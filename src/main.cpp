// bibbity command-line entry point (FR-23). Grows a subcommand per milestone.
//
//   bibbity load <model_dir> [--willneed]          time the load, count page faults (M3)
//   bibbity generate <model_dir> <ids_file> [n]    greedy-generate n tokens (default 32)
//
// Tokenization stays in Python in v1 (FR-7):
//   uv run --project tools python tools/tokenize_prompt.py models/Qwen3.5-0.8B prompt.txt > ids.txt
//   ./build/release/bibbity generate models/Qwen3.5-0.8B ids.txt 32
//   uv run --project tools python tools/tokenize_prompt.py models/Qwen3.5-0.8B --decode <ids>

#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "loader/config.h"
#include "loader/safetensors.h"
#include "model/forward.h"
#include "model/weights.h"
#include "state/state.h"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Faults {
    long minor;  // page was in RAM (page cache), only the mapping was missing
    long major;  // page had to be read from disk
};

Faults faults_now() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return {ru.ru_minflt, ru.ru_majflt};
}

int cmd_load(const std::string& dir, bool willneed) {
    using namespace bibbity;
    const Faults f0 = faults_now();
    const auto t0 = Clock::now();

    Result<ModelConfig> cfg = load_config(dir);
    if (!cfg) {
        std::fprintf(stderr, "error: %s\n", cfg.error().c_str());
        return 1;
    }
    Result<std::string> path = find_checkpoint(dir);
    if (!path) {
        std::fprintf(stderr, "error: %s\n", path.error().c_str());
        return 1;
    }
    const auto t_open = Clock::now();
    Result<Safetensors> st = Safetensors::open(path.value());
    if (!st) {
        std::fprintf(stderr, "error: %s\n", st.error().c_str());
        return 1;
    }
    if (willneed) {
        st.value().file().advise_willneed();
    }
    const double open_ms = ms_since(t_open);
    const Faults f1 = faults_now();

    const auto t_conv = Clock::now();
    Result<ModelWeights> w = load_weights(st.value(), cfg.value());
    if (!w) {
        std::fprintf(stderr, "error: %s\n", w.error().c_str());
        return 1;
    }
    const double conv_ms = ms_since(t_conv);
    const double total_ms = ms_since(t0);
    const Faults f2 = faults_now();

    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    const double rss_gb = static_cast<double>(ru.ru_maxrss) / 1e9;  // macOS reports bytes
    const double file_gb = static_cast<double>(st.value().file().bytes().size()) / 1e9;

    std::printf("load %s%s\n", path.value().c_str(), willneed ? " (MADV_WILLNEED)" : "");
    std::printf("  map + header      %8.1f ms   faults: minor %ld, major %ld\n", open_ms,
                f1.minor - f0.minor, f1.major - f0.major);
    std::printf("  bf16 -> fp32      %8.1f ms   faults: minor %ld, major %ld\n", conv_ms,
                f2.minor - f1.minor, f2.major - f1.major);
    std::printf("  total             %8.1f ms   read %.2f GB from the mapping: %.2f GB/s\n",
                total_ms, file_gb, file_gb / (conv_ms / 1e3));
    std::printf("  peak RSS          %8.2f GB   (%zu layers)\n", rss_gb, w.value().layers.size());
    return 0;
}

// <|im_end|>: the chat template's end of turn (config.json's eos_token_id is the pad token).
constexpr std::int32_t kImEnd = 248046;

int cmd_generate(const std::string& dir, const std::string& ids_path, std::int64_t max_new) {
    using namespace bibbity;
    std::vector<std::int32_t> prompt;
    {
        std::ifstream f(ids_path);
        if (!f) {
            std::fprintf(stderr, "error: cannot open %s\n", ids_path.c_str());
            return 1;
        }
        long long id = 0;
        while (f >> id) {
            prompt.push_back(static_cast<std::int32_t>(id));
        }
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "error: no token ids in %s\n", ids_path.c_str());
        return 1;
    }
    Result<ModelConfig> cfg = load_config(dir);
    Result<std::string> path = cfg ? find_checkpoint(dir) : Result<std::string>(Error{cfg.error()});
    Result<Safetensors> st =
        path ? Safetensors::open(path.value()) : Result<Safetensors>(Error{path.error()});
    if (!st) {
        std::fprintf(stderr, "error: %s\n", st.error().c_str());
        return 1;
    }
    st.value().file().advise_willneed();  // 2x faster when cold (M3), small cost when warm
    Result<ModelWeights> w = load_weights(st.value(), cfg.value());
    if (!w) {
        std::fprintf(stderr, "error: %s\n", w.error().c_str());
        return 1;
    }
    for (std::int32_t id : prompt) {
        if (id < 0 || id >= cfg.value().vocab) {
            std::fprintf(stderr, "error: token id %d out of range\n", id);
            return 1;
        }
    }

    // Prefill and decode timed separately (PR-2): they're different problems.
    const ModelConfig& c = cfg.value();
    const std::int64_t ctx = static_cast<std::int64_t>(prompt.size()) + max_new;
    ModelState state = make_state(c, ctx);
    Workspace ws = make_workspace(c, kDefaultChunk, ctx);
    Tensor logits({c.vocab});
    const auto t0 = Clock::now();
    forward(w.value(), c, prompt, state, ws, logits.view());
    const double prefill_ms = ms_since(t0);
    std::vector<std::int32_t> out;
    const auto t1 = Clock::now();
    while (static_cast<std::int64_t>(out.size()) < max_new) {
        const std::int32_t next = argmax(logits.view());
        out.push_back(next);
        if (next == kImEnd || static_cast<std::int64_t>(out.size()) == max_new) break;
        const std::int32_t one[] = {next};
        forward(w.value(), c, one, state, ws, logits.view());
    }
    const double decode_ms = ms_since(t1);

    for (std::size_t i = 0; i < out.size(); ++i) {
        std::printf("%s%d", i ? " " : "", out[i]);
    }
    std::printf("\n");
    const double n_dec = out.size() > 1 ? static_cast<double>(out.size() - 1) : 1.0;
    std::fprintf(
        stderr,
        "prefill %zu tokens: %.1f ms (%.1f tok/s) | decode %zu tokens: %.1f ms (%.2f tok/s)\n",
        prompt.size(), prefill_ms, static_cast<double>(prompt.size()) / (prefill_ms / 1e3),
        out.size() - 1, decode_ms, n_dec / (decode_ms / 1e3));
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "load") == 0) {
        const bool willneed = argc >= 4 && std::strcmp(argv[3], "--willneed") == 0;
        return cmd_load(argv[2], willneed);
    }
    if (argc >= 4 && std::strcmp(argv[1], "generate") == 0) {
        const std::int64_t n = argc >= 5 ? std::atoll(argv[4]) : 32;
        if (n <= 0) {
            std::fprintf(stderr, "error: n must be > 0\n");
            return 2;
        }
        return cmd_generate(argv[2], argv[3], n);
    }
    std::fprintf(
        stderr,
        "usage:\n"
        "  bibbity load <model_dir> [--willneed]          time the load, count page faults\n"
        "  bibbity generate <model_dir> <ids_file> [n]    greedy-generate n tokens (default 32)\n");
    return 2;
}
