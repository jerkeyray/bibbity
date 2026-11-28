// bibbity command-line entry point (FR-23). Grows a subcommand per milestone.
//
//   bibbity load <model_dir> [--willneed]   time the load, count page faults (M3 prove-it)

#include <sys/resource.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>

#include "loader/config.h"
#include "loader/safetensors.h"
#include "model/weights.h"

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

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "load") == 0) {
        const bool willneed = argc >= 4 && std::strcmp(argv[3], "--willneed") == 0;
        return cmd_load(argv[2], willneed);
    }
    std::fprintf(stderr,
                 "usage:\n"
                 "  bibbity load <model_dir> [--willneed]   time the load, count page faults\n");
    return 2;
}
