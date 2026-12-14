// bibbity command line.
//
//   bibbity load <model_dir> [--willneed]              time the load, count page faults
//   bibbity generate <model_dir> <ids_file> [n] [--trace] [sampling flags]
//                                                      generate n tokens (default 32), greedy
//                                                      unless sampling flags are given;
//                                                      --trace: per-op table for the decode steps
//     sampling: --temp T  --top-k K  --top-p P  --presence X  --seed S
//                    --recommended  (Qwen3.5 text, thinking off: T 1.0, top-k 20, presence 2.0)
//   bibbity bench-decode <model_dir> [ctx ...]         decode tok/s at each context length
//   bibbity profile-decode <model_dir> [--ctx N] [--steps N] [--seconds S]
//                                                      where a decode step's time goes: traced
//                                                      ops, untraced time, the pool; --seconds:
//                                                      sustained tok/s over time instead
//   bibbity memory <model_dir> [ctx ...]               KV cache vs DeltaNet state bytes
//   bibbity prefix-bench <model_dir> <ids_file>        prefix-cache checkpoint policies
//   bibbity prefix-evict <model_dir> <ids_file>        eviction rules x budgets (simulated)
//   bibbity lossy-ckpt <model_dir> <calib_ids> <eval_ids>  drift from bf16/ragged checkpoints
//   bibbity spec-bench <model_dir> <ids_file> [n] [reps]  speculative decoding vs greedy
//   bibbity chat-worker <model_dir> [--ctx N] [--sample] [--seed S] [--drafter lookup|mtp|both]
//                                                      engine side of tools/chat.py (line protocol)
//
// Tokenization is in Python:
//   uv run --project tools python tools/tokenize_prompt.py models/Qwen3.5-0.8B prompt.txt > ids.txt
//   ./build/release/bibbity generate models/Qwen3.5-0.8B ids.txt 32
//   uv run --project tools python tools/tokenize_prompt.py models/Qwen3.5-0.8B --decode <ids>

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <memory>
#include <string>
#include <vector>

#include "counting/alloc_counter.h"
#include "loader/config.h"
#include "loader/safetensors.h"
#include "model/chat.h"
#include "model/forward.h"
#include "model/weights.h"
#include "research/lossy_checkpoint.h"
#include "research/prefix_bench.h"
#include "research/spec_bench.h"
#include "runtime/trace.h"
#include "sample/sampler.h"
#include "sched/thread_pool.h"
#include "state/state.h"

namespace {

using namespace bibbity;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// <|im_end|>: the chat template's end of turn (config.json's eos_token_id is the pad token).
constexpr std::int32_t kImEnd = 248046;

struct Faults {
    long minor;  // page was in RAM (page cache), only the mapping was missing
    long major;  // page had to be read from disk
};

Faults faults_now() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return {ru.ru_minflt, ru.ru_majflt};
}

struct Loaded {
    ModelConfig cfg;
    Safetensors st;
    ModelWeights w;
};

// The checkpoint stays in BF16. Only the in-memory representation changes.
struct WeightOptions {
    WeightFormat format;
    Int4Scale scale = Int4Scale::Peak;
};

WeightOptions weight_options() {
    const char* v = std::getenv("BIBBITY_WEIGHTS");
    if (v && std::strcmp(v, "w4a8-fit") == 0) return {WeightFormat::W4A8, Int4Scale::Fitted};
    if (v && std::strcmp(v, "w4a8") == 0) return {WeightFormat::W4A8};
    if (v && std::strcmp(v, "f32") == 0) return {WeightFormat::F32};
    return {WeightFormat::BF16};
}

std::unique_ptr<Loaded> load_model(const std::string& dir, bool willneed) {
    Result<ModelConfig> cfg = load_config(dir);
    Result<std::string> path = cfg ? find_checkpoint(dir) : Result<std::string>(Error{cfg.error()});
    Result<Safetensors> st =
        path ? Safetensors::open(path.value()) : Result<Safetensors>(Error{path.error()});
    if (!st) {
        std::fprintf(stderr, "error: %s\n", st.error().c_str());
        return nullptr;
    }
    if (willneed) {
        st.value().file().advise_willneed();  // 2x faster cold, small cost warm
    }
    const auto options = weight_options();
    auto w = load_weights(st.value(), cfg.value(), options.format, options.scale);
    if (!w) {
        std::fprintf(stderr, "error: %s\n", w.error().c_str());
        return nullptr;
    }
    return std::make_unique<Loaded>(
        Loaded{std::move(cfg).value(), std::move(st).value(), std::move(w).value()});
}

int cmd_load(const std::string& dir, bool willneed) {
    const Faults f0 = faults_now();
    const auto t0 = Clock::now();
    Result<ModelConfig> cfg = load_config(dir);
    Result<std::string> path = cfg ? find_checkpoint(dir) : Result<std::string>(Error{cfg.error()});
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
    const auto options = weight_options();
    auto w = load_weights(st.value(), cfg.value(), options.format, options.scale);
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
    std::int64_t matrix_bytes = w.value().embed.bytes();
    for (const LayerWeights& l : w.value().layers) {
        matrix_bytes += l.mlp.gate.bytes() + l.mlp.up.bytes() + l.mlp.down.bytes();
        if (l.type == LayerType::Attention) {
            matrix_bytes += l.attn.q_proj.bytes() + l.attn.k_proj.bytes() +
                            l.attn.v_proj.bytes() + l.attn.o_proj.bytes();
        } else {
            matrix_bytes += l.delta.in_proj_qkv.bytes() + l.delta.in_proj_z.bytes() +
                            l.delta.in_proj_a.bytes() + l.delta.in_proj_b.bytes() +
                            l.delta.out_proj.bytes();
        }
    }
    const char* qname = options.scale == Int4Scale::Fitted ? "w4a8-fit" : "w4a8";
    const bool packed = w.value().embed.format() == WeightFormat::W4A8;
    const bool bf16 = w.value().embed.format() == WeightFormat::BF16;
    std::printf("  weights (%s)    %8.1f ms   faults: minor %ld, major %ld\n",
                packed ? qname : bf16 ? "bf16" : "fp32", conv_ms,
                f2.minor - f1.minor, f2.major - f1.major);
    std::printf("  total             %8.1f ms   file %.2f GB, matrices %.2f GB (%s)\n", total_ms,
                file_gb, static_cast<double>(matrix_bytes) / 1e9,
                packed ? "packed + bf16" : bf16 ? "borrowed from the mapping" : "widened copies");
    std::printf("  peak RSS          %8.2f GB   (%zu layers)\n", rss_gb, w.value().layers.size());
    return 0;
}

void print_trace(std::int64_t steps) {
    std::vector<TraceEntry> e = trace().entries();
    std::sort(e.begin(), e.end(),
              [](const TraceEntry& a, const TraceEntry& b) { return a.ns > b.ns; });
    std::int64_t total_ns = 0;
    for (const TraceEntry& x : e) total_ns += x.ns;
    std::fprintf(stderr, "\nper-op trace, %lld decode steps (sorted by time)\n",
                 static_cast<long long>(steps));
    std::fprintf(stderr, "  %-16s %7s %10s %7s %10s %9s %7s\n", "op", "calls", "ms/token", "share",
                 "MB/token", "GB/s", "allocs");
    for (const TraceEntry& x : e) {
        const double ms = static_cast<double>(x.ns) / 1e6 / static_cast<double>(steps);
        const double mb = static_cast<double>(x.bytes) / 1e6 / static_cast<double>(steps);
        std::fprintf(stderr, "  %-16.*s %7lld %10.2f %6.1f%% %10.1f %9.2f %7lld\n",
                     static_cast<int>(x.name.size()), x.name.data(),
                     static_cast<long long>(x.calls), ms,
                     100.0 * static_cast<double>(x.ns) / static_cast<double>(total_ns), mb,
                     x.ns > 0 ? static_cast<double>(x.bytes) / static_cast<double>(x.ns) : 0.0,
                     static_cast<long long>(x.allocs));
    }
}

int cmd_generate(const std::string& dir, const std::string& ids_path, std::int64_t max_new,
                 bool with_trace, const SamplingParams& sp) {
    std::vector<std::int32_t> prompt;
    {
        std::ifstream f(ids_path);
        if (!f) {
            std::fprintf(stderr, "error: cannot open %s\n", ids_path.c_str());
            return 1;
        }
        long long id = 0;
        while (f >> id) prompt.push_back(static_cast<std::int32_t>(id));
    }
    if (prompt.empty()) {
        std::fprintf(stderr, "error: no token ids in %s\n", ids_path.c_str());
        return 1;
    }
    const std::unique_ptr<Loaded> m = load_model(dir, true);
    if (!m) return 1;
    const ModelConfig& c = m->cfg;
    for (std::int32_t id : prompt) {
        if (id < 0 || id >= c.vocab) {
            std::fprintf(stderr, "error: token id %d out of range\n", id);
            return 1;
        }
    }

    // Prefill and decode timed separately: they're different problems.
    const std::int64_t ctx = static_cast<std::int64_t>(prompt.size()) + max_new;
    ModelState state = make_state(c, ctx);
    Workspace ws = make_workspace(c, kDefaultChunk, ctx);
    Tensor logits({c.vocab});
    Sampler sampler(c.vocab, sp);
    const auto t0 = Clock::now();
    prefill(m->w, c, prompt, state, ws, logits.view());
    const double prefill_ms = ms_since(t0);

    std::vector<std::int32_t> out;
    out.reserve(static_cast<std::size_t>(max_new));
    if (with_trace) {
        g_alloc_counter = test::allocation_counter();
        trace().clear();
        trace().enable(true);  // the decode steps only
    }
    const auto t1 = Clock::now();
    while (static_cast<std::int64_t>(out.size()) < max_new) {
        const std::int32_t next = sampler.sample(logits.view());
        sampler.observe(next);
        out.push_back(next);
        if (next == kImEnd || static_cast<std::int64_t>(out.size()) == max_new) break;
        const std::int32_t one[] = {next};
        forward(m->w, c, one, state, ws, logits.view());
    }
    const double decode_ms = ms_since(t1);
    trace().enable(false);

    for (std::size_t i = 0; i < out.size(); ++i) std::printf("%s%d", i ? " " : "", out[i]);
    std::printf("\n");
    const auto steps = static_cast<std::int64_t>(out.size()) - 1;
    std::fprintf(
        stderr,
        "prefill %zu tokens: %.1f ms (%.1f tok/s) | decode %lld tokens: %.1f ms (%.2f tok/s)\n",
        prompt.size(), prefill_ms, static_cast<double>(prompt.size()) / (prefill_ms / 1e3),
        static_cast<long long>(steps), decode_ms,
        steps > 0 ? static_cast<double>(steps) / (decode_ms / 1e3) : 0.0);
    if (sp.temperature > 0.0f) {
        std::fprintf(stderr,
                     "sampling: temperature %.2f, top-k %lld, top-p %.2f, presence %.2f, seed "
                     "%llu\n",
                     static_cast<double>(sp.temperature), static_cast<long long>(sp.top_k),
                     static_cast<double>(sp.top_p), static_cast<double>(sp.presence_penalty),
                     static_cast<unsigned long long>(sp.seed));
    }
    if (with_trace && steps > 0) print_trace(steps);
    return 0;
}

std::vector<std::int64_t> parse_contexts(int argc, char** argv, int first,
                                         std::vector<std::int64_t> fallback) {
    std::vector<std::int64_t> v;
    for (int i = first; i < argc; ++i) v.push_back(std::atoll(argv[i]));
    return v.empty() ? fallback : v;
}

// Decode speed as the context grows. Timing doesn't depend on what's in the cache, only
// on how much, so each run marks `ctx` positions as filled (zeros) instead of running a
// prefill. The DeltaNet state is fixed size, so only attention cost should grow.
int cmd_bench_decode(const std::string& dir, const std::vector<std::int64_t>& contexts) {
    const std::unique_ptr<Loaded> m = load_model(dir, true);
    if (!m) return 1;
    const ModelConfig& c = m->cfg;
    constexpr std::int64_t kSteps = 8;
    Tensor logits({c.vocab});
    std::printf("| context | decode ms/token (median of %lld) | tok/s | attention share |\n",
                static_cast<long long>(kSteps));
    std::printf("| --- | --- | --- | --- |\n");
    for (std::int64_t ctx : contexts) {
        ModelState state = make_state(c, ctx + kSteps);
        for (KVCache& kv : state.kv) {
            if (kv.k.empty()) continue;
            std::fill_n(kv.k.data(), kv.k.numel(), 0.0f);
            std::fill_n(kv.v.data(), kv.v.numel(), 0.0f);
            kv.len = ctx;
        }
        state.pos = ctx;
        Workspace ws = make_workspace(c, 1, ctx + kSteps);
        std::vector<double> ms;
        trace().clear();
        trace().enable(true);
        for (std::int64_t s = 0; s < kSteps; ++s) {
            const std::int32_t tok[] = {760};
            const auto t0 = Clock::now();
            forward(m->w, c, tok, state, ws, logits.view());
            ms.push_back(ms_since(t0));
        }
        trace().enable(false);
        std::int64_t attend = 0;
        std::int64_t total = 0;
        for (const TraceEntry& e : trace().entries()) {
            total += e.ns;
            if (e.name == "attn.attend") attend = e.ns;
        }
        std::sort(ms.begin(), ms.end());
        const double med = ms[ms.size() / 2];
        std::printf("| %lld | %.1f | %.2f | %.1f%% |\n", static_cast<long long>(ctx), med,
                    1e3 / med,
                    100.0 * static_cast<double>(attend) /
                        static_cast<double>(std::max<std::int64_t>(total, 1)));
    }
    return 0;
}

// Where a decode step's wall time goes. Like bench-decode, the context is filled with zeros
// (timing depends on how much is cached, not on what). Three views of the same steps:
//   - the per-op trace, and the wall time no traced scope covers
//   - the pool: time inside run(), the caller's wait for stragglers, how busy the threads were
//   - the rest: wall time outside run(), i.e. work done by the calling thread alone
// The trace and the pool counters each add a few clock reads, so the run is repeated with
// both off for the clean tok/s.
//
// --seconds S runs decode back to back for S seconds instead and prints tok/s per window, to
// show how speed changes as the machine warms up. Every 256 steps the context is rewound to
// --ctx so the attention cost stays the same.
int cmd_profile_decode(const std::string& dir, std::int64_t ctx, std::int64_t steps,
                       double seconds) {
    const std::unique_ptr<Loaded> m = load_model(dir, true);
    if (!m) return 1;
    const ModelConfig& c = m->cfg;
    constexpr std::int64_t kRewind = 256;
    const auto capacity = ctx + (seconds > 0 ? kRewind : std::max(steps, std::int64_t{16})) + 1;
    auto fresh_state = [&] {
        ModelState initial = make_state(c, capacity);
        for (KVCache& kv : initial.kv) {
            if (kv.k.empty()) continue;
            std::fill_n(kv.k.data(), kv.k.numel(), 0.0f);
            std::fill_n(kv.v.data(), kv.v.numel(), 0.0f);
        }
        return initial;
    };
    ModelState state = fresh_state();
    auto rewind = [&] {
        for (KVCache& kv : state.kv) {
            if (!kv.k.empty()) kv.len = ctx;
        }
        state.pos = ctx;
    };
    rewind();
    Workspace ws = make_workspace(c, 1, capacity);
    Tensor logits({c.vocab});
    Sampler sampler(c.vocab, SamplingParams{});
    sched::ThreadPool& pool = sched::pool();
    constexpr std::int32_t kStartToken = 760;
    std::int32_t tok = kStartToken;
    auto step = [&] {
        const std::int32_t one[] = {tok};
        forward(m->w, c, one, state, ws, logits.view());
        tok = sampler.sample(logits.view());  // greedy: an argmax over the vocab, as in generate
    };

    std::fprintf(stderr, "threads %d, spin %lld us, ctx %lld\n", pool.size(),
                 static_cast<long long>(sched::spin_us()), static_cast<long long>(ctx));

    using Policy = sched::ThreadPool::Policy;
    const auto policy = pool.gemv_policy();
    const char* mode = policy == Policy::weighted ? "weighted" :
                       policy == Policy::guided ? "guided" : "baseline";
    std::fprintf(stderr, "GEMV schedule %s\n", mode);

    // Nearest-rank percentile for a nonempty window of step latencies.
    auto sorted_p95 = [](const std::vector<double>& v) {
        return v[v.size() - 1 - v.size() / 20];
    };
    if (seconds > 0) {
        // Sustained: one line per window of ~5 s.
        std::printf("| t (s) | tok/s | ms/token | p95 ms |\n| --- | --- | --- | --- |\n");
        std::vector<double> samples;
        samples.reserve(1024);
        const auto start = Clock::now();
        auto win = start;
        std::int64_t since_rewind = 0;
        for (;;) {
            const auto t0 = Clock::now();
            step();
            samples.push_back(ms_since(t0));
            if (++since_rewind == kRewind) {
                rewind();
                since_rewind = 0;
            }
            const double w = ms_since(win);
            const double elapsed = ms_since(start);
            const bool finished = elapsed >= seconds * 1e3;
            if (w >= 5000.0 || finished) {
                const auto n = static_cast<double>(samples.size());
                std::sort(samples.begin(), samples.end());
                const double p95 = sorted_p95(samples);
                std::printf("| %.2f | %.1f | %.2f | %.2f |\n", elapsed / 1e3,
                            n / (w / 1e3), w / n, p95);
                std::fflush(stdout);
                samples.clear();
                win = Clock::now();
                if (finished) break;
            }
        }
        return 0;
    }

    // Warm up: page in the weights, wake the workers, settle the caches.
    for (int i = 0; i < 16; ++i) step();

    rusage ru0{};
    rusage ru1{};
    auto timed = [&](bool instrument, std::vector<double>& ms_out) {
        ms_out.reserve(static_cast<std::size_t>(steps));
        state = ModelState{};
        state = fresh_state();
        tok = kStartToken;
        sampler.reset();
        rewind();
        if (instrument) {
            trace().clear();
            trace().enable(true);
            pool.reset_stats();
            pool.enable_stats(true);
            getrusage(RUSAGE_SELF, &ru0);
        }
        for (std::int64_t s = 0; s < steps; ++s) {
            const auto t0 = Clock::now();
            step();
            ms_out.push_back(ms_since(t0));
        }
        if (instrument) getrusage(RUSAGE_SELF, &ru1);
        trace().enable(false);
        pool.enable_stats(false);
    };
    auto median = [](std::vector<double>& v) {
        std::sort(v.begin(), v.end());
        return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
    };

    std::vector<double> clean;
    timed(false, clean);
    std::vector<double> inst;
    timed(true, inst);
    const double clean_ms = median(clean);
    const double p95 = sorted_p95(clean);  // median() sorted the samples
    const double inst_ms = median(inst);
    const sched::ThreadPool::Stats ps = pool.stats();

    double wall_ms = 0;
    for (double x : inst) wall_ms += x;
    const double per = static_cast<double>(steps);
    std::int64_t traced_ns = 0;
    std::int64_t traced_bytes = 0;
    for (const TraceEntry& e : trace().entries()) {
        traced_ns += e.ns;
        traced_bytes += e.bytes;
    }
    const double tok_ms = wall_ms / per;
    const double traced_ms = static_cast<double>(traced_ns) / 1e6 / per;
    const double run_ms = static_cast<double>(ps.run_ns) / 1e6 / per;
    const double tail_ms = static_cast<double>(ps.tail_ns) / 1e6 / per;
    const double busy_ms = static_cast<double>(ps.busy_ns) / 1e6 / per;
    const double gb = static_cast<double>(traced_bytes) / 1e9 / per;

    std::printf("decode, ctx %lld, %lld steps, %d threads, spin %lld us\n",
                static_cast<long long>(ctx), static_cast<long long>(steps), pool.size(),
                static_cast<long long>(sched::spin_us()));
    std::printf("  clean        %7.2f ms/token median  %6.2f tok/s  %6.1f GB/s over %.3f GB\n",
                clean_ms, 1e3 / clean_ms, gb / (clean_ms / 1e3), gb);
    std::printf("  p95          %7.2f ms/token clean\n", p95);
    std::printf("  instrumented %7.2f ms/token median  (%+.1f%% vs clean)\n", inst_ms,
                100.0 * (inst_ms / clean_ms - 1.0));
    std::printf("  breakdown    %7.2f ms/token instrumented mean\n", tok_ms);
    std::printf("  traced ops   %7.2f ms   untraced %6.3f ms\n", traced_ms, tok_ms - traced_ms);
    std::printf("  in pool run  %7.2f ms   (%.1f jobs, %.1f tasks/job, caller ran %.0f%% of "
                "tasks)\n",
                run_ms, static_cast<double>(ps.jobs) / per,
                ps.jobs ? static_cast<double>(ps.tasks) / static_cast<double>(ps.jobs) : 0.0,
                ps.tasks ? 100.0 * static_cast<double>(ps.caller_tasks) /
                               static_cast<double>(ps.tasks)
                         : 0.0);
    std::printf("    caller waiting on stragglers %6.3f ms (%.1f us/job)\n", tail_ms,
                ps.jobs ? static_cast<double>(ps.tail_ns) / 1e3 / static_cast<double>(ps.jobs)
                        : 0.0);
    std::printf("    thread-busy  %7.2f ms of %.2f available (%.0f%%)\n", busy_ms,
                run_ms * pool.size(), run_ms > 0 ? 100.0 * busy_ms / (run_ms * pool.size()) : 0.0);
    std::printf("    job shape       jobs/token  claims/job   run us/token   wait us/token\n");
    for (const auto& b : pool.breakdown()) {
        if (!b.jobs) break;
        const double jobs = static_cast<double>(b.jobs);
        std::printf("    %-9s %6lldx%-5lld %6.1f %9.1f %13.1f %14.1f\n", b.shape.op,
                    static_cast<long long>(b.shape.rows), static_cast<long long>(b.shape.cols),
                    jobs / per, static_cast<double>(b.tasks) / jobs,
                    static_cast<double>(b.run_ns) / 1e3 / per,
                    static_cast<double>(b.tail_ns) / 1e3 / per);
    }
    std::printf("  outside pool %7.2f ms   (calling thread alone)\n", tok_ms - run_ms);
    // Context switches of the whole process (all threads): involuntary means the scheduler
    // took the core away, voluntary means a thread blocked (a worker going to sleep).
    std::printf("  switches     %7.1f involuntary, %.1f voluntary per token\n",
                static_cast<double>(ru1.ru_nivcsw - ru0.ru_nivcsw) / per,
                static_cast<double>(ru1.ru_nvcsw - ru0.ru_nvcsw) / per);
    print_trace(steps);
    return 0;
}

// What the state costs at each context length: the KV cache grows with it, the DeltaNet
// state doesn't. Computed from real allocations, fp32.
int cmd_memory(const std::string& dir, const std::vector<std::int64_t>& contexts) {
    Result<ModelConfig> cfg = load_config(dir);
    if (!cfg) {
        std::fprintf(stderr, "error: %s\n", cfg.error().c_str());
        return 1;
    }
    std::printf(
        "| context | KV cache (6 layers, fp32) | DeltaNet state (18 layers) | KV / DeltaNet |\n");
    std::printf("| --- | --- | --- | --- |\n");
    for (std::int64_t ctx : contexts) {
        const ModelState s = make_state(cfg.value(), ctx);
        const StateBytes b = state_bytes(s);
        std::printf("| %lld | %.1f MiB | %.1f MiB | %.2fx |\n", static_cast<long long>(ctx),
                    static_cast<double>(b.kv_allocated) / (1 << 20),
                    static_cast<double>(b.deltanet) / (1 << 20),
                    static_cast<double>(b.kv_allocated) / static_cast<double>(b.deltanet));
    }
    return 0;
}

int cmd_prefix_bench(const std::string& dir, const std::string& ids_path) {
    std::vector<std::int32_t> text;
    {
        std::ifstream f(ids_path);
        long long id = 0;
        while (f >> id) text.push_back(static_cast<std::int32_t>(id));
    }
    if (text.size() < 2600) {
        std::fprintf(stderr, "error: %s needs at least 2,600 token ids (has %zu)\n",
                     ids_path.c_str(), text.size());
        return 1;
    }
    const std::unique_ptr<Loaded> m = load_model(dir, true);
    if (!m) return 1;
    run_prefix_bench(m->w, m->cfg, make_workloads(text));
    return 0;
}

// Simulated: needs only the config, not the weights.
int cmd_prefix_evict(const std::string& dir, const std::string& ids_path) {
    std::vector<std::int32_t> text;
    {
        std::ifstream f(ids_path);
        long long id = 0;
        while (f >> id) text.push_back(static_cast<std::int32_t>(id));
    }
    if (text.size() < 3900) {
        std::fprintf(stderr, "error: %s needs at least 3,900 token ids (has %zu)\n",
                     ids_path.c_str(), text.size());
        return 1;
    }
    Result<ModelConfig> cfg = load_config(dir);
    if (!cfg) {
        std::fprintf(stderr, "error: %s\n", cfg.error().c_str());
        return 1;
    }
    std::vector<Workload> wl = make_workloads(text);
    for (std::uint64_t seed : {1, 2, 3}) {
        Workload m = make_mixed_workload(text, seed);
        m.name += " (seed " + std::to_string(seed) + ")";
        wl.push_back(std::move(m));
    }
    run_eviction_sweep(cfg.value(), wl);
    return 0;
}

std::vector<std::int32_t> read_ids(const std::string& path) {
    std::vector<std::int32_t> ids;
    std::ifstream f(path);
    long long id = 0;
    while (f >> id) ids.push_back(static_cast<std::int32_t>(id));
    return ids;
}

int cmd_lossy_ckpt(const std::string& dir, const std::string& calib_path,
                   const std::string& eval_path) {
    const std::vector<std::int32_t> calib = read_ids(calib_path);
    const std::vector<std::int32_t> eval = read_ids(eval_path);
    if (calib.empty() || eval.size() < 3232) {
        std::fprintf(stderr, "error: need calibration ids and >= 3,232 eval ids (have %zu, %zu)\n",
                     calib.size(), eval.size());
        return 1;
    }
    const std::unique_ptr<Loaded> m = load_model(dir, true);
    if (!m) return 1;
    run_lossy_checkpoint_sweep(m->w, m->cfg, calib, eval);
    return 0;
}

int cmd_spec_bench(const std::string& dir, const std::string& ids_path, std::int64_t n,
                   int reps) {
    const std::vector<std::int32_t> prompt = read_ids(ids_path);
    if (prompt.empty()) {
        std::fprintf(stderr, "error: no token ids in %s\n", ids_path.c_str());
        return 1;
    }
    const std::unique_ptr<Loaded> m = load_model(dir, true);
    if (!m) return 1;
    run_spec_bench(m->w, m->cfg, prompt, n, reps);
    return 0;
}

// The engine side of tools/chat.py: keeps the model and the conversation in memory and talks
// a line protocol on stdin/stdout.
//   <- READY <vocab> <ctx>
//   -> TURN <max_new> <eos> <header_end> <n> <id> x n   whole conversation, rendered
//   <- T <id>                                          each reply token, as it's decided
//   <- END <eos|length> <tokens> <prefilled> <reused> <prefill_ms> <decode_ms> <drafted> <accepted>
//   <- ERR <message>
//   -> RESET   <- OK          forget the conversation
//   -> QUIT
int cmd_chat_worker(const std::string& dir, std::int64_t ctx, bool sample, std::uint64_t seed,
                    std::optional<Drafter> drafter) {
    const std::unique_ptr<Loaded> m = load_model(dir, true);
    if (!m) return 1;
    std::optional<SamplingParams> sampling;
    if (sample) {
        sampling = qwen_recommended(seed);
        drafter = Drafter::PromptLookup;  // sampled decode makes no drafts
    } else if (!drafter) {
        drafter = m->w.mtp ? Drafter::Both : Drafter::PromptLookup;
    }
    if (*drafter != Drafter::PromptLookup && !m->w.mtp) {
        std::printf("ERR this checkpoint has no MTP block\n");
        return 1;
    }
    ChatSession session(m->w, m->cfg, ctx, sampling, *drafter);
    std::printf("READY %lld %lld\n", static_cast<long long>(m->cfg.vocab),
                static_cast<long long>(ctx));
    std::fflush(stdout);

    std::string line;
    std::vector<std::int32_t> ids;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::string cmd;
        in >> cmd;
        if (cmd == "QUIT") break;
        if (cmd == "RESET") {
            session.reset();
            std::printf("OK\n");
            std::fflush(stdout);
            continue;
        }
        if (cmd != "TURN") {
            std::printf("ERR unknown command %s\n", cmd.c_str());
            std::fflush(stdout);
            continue;
        }
        long long max_new = 0;
        long long eos = 0;
        long long header_end = 0;
        long long n = 0;
        in >> max_new >> eos >> header_end >> n;
        ids.clear();
        for (long long i = 0, id = 0; i < n && in >> id; ++i) {
            ids.push_back(static_cast<std::int32_t>(id));
        }
        bool bad = !in || n <= 0 || max_new <= 0 || static_cast<long long>(ids.size()) != n;
        for (std::int32_t id : ids) bad = bad || id < 0 || id >= m->cfg.vocab;
        if (bad) {
            std::printf("ERR malformed TURN\n");
            std::fflush(stdout);
            continue;
        }
        if (n + max_new > ctx) {
            std::printf("ERR context %lld + %lld > %lld\n", n, max_new,
                        static_cast<long long>(ctx));
            std::fflush(stdout);
            continue;
        }
        const TurnStats ts = session.turn(ids, header_end, max_new, static_cast<std::int32_t>(eos),
                                          [](std::int32_t token) {
                                              std::printf("T %d\n", token);
                                              std::fflush(stdout);
                                          });
        std::printf("END %s %lld %lld %lld %.1f %.1f %lld %lld\n", ts.ended ? "eos" : "length",
                    static_cast<long long>(ts.tokens), static_cast<long long>(ts.prefilled),
                    static_cast<long long>(ts.reused), ts.prefill_ms, ts.decode_ms,
                    static_cast<long long>(ts.drafted), static_cast<long long>(ts.accepted));
        std::fflush(stdout);
    }
    return 0;
}

int usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  bibbity load <model_dir> [--willneed]\n"
                 "  (BIBBITY_WEIGHTS=bf16 (default), f32, w4a8 or w4a8-fit)\n"
                 "  bibbity generate <model_dir> <ids_file> [n] [--trace]\n"
                 "      [--temp T] [--top-k K] [--top-p P] [--presence X] [--seed S]\n"
                 "      [--recommended]\n"
                 "  bibbity bench-decode <model_dir> [ctx ...]   (default 64 512 2048 8192)\n"
                 "  bibbity profile-decode <model_dir> [--ctx N] [--steps N] [--seconds S]\n"
                 "      (default ctx 64, 128 steps; BIBBITY_THREADS, BIBBITY_SPIN_US)\n"
                 "  bibbity memory <model_dir> [ctx ...]         (default 1024 8192 32768)\n"
                 "  bibbity prefix-bench <model_dir> <ids_file>  (ids: >= 2,600 tokens of text)\n"
                 "  bibbity prefix-evict <model_dir> <ids_file>  (ids: >= 3,900; simulated)\n"
                 "  bibbity lossy-ckpt <model_dir> <calib_ids> <eval_ids>  (eval: >= 3,232 ids)\n"
                 "  bibbity spec-bench <model_dir> <ids_file> [n] [reps]  (default 128, 3)\n"
                 "  bibbity chat-worker <model_dir> [--ctx N] [--sample] [--seed S]\n"
                 "                      [--drafter lookup|mtp|both]\n"
                 "      (the engine side of tools/chat.py)\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string cmd = argv[1];
    const std::string dir = argv[2];
    if (cmd == "load") {
        return cmd_load(dir, argc >= 4 && std::strcmp(argv[3], "--willneed") == 0);
    }
    if (cmd == "generate" && argc >= 4) {
        std::int64_t n = 32;
        bool with_trace = false;
        SamplingParams sp;  // greedy
        for (int i = 4; i < argc; ++i) {
            const std::string a = argv[i];
            const bool has_value = i + 1 < argc;
            if (a == "--trace") {
                with_trace = true;
            } else if (a == "--recommended") {
                sp = qwen_recommended(sp.seed);
            } else if (a == "--temp" && has_value) {
                sp.temperature = std::strtof(argv[++i], nullptr);
            } else if (a == "--top-k" && has_value) {
                sp.top_k = std::atoll(argv[++i]);
            } else if (a == "--top-p" && has_value) {
                sp.top_p = std::strtof(argv[++i], nullptr);
            } else if (a == "--presence" && has_value) {
                sp.presence_penalty = std::strtof(argv[++i], nullptr);
            } else if (a == "--seed" && has_value) {
                sp.seed = std::strtoull(argv[++i], nullptr, 10);
            } else if (!a.empty() && a[0] != '-') {
                n = std::atoll(argv[i]);
            } else {
                std::fprintf(stderr, "error: unknown or incomplete flag %s\n", a.c_str());
                return usage();
            }
        }
        if (n <= 0) {
            std::fprintf(stderr, "error: n must be > 0\n");
            return 2;
        }
        // Bad sampling values are user input, not bugs: reject them here rather than let
        // the sampler's checks abort.
        if (!(sp.temperature >= 0.0f) || sp.top_k < 0 || !(sp.top_p > 0.0f && sp.top_p <= 1.0f)) {
            std::fprintf(stderr, "error: need --temp >= 0, --top-k >= 0, 0 < --top-p <= 1\n");
            return 2;
        }
        return cmd_generate(dir, argv[3], n, with_trace, sp);
    }
    if (cmd == "chat-worker") {
        std::int64_t ctx = 8192;
        bool sample = false;
        std::uint64_t seed = 1;
        std::optional<Drafter> drafter;  // default: both if the checkpoint has an MTP block
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--ctx" && i + 1 < argc) {
                ctx = std::atoll(argv[++i]);
            } else if (a == "--sample") {
                sample = true;
            } else if (a == "--seed" && i + 1 < argc) {
                seed = std::strtoull(argv[++i], nullptr, 10);
            } else if (a == "--drafter" && i + 1 < argc) {
                const std::string d = argv[++i];
                if (d == "lookup") {
                    drafter = Drafter::PromptLookup;
                } else if (d == "mtp") {
                    drafter = Drafter::Mtp;
                } else if (d == "both") {
                    drafter = Drafter::Both;
                } else {
                    return usage();
                }
            } else {
                return usage();
            }
        }
        if (ctx < 16) return usage();
        return cmd_chat_worker(dir, ctx, sample, seed, drafter);
    }
    if (cmd == "spec-bench" && argc >= 4) {
        return cmd_spec_bench(dir, argv[3], argc >= 5 ? std::atoll(argv[4]) : 128,
                              argc >= 6 ? std::atoi(argv[5]) : 3);
    }
    if (cmd == "lossy-ckpt" && argc >= 5) {
        return cmd_lossy_ckpt(dir, argv[3], argv[4]);
    }
    if (cmd == "prefix-evict" && argc >= 4) {
        return cmd_prefix_evict(dir, argv[3]);
    }
    if (cmd == "prefix-bench" && argc >= 4) {
        return cmd_prefix_bench(dir, argv[3]);
    }
    if (cmd == "bench-decode") {
        return cmd_bench_decode(dir, parse_contexts(argc, argv, 3, {64, 512, 2048, 8192}));
    }
    if (cmd == "profile-decode") {
        std::int64_t ctx = 64;
        std::int64_t steps = 128;
        double seconds = 0;
        for (int i = 3; i < argc; ++i) {
            const std::string a = argv[i];
            if (i + 1 == argc) return usage();
            const char* value = argv[++i];
            char* end = nullptr;
            if (a == "--ctx" || a == "--steps") {
                const auto n = std::strtoll(value, &end, 10);
                if (*end || n < 1) return usage();
                (a == "--ctx" ? ctx : steps) = std::min<std::int64_t>(n, 65'536);
            } else if (a == "--seconds") {
                seconds = std::strtod(value, &end);
                if (*end || !std::isfinite(seconds) || seconds <= 0) return usage();
            } else {
                return usage();
            }
        }
        return cmd_profile_decode(dir, ctx, steps, seconds);
    }
    if (cmd == "memory") {
        return cmd_memory(dir, parse_contexts(argc, argv, 3, {1024, 8192, 32768}));
    }
    return usage();
}
