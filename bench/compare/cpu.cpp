// Build twice. The two workers share the clock, input stream and top-1 reduction.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <pthread/qos.h>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef USE_LLAMA
#include "llama.h"
#else
#include "model/forward.h"
using namespace bibbity;
#endif

using Clock = std::chrono::steady_clock;
using Token = std::int32_t;

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    const int threads = std::stoi(argv[2]);
    const int capacity = std::stoi(argv[3]);
    if (threads < 1 || capacity < 2) return 2;
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)) return 1;
#ifdef USE_LLAMA
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto* model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto params = llama_context_default_params();
    params.n_ctx = capacity;
    params.n_batch = capacity;
    params.n_ubatch = 256;
    params.n_threads = params.n_threads_batch = threads;
    params.offload_kqv = params.op_offload = false;
    params.type_k = params.type_v = GGML_TYPE_F32;
    auto* ctx = llama_init_from_model(model, params);
    if (!ctx) return 1;
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
#else
    if (setenv("BIBBITY_THREADS", argv[2], 1)) return 1;
    const auto config = load_config(argv[1]).value();
    const auto file = Safetensors::open(find_checkpoint(argv[1]).value()).value();
    const auto format = std::getenv("COMPARE_INT4") ? WeightFormat::W4A8 : WeightFormat::BF16;
    const auto weights = load_weights(file, config, format, Int4Scale::Fitted).value();
    const int vocab = static_cast<int>(config.vocab);
    auto ws = make_workspace(config, kDefaultChunk, capacity);
    Tensor logits({vocab});
#endif
    std::cout << vocab << std::endl;
    int prompt, steps;
    while (std::cin >> prompt >> steps) {
        if (prompt < 1 || steps < 1 || prompt > capacity - steps) return 2;
        std::vector<Token> ids(prompt + steps), picks(steps + 1);
        for (auto& id : ids) {
            if (!(std::cin >> id) || id < 0 || id >= vocab) return 2;
        }
#ifdef USE_LLAMA
        llama_memory_clear(llama_get_memory(ctx), true);
#else
        auto state = make_state(config, capacity);
#endif
        auto run = [&](Token* input, int n, bool first) {
#ifdef USE_LLAMA
            llama_batch batch{};
            batch.n_tokens = n;
            batch.token = input;
            if (llama_decode(ctx, batch)) throw std::runtime_error("llama_decode failed");
            const float* scores = llama_get_logits_ith(ctx, -1);
            if (!scores) throw std::runtime_error("missing logits");
#else
            if (first) prefill(weights, config, {input, size_t(n)}, state, ws, logits.view());
            else forward(weights, config, {input, size_t(n)}, state, ws, logits.view());
            const float* scores = logits.data();
#endif
            const auto best = std::max_element(scores, scores + vocab);
            if (!std::isfinite(*best)) throw std::runtime_error("invalid score");
            return static_cast<Token>(best - scores);
        };
        const auto start = Clock::now();
        picks[0] = run(ids.data(), prompt, true);
        const auto first = Clock::now();
        for (int i = 0; i < steps; ++i) picks[i + 1] = run(&ids[prompt + i], 1, false);
        const auto end = Clock::now();
        std::cout << (first - start).count() << ' ' << (end - first).count();
        for (auto id : picks) std::cout << ' ' << id;
        std::cout << std::endl;
    }
#ifdef USE_LLAMA
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
#endif
}
