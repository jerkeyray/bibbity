# State and decode

- **A decode step makes zero heap allocations,** checked by a test in the counting binary, with the trace off and on. Everything is allocated once: weights, state, workspace, logits.
- **The arena:** one buffer, a bump pointer, and mark/release per layer. It only has to hold the biggest layer's temporaries. Running out is a sizing bug, so it aborts.
- **Hidden allocations hide in convenience:** building "layer_03.mixer" strings for an observer nobody attached, or a positions vector per call. Both only happen now when needed.
- **Paged KV cache from day one:** `[block][kv_head][offset][dim]` plus a block table (identity for now). Attention asks `cache.key(pos, h)`, so blocks can later be shared without touching attention. The golden numbers didn't change by a single bit.
- **Chunked prefill is exact:** a prompt in 5-token chunks gives the same logits, bit for bit, as one chunk. The state carries between chunks like between decode steps. Chunking bounds the arena.
- **One dispatch point, `ops::linear`:** one token → the GEMV (decode), many → the GEMM (prefill).
- **Where a decode token went, with naive kernels (trace):** weight matvecs are 99%. Each streams at ~9 GB/s, 7% of the 129 GB/s ceiling. **lm_head alone is 33%** (the 1 GB fp32 embedding table, read every token). The DeltaNet recurrence runs at 96 GB/s, because its 1 MiB per layer stays in cache.
- **State reuse is everything:** with state, a token costs 0.30 s at context 64. Recomputing the context costs 13 s (43×), and at 512 it's 105 s (342×).
- **Decode vs context, naive kernels:** 3.3 tok/s at 64 → 2.1 at 32K. Only attention grows: 0.1% of the time at 64, 35% at 32K. The DeltaNet state doesn't care about length.
- **KV cache vs DeltaNet state:** 24 vs 19.3 MiB at 1K, 192 MiB at 8K, 768 MiB at 32K (40×). The KV cache passes the fixed DeltaNet state at ~800 tokens of fp32.
- **The per-token ops were the slow tail once the GEMVs were fast:** the conv computed all 3 + T rows of its input, including the 3 padding rows it then threw away, with a strided, branchy loop (1.26 ms per token). Computing only the needed rows with one 4-wide load for the 4 taps: 0.11 ms, bit-identical. silu, sigmoid and softmax called scalar exp ~200K times per token; Accelerate's vectorized exp halved them. Attention's dot product was a single dependency chain; 16 independent ones cut attention from 1.89 to 0.77 ms at a 270-token context.
- **Decode after that, best of 3 on a noisy machine:** 53.8 → 59.5 tok/s at context 64, 36.7 → 44.6 at 2K, 15.8 → 23.2 at 8K. The gain grows with context because attention does.
- **Measure old and new together:** the machine swung by 50% between identical runs after hours of builds. A single before/after pair would have shown anything. Building the old commit separately and interleaving runs is what made the comparison usable.

