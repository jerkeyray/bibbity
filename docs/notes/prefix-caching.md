# Prefix caching for a hybrid model

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/prefix-placement-dark.svg">
  <img alt="Prompt tokens saved per MB of checkpoints for each placement policy and workload" src="../images/prefix-placement-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/prefix-eviction-dark.svg">
  <img alt="Share of prompt tokens computed against checkpoint budget for LRU, LFU and utility eviction" src="../images/prefix-eviction-light.svg">
</picture>

- **Where this cache can resume:** attention KV for [0, p) is valid at any p. This cache restores DeltaNet state from the last checkpoint at or before the end of the matching prefix.
- **Checkpoints are expensive:** 18 DeltaNet layers × (1 MiB state + 72 KiB conv) = 20.2 MB, the same as ~820 tokens of KV (24 KiB each, fp32). Where you put them is the whole problem.
- **Exactness carries over:** a cached request gets bit-identical logits to computing it from scratch, because chunked prefill is exact and a checkpoint is an exact copy. That needs the prefill GEMM to give each row the same result whatever the chunk size, including a chunk of one token. A resume with one token left first went through the decode GEMV and differed in the low bits (3e-5 on the logits). Prefill chunks now always take the GEMM, and Accelerate's sgemm gives a single row different bits from the same row in a batch, so a one-token chunk is padded to two rows. The price: a one-token prefill now widens every bf16 weight for the GEMM and takes about three decode steps (138–190 ms against 36–59 ms on a loaded machine). Decode keeps the GEMV.
- **Fixed grids are fragile:** with a block grid like vLLM's align mode, a checkpoint every 512 or 1,024 tokens reuses nothing from a 500-token shared prompt. Every 64 reuses most of it but stores 600+ MB, mostly on unique suffixes nobody comes back to. A first sweep with a 512-token prompt made "every 512" look perfect, purely by alignment luck.
- **Branch checkpoints on CPU:** as in Marconi and SGLang, this cache saves state at branch points. With an initially unknown branch, the second request finds it at lookup and saves the state as its own prefill passes through. One 20 MB checkpoint saved 80% of the few-shot workload's prefill.
- **Multi-turn wants end checkpoints:** each turn extends the last one exactly. End + branch is best or tied on all three workloads.
- **End checkpoints on one-off requests are waste:** 12 × 20 MB in the shared-prompt workload. Under a memory budget, something has to decide which checkpoints to keep.
- **Simulate what's deterministic:** token counts depend only on which checkpoints exist, not on the numbers inside them. A metadata-only cache gives exact counts with no model, so a full eviction sweep runs in 0.5 s instead of hours. A golden test runs the same requests both ways and checks they agree, evictions included.
- **Utility eviction wins in the sweep:** as in Marconi, the score accounts for recompute saved. The heuristic is close to GreedyDual-Size-Frequency. It scores each checkpoint by the tokens it saves over the one above it × (1 + times used) ÷ (1 + requests since last use). On a mixed stream of 48 requests it beats LRU and LFU at every budget. With 8 checkpoints (162 MB) it computes 38–39% of the prompt tokens, vs 32% with no limit (~1 GB).
- **The budget covers checkpoints, not KV:** the radix tree keeps every request's KV even after its checkpoints are evicted, at 24 KiB per token. A thousand unique 1,000-token requests would hold ~24 GB of KV under any checkpoint budget. A cache with a total memory limit would also have to prune KV that no checkpoint can reach.
- **LRU fails like a classic cache under a scan:** with room for one checkpoint, every one-off request's end checkpoint pushes out the branch checkpoint everyone shares, so nothing is reused. Utility gives a fresh, unused checkpoint with a small gap a low score, so the shared one survives.
- **bf16 checkpoints preserved greedy tokens in these runs:** rounding the state to bf16 once, at save time, halves a checkpoint (10.8 MB) and changed no greedy token in any of 9 resumes. All subsequent updates run in fp32. Keeping the state in bf16 throughout would round every token and drift.
- **Short-memory heads matter:** zeroing the heads that forget fastest broke the very next token. Those heads hold the last few tokens, exactly what the next prediction needs. A head that forgets in 5 tokens is a candidate for rebuilding approximately from 5 tokens of replay. The error fades as new tokens refill them (KL 1.5e-2 → 4e-4 → 2e-5 after 1 → 16 → 128 tokens).
- **Bounded replay for ragged checkpoints:** as in DASC-WR, choose heads by their decay horizon and approximate their state by replaying a bounded suffix. This cache stores a fast-forgetting head's last R recurrence inputs (k, v, decay, beta: 258 values per token) in place of its 128 × 128 state, then replays them from zero. Replaying the 63 heads with a horizon of 4 tokens or less from 16 tokens gives back every greedy token that zeroing them broke. A full state-only replay of logged inputs from position 0 reproduces the state bit for bit in the test, using the same replay principle as FrontierReplay.
- **Replay only pays below ~63 tokens:** one token's inputs are 258 values and the state is 16,384, so R = 64 costs as much as storing the state. Best measured: bf16, with the 127 heads of horizon ≤ 16 replayed from 32 tokens: 8.7 MB, 43% of the fp32 checkpoint and ~20% under bf16 alone, still no greedy token changed. The conv state (1.3 MB, kept in fp32) is now a noticeable share.
- **Calibrate on real text:** with the input-dependent decay, 127 of 288 heads forget within 16 tokens and 96 remember more than 256, close to the static estimate (135 / 93).

## Related work

- Branch checkpoints and compute-aware eviction, hybrid radix caching, and a block grid with an optional junction checkpoint. [Marconi](https://arxiv.org/abs/2411.19379), [SGLang MambaRadixCache](https://github.com/sgl-project/sglang/pull/14792), [vLLM hybrid models](https://pytorch.org/blog/hybrid-models-as-first-class-citizens-in-vllm/)
- Cache eviction based on cost, size, frequency and age. GreedyDual-Size-Frequency (Cherkasova, HP Labs, 1998)
- Per-head decay horizons and approximate bounded replay, exact state-only replay from inputs logged during unsplit prefill, and approximate recent-tail replay without recurrent checkpoints. [DASC](https://arxiv.org/abs/2608.30386), [FrontierReplay](https://arxiv.org/abs/2611.26020), [Tail-Replay](https://arxiv.org/abs/2608.30310)
- Compression of differences between checkpoints and quantization of recurrent state. [WEAVE](https://arxiv.org/abs/2611.36893), [Low-Bit GDN Recurrent-State Quantization](https://arxiv.org/abs/2610.39931)
