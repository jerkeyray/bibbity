<h1 align="center">bibbity</h1>

<p align="center">
  <i>an LLM inference engine for the Apple Silicon CPU</i>
</p>

---

bibbity runs Qwen3.5-0.8B on the CPU of an M5 MacBook Pro, in C++20 with no ML framework. The model is a hybrid: 18 Gated DeltaNet layers, which keep a fixed-size recurrent state, and 6 attention layers with a KV cache. The engine is a base for experiments on running hybrid models.

| | |
| --- | --- |
| decode | ~60 tok/s at short context (1.5 GB of weights per token ≈ 69% of the measured 129 GB/s), ~58 at 2K, ~52 at 8K, ~45 at 16K; bf16 weights, 10 threads, best of 3 on a cool machine (a warm laptop runs 20–30% slower) |
| prefill | ~560 tok/s on a 634-token prompt (62% of the all-core NEON fp32 peak, counting projection FLOPs), ~480 on a 3,932-token one (53%); median of 3 |
| correctness | greedy output identical to Hugging Face fp32 on every test prompt, up to 4K tokens |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/decode-vs-context-dark.svg">
  <img alt="Decode tok/s against context length: 60 at 64 tokens, 59 at 2K, 52 at 8K, 45 at 16K, against 43, 27 and 17 with naive attention" src="docs/images/decode-vs-context-light.svg">
</picture>

## What's in it

- safetensors loader; bf16 weights used straight from the mmapped file
- one forward pass for prefill and decode, with a paged KV cache and the DeltaNet state carried between calls
- NEON GEMV for decode on a persistent thread pool; Accelerate `sgemm` for prefill
- sampling (temperature, top-k, top-p, presence penalty) with a portable seeded RNG
- zero heap allocations per decode step
- a prefix cache for the hybrid model: a radix tree of KV plus DeltaNet state checkpoints, with eviction
- speculative decoding (drafts from prompt lookup and the checkpoint's MTP block) that rolls the DeltaNet state back exactly; output identical to greedy
- a terminal chat that keeps the conversation's state between turns and streams replies

Every fast kernel is tested against a naive one, and the model layer by layer against Hugging Face.

## Prefix caching for a hybrid model

A transformer can reuse a cached prefix from any position. This hybrid cache resumes from saved DeltaNet checkpoints, each 20 MB. The following results are for batch 1 on the CPU. [Prefix caching notes](docs/notes/prefix-caching.md)

- as in Marconi and SGLang, checkpoint where requests branch. On shared-prompt and few-shot workloads this saves 5–7× more prompt tokens per MB stored than the best fixed grid; on multi-turn chat, checkpoints at the end of each turn do the work and tie the best grid
- as in Marconi, account for recompute saved when evicting. A utility score close to GreedyDual-Size-Frequency gets within 6 points of an unlimited cache with 16% of its checkpoint memory (the KV cache is not bounded yet)
- as in DASC, use per-head decay horizons to select which heads to rebuild approximately from a short replay log. Combined with bf16 checkpoints, the modeled packed size is 43% of an fp32 checkpoint, and the greedy tokens were unchanged in the tested resumes. The experiment computes the size; the cache does not store this format yet

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefix-eviction-dark.svg">
  <img alt="Share of prompt tokens computed against checkpoint budget for LRU, LFU and utility eviction; utility is lowest at every budget" src="docs/images/prefix-eviction-light.svg">
</picture>

## Speculative decoding with state rollback

A rejected draft token can be trimmed from a KV cache, but a DeltaNet layer has already folded it into its state. As in ReplaySSM, the engine logs the recurrence inputs of the verified tokens; on a rejection it restores a snapshot taken before verifying and replays just the delta rule for the accepted ones. That takes under a millisecond (0.64 ms median per rejection), where recomputing the accepted tokens costs 20–25 ms. ReplaySSM avoids the per-verification snapshot. Output matched greedy in every run. [Speculative decoding notes](docs/notes/speculative-decoding.md)

- prompt lookup alone only pays when the reply repeats the prompt: 2.1–2.4× on an edit, ~1× on ordinary chat
- the checkpoint's MTP block guesses the next token right 62–72% of the time on every non-edit prompt tried, but drafting with the full 508 MB output layer eats most of the gain (1.2×)
- as in FR-Spec, draft from a reduced vocabulary. Scoring the first 32K token ids makes a draft 4× cheaper for a few points of accuracy, yielding 1.3–1.4× on chat, code and long-document questions
- choosing between the two drafters with a cost model: 1.28–1.44× on the five ordinary prompts tried, 2.2× on the edit (median of 3 paired runs, each against greedy timed just before it)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/spec-speedup-dark.svg">
  <img alt="Speedup over greedy per prompt for each drafter; the cost-model combination is 1.28–1.44x on ordinary prompts and 2.17x on the edit" src="docs/images/spec-speedup-light.svg">
</picture>

## Layout

| | |
| --- | --- |
| `src/runtime` | tensors and views, scratch arena, per-op trace |
| `src/loader` | safetensors, config and npy readers |
| `src/ops` | naive reference ops, NEON GEMV, bf16 kernels, Accelerate GEMM |
| `src/layers` | gated attention, Gated DeltaNet, FFN |
| `src/model` | weights, forward pass, MTP block, speculative decoding, chat session, prefix prefill |
| `src/state` | KV cache and DeltaNet state, checkpoints, prefix cache |
| `src/sample`, `src/sched` | sampler and RNG; thread pool |
| `src/research` | the prefix-cache, lossy-checkpoint and speculative-decoding experiments |
| `src/main.cpp` | the `bibbity` CLI: generate, chat worker, benchmarks, experiments |
| `src/counting` | a counting `operator new` for the zero-allocation tests |
| `tests`, `bench` | unit, golden (vs Hugging Face), allocation tests; micro benchmarks |
| `tools` | Python: tokenizer, golden dumps, NumPy reference model, studies, chat front end |

## Build

```bash
cmake --workflow --preset release
uv run --project tools python tools/chat.py models/Qwen3.5-0.8B
```

Model download, tests and every command: [docs/setup.md](docs/setup.md). Measured machine limits: [docs/machine-profile.md](docs/machine-profile.md). Notes on what each part taught: [docs/notes](docs/notes).
