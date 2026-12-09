<h1 align="center">bibbity</h1>

<p align="center">
  <i>an LLM inference engine for the Apple Silicon CPU</i>
</p>

---

bibbity runs Qwen3.5-0.8B on the CPU of an M5 MacBook Pro, in C++20 with no ML framework. The model is a hybrid: 18 Gated DeltaNet layers, which keep a fixed-size recurrent state, and 6 attention layers with a KV cache. The engine is a base for experiments on running hybrid models.

| | |
| --- | --- |
| decode | ~60 tok/s at short context (1.5 GB of weights per token ≈ 69% of the measured 129 GB/s), ~58 at 2K, ~52 at 8K, ~45 at 16K; bf16 weights, 10 threads |
| prefill | ~450 tok/s on a 634-token prompt, ~410 on a 3,932-token one |
| correctness | greedy output identical to Hugging Face fp32 on every test prompt, up to 4K tokens |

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

A transformer can reuse a cached prefix from any position. A hybrid can only resume where it saved its DeltaNet state, and each save is 20 MB. Findings ([notes](docs/notes/prefix-caching.md)):

- checkpoint where requests branch, not on a fixed grid: 5–7× more reuse per MB
- under a memory budget, evict by tokens saved × uses ÷ age: within 6 points of an unlimited cache on 16% of the memory
- store checkpoints in bf16, and rebuild fast-forgetting heads from a short replay log: 43% of the size, no change in output

## Speculative decoding with state rollback

A DeltaNet layer can't un-see a rejected draft token. Restoring a snapshot and replaying only the delta rule for the kept tokens rolls it back exactly in ~1.5 ms, 15–20× cheaper than recomputing them. Findings, output identical to greedy throughout ([notes](docs/notes/speculative-decoding.md)):

- prompt lookup alone only pays when the reply repeats the prompt: 2.1–2.4× on an edit, ~1× on ordinary chat
- the checkpoint's MTP block guesses the next token right 55–70% of the time on any text, but drafting with the full 508 MB output layer eats most of the gain (1.2×)
- scoring only the first 32K token ids makes a draft 4× cheaper for a few points of accuracy: 1.3–1.4× on chat, code and long-document questions
- choosing between the two drafters with a cost model: 1.28–1.44× on every prompt tried, 2.2× on the edit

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
