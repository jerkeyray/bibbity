<h1 align="center">bibbity</h1>

<p align="center">
  <i>an LLM inference engine for the Apple Silicon CPU</i>
</p>

---

bibbity runs Qwen3.5-0.8B on the CPU of an M5 MacBook Pro, in C++20 with no ML framework. The model is a hybrid: 18 Gated DeltaNet layers, which keep a fixed-size recurrent state, and 6 attention layers with a KV cache. The engine is a base for experiments on running hybrid models.

| | |
| --- | --- |
| decode | ~60 tok/s at short context, ~58 at 2K, ~52 at 8K, ~45 at 16K (bf16 weights, 10 threads) |
| prefill | ~450 tok/s on a 634-token prompt, ~410 on a 3,932-token one |
| correctness | greedy output identical to Hugging Face fp32 on every test prompt, up to 4K tokens |

## What's in it

- safetensors loader; bf16 weights used straight from the mmapped file
- one forward pass for prefill and decode, with a paged KV cache and the DeltaNet state carried between calls
- NEON GEMV for decode on a persistent thread pool; Accelerate `sgemm` for prefill
- sampling (temperature, top-k, top-p, presence penalty) with a portable seeded RNG
- zero heap allocations per decode step
- a prefix cache for the hybrid model: a radix tree of KV plus DeltaNet state checkpoints, with eviction
- speculative decoding (prompt-lookup drafts) that rolls the DeltaNet state back exactly; output identical to greedy
- a terminal chat that keeps the conversation's state between turns and streams replies

Every fast kernel is tested against a naive one, and the model layer by layer against Hugging Face.

## Prefix caching for a hybrid model

A transformer can reuse a cached prefix from any position. A hybrid can only resume where it saved its DeltaNet state, and each save is 20 MB. Findings so far ([notes](docs/notes/prefix-caching.md)):

- checkpoint where requests branch, not on a fixed grid: 5–7× more reuse per MB
- under a memory budget, evict by tokens saved × uses ÷ age: within 6 points of an unlimited cache on 16% of the memory
- store checkpoints in bf16, and rebuild fast-forgetting heads from a short replay log: 43% of the size, no change in output

## Speculative decoding with state rollback

A DeltaNet layer can't un-see a rejected draft token. Restoring a snapshot and replaying only the delta rule for the kept tokens rolls it back exactly in ~1.5 ms, 15–20× cheaper than recomputing them. Choosing the draft length from a running cost model keeps it from ever losing to greedy: 2.7× faster on an edit-style prompt, 1.1× on prompts where guesses rarely land, output identical to greedy ([notes](docs/notes/speculative-decoding.md)).

## Build

```bash
cmake --workflow --preset release
uv run --project tools python tools/chat.py models/Qwen3.5-0.8B
```

Model download, tests and every command: [docs/setup.md](docs/setup.md). Measured machine limits: [docs/machine-profile.md](docs/machine-profile.md). Notes on what each part taught: [docs/notes](docs/notes).
