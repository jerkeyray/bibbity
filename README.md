# bibbity

**A C++20 inference engine for Qwen3.5-0.8B on Apple Silicon CPUs.** Run a streaming terminal chat, inspect the cost of a token, or experiment with how a hybrid language model remembers and revises text.

[Setup](docs/setup.md) · [Performance](docs/notes/decode-accounting.md) · [Experiment log](docs/experiment-log.md) · [Research notes](docs/notes/README.md) · [Machine profile](docs/machine-profile.md)

## Run it

On macOS with Apple clang 21, CMake 3.25+, Ninja and uv installed, run these commands from the repository root.

```bash
uv sync --project tools
uv run --project tools hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
cmake --workflow --preset release
uv run --project tools python tools/chat.py models/Qwen3.5-0.8B
```

Chat streams greedy replies with speculative decoding enabled. Use `--sample` for sampling, `/stats` to inspect reuse across turns and `/reset` to start over. Python handles tokenization and the terminal. The C++ engine runs the model without an ML framework.

## Performance on the Apple M5

With bf16 weights and a single sequence, bibbity sustains **65.3 tokens/s** at short context and **46.6 tokens/s** at 16K. The default pool uses eight threads, including the caller, and spins for 50 µs before checking whether to sleep.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/sustained-decode-dark.svg">
  <img alt="Median decode rates at 64, 2,048, 8,192 and 16,384 tokens were 65.3, 62.9, 54.8 and 46.6 tokens/s with the default pool, versus 61.1, 59.1, 53.2 and 46.2 with ten threads and a 2 ms spin." src="docs/images/sustained-decode-light.svg">
</picture>

At those four context lengths, weight reads alone account for **76%, 73%, 64% and 54%** of the measured 129 GB/s. Each token streams about 1.50 GB of weights. Longer contexts also require more KV reads.

**Prefill** processed a 634-token prompt at **601.5 tokens/s** and a 3,932-token prompt at **520.8 tokens/s**. Those rates correspond to 66% and 57% of the measured fp32 NEON peak counting projection work. The eight-thread pool traded about 3% of prefill throughput for faster short-context decode.

[Benchmark methods and results](docs/notes/decode-accounting.md) · [Reproduce the measurements](docs/setup.md#measure)

## What a hybrid model changes

Six attention layers keep keys and values for every token. The other 18 layers use Gated DeltaNet, which updates a fixed-size matrix as each token arrives. At fp32 the attention cache grows by **24 KiB per token**. The recurrent state and convolution history together occupy **20.2 MB** regardless of context length.

That difference matters when two requests share a prefix or the model rejects a speculative token. In both cases, the engine has to recover an earlier version of the recurrent state.

### Sharing a prompt

Saving a DeltaNet checkpoint costs as much memory as roughly 820 tokens of attention history. A regular checkpoint grid can miss the exact point where requests diverge. Saving at branches let the engine reuse **5–7× more tokens per MB** than the best fixed grid on the shared-system and few-shot workloads. For a continuing conversation, the end of the last turn is the useful checkpoint.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/prefix-eviction-dark.svg">
  <img alt="With eight checkpoints, utility eviction computes 38.7% of prompt tokens, compared with 46.0% for LFU, 48.7% for LRU and 32% with unlimited checkpoints." src="docs/images/prefix-eviction-light.svg">
</picture>

The simulation budgets only the checkpoints. The radix tree still retains KV for every request. [Prefix caching experiments](docs/notes/prefix-caching.md) cover eviction, exact resume tests and a smaller experimental checkpoint format.

### Rejecting a draft

The engine can copy a continuation from the prompt or ask the model’s multi-token prediction (MTP) layer for a guess. A cost model chooses between them. The verifier checks the full vocabulary even when the drafter scores only the first 32K token IDs and the end-of-turn token.

If a guess fails, the engine trims the attention cache, restores a snapshot and replays the accepted recurrence updates. This avoids running the accepted tokens through the whole model again. [How rollback works](docs/notes/speculative-decoding.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/spec-speedup-dark.svg">
  <img alt="The cost model sped up greedy decoding by 2.34× on editing, 1.48× on code and 1.35× on chat. A single 32K MTP guess was faster on code and chat." src="docs/images/spec-speedup-light.svg">
</picture>

Prompt lookup pays on the edit because most of the original paragraph survives. On code and chat, a single reduced-vocabulary MTP guess beat the adaptive combination. All nine configurations matched greedy output on all three prompts.

## Inside the engine

| Start here | What to look for |
| --- | --- |
| [Forward pass](src/model/forward.cpp) · [layers](src/layers) | One path for prompt processing and generation, with reusable workspace |
| [Matrix kernels](src/ops/gemv.cpp) · [thread pool](src/sched/thread_pool.cpp) | NEON reads bf16 weights directly from the mapped file during decode. Prefill uses Accelerate SGEMM |
| [State](src/state) · [speculative decoder](src/model/speculative.cpp) | Paged KV, recurrent checkpoints, draft verification and rollback |
| [Experiments](src/research) · [benchmarks](bench) | Cache policies, lossy checkpoints and paired comparisons with greedy decoding |
| [Tests](tests) · [Python reference](tools/reference.py) | Kernel comparisons, allocation checks and layer-by-layer checks against Hugging Face fp32 |

The decode step makes zero heap allocations in the allocation tests. Greedy output matched the Hugging Face reference on the tested prompts up to 4K tokens. [Generate the golden data](docs/setup.md#model-and-golden-data) to run those checks locally. They skip when the model or fixtures are missing.
