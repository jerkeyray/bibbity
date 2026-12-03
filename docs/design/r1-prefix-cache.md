# R1: prefix caching for a hybrid model

## The question
A transformer's prefix cache is easy: the KV entries for positions `[0, p)` depend only on tokens `[0, p)`, so any cached request can be resumed at **any** position up to where it matches a new request. Qwen3.5-0.8B has 6 attention layers like that, and 18 Gated DeltaNet layers that keep one fixed-size state, overwritten every token. The state after `p` tokens exists only if someone saved it at exactly `p`. So a hybrid's prefix cache can resume only at a **checkpoint**, and the question is which checkpoints to keep:

> What checkpoint policy gives the most reuse per byte of cache?

## The sizes that make it interesting (fp32, measured from the code)
| thing | size |
| --- | --- |
| DeltaNet state, one layer: `s` [16, 128, 128] + conv [3, 6144] | 1 MiB + 72 KiB = 1.12 MB |
| **one checkpoint** (18 DeltaNet layers) | **20.2 MB** |
| KV cache per token (6 layers x k, v x 2 heads x 256) | 24 KiB |
| one checkpoint, in tokens of KV | ~820 tokens |
| recompute cost per token (prefill, ~250 tok/s) | ~4 ms |

A checkpoint every 64 tokens costs ~13x more memory than the KV it sits next to. A checkpoint only at the end of each request is cheap but only helps when the next request extends it exactly (multi-turn chat), not when two requests share a system prompt and then diverge.

## What's reused when a request arrives
Let `m` = longest common prefix with a cached sequence, and `c` = the largest checkpoint position `<= m` on that sequence.
- Attention layers: KV for `[0, c)` is copied back (it's valid up to `m`, but the DeltaNet layers can only restart at `c`, and every layer must restart at the same position).
- DeltaNet layers: the checkpoint at `c`.
- The model then prefills tokens `[c, n)`. Wasted work = `m - c` tokens that were cached but recomputed.

## Correctness (CR-7)
Resuming from a cache must equal computing from scratch, **bit for bit**. That holds because chunked prefill is exact (`E2E.ChunkedPrefillEqualsOneChunk`) and a checkpoint is an exact copy of the state. Tested by `E2E.PrefixCacheEqualsFromScratch` in `tests/golden/golden_test.cpp` (prefill and 4 decode steps, for a cached request, a diverging one, an extension and a branch resume), and the tree logic by `tests/unit/prefix_cache_test.cpp`. It depends on the prefill matmul giving each row the same result whatever the chunk size, which Accelerate does today; a GEMM whose order depends on M would break it.

## Implementation, v1 (simple on purpose)
- `StateCheckpoint` (`src/state/checkpoint.h`): copies of every DeltaNet layer's conv and recurrent state, plus the position. `save_checkpoint(state)`, `restore_checkpoint(ckpt, state)`.
- `PrefixCache` (`src/state/prefix_cache.h`): a radix tree over token ids. Each node is one edge's span of tokens and holds a copy of the attention KV for those positions plus the checkpoints that fall inside it. Shared prefixes are stored once, so the byte counts are what a real cache would hold.
  - Copies, not shared blocks: v1 measures the policy, not the allocator. Shared refcounted KV blocks come later (the block table in `KVCache` is already there for it).
  - Dropping a duplicate checkpoint (same position, same path) relies on the state being a pure function of the tokens, bit for bit.
  - No eviction yet: the sweep reports bytes; a capacity limit comes with eviction.
- Recording checkpoints: prefill is split at the policy's positions (exact, see above) and the state is saved after each piece.

## Policies swept (experiment 1)
- `every C` for C in 64, 128, 256, 512, 1024
- `end`: only at the end of each request's prompt
- `every C + end`
- `branch`: at the point where a request stops matching the cache. The ideal checkpoint is exactly at a branch point, but a hybrid can't make one after the fact: when the second request reveals the branch, the state there is gone. Its own prefill passes through that position, though, so it saves a checkpoint there for every later request.
- `end + branch`

Shared-prefix lengths in the workloads are deliberately not multiples of any grid step (500 and 1,000 tokens). A first sweep with 512 and 1,024 made "every 512" look perfect by luck.

## Workloads (synthetic, reproducible, real text tokens)
- **shared system prompt:** 12 requests = a fixed 500-token prefix + a different 96-token suffix each.
- **multi-turn:** 6 turns, each the previous prompt + 400 tokens (standing in for the answer + a new message).
- **few-shot:** 12 requests = a fixed 1,000-token template + a different 48-token question.

Metrics per policy: prefill tokens computed vs a no-cache baseline, wall time, cache bytes (KV + checkpoints), tokens wasted (`m - c`), and reuse per MB.

## Experiment 2: eviction under a checkpoint budget
- The cache caps checkpoint bytes; after each insert it evicts one checkpoint at a time until it fits. KV isn't evicted (24 KiB per position vs 20.2 MB per checkpoint; not the hybrid-specific question).
- Rules:
  - **LRU:** least recently created or resumed from.
  - **LFU:** fewest resumes, then least recent.
  - **utility:** lowest `gap × (1 + resumes) / (1 + age)`, where `gap` is how many tokens this checkpoint saves over falling back to the nearest checkpoint above it on the same path, and `age` is requests since it was last used. Tokens saved per use, times how often it's used, discounted by staleness.
- **Simulation.** Token counts depend only on which checkpoints exist, so a metadata-only cache (`PrefixCache::Storage::MetadataOnly`) driven by `simulate_prefill` gives the exact counts a real run would, with no model: the whole sweep takes 0.5 s. `plan_prefill` is shared by the real and simulated runners, and `E2E.PrefixCacheSimulationMatchesReal` checks they agree request by request, evictions included.
- **Mixed workload.** 48 requests interleaved at random (3 seeds): 4 five-turn chats on 2 system prompts, 8 requests on one system prompt, 10 few-shot questions, 10 one-offs.
- Run: `bibbity prefix-evict models/Qwen3.5-0.8B <ids_file>` (needs only the config).

## Experiment 3: smaller checkpoints
- **bf16 state:** round the recurrent state to bf16 when saving (conv state stays fp32): 10.8 MB instead of 20.2. Restoring widens it back; the model then runs in fp32 as usual.
- **Ragged:** keep the recurrent state only for the heads with the longest memory; restore the others as zero. Horizons are calibrated on real text (one text), drift measured on another: horizon = 1 / (1 − exp(mean g)), with g = log(decay) per token.
- Measured: resume from the lossy checkpoint vs the exact one, checkpoint at positions 512 / 1,536 / 3,072, continuing 1 / 16 / 128 prompt tokens, then 32 greedy tokens. KL of the next-token distribution, top-1 agreement, greedy tokens matched.
- Run: `bibbity lossy-ckpt models/Qwen3.5-0.8B <calib_ids> <eval_ids>`.
- Results (`temp_docs/r1-lossy-1.md`): bf16 is essentially free (KL ≤ 3e-6, all 32 greedy tokens identical in all 9 cases). Ragged without replay fails right after the resume, even dropping only the shortest-memory 25% (KL 1.5e-2 after 1 token): a short-memory head holds the most recent tokens, which matter most next. Its error fades as new tokens arrive. Ragged needs a replay that rebuilds the dropped heads from the last few tokens.

## Later experiments (from plan.md)
2. Ragged checkpoints: store only the long-memory heads, rebuild short-memory heads from a short replay. Approximate: measure the error.
3. State-only fast-forward: rebuild DeltaNet state from a checkpoint without attention or the FFN.
4. Lossy checkpoints (bf16 state): half the bytes, no longer bit-exact.
