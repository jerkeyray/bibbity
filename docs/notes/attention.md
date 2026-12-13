# Attention at long context

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/decode-vs-context-dark.svg">
  <img alt="Decode tok/s against context length before and after the attention rewrite" src="../images/decode-vs-context-light.svg">
</picture>

- **The simple version did 8 passes over the cache:** for every query head it computed a full row of scores, softmaxed it, then walked the values again. But 4 query heads share each key/value head, so each cached row was read 4 times more than needed, and the scores for a long context were written out and read back.
- **Read each key and value once per group:** the 4 query heads of a KV head are scored against a key while it's in L1, and their weighted values accumulate from the same value load. 4x less traffic through the cache.
- **Online softmax in fixed blocks:** a block of 256 positions computes its own max m, sum l = Σ exp(s - m) and weighted values acc, from scratch. Blocks merge left to right by rescaling to the larger max: m = max(m1, m2), l = l1·e^(m1-m) + l2·e^(m2-m), same for acc. The output is acc / l. No score row is stored, and the result is exact softmax, just summed in a different order.
- **Fixed blocks keep it deterministic:** blocks start at position 0 and always merge in order, so a query's result depends only on its position and the cache. The same bits whether it's decoded alone, checked inside a speculative chunk, computed in a prefill of any chunk size, or run on 1 or 10 threads. Tested directly; a planted change to the merge order fails those tests while the accuracy test still passes.
- **Threads two ways:** prefill has plenty of (query token, KV head) pairs to spread over cores. Decode has 2, so it spreads the blocks of each query over the cores instead, keeps each block's partial result, and merges them in order afterwards.
- **Historical comparison** (10 threads, best of three eight-step samples). decode at 8K tokens 26.8 → 52.4 tok/s, at 16K 16.6 → 45.4; attention's share of a decode step at 8K went from 60% to 16%. Prefill of a 3,932-token prompt 19.5 s → 9.5 s. For sustained rates with the current pool, see [decode accounting](decode-accounting.md).
