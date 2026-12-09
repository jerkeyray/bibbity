# bf16 weights

- **bf16 is the top half of an fp32:** same sign and 8-bit exponent, 7 of the 23 mantissa bits. Widening is a 16-bit left shift, exact. The checkpoint is stored in bf16, so the fp32 weights we used before were these same numbers, widened at load.
- **So bf16 can be bit-identical, not just close:** if the kernel widens in registers and keeps the fp32 kernel's lanes and summation order, every product and sum is the same. The tests demand equality on random data, and the whole model gives identical logits through prefill and 4 decode steps.
- **Zero-copy:** the matrices point straight into the mmapped file. Load went from 490 ms (widening 3 GB) to 0.5 ms, and nothing is read until the first forward pass touches it.
- **The widen:** 16 bf16 values are two 8-lane loads; `vshll_n_u16(lo, 16)` / `vshll_high_n_u16` shift each half into the top of 32-bit lanes. Swapping low and high halves (a planted bug) broke 3 tests.
- **Accelerate's order depends on N:** a 3-row last block summed differently from the same rows inside one big sgemm. So the fp32 prefill now calls sgemm in the same ~4 MiB row blocks the bf16 path needs for its widened scratch.
- **Decode 30.8 → 47.8 tok/s at short context, not 2x:** the GEMVs halved, but the pool's fixed cost per GEMV, the DeltaNet update and the norms didn't. 72 GB/s of weights per token, 56% of the all-core ceiling (fp32 was 72%).
- **That left attention as the bottleneck:** 40% of a decode step at 2K tokens, 69% at 8K, still the naive loop at this point (see [attention](attention.md)).
