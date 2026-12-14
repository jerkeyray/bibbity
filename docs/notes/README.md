# Notes

Start with [decode accounting](decode-accounting.md) for the current performance measurements, [prefix caching](prefix-caching.md) for the cost of saving recurrent state, or [speculative decoding](speculative-decoding.md) for how to undo a rejected draft.

Read the [experiment log](../experiment-log.md) for the story in commit order, including the dead ends and the measurements that changed our minds.

The notes below follow the engine from basic operations to end-to-end experiments. Earlier measurements describe the implementation at each stage.

**Foundations**

1. [Measuring the machine](machine.md): memory bandwidth and FMA peak, the ceilings every speed is reported against
2. [Tensors and ops](tensors-and-ops.md): owning tensors and views, alignment, counting allocations, the naive reference ops
3. [Loading the model](loading.md): safetensors, mmap, page faults
4. [The NumPy reference model](reference-model.md): the whole model in NumPy, and where float32 error comes from
5. [The forward pass](forward-pass.md): DeltaNet state, the conv state, matching Hugging Face end to end
6. [State and decode](state-and-decode.md): KV cache and DeltaNet state, zero allocations, chunked prefill, the per-token ops
7. [Sampling](sampling.md): temperature, top-k, top-p, presence penalty, a portable RNG

**Speed**

8. [The GEMV and the thread pool](gemv.md): decode from 3 to 25 tok/s
9. [bf16 weights](bf16-weights.md): half the bytes, bit-identical results
10. [Attention at long context](attention.md): how four query heads share one cache read
11. [Where a decode step goes](decode-accounting.md): how thread count and idle spin affect throughput

**Research on the hybrid**

12. [Chat](chat.md): one snapshot per turn
13. [Prefix caching for a hybrid model](prefix-caching.md): where to checkpoint DeltaNet state, what to evict, lossy checkpoints
14. [Speculative decoding with state rollback](speculative-decoding.md): replaying the delta rule, MTP drafts, a cost model

**Quantization**

15. [Four-bit CPU projections](int4.md) compares packed W4A8 and BF16 on the same checkpoint.
16. [Against llama.cpp on the same CPU](llama-cpp.md): paired 4-bit and BF16 runs with identical token IDs
