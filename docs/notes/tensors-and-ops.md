# Tensors and ops

- **Tensor owns, views look.** `Tensor` frees its buffer when it dies (RAII via `unique_ptr`). A view is a pointer + shape + strides and keeps nothing alive.
- **Strides let a view skip memory.** One attention head of `[seq, heads * head_dim]` has strides `[heads * head_dim, 1]`: not contiguous, and no copy needed.
- **Copies don't compile.** `b = a` is an error; `std::move` hands the pointer over, `clone()` is the only deep copy. Hidden gigabyte copies become compile errors.
- **A moved-from tensor must be truly empty.** The default move would null the pointer but keep the shape, so `numel()` would lie. Hand-written moves reset it.
- **Move assignment frees the old buffer** (assigning to the `unique_ptr` does it) and must survive `t = std::move(t)`.
- **`noexcept` on moves:** a growing `std::vector` uses `std::move_if_noexcept`. A *copyable* type with a throwing move gets **copied** on growth. A move-only type like `Tensor` is moved either way, but without `noexcept` the vector loses its "failed growth leaves it unchanged" guarantee. Mark moves `noexcept`.
- **`new float[n]` only guarantees 16-byte alignment.** `::operator new(bytes, std::align_val_t{128})` gives 128, and must be freed by the matching aligned `delete`.
- **Counting allocations:** a program may replace the global `operator new`/`delete`. Every form must be replaced, aligned ones included, or `Tensor` (aligned `new`) counts as 0 and the test proves nothing. Sanity-test the counter itself.
- **Measured:** construct = 1 alloc, move = 0, move-assign = 0 allocs + 1 free (the old buffer), view/row/slice = 0, clone = 1, pass by `const&` = 0, pass by value with `std::move` = 0 allocs + 1 free inside the callee.
- **Dangling view, under ASan:** a view returned from a function whose tensor died → `heap-use-after-free`, with the free in `AlignedDeleter` and the allocation in `Tensor::allocate`. C++ compiles it happily; only the sanitizer catches it.
- **Ops take views, never allocate.** The caller owns every output buffer, so the forward pass decides all allocations.
- **Test against float64, stored as float32.** The reference is the best possible float32 answer; the tolerance then measures only the op's own rounding. add/mul match bit for bit (one rounding of the exact result).
- **Softmax needs the max subtracted:** exp(1000) is inf in float32, so a row near 1000 becomes inf/inf = NaN. exp(x - max) ≤ 1 and the sum is ≥ 1.
- **Two RMSNorms in one model:** `(1 + w)` for zero-centered weights (layer, q/k, final norms), plain `w` for the DeltaNet output norm. l2norm puts eps on the sum, RMSNorm on the mean.
- **x wᵀ suits the [out, in] layout:** every output is a dot of two contiguous rows. Matmul row m is matvec(w, x[m]): prefill is many decode-shaped products.
- **RoPE is a 2-D rotation per pair** (i, i + rotary_dim/2): length-preserving, identity at position 0. Only the first 64 of 256 dims rotate in Qwen3.5.
- **Causal conv = only the past K-1 steps.** Test it by changing one input and checking no earlier output moves.
