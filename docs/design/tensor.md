# Tensor (M1)

Two types: `Tensor` owns memory, `TensorView` looks at memory. Ops take views, never own.

## 1. Ownership
- `Tensor` owns one heap buffer through a `std::unique_ptr` with a custom deleter. The destructor frees it; no `delete` anywhere else.
- Later (M10, FR-1) weights are mmapped, zero-copy. The mapped file owns those bytes and weights become views into it. So ops must not care who owns memory, which is the main reason ops take views.

## 2. Layout
- Stored: data pointer, `rank`, `shape[4]`, `strides[4]` (in elements), and `numel` for owners.
- Fixed max rank 4 (`std::array<std::int64_t, 4>`). The model needs at most `[seq, heads, head_dim]` plus one spare. A fixed array means making a view never allocates, so the allocation counter stays at zero.
- Sizes and strides are `std::int64_t`, signed: `i - 1` in a loop can't wrap to 2^64.
- An owning `Tensor` is always contiguous row-major: `stride[last] = 1`, `stride[d] = stride[d+1] * shape[d+1]`. Only views can be strided.

## 3. Dtype
- fp32 only in M1. No dtype tag yet: nothing needs it, and a tag that's never tested is a bug waiting.
- Revisit at M10 (bf16) and M11 (int8, with per-group scales). Quantized weights likely get their own type rather than a tag, since int8 needs scales alongside the data.

## 4. Copy and move
- `b = a`: does not compile. Copy constructor and copy assignment are deleted.
- `b = std::move(a)`: `b` takes the buffer pointer and shape; no allocation. Write the move operations by hand so `a` is left **empty** (null data, rank 0, numel 0). The defaulted versions would null the pointer but leave `a`'s shape claiming data it doesn't have.
- `a.clone()`: explicit deep copy, allocates. The only way to copy.
- A moved-from tensor may only be destroyed, assigned to, or asked `empty()`.

## 5. Views
- Separate type, `TensorView` (and a read-only `ConstTensorView`, or a template on `float` / `const float`). Small and trivially copyable: pass by value.
- `Tensor::view()` gives a view of the whole tensor.
- Row `r`: data + `r * stride[0]`, drop dimension 0.
- Slice rows `[a, b)`: data + `a * stride[0]`, `shape[0] = b - a`, same strides. Still contiguous.
- Head `h` of a `[seq, n_heads * head_dim]` buffer: data + `h * head_dim`, shape `[seq, head_dim]`, strides `[n_heads * head_dim, 1]`. **Not contiguous**, which is why views carry strides.
- Ops that need contiguous input check `is_contiguous()` rather than assuming it.
- Lifetime rule: a view never outlives its owner and is never stored in a long-lived object. Views are made, used and dropped inside one function.

## 6. Alignment
- Allocate with `::operator new(bytes, std::align_val_t{128})`. Free with the matching `::operator delete(p, std::align_val_t{128})` inside the deleter. Mismatched new/delete forms are UB.
- 128 = the M5 cache line (`sysctl hw.cachelinesize`).
- Round the byte count up to a multiple of 128, so the next allocation never shares this buffer's last line.
- New buffers are uninitialized (filling gigabytes costs time). Use `Tensor::zeros(...)` when zeros are needed.
- Gotcha for the allocation counter: overriding plain `operator new` doesn't catch the aligned form. Override `operator new(std::size_t, std::align_val_t)` too, or the counter reports 0 for every tensor.

## 7. Errors
- Shape mismatch, bad index, wrong rank = programmer bug. A `BIBBITY_CHECK(cond, msg)` macro prints file, line and message, then aborts, **in every build**. It runs once per op call (a few integer compares), which costs nothing next to the op.
- Per-element bounds checks inside hot loops: `assert`-style, debug only.
- No exceptions in the engine.
- Bad input from outside (a malformed file, a missing tensor, FR-4) is not a bug. Report it as a returned error with a clear message, decided at M3.

## Open
- Name for the read-only view: `ConstTensorView` vs `TensorView<const float>`.
- Does `Tensor` get `operator()(i, j)` for tests, or only raw `data()` plus strides?
