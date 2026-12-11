# The NumPy reference model

- **The whole model in ~300 lines of NumPy** (`tools/reference.py`) matches HF fp32 at every stage: worst relative error 7e-6, and greedy tokens identical on all three prompts (32 tokens on the 634-token prompt).
- **bf16 → fp32 is a bit shift.** bf16 is the top 16 bits of a float32: `uint16 << 16`, reinterpreted. Exact, no rounding. The loader reads the safetensors header (8-byte length + JSON) and slices the raw bytes.
- **Recurrent DeltaNet = HF's chunked DeltaNet** to fp32 noise. Same math, different summation order. The state is a 128×128 matrix per head: decay it, read what it recalls for k, write the correction toward v, read with q.
- **mRoPE is plain RoPE for text.** The reference uses 1-D positions and matches the golden logits.
- **Our error vs HF (~4e-5 on logits) equals float32's own error vs float64 (~4e-5).** The reference is as close to HF as float32 allows; the rest is rounding noise.
- **Matmuls cause almost all of the float32 error** (3–5e-5 alone ≈ the all-float32 total). Attention (softmax over scores) is next at ~1e-5. Norms and the DeltaNet recurrence are ~4e-6, activations (including the decay) ~2.5e-6, RoPE and conv below 1e-6.
- **Running the reference in bf16 moves logits by 0.2–0.5 (1–2.5%)** but keeps the top-1 token, with KL ≈ 3e-4 to 2e-2 nats. **Greedy text diverges after ~17–21 tokens** on two of three prompts. So bf16 arithmetic can't be judged by identical tokens: it needs a distribution measure (KL, top-k agreement). Storing the weights in bf16 and widening them exactly to fp32, as the engine does, is different: it gives identical logits (see [bf16 weights](bf16-weights.md)).
- **RoPE angle precision doesn't matter here:** float64 and float32 angles give the same error vs HF (~4e-5) up to position 633. Keep float64 angles in C++.
- **NumPy promotes silently.** Loading two small weights as float64 turned the whole decay term float64 in a "float32" run. In a precision study, check the dtype of every intermediate.
