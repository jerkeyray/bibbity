# The forward pass

- **bibbity generates text:** "What is the capital of France?" → "The capital of France is Paris." Greedy tokens are identical to HF on every golden prompt: 8 to `<|im_end|>`, then 32 each on the 36-, 634- and 3932-token prompts.
- **Chained forward, our outputs feeding each layer: worst rel error 9.7e-6.** It doesn't grow along the sequence: final_norm errors stay around 1e-4 from position 0 to 3931, and 1.5e-5 worst at 4K tokens.
- **DeltaNet's state is the whole history.** S is a 128×128 matrix per head, fixed size. Each token decays it, reads what it recalls for k, writes the correction toward v (k ⊗ delta), and reads with q.
- **The conv needs state too:** output t reads inputs t-3..t, so a new call needs the previous call's last 3 inputs. Prefill and single-token decode are then the same function.
- **Prefill + decode = recompute, bit for bit.** Masked attention scores are exact zeros after exp(-inf), and every op keeps the same order, so the tests can demand exact equality, not a tolerance. (True with the naive kernels. Once decode used a GEMV and prefill a GEMM, the two sum in different orders and agree only to fp32 noise, ~5e-5 on the logits; see [the GEMV](gemv.md).)
- **A KV cache from the first full forward pass:** recomputing the whole prompt for every new token would take over an hour on 634 tokens with naive kernels. It started as one contiguous buffer and became paged later.
- **Logits only for the last token:** generation never needs the others, and the tied output layer is a 248,320-row matvec.
- **A bf16 DeltaNet state drifts with position.** Logit drift is 0.05 at 24 tokens, 0.36 at 634 and 0.82 at 3932; final_norm error grows 0.6 → 7.0 across the 4K prompt. The state carries every rounding forward. Keep it fp32.
- **4K-token prompt:** golden dumps for every layer would be 2 GB, so it saves layers 0, 3, 12 and 23 (339 MB). HF and our NumPy reference both answer its recall question correctly.
