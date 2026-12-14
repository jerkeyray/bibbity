# Can four-bit projections keep the CPU busy?

On the base Apple M5, the eight-thread projection sweep fell from **12.975 ms to 3.575 ms**. The packed weights use 422.94 MB including scales, down from 1,503.79 MB. The sweep covers all 187 dense matrix-vector products in one decode step, including the tied output head. It excludes recurrence, attention over cached tokens, sampling, normalization and other work. Generation defaults to BF16. The opt-in packed path is measured below.

## Reproduce

```bash
cmake --build --preset release --target int4_sweep
for t in 8 9 9 8 8 9; do
  BIBBITY_THREADS=$t caffeinate -i build/release/bench/int4_sweep models/Qwen3.5-0.8B
done
```

The [benchmark](../../bench/micro/int4_sweep.cpp) packs real BF16 weights once in memory. Each projection gets a seeded, independent uniform input in [−1, 1]. It uses the same input for both formats. Timings include converting those inputs to INT8 each sweep, with preallocated scratch. Both kernels use the same row scheduler. After two warmup pairs, each run alternates order for 51 paired sweeps. The table uses the median of three run medians. The per-shape output uses a separate instrumented pass and sums all calls of each shape.

| Threads | BF16 | W4A8 | Speedup | BF16 bandwidth | W4A8 bandwidth |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 12.975 ms | 3.575 ms | 3.63× | 115.9 GB/s (89.8%) | 118.3 GB/s (91.7%) |
| 9 | 12.551 ms | 3.608 ms | 3.48× | 119.8 GB/s (92.9%) | 117.2 GB/s (90.9%) |

Bandwidth counts weight and scale bytes divided by elapsed time, relative to the [129 GB/s read measurement](../machine-profile.md). The benchmark retains both formats in memory. The byte reduction describes projection traffic, not process memory savings.

## How it works

The [kernel](../../src/research/int4.cpp) groups 64 consecutive weights per row and stores one FP32 scale (maximum magnitude divided by seven). Each weight rounds to a signed integer from −7 to 7. A 32-byte payload plus four scale bytes costs 4.5 bits per weight. Four adjacent rows share a tile so each group of 64 signed INT8 activations can feed four dot products. Each activation group has its own scale based on its maximum magnitude divided by 127.

The low and high nibbles of each byte hold weights 32 positions apart. Shifting the low nibble left and masking the high one places both signs in bit seven. The NEON signed dot product then sees 16 times the intended weights. Dividing the combined scale by 16 compensates for that factor. A [scalar test](../../tests/unit/int4_test.cpp) computes the quantized products directly from the original values and checks exact agreement.

## Projection accuracy and time budgets

For each shape, concatenate the projection outputs and divide the L2 norm of the difference by the L2 norm of the BF16 reference. W4A8 gave 9.36–13.02% relative error. BF16 weights with the same rounded activations gave 0.30–0.39%. Synthetic projection error cannot establish model quality.

At 180 tokens/s the entire step has 5.56 ms, leaving 1.98 ms beyond the eight-thread projection sweep. At 218 tokens/s that allowance shrinks to 1.01 ms. At 266 tokens/s it is only 0.18 ms. These budgets assume the projections keep their isolated speed inside the engine. Actual throughput requires an end-to-end measurement.

## Quantized generation

```bash
model=models/Qwen3.5-0.8B
uv run --project tools python tools/tokenize_prompt.py "$model" tools/prompts/spec/chat.txt > /tmp/chat.ids
BIBBITY_WEIGHTS=w4a8-fit ./build/release/bibbity generate "$model" /tmp/chat.ids 128
BIBBITY_WEIGHTS=w4a8-fit ./build/release/bibbity spec-bench "$model" /tmp/chat.ids 128 3
```

Both `w4a8` and `w4a8-fit` pack weights once per process from the BF16 checkpoint. No checkpoint files change. The tied table supplies unpacked embedding rows and packed output logits. The 16-row DeltaNet control projections and MTP layer keep their BF16 matrices. State stays FP32. Main-model matrix storage is about 424 MB including scales. Loading still touches the original mapping, so peak process memory can be much higher.

The fitted variant tries both signs and four candidate scale magnitudes per group, including the extra −8 code. For each candidate integer vector q, the scale minimizing squared error is (w·q)/(q·q). Choose the candidate with the smallest residual, then round again with the fitted scale. This costs about three seconds to pack on the test machine and adds no bytes per weight. Prefill and speculative verification process up to four tokens per tile using the same accumulation order as single-token decode.

## Quality

```bash
cmake --build --preset release --target int4_quality
uv run --project tools python - <<'PY'
import numpy as np
for name in ["long_context", "long_4k"]:
    np.savetxt(f"/tmp/{name}.ids", np.load(f"golden/{name}/tokens.npy").ravel(), fmt="%d")
PY
./build/release/bench/int4_quality models/Qwen3.5-0.8B /tmp/long_context.ids /tmp/long_4k.ids
```

The [probe](../../bench/micro/int4_quality.cpp) samples eight positions in the first 256 calibration tokens and up to 128 output rows per projection. It simulates peak scaling at three group sizes on normalized inputs from the BF16 model. Activation groups stay at 64. Across ten sampled projection families, 32 weights per scale always reduced relative L2 error compared with 64. For the output head, the errors were 9.40%, 10.76% and 12.29% at 32, 64 and 128. The actual packed kernel uses 64. This probe excludes the down and output projections that consume internal sublayer activations.

Four separate windows from the evaluation document each start with 64 tokens, then score 128 next tokens with the true history. Agreement compares each top prediction to Bibbity BF16. Perplexity is the exponential of mean negative log probability, so lower is better.

| Model | Perplexity | Agreement | Logit RMSE |
| --- | ---: | ---: | ---: |
| BF16 | 25.123 | 512/512 | 0 |
| Peak W4A8 | 34.920 | 379/512 | 0.944 |
| Peak W4A8 with BF16 tied table | 32.544 | 403/512 | 0.889 |
| Fitted W4A8 | 31.795 | 403/512 | 0.779 |

MLX-LM 0.32.2 on the same checkpoint and windows scored 25.159 at BF16 and 31.505 with affine 4-bit groups of 64. This is one small technical document. The scale experiment was chosen after inspecting the first results, so broader, independent evaluation is still needed.

## Decode comparison on the Apple M5

Local medians over three runs, tokens/s, one sequence. The CPU used eight threads with fitted W4A8. MTP drafted one token using the first 32,768 vocabulary entries. MLX-LM used GPU greedy generation with the same 4-bit settings as above. Each engine saw identical prompt IDs and the same fixed number of timed decode steps after prefill. The models generate different text. The speculative run matched its own quantized greedy output in every case.

| Prompt | Input tokens | Timed steps | CPU greedy | CPU with MTP | GPU greedy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat | 30 | 127 | 213.3 | 219.7 | 221.9 |
| Code | 36 | 24 | 216.3 | 264.2 | 224.0 |
| Edit | 143 | 80 | 208.4 | 280.3 | 222.5 |
| Technical prefix | 1,024 | 64 | 196.7 | 246.3 | 216.9 |
| Full technical prompt | 3,932 | 53 | 159.4 | 184.3 | 203.2 |

These are decode-only comparisons. GPU prefill at 1,024 tokens was about 7,865 tokens/s versus 710 for CPU greedy. At 3,932 it was about 7,958 versus 562. The code test is short because one model ended its answer early. MTP helps most when many guesses are accepted. For example, it accepted 37 of 43 on editing and 40 of 87 on chat. Even when generation is faster, total time for a short answer to a long prompt can still favor the GPU.

Separately, `spec-bench` with peak scaling, up to 128 output tokens and three repetitions per configuration reproduced quantized greedy output for all nine configurations on each of chat, code and editing. A single reduced-vocabulary MTP guess gave median speedups of 1.08×, 1.18× and 1.32× respectively. The adaptive combination gave 0.98×, 0.99× and 1.39×.
