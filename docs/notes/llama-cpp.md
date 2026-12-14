# Against llama.cpp on the same CPU

A paired comparison with llama.cpp's CPU backend on the Apple M5, using the same checkpoint, identical token IDs and the same timing boundaries.

## Method

- llama.cpp was built from upstream revision `de96f03` with Metal off (`n_gpu_layers = 0`, no KQV or op offload). CMake chose `-mcpu=native+dotprod+i8mm+nosve+sme`.
- Apple's BLAS backend (Accelerate) was left on, as on a default macOS build. The 4-bit matrices load into llama.cpp's repacked CPU buffer (403 MB) and run on its own int8 kernels. BF16 matrices stay in mapped memory, so its BF16 prefill goes through Accelerate.
- One GGUF was converted from the local safetensors checkpoint at BF16, then quantized to Q4_0 twice: `--pure` (every matrix Q4_0, 436 MB) and the default mix (Q4_0 with a Q6_K embedding table, 501 MB).
- Bibbity ran fitted W4A8 against both 4-bit files and BF16 against BF16.
- Both engines ran as long-lived workers behind one driver (`bench/compare/`). Each trial prefills a prompt from a fixed 4K-token technical document, then runs 128 teacher-forced single-token steps on the document's next tokens. Because the inputs never depend on a model's own picks, both engines do identical work even where their predictions differ.
- 8 threads, user-interactive QoS, FP32 attention cache in both engines, AC power, one engine at a time. One warmup and five measured rounds, with engine order alternating between rounds. Medians are reported, and every repeat had to reproduce its first round's picks exactly.

## Results

Tokens/s, median of five.

| Weights | Prompt | Bibbity prefill | llama.cpp prefill | Bibbity decode | llama.cpp decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4-bit (llama Q4_0 pure) | 64 | 772 | **1,037** | **212.6** | 190.5 |
| 4-bit (llama Q4_0 pure) | 1,024 | 712 | **1,042** | **195.6** | 162.8 |
| 4-bit (llama Q4_0 default) | 64 | 777 | **1,018** | **212.1** | 172.7 |
| 4-bit (llama Q4_0 default) | 1,024 | 714 | **1,044** | **195.0** | 149.1 |
| BF16 | 64 | 488 | 450 | 70.7 | 16.0 † |
| BF16 | 1,024 | 636 | 890 | 67.1 | 15.5 † |

† At this revision ggml's BF16 dot product has AVX-512, AVX2 and RISC-V vector paths but no NEON path, so CPU BF16 decode on Apple silicon runs scalar code. This shows a missing kernel, not a property of the engine design. Use the 4-bit rows to compare engines.

At about 423 MB of weight traffic per step, Bibbity's 4-bit decode moves 90 GB/s at 64 tokens of context and 83 GB/s at 1,024. That is 70% and 64% of the measured 129 GB/s read ceiling. The isolated projection sweep reached 92%, so attention, DeltaNet and the remaining per-token work now take a visible share of each step.

## Quality on the same positions

Top-1 agreement with the BF16 pick over the 129 teacher-forced positions of each trial. Both engines' BF16 runs agreed with each other on 128 of 129.

| Model | 64-token prompt | 1,024-token prompt |
| --- | ---: | ---: |
| Bibbity fitted W4A8 | 110 | 97 |
| llama.cpp Q4_0 pure | 108 | 100 |
| llama.cpp Q4_0 default | 111 | 102 |

The differences fall within what 129 positions can resolve. All three formats cost about the same 4.5 bits per weight in their matrices. This test cannot rank their quality. It only shows that Bibbity's decode lead does not come from a cruder format.

## What it says

- **Decode:** Bibbity is 1.12× faster at short context and 1.20× faster at 1K against the matching pure Q4_0 file. The gap widens with context, which points at the recurrent and attention work rather than the projections.
- **Prefill:** llama.cpp is 1.31–1.46× faster on 4-bit prompts. When loading, it repacks Q4_0 matrices into an interleaved `q4_0_4x8` layout. That layout feeds the `i8mm` matrix-multiply instructions, which multiply a tile of weights by several tokens at once. Bibbity's W4A8 path still uses dot products over at most four tokens per pass. Its 4-bit prefill at 1K is only 12% faster than its own BF16 prefill, which uses Accelerate. Fixing that is the clearest next step for prefill.
- The default mix gives up 8–9% of llama.cpp's decode speed for its higher-precision embedding table. The pure file is the fair speed comparison.

## Closing the prefill gap

Profiling 4-bit prefill of 1,024 tokens (`bench/micro/int4_prefill.cpp`, per-op trace) showed projections were only about half the time. Three changes, each bit-identical to the code it replaced:

| Change | 4-bit prefill, 1,024 tokens |
| --- | ---: |
| Before | 704 tok/s |
| SiLU, sigmoid and multiply split across the pool above 64K elements | 809 |
| L2 and RMS norms split by rows across the pool | 873 |
| SMMLA projection path for calls of more than eight tokens | 963 |
| DeltaNet recurrence split by state columns, one sweep per token | 1,022 |

- SiLU already used Accelerate's vectorized exp, but it ran on one thread between eight-thread projections. It cost 91 ms in the FFN and about 15 ms per pass over DeltaNet's qkv.
- Each norm row sums squares in a single dependency chain, which runs at add latency. Changing that order would change results. Splitting whole rows across threads keeps each row's order, so outputs stay bit-identical.
- The SMMLA path unpacks each weight tile once per eight tokens instead of once per token. It pairs rows with a 64-bit zip in registers, so the stored tile layout and decode stay unchanged. It quantizes activations once per 64 tokens in parallel and interleaves them in token pairs. Integer sums are exact and the float scale-and-accumulate runs in the same group order, so every output equals the single-token result bit for bit. Calls of up to eight tokens, which is what speculative verification uses, keep the streaming kernel.
- On an Apple M5 performance core SMMLA issues at about half the rate of SDOT (8.3 vs 14.2 G instr/s), so peak MACs rise only from 227 to 266 G/s per core. The projections reached 887 GMAC/s on eight threads, up from 714. Most of what remains is outside NEON's reach.
- Column j of a DeltaNet head's state only meets column j of the value, recall, delta and output, so the recurrence can split each head into 16-column blocks: 128 tasks instead of 16, which balances performance and efficiency cores. Inside a block, token t's write and read share one sweep over the state with token t + 1's decay and recall, and the per-token vectors stay in registers. Every value takes the same operations in the same order as the one-token step, so for finite inputs state and outputs stay bit-identical and replay stays exact. The recurrence fell from 160 to 87 ms. Calls of eight tokens or fewer keep one task per head, because splitting a single token cost decode about 3%.
- Splitting the per-token DeltaNet preparation and the causal conv across threads saved 37 ms in those ops but slowed the recurrence that reads their output by about as much. The two clusters have separate L2 caches, so data written by efficiency-core threads had to cross clusters. Those ops stayed on one thread.

Paired rerun against the pure Q4_0 file, same protocol. Both engines' decode was 4–5% lower than in the first run, so compare within a row.

| Prompt | Bibbity prefill | llama.cpp prefill | Bibbity decode | llama.cpp decode |
| ---: | ---: | ---: | ---: | ---: |
| 64 | **993** | 978 | **204.0** | 183.1 |
| 1,024 | 926 | **980** | **187.2** | 154.5 |

Bibbity's picks matched the first run exactly at both lengths.

After the recurrence change, same protocol again (the machine was busier, so both engines ran slower):

| Prompt | Bibbity prefill | llama.cpp prefill | Bibbity decode | llama.cpp decode |
| ---: | ---: | ---: | ---: | ---: |
| 64 | **1,028** | 952 | **200.4** | 174.6 |
| 1,024 | 956 | 948 | **186.8** | 153.2 |

Prefill now leads at 64 tokens and is level at 1,024. Picks again matched the first run. Of what remains outside the projections, attention is the largest at about 120 ms. It computes one query at a time in a fixed block order, so a token gets the same bits whether it is decoded alone or inside a prefill. A matrix-multiply form would be faster but would give up that property.

## Limits

One CPU, one document and two prompt lengths. Single sequence, greedy, no speculation. Bibbity's speculative decoding is not included because llama.cpp's speculative path would need its own draft setup. GPU engines are compared separately in [the four-bit note](int4.md).
