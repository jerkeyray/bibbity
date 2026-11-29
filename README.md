<h1 align="center">bibbity</h1>

<p align="center">
  <i>a hand-built LLM inference engine for the Apple Silicon CPU</i>
</p>

---

bibbity runs Qwen3.5-0.8B, a hybrid model with 18 Gated DeltaNet layers and 6 gated attention layers, on the CPU of an M5 MacBook Pro. Every speed it reports is a fraction of a measured hardware ceiling, with prefill and decode measured separately.

## Architecture

- **Loader:** mmaps safetensors; weights in fp32, then bf16 and int8.
- **Forward pass:** one code path for prefill and decode. A prompt goes through in chunks; a decode step is one token.
- **Kernels:**
  - GEMV for decode, on a thread pool
  - GEMM for prefill, NEON and SME2
  - attention with online softmax, and chunked DeltaNet
  - int8 dot-product kernels
- **State:** a paged KV cache for the attention layers and a fixed-size recurrent state for the DeltaNet layers.
- **Memory:** everything is allocated up front; a decode step makes no heap allocations.
- **Generation:**
  - greedy decoding and sampling
  - speculative decoding with the model's MTP head
  - prefix caching across requests
  - continuous batching
- **Correctness:** tested layer by layer against Hugging Face, and every fast kernel against a naive one.

## Build

```bash
cmake --workflow --preset release
```

Setup, model download and all commands: [docs/setup.md](docs/setup.md).
