# Loading the model

- **The C++ layers match HF stage by stage.** All 24 FFNs, the 6 attention layers, both norms in every layer, the final norm and the logits are within 1.5e-6 relative error on all three prompts, with the same next token. Each stage is fed HF's own input, so an error can't come from an earlier stage.
- **safetensors = 8-byte length + JSON + raw bytes.** Validate everything before trusting it: the header length, every offset in bounds, and size = numel × dtype size. An overflowing shape product is UB, so check each multiply.
- **mmap, not read.** Pages load on first touch, shared with the page cache. A warm load is 222 ms for 1.5 GB of text weights → 3 GB fp32. (These load numbers are from widening every weight to fp32; using bf16 straight from the mapping later made load 0.5 ms, see [bf16 weights](bf16-weights.md).)
- **Most of the load time is page faults, not conversion.** There are about 275,000 minor faults: one per 16 KiB page of mapping read (~92K) and of fp32 buffer written (~183K).
- **`MADV_WILLNEED`: slower warm, 2× faster cold.**
  - Warm, 268 vs 222 ms: it prefaults the whole 1.75 GB file, including the vision weights the engine never reads.
  - Cold, after `sudo purge`, 639–709 ms (2 runs) vs 1306 ms: without the hint, each 16 KiB page is its own disk read while the loop waits (92K major faults, ~1.2 GB/s). With it, the kernel reads ahead in big batches (~4 GB/s), and the conversion then runs at warm speed.
  - Advising only the text tensors' byte ranges would get the cold win without the warm cost.
- **Result<T> for the outside world, BIBBITY_CHECK for bugs.** A bad file returns an error naming the tensor and both shapes; a wrong shape inside the engine aborts.
- **Attention one head at a time** keeps only one [T, T] score matrix alive (64 MB at 4K tokens instead of 512 MB). The current kernel stores no score matrix at all: it uses an online softmax over fixed blocks, see [attention](attention.md).
- **q_proj is [q | gate] per head,** not all q then all gate. The layer test would catch the wrong split immediately.
- **Golden tests skip without the model,** so a clean clone stays green. `scripts/check_all.sh` makes a skip a failure, so it can't hide locally.
