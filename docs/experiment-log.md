# Bibbity · Experiment log

The first benchmark put a tiny array in L1 cache and a gigabyte in main memory. They came back almost tied. Before we could say how fast a language model might run on this machine, we had to explain why.

This notebook follows Qwen3.5-0.8B on the base Apple M5, in commit order. Each entry links to the changes behind it. The [research notes](notes/README.md) have the commands and full tables.

[The machine](#the-machine) · [First tokens](#first-tokens) · [Faster decode](#faster-decode) · [Remembering and rewinding](#remembering-and-rewinding) · [Drafting](#drafting) · [Mixed cores](#mixed-cores) · [Open bench](#open-bench)

> **Reading the numbers** — Prefill processes the prompt. Decode produces the reply. A faster kernel only helps for the fraction of a token spent in that kernel. Compare numbers within an experiment. Context length, thread count, precision and timing windows change along the way.

## The machine

### 01 · The benchmark was timing addition

The build needed an explicit Apple M5 target. Native detection picked the previous chip. Then the first read loop clocked **7.94 GiB/s from L1 and 7.81 GiB/s from RAM**. Each addition needed the result of the one before it. Both memories could feed that loop comfortably.

Four running sums gave the compiler four lanes in a single vector. Eight gave it two independent chains. At eight sums RAM trailed L1 by just 3 GiB/s. At sixteen the gap widened to 32 GiB/s. Doubling and doubling again left RAM at 64 GiB/s. That plateau gave us a useful one-core target for every weight-reading kernel to come.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/read-chains-dark.svg">
  <img src="images/read-chains-light.svg" alt="L1 and RAM both start near 8 GiB/s. With sixteen sums L1 reaches 96 and RAM reaches 64 GiB/s.">
</picture>

[`07c6916`](https://github.com/jerkeyray/bibbity/commit/07c6916e4d720d931e42c92b38086c8fc32988aa) · [`1e7f213`](https://github.com/jerkeyray/bibbity/commit/1e7f213d4a49ca0b703906034ac9c8a111c4881e) · [`f2cb8af`](https://github.com/jerkeyray/bibbity/commit/f2cb8af21e3dc6413d90332ae2fa71fd0da4266a) · [`05df03c`](https://github.com/jerkeyray/bibbity/commit/05df03cb348521554b96e3d7a366f1f19dc35937) · [`e76d873`](https://github.com/jerkeyray/bibbity/commit/e76d8737ada3935d28db6d56708bc4e9d7aacfc0) · [`7dda37f`](https://github.com/jerkeyray/bibbity/commit/7dda37fbfdd0e98bf8182e118093e08586931fb4)

### 02 · Where the extra cores earn their keep

Going from two threads to four bought exactly nothing in the read sweep. Both hit 82 GB/s. Six reached 119 and ten reached **129 GB/s**. That became our working ceiling. The earlier 64 GiB/s is about 69 GB/s in decimal units.

Arithmetic had its own sweet spot. Sixteen independent multiply-add chains delivered 139 GFLOP/s on one core. At 32, register spills pulled it down to 112. Across the chip we measured 905 GFLOP/s. Dividing by bandwidth gives about seven operations per byte. A decode pass that reads a two-byte weight for one multiply and add has plenty of arithmetic capacity to spare.

The [machine sweeps](notes/machine.md) also covered cache sizes and a loop that writes as well as reads. The read ceiling applies to streaming weights. It would be optimistic for copying state.

[`ec93701`](https://github.com/jerkeyray/bibbity/commit/ec93701771e1bf1144500f63c2049cf7a837cd54) · [`030176c`](https://github.com/jerkeyray/bibbity/commit/030176cb4ba1c5e2b4cb0ee3ab19cc2bd9f0e979) · [`ef69091`](https://github.com/jerkeyray/bibbity/commit/ef690918c086149ae60ff73cf1d453f0293cc40e)

## First tokens

### 03 · Give the fast code something to lose against

Owning tensors and strided views came first. A buffer overrun in the benchmark and a missing size check in the tensor code were early reminders to check the measuring equipment. An allocation counter proved that moving a tensor or taking a view allocated nothing. Straightforward [operators](notes/tensors-and-ops.md) got NumPy fixtures before any vectorization.

[`540d66a`](https://github.com/jerkeyray/bibbity/commit/540d66a38e6e4fd6a280f95dd27f84450e9a7dbb) · [`7e224ac`](https://github.com/jerkeyray/bibbity/commit/7e224ac16e155ae85619ab4d3b4cc18c2d516492) · [`de2afdb`](https://github.com/jerkeyray/bibbity/commit/de2afdb28102e21b97e94a85195231526d52af40) · [`edda8f1`](https://github.com/jerkeyray/bibbity/commit/edda8f1c575d2d32ac4042c55eb0b6e516bee08f)

### 04 · A reference can be too precise

Two small weights loaded in double precision quietly promoted the entire decay calculation in NumPy. Once the arithmetic was pinned down, the [reference](notes/reference-model.md) matched Hugging Face FP32 to a worst relative error of 7 × 10⁻⁶ and picked the same greedy tokens on all three prompts.

Running the arithmetic in BF16 looked fine for the first token. On two prompts the text parted ways after 17–21 tokens. That distinction mattered later. We could **store** the checkpoint's BF16 values and expand them exactly before doing the math.

Alongside the precision work, disabling compiler outlining across optimized builds protected a hot loop that had fallen from 139 to 113 GFLOP/s.

[`9bc2201`](https://github.com/jerkeyray/bibbity/commit/9bc2201cfe2b69a37e97704a22b5a5c5b3d80b3b) · [`3941042`](https://github.com/jerkeyray/bibbity/commit/3941042d484a42bc97649c03f99a44fe1ba157db) · [`53225c9`](https://github.com/jerkeyray/bibbity/commit/53225c91c368eb186ddcee8bfc9c5e54d63e4f1f)

### 05 · The first complete pass

The loader, feed-forward layers and gated attention matched saved intermediate values. DeltaNet completed the [forward pass](notes/forward-pass.md). The C++ engine could now reproduce greedy generation, with enough intermediate checks to find the first layer that went wrong.

[`52e2833`](https://github.com/jerkeyray/bibbity/commit/52e2833f9331c186884ebb5c2c8e218766a93c1d) · [`1e67d8e`](https://github.com/jerkeyray/bibbity/commit/1e67d8e2fdbbd30e482c87f851643493a1863558)

### 06 · A token gets a memory budget

The counter moved into the executable. A scratch arena supplied temporary storage, a trace attributed time and bytes to each operation, and the linear layer chose a matrix-vector multiply for one token and a matrix multiply for a batch. Paged key/value storage let the prompt grow in chunks.

Two tests made the payoff concrete. Splitting the tested prompt preserved every bit of its logits, and a [decode step](notes/state-and-decode.md) made **zero heap allocations**. The CLI gained trace, memory and decode commands. A one-token edge case would turn up much later.

[`434f928`](https://github.com/jerkeyray/bibbity/commit/434f92815ed561fc625ce7c73e22192ba30b0b11) · [`5e808c6`](https://github.com/jerkeyray/bibbity/commit/5e808c6ecd1c326858a5d1ba0bf99eff6cf2cd34) · [`a27469a`](https://github.com/jerkeyray/bibbity/commit/a27469a1cecfaabd09aa3dc23757680ad327ec07) · [`c9a9672`](https://github.com/jerkeyray/bibbity/commit/c9a96728fc08e75e3ecdd4e034de02bf918c7c66) · [`7ee9470`](https://github.com/jerkeyray/bibbity/commit/7ee947045bbb4c626a0a87db2b1a3a9a110309f8) · [`05c07bf`](https://github.com/jerkeyray/bibbity/commit/05c07bf5da2adb667801ee439655ea95cd3625d6) · [`9e04f8c`](https://github.com/jerkeyray/bibbity/commit/9e04f8cf37a0ab1a6278af5162a404fae876c66a) · [`7ea7ef7`](https://github.com/jerkeyray/bibbity/commit/7ea7ef74f322c1fc002e968d8bb331477be5be53) · [`3c6f3f9`](https://github.com/jerkeyray/bibbity/commit/3c6f3f9acbd89db3aec5db06d9ccd1b272af2d99) · [`7bf006b`](https://github.com/jerkeyray/bibbity/commit/7bf006b9532e91c4a3ad1dacf6e0da2ae23b3616)

### 07 · Remember the winning score

Finding the largest of 248,320 scores took **0.37 ms**. The loop remembered the winning index and fetched its score again on every comparison. Keeping the score in a register cut that to **0.11 ms**.

Seeded sampling brought temperature, top-k, top-p and a presence penalty. In the [sampling benchmark](notes/sampling.md), a heap found the top 20 in 0.11 ms against 0.98 ms for quickselect. Most candidates cost the heap a single comparison.

[`530158a`](https://github.com/jerkeyray/bibbity/commit/530158a7f46753f744b04cd30321ad075fd0ea96) · [`2b8a9df`](https://github.com/jerkeyray/bibbity/commit/2b8a9dfb94fb55c5ebc81a9637c64b9b47345259) · [`b86a9ed`](https://github.com/jerkeyray/bibbity/commit/b86a9eddd0b8374fc8ba66483cf0a3b92c956e88) · [`fce990c`](https://github.com/jerkeyray/bibbity/commit/fce990c5557176a8de3947cc1b13764d6a6ca3e0) · [`a5b0541`](https://github.com/jerkeyray/bibbity/commit/a5b05413fbaa7043d3180d20b02aac7795f3e64b)

## Faster decode

### 08 · Make a missing element impossible to hide

An optimized dot product can add terms in a different order. We allowed the resulting FP32 noise in the end-to-end test, then took rounding out of the kernel test entirely. Small integers keep every partial sum exact. A deliberately planted error failed the check.

The [GEMV harness](notes/gemv.md) rotated through 512 MiB of weights, timed the shapes the model actually uses and included Accelerate for comparison. The output head was still bypassing the new dispatch. Fixing that put one of the largest reads in the model on the path we were about to optimize.

[`df6c613`](https://github.com/jerkeyray/bibbity/commit/df6c613ebbe85085a579ba5dffaa222aa08d9f78) · [`c38a887`](https://github.com/jerkeyray/bibbity/commit/c38a887d0dedd5e85fd29cfd319e589f7bc94409) · [`a89e5f1`](https://github.com/jerkeyray/bibbity/commit/a89e5f16dc51c3cba4a9a484bd5962026473919b) · [`b9cb137`](https://github.com/jerkeyray/bibbity/commit/b9cb1376eb804a2b7f678d242018fab1bbf10003) · [`1b6fb9d`](https://github.com/jerkeyray/bibbity/commit/1b6fb9dfee44925d6002c9f6f0c06c6c76742bd9) · [`9279616`](https://github.com/jerkeyray/bibbity/commit/9279616cbef64006f7f6905306be35d3cb77524e)

### 09 · The sixteen sums come back

Accelerate took over batched prefill. For decode, a persistent pool let workers claim rows as they finished. One test made tasks wait for a second task to start. It caught workers that joined just late enough to skip the first job. A separate shutdown hang led to a condition variable for sleeping workers.

The same trick from the first benchmark worked inside each row. Sixteen partial sums lifted single-thread matrix-vector throughput from **10 to 63 GB/s**, close to the measured 69 GB/s ceiling. Short-context generation reached **30.8 tokens/s**.

[`d3e4548`](https://github.com/jerkeyray/bibbity/commit/d3e4548aa2042905e0f8d89a10b7c3a9822164ba) · [`1e5b526`](https://github.com/jerkeyray/bibbity/commit/1e5b526e560858e7ebaac2c7ae1d6ae4e8cdcbfc) · [`0938e0b`](https://github.com/jerkeyray/bibbity/commit/0938e0b06e2fa0691ed67b92d4e212e814aa7564) · [`8fa400e`](https://github.com/jerkeyray/bibbity/commit/8fa400e2e90f24397e60f3f0ac928fed00bf193b)

### 10 · Stop expanding the whole model at startup

[BF16 matrices](notes/bf16-weights.md) could point directly into the mapped checkpoint. The kernels widened values as they used them. Weight traffic fell from 3.0 to 1.5 GB per token and short decode climbed from **30.8 to 47.8 tokens/s**.

The loader clock fell from 490 to 0.5 ms. There was a catch. The first forward pass still had to touch those pages. And at 8K context, attention now took 69% of a step.

[`9b6f5b3`](https://github.com/jerkeyray/bibbity/commit/9b6f5b3330c21d8a9f7d21c12d08b7d1c6913a5d) · [`9c90078`](https://github.com/jerkeyray/bibbity/commit/9c90078581c742861725849d6aaff55e3011d18d) · [`d27c8e7`](https://github.com/jerkeyray/bibbity/commit/d27c8e71508e8ead6094835112d361f135af90b7)

## Remembering and rewinding

### 11 · A suspiciously perfect cache

Every 512 tokens looked like an excellent place to save DeltaNet. The shared prompt happened to be 512 tokens long. Shorten it to 500 and the same policy reuses **zero** tokens. Saving at the point where requests diverged let one 20.2 MB checkpoint save 80% of prefill on the few-shot workload.

A metadata simulator reproduced the real cache's token counts, evictions included, in a half-second sweep. Across 48 mixed requests, scoring checkpoints by work saved, reuse and age beat both recency and frequency alone. Eight slots needed 162 MB and left 38–39% of prompt tokens to compute. Unlimited checkpoints left 32%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/prefix-eviction-dark.svg">
  <img src="images/prefix-eviction-light.svg" alt="On the simulated mixed workload, utility eviction leaves fewer prompt tokens to compute than LRU or LFU at each tested budget.">
</picture>

**Still open** — Evicting a checkpoint leaves its attention keys and values in the tree. At 24 KiB per unique token, a million tokens would still occupy roughly 24 GB.

[`928d35e`](https://github.com/jerkeyray/bibbity/commit/928d35e08363f9b5017474621e2c8d5b8e66706f) · [`883bbf3`](https://github.com/jerkeyray/bibbity/commit/883bbf37502d450d29d8da4dab2eda4754c70494)

### 12 · The heads that forget fastest remember the last word

Rounding the recurrent state once to BF16 brought the modeled checkpoint size to 10.8 MB. All nine tested resumes kept their greedy tokens. Dropping the fastest-forgetting heads altogether changed the very next token. Recent history was precisely what those heads carried.

The [replay experiment](notes/prefix-caching.md) rebuilt 63 short-memory heads from the last 16 recurrence inputs. That recovered every greedy token lost to zeroing in this test. The [prototype](../src/research/lossy_checkpoint.h) measures drift and counts the bytes a packed representation would use. Actual storage remains open.

[`3c23b1f`](https://github.com/jerkeyray/bibbity/commit/3c23b1f5b0a561893e41d6419737581d188d19d4) · [`c154d35`](https://github.com/jerkeyray/bibbity/commit/c154d35979098bf9ba177ebd692e35871716a79d) · [`ff558d3`](https://github.com/jerkeyray/bibbity/commit/ff558d32a30a5ee57bf1f5a4510b47d3d81a4295)

### 13 · Pay only for the part worth replaying

Speculative decoding checks several guesses in one pass. On rejection, attention can trim its history. DeltaNet has already overwritten its state. Restoring a snapshot and rerunning the accepted tokens cost **20–34 ms**. Logging the recurrence inputs and replaying just those updates brought the replay to **1.1–1.8 ms**. Tests checked the state as well as the text.

Vectorizing convolution, exponentials and the attention dot cut an eight-token verification from 72 to 55 ms. Wrong guesses were still expensive. An online cost model began choosing how far to draft.

[`133dccc`](https://github.com/jerkeyray/bibbity/commit/133dcccaa707cd9859a81c11076a73794d129a3a) · [`7e931b7`](https://github.com/jerkeyray/bibbity/commit/7e931b7425e0f0960fc7093a9f31cb6271ad9b01) · [`543aa36`](https://github.com/jerkeyray/bibbity/commit/543aa361e29aa8d3d18fb4bbd5bf3846ef4498b2)

### 14 · The benchmark that almost missed the win

At 64 tokens, the new attention kernel moved from 60.6 to 60.0 tokens/s. Judged there, it barely deserved a second look. At 16K it took decode from **16.6 to 45.4 tokens/s**. Sharing reads across grouped heads, processing blocks in parallel and updating softmax as blocks arrived paid off as the history grew.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/decode-vs-context-dark.svg">
  <img src="images/decode-vs-context-light.svg" alt="The old and grouped attention kernels start around 60 tokens/s. At 16K they reach 16.6 and 45.4 respectively.">
</picture>

The [attention comparison](notes/attention.md) interleaved the two binaries and took the best of three. Here is the earlier short-context series in one place. The first bar uses one thread and the rest use ten. The last two bars come from the historical series, a separate run from the paired test above.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/decode-history-dark.svg">
  <img src="images/decode-history-light.svg" alt="Historical decode at context 64 progressed through 3.3, 30.8, 47.8, 59.5 and 60.0 tokens/s.">
</picture>

[`dbb4e97`](https://github.com/jerkeyray/bibbity/commit/dbb4e970c8a8c60dc808d4638f28d4f417477706) · [`a79b5f3`](https://github.com/jerkeyray/bibbity/commit/a79b5f3652377e1c0ba2b764bb9e6b45dc20a597)

### 15 · A conversation edits its own past

The chat template can remove text from an earlier turn. A single snapshot at the start of the assistant reply let [terminal chat](notes/chat.md) rewind, trim attention history and process the revised suffix. Three turns matched a fresh conversation. Skipping the restore broke the test.

Streaming had a smaller version of the same problem. Half an emoji can arrive in one token. The renderer waits for the remaining bytes before printing it.

[`0649232`](https://github.com/jerkeyray/bibbity/commit/0649232e216fe9957a30ab413a7b31117f7d1916) · [`27ea648`](https://github.com/jerkeyray/bibbity/commit/27ea64842a40325d7e37016c8af2c9e8bd03bf8d)

## Drafting

### 16 · A cheap guess with an expensive last layer

The checkpoint already contained a multi-token prediction block (MTP). Running it on known text was promising enough to wire into generation. Then the timer showed where the money went. Scoring the 508 MB vocabulary table took **4.6 of the 5 ms** spent on a guess.

Even catching up by a handful of rows could cost as much as processing 256 through the general matrix multiply. With the full vocabulary, prompt lookup followed by MTP when lookup drew a blank reached 2.33× on an edit. Plain chat was close to break-even for MTP alone.

[`0723818`](https://github.com/jerkeyray/bibbity/commit/07238189810c343a305f49650bf39e3871674c1f) · [`f780979`](https://github.com/jerkeyray/bibbity/commit/f7809790bd09b2c8ee33248bdc7e56eae0cbfec4) · [`b80b83b`](https://github.com/jerkeyray/bibbity/commit/b80b83bc10eb6c63e4b498e613eb0ad20473209b) · [`dd27242`](https://github.com/jerkeyray/bibbity/commit/dd27242cf914285591951ef49727fe1c8f397622)

### 17 · Let the drafter miss a few

The first 32,768 token IDs form a contiguous slice of the table and cover many frequent tokens. Scoring that slice plus the end-of-turn token brought a guess from **6 to 1.4 ms** in the vocabulary sweep. Chat acceptance dropped from 62% to 54%. The cheaper guesses still won. The verifier kept the full vocabulary and reproduced greedy output.

The 16K, 32K and 64K variants were within run-to-run noise. Chat adopted lookup plus MTP, and the [paired benchmark](notes/speculative-decoding.md) timed greedy generation beside each speculative run.

[`53989d0`](https://github.com/jerkeyray/bibbity/commit/53989d09fabf3fd30767450c7e265d494532b727) · [`747d574`](https://github.com/jerkeyray/bibbity/commit/747d574790744a87c4fe1abb3f154ef0db6a581e) · [`33afecd`](https://github.com/jerkeyray/bibbity/commit/33afecd77ce2dccb067ebf131dbe6a347a70c488) · [`214c181`](https://github.com/jerkeyray/bibbity/commit/214c18124af4a812ccc326f9d020ddff0b9947cc) · [`35c8b98`](https://github.com/jerkeyray/bibbity/commit/35c8b98306ae10f579f8a01422fb15affef20b40)

### 18 · A faster rewind and two awkward boundaries

Processing one DeltaNet head at a time kept its state hot. Replay fell again, to **0.5–0.9 ms**. Reset now clears the sampler and recurrence log fully, and the loader checks size overflow.

Then came the last token of a cached prompt. With exactly one row left, the engine switched kernels and the logits moved by about 0.00003. Even a one-row call to Accelerate rounded differently. Padding that row to two restored bitwise agreement at the cost of roughly three decode steps for a singleton prefill.

The opposite boundary mattered too. If verification reached an end-of-turn token or the output limit, the engine had to stop updating state there. Printing the right reply could still leave the next turn starting in the wrong place.

[`d0ee46c`](https://github.com/jerkeyray/bibbity/commit/d0ee46cdb0a9df4188f2f1dfab681ed18ac23358) · [`34afb52`](https://github.com/jerkeyray/bibbity/commit/34afb524190e1cd44b4db937b09f4ea4c30835c4) · [`6e39ac9`](https://github.com/jerkeyray/bibbity/commit/6e39ac92082f3d8925e01e5087fb049811dc424f) · [`17a8b95`](https://github.com/jerkeyray/bibbity/commit/17a8b95418ad153d78355a5165c68e51dc947c3a) · [`5bfb93c`](https://github.com/jerkeyray/bibbity/commit/5bfb93cdd6eacbdd126779b0c9eaf2cc753b0819)

## Mixed cores

### 19 · Give the workers less time to spin

Profiling separated time doing work from time waiting for the pool. With ten threads, shortening the spin from 2 ms to 50 µs took short decode from **46.8 to 60.9 tokens/s** over five interleaved runs. Simply handing out four times as many tasks at the old spin setting reached only 48.5.

Eight threads and 50 µs became the default. The [sustained runs](notes/decode-accounting.md) measured 65.3 tokens/s at short context and 46.6 at 16K. Those are longer runs than the spin sweep.

Revisiting drafting on this pool turned up a useful split. A single MTP guess won on the chat and code prompts. The edit contained long stretches that lookup could copy, and the combined policy won there. These three prompts give us a reason to test draft selection on more workloads.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/draft-choice-dark.svg">
  <img src="images/draft-choice-light.svg" alt="One MTP guess beats adaptive lookup plus MTP on chat and code. The combined policy wins 2.34× to 1.77× on editing.">
</picture>

[`29968c3`](https://github.com/jerkeyray/bibbity/commit/29968c39da80da3c383b55cc33c1e1e6516c842a) · [`7d85e59`](https://github.com/jerkeyray/bibbity/commit/7d85e598f94c195a6b57fe5f5e6c4d55ec483520) · [`0b186dd`](https://github.com/jerkeyray/bibbity/commit/0b186dd16bb70ccca20ad17df514f8a8b0137acb)

### 20 · Make the last job smaller

In 75.4% of the 67,200 jobs sampled, the last task started and ended on the same efficiency core. Those jobs accounted for **86% of caller wait**. The probe sampled the endpoints. It could miss a migration in between.

For a 3,584-row projection, workers used to take 112 rows at a time. Guided scheduling keeps those large batches early and drops to 56 rows near the end. A second policy gave efficiency cores smaller batches from the start. Explicit weighting added no consistent benefit.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/guided-decode-dark.svg">
  <img src="images/guided-decode-light.svg" alt="Guided scheduling lifts eight threads from 67.7 to 69.7 tokens/s without extra load and 66.3 to 69.3 with one busy loop. Nine threads reach 72.6 and 70.0.">
</picture>

At eight threads, guided won all five pairs in each load condition. The gain was **3.0% without added load and 4.5% with one busy loop**. Nine guided threads led eight by 4.2% on the quiet machine, shrinking to 1.0% with the loop. We kept eight to leave two cores available. Other applications' responsiveness remains unmeasured.

These [30-second runs](notes/decode-accounting.md#smaller-claims-near-the-end-of-a-gemv) started at context 64. We discarded the first five seconds and took the median of the remaining windows, then the median across runs. Use the fixed and guided results here to estimate the scheduler's effect.

[`f33957d`](https://github.com/jerkeyray/bibbity/commit/f33957dfb70b4061e5a33627bce7bb2e029f884d)

## Open bench

### Four-bit weights · Working tree, outside the commit trail

**Can we read fewer bytes without losing too much of the model?** These preliminary INT4 experiments use an unpublished prototype. They pack four-bit weights with a scale per 64 weights and use eight-bit activations for the dot products. BF16 remains the default.

1. **Count the bytes.** The 187 dense projections shrank from 1,503.79 to 422.94 MB including scales. At eight threads the sweep fell from 12.975 to 3.575 ms. That 3.63× excludes attention over history, recurrence, sampling and normalization.
2. **Check the predictions.** On 512 positions in one technical document, peak scaling agreed with BF16 379 times. Fitting scales raised that to 403 and brought perplexity down from 34.920 to 31.795. BF16 scored 25.123. The fitting choice followed inspection of the first results. A fresh evaluation set is the next test.
3. **Time real replies.** On the edit, fitted CPU decode reached 208.4 tokens/s greedy and 280.3 with one MTP guess. MLX-LM GPU greedy reached 222.5. On the 3,932-token prompt, the GPU led even speculative CPU decode, 203.2 to 184.3, and processed the prompt much faster. The engines produced different text. Speculation matched the CPU's own quantized greedy output.

### Keeping the record

Append each completed experiment above **Open bench** in commit order. Record the question, the change, the baseline and result under matching conditions, what broke or stayed exact, and the decision. Link the commits and the note containing the command. Keep exploratory numbers here until the work lands. Preserve earlier measurements when a new harness changes the baseline.

Regenerate the light and dark figures from [the plot source](../tools/plots.py) with `uv run --project tools python tools/plots.py` at the repository root.
