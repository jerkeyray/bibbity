# Where a decode step goes

A decode step dispatches about 175 parallel jobs. The caller takes tasks alongside the workers, then waits for the last one to finish. An extra 10 µs at that boundary adds **1.75 ms per token**. That makes the time between matrix multiplies worth measuring.

The default pool uses `max(1, hw.ncpu − 2)` threads including the caller and a 50 µs idle spin. On the [10-core Apple M5](../machine-profile.md) that means eight threads. macOS chooses which cores they use.

## Comparing the defaults

The same release binary ran both configurations on AC power with bf16 weights, one process at a time. Each pair ran three times, reversing the order in the middle repetition. The starting one-minute load average was 2.65. Each decode value below is the median of three 30-second runs, each summarized by the median of its last five windows.

| Starting tokens | 10 threads, 2 ms | 8 threads, 50 µs | Change |
| ---: | ---: | ---: | ---: |
| 64 | 61.1 (71.0%) | 65.3 (75.9%) | +6.9% |
| 2,048 | 59.1 (68.7%) | 62.9 (73.1%) | +6.4% |
| 8,192 | 53.2 (61.9%) | 54.8 (63.7%) | +3.0% |
| 16,384 | 46.2 (53.7%) | 46.6 (54.2%) | +0.9% |

Rates are tokens/s. Percentages estimate weight traffic as tokens/s × 1.50 GB divided by 129 GB/s. This excludes KV, activations and recurrent state. The profiler’s per-op byte estimate includes more traffic, so the two percentages differ. At 16K the ranges overlap substantially. The 0.4 token/s difference is too small to call a consistent gain.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/sustained-decode-dark.svg">
  <img alt="The eight-thread pool led at short contexts. At 16K the runs ranged from 44.8 to 46.8 tokens/s versus 44.1 to 46.5 for the ten-thread pool." src="../images/sustained-decode-light.svg">
</picture>

**Prefill went the other way.** The 634-token prompt fell from 618.1 to 601.5 tokens/s (−2.7%). The 3,932-token prompt fell from 534.5 to 520.8 (−2.6%). The latter comparison includes a slow 510.5 run on ten threads. Prefill reuses weights across tokens, so multiplying by 1.50 GB per token would overcount weight reads. Counting 0.995 GFLOP of projections per token gives 68.0% → 66.1% and 58.8% → 57.3% of the 905 GFLOP/s NEON reference. Accelerate can use a different execution path.

## Why shorten the spin?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../images/spin-contention-dark.svg">
  <img alt="One competing busy loop reduced throughput from 43.0 to 35.8 tokens/s with ten threads and a 2 ms spin, and from 57.1 to 55.2 with eight threads and a 50 µs spin." src="../images/spin-contention-light.svg">
</picture>

With ten threads, shortening the spin from 2 ms to 50 µs raised short-run throughput from 46.8 to 60.9 tokens/s in five interleaved runs. That is 54% to 71% of measured read bandwidth counting 1.50 GB of weights per token. A separate three-run sweep measured 55.3 tokens/s at zero spin. Even at zero the worker polls 1,024 times before checking its deadline, so some jobs arrive before the worker sleeps.

Adding a busy loop cost the ten-thread pool 17% at 2 ms and 1% at 50 µs. With eight threads and 50 µs the loss was 3%. This sensitivity to competing work explains why a short burst on all ten cores can be a poor predictor of interactive performance.

Splitting jobs more finely had a smaller effect. With ten threads at 2 ms, raising the target from four to sixteen tasks per thread improved throughput from 46.8 to 48.5 tokens/s. Each extra task adds another atomic claim and completion.

## How to read the profiler

```bash
./build/release/bibbity profile-decode models/Qwen3.5-0.8B --ctx 64 --steps 128
```

The profiler runs the same greedy sequence twice, starting each pass with fresh DeltaNet state, zero-filled KV history and the same token. Compare the **medians** to estimate how much instrumentation changes latency. The breakdown uses **means** so its parts add up. There are two overlapping views of the same wall time.

| View | What adds up | What overlaps |
| --- | --- | --- |
| Operators | Traced scopes + untraced time | A traced matrix multiply includes the pool call |
| Pool | Parallel calls + time outside them | Caller wait is part of parallel time |
| Task occupancy | Summed task durations ÷ (pool time × threads) | A task can be descheduled while its wall clock runs |

For example, the original ten-thread run had a **21.4 ms clean median**. The instrumented mean was about **21.9 ms**, split into 20.6 ms inside the pool and 1.3 ms outside. The caller spent 6.5 ms waiting, about 30% of the instrumented mean. The 0.05 ms outside traced scopes is already included.

Those early pool counters started after publication and wake-up, and workers could report their last duration late. They give historical estimates. The current timer starts before publication and every task records its duration before signaling completion. The process-wide involuntary switch count cannot identify which worker delayed a job.

## Sustained throughput

```bash
./build/release/bibbity profile-decode models/Qwen3.5-0.8B --ctx 64 --seconds 30
```

The profiler advances a synthetic context for 256 tokens, then rewinds the KV length and position. The recurrence continues. This keeps attention cost within a narrow range and excludes tokenization, model loading and prompt processing. A five-second window includes all completed steps, including slow ones.

In the original background-load experiment, two one-minute runs at eight threads and 50 µs stayed between 56.4 and 57.7 tokens/s. One ten-thread run at the same spin ranged from 34 to 52. These windows show variability. They cannot by themselves distinguish scheduler activity from clock or thermal changes.

## Which workers finish last?

The earlier eight-thread profile measured 2.4 ms of caller wait per token. Repeating the experiment under lighter background load gave 1.71 ms in the standard profiler. To investigate the cause, a separate diagnostic build recorded each task’s start and end CPU with `pthread_cpu_number_np`, wall time with a steady clock and thread CPU time with `CLOCK_THREAD_CPUTIME_ID`. The device tree identified logical CPUs 0–5 as efficiency cores and 6–9 as performance cores.

Across three 128-step passes at context 64, the probe measured 1.64–1.72 ms of wait per token. For each job it selected the task with the latest recorded end time and attributed the caller’s wait to that task’s endpoint CPUs.

| Last task | Share of 67,200 jobs | Share of caller wait |
| --- | ---: | ---: |
| Same E core at both ends | 75.4% | 86.0% |
| Same P core at both ends | 19.6% | 6.2% |
| Different CPUs at the two samples | 1.0% | 7.9% |
| No task still executing when the caller began waiting | 4.0% | <0.1% |

E cores handled 37.7% of tasks but finished last disproportionately often. For the last task of each job, the positive difference between wall time and thread CPU time, capped at that job’s wait, summed to 2.8% of total wait. The evidence favors E-core finishes on this workload. The clock difference is a proxy for time off CPU. It includes measurement error and can miss delays outside the timed task. Endpoint samples also miss a migration away and back. These observations cannot reconstruct the earlier 2.4 ms run.

## Is eight the fastest thread count?

**Nine was fastest on the lightly loaded machine.** All three 30-second runs at nine threads beat all three at eight. The advantage over eight was 3.1% at context 64. This separate sweep ran later than the old/new comparison, so compare within each column.

| Threads at 50 µs | Short sweep, tokens/s | Sustained runs, tokens/s | Sustained median | Weight reads / 129 GB/s |
| ---: | ---: | --- | ---: | ---: |
| 7 | 63.31 | 64.7, 64.0, 64.9 | 64.7 | 75.2% |
| 8 | 66.16 | 67.2, 67.9, 67.8 | 67.8 | 78.8% |
| 9 | 68.31 | 68.9, 69.9, 69.9 | 69.9 | 81.3% |

The [short sweep](../../scripts/decode_sweep.sh) used 128 steps with ten seconds of rest between runs. The sustained sweep cycled through seven, eight and nine threads three times, with six seconds of rest. Both included the caller.

Try `BIBBITY_THREADS=9` for short-context generation on a quiet 10-core machine. Eight remains the general default to leave headroom for other work. The busy-loop experiment compared eight and ten, so nine’s behavior under competing load remains unmeasured.
