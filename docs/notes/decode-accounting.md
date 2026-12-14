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

Try `BIBBITY_THREADS=9` for short-context generation on a quiet 10-core machine. Eight remains the general default to leave headroom for other work. The earlier busy-loop experiment compared eight and ten. The sustained comparison below includes nine under competing load.

## Smaller claims near the end of a GEMV

A baseline eight-thread profile attributed 621 µs/token of caller wait to the 48 gate and up projections (3,584 × 1,024), and 370 µs to the 18 DeltaNet QKV projections (6,144 × 1,024). Together they accounted for 61% of 1.62 ms/token of wait. The output head took the most wall time for a single job but contributed only 101 µs/token of wait.

The guided and weighted schedules apply to single-token GEMVs whose usual claim covers at least 64 rows. For a 3,584-row projection at eight threads, the baseline is 32 claims of 112 rows. Both schedules divide the matrix into 64 units of 56 rows.

- **Guided** takes two units per claim until at most 16 units remain, then one. That gives 24 large claims and 16 small ones. Fast workers naturally return for more work.
- **Weighted** also gives E cores one unit throughout the job. Each participating thread samples its logical CPU once when it starts draining the job. Migration can make that hint stale. Every worker can still claim work, and the shared counter assigns each unit exactly once.

Use the local device tree to supply the CPU map. A missing or malformed map falls back to guided scheduling. The profiler prints the effective policy on stderr.

```bash
export BIBBITY_CPU_CLASSES="$(python3 scripts/cpu_classes.py)"
BIBBITY_THREADS=8 BIBBITY_SPIN_US=50 SWEEP_ARGS="--ctx 64 --steps 128" \
  scripts/decode_sweep.sh 3 1 BIBBITY_GEMV_SCHEDULE=baseline \
  BIBBITY_GEMV_SCHEDULE=guided BIBBITY_GEMV_SCHEDULE=weighted
```

The short experiment rotated the first policy each repetition, with one second of rest before each run. Each value is the median of three runs at context 64, 128 steps, four target tasks per thread and 50 µs spin. The competing process was one `yes >/dev/null`. The thread counts and load conditions ran in separate blocks. Compare policies within each block. Rates use clean median latency, with weight bandwidth as a percentage of 129 GB/s in parentheses. Caller wait comes from the instrumented pass.

| Threads | Added load | Baseline tok/s | Guided tok/s | Weighted tok/s | Caller wait, ms/token (same order) |
| ---: | --- | ---: | ---: | ---: | --- |
| 8 | None | 68.45 (79.6%) | 70.28 (81.7%) | 70.03 (81.4%) | 1.621 / 0.766 / 0.788 |
| 8 | One process | 66.75 (77.6%) | 70.06 (81.5%) | 69.87 (81.2%) | 2.100 / 1.024 / 1.040 |
| 9 | None | 70.51 (82.0%) | 73.04 (84.9%) | 72.99 (84.9%) | 1.882 / 1.079 / 1.026 |
| 9 | One process | 67.98 (79.0%) | 70.32 (81.8%) | 70.22 (81.7%) | 2.189 / 1.534 / 1.492 |

Guided gained 2.7–5.0% over baseline. Explicit weighting finished within 0.4% of guided in each block. At eight threads with competing work, clean p95 fell from 15.35 to 14.44 ms with guided scheduling. The reduction in caller wait exceeds the improvement in total step time because the caller also picks up smaller tasks.

## Sustained scheduling comparison

**Guided scheduling is the default for single-token GEMV.** At eight threads it beat fixed-size claims in all five paired runs with no added load and all five with one competing CPU loop. Median throughput rose 3.0% and 4.5% respectively. Explicit E-core weighting provided no further gain.

Run `caffeinate -i python3 scripts/sustained_decode.py > windows.csv` from the repository root with the release build and bf16 weights. The [sweep](../../scripts/sustained_decode.py) ran on AC power at context 64 and 50 µs spin. Each configuration occupied every position once across five rounds, alternating the order of load conditions. Runs lasted 30 seconds with one second of rest before each. The competing process ran a Python busy loop on one thread.

Discard the first five-second window. For throughput and step p95, take the median of the remaining five window values and then the median across runs. The low column is the slowest retained window across all five runs. Bandwidth counts 1.50 GB of weights per token against 129 GB/s.

| Added load | Threads | Policy | Tokens/s | Bandwidth | Low tokens/s | Step p95 (ms) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| None | 8 | Baseline | 67.7 | 78.7% | 66.8 | 14.97 |
| None | 8 | Guided | 69.7 | 81.0% | 69.1 | 14.49 |
| None | 8 | Weighted | 69.5 | 80.8% | 65.9 | 14.52 |
| None | 9 | Baseline | 69.9 | 81.3% | 68.8 | 14.51 |
| None | 9 | Guided | 72.6 | 84.4% | 72.2 | 14.01 |
| One loop | 8 | Baseline | 66.3 | 77.1% | 63.6 | 15.45 |
| One loop | 8 | Guided | 69.3 | 80.6% | 69.0 | 14.76 |
| One loop | 8 | Weighted | 69.2 | 80.5% | 68.3 | 14.81 |
| One loop | 9 | Baseline | 68.0 | 79.1% | 65.1 | 15.03 |
| One loop | 9 | Guided | 70.0 | 81.4% | 69.4 | 14.67 |

Nine guided threads led eight by 4.2% without added load and 1.0% with one busy loop. Eight remains the general default to leave two cores available. The test measured decode speed under one competing process. It did not measure the responsiveness of other applications or heavier contention.

A separate eight-thread check at context 4,096 used the median of three 128-step profiles per condition. Without added load, baseline reached 61.39 tokens/s (71.4%) and guided reached 62.77 (73.0%). With one busy loop, baseline reached 60.40 (70.2%) and guided reached 63.03 (73.3%). Loaded guided runs varied from 61.04 to 63.15 tokens/s. These short checks do not establish sustained long-context performance.
