# Setup

## Toolchain

| Tool | Why | Install |
| --- | --- | --- |
| Apple clang (CLT or Xcode) | compiler | `xcode-select --install` |
| Full Xcode | Instruments, `xctrace` (M7 onward) | App Store |
| CMake ≥ 3.25 | build | `brew install cmake` |
| Ninja | generator used by all presets | `brew install ninja` |
| uv | Python tooling env | https://docs.astral.sh/uv/ |

GoogleTest v1.15.2 and Google Benchmark v1.9.1 are fetched and pinned (URL + SHA256) by CMake; nothing is vendored.

## Build, test, bench (ER-1)

```bash
cmake --workflow --preset debug      # -O0 -g, ASan + UBSan; configure + build + test
cmake --workflow --preset release    # -O3 -mcpu=apple-m5; configure + build + test
cmake --workflow --preset tsan       # ThreadSanitizer build + test
cmake --preset profile && cmake --build --preset profile   # release + -g for Instruments
./build/release/bench/bibbity_bench  # all benchmarks (--benchmark_filter=... to narrow)
scripts/leaks.sh                     # tests under `leaks --atExit` (release build, skips death tests: they hang under leaks)
scripts/check_all.sh                 # everything: debug, tsan, release with all golden prompts, leaks (golden may not skip)
./build/release/bibbity load models/Qwen3.5-0.8B [--willneed]   # load timing and page faults
./build/release/bibbity bench-decode models/Qwen3.5-0.8B 64 2048 32768   # decode tok/s vs context
./build/release/bibbity memory models/Qwen3.5-0.8B                  # KV cache vs DeltaNet state bytes
```

Generate text (tokenization stays in Python in v1):

```bash
uv run --project tools python tools/tokenize_prompt.py models/Qwen3.5-0.8B tools/prompts/short_chat.txt > /tmp/ids.txt
./build/release/bibbity generate models/Qwen3.5-0.8B /tmp/ids.txt 32 [--trace]   # --trace: per-op time, bytes, GB/s, allocs
./build/release/bibbity generate models/Qwen3.5-0.8B /tmp/ids.txt 32 --recommended --seed 1   # sampled (Qwen3.5 text settings)
./build/release/bibbity generate models/Qwen3.5-0.8B /tmp/ids.txt 32 --temp 0.7 --top-k 20 --top-p 0.8 --presence 1.5 --seed 7
uv run --project tools python tools/tokenize_prompt.py models/Qwen3.5-0.8B --decode <ids printed above>
```

- **Golden tests** (`tests/golden/`) need `models/` and `golden/`. Without them they skip, so a clean clone stays green; `BIBBITY_REQUIRE_GOLDEN=1` turns a skip into a failure. `Layers.*` checks each stage with golden inputs; `E2E.*` runs the real forward pass plus greedy decoding. By default: `Layers.ShortChat` everywhere, and `E2E.ShortChat` in optimized builds. `BIBBITY_GOLDEN_ALL=1` adds code, long_context and the 4K prompt's layers (~45 s in release). `BIBBITY_GOLDEN_4K=1` adds the 4K end-to-end run (~1 min). `BIBBITY_MODEL_DIR` overrides the model path.

- Tests: any `tests/**/*_test.cpp` is compiled into `bibbity_tests` and discovered by ctest. `BIBBITY_SOURCE_DIR` is defined for locating `golden/` and fixtures.
- Exception: `tests/allocation/` builds its own binary, `bibbity_alloc_tests`, linked with `src/counting/` (a replaced global `operator new` that counts allocations; in the main test binary it would take over from ASan's). It proves moves don't allocate and a decode step allocates nothing. The CLI links `src/counting/` too, for `--trace`.
- Benches: any `bench/**/*_bench.cpp` is compiled into `bibbity_bench`.
- GEMV: `ops::linear` sends one token to `ops::matvec_fast` (`src/ops/gemv.cpp`): NEON, 4 rows x 16 lanes of independent accumulators, rows split over the process-wide thread pool (`src/sched/thread_pool.h`). `BIBBITY_THREADS=n` sets the pool size (default: every core, 10; decode is bandwidth-bound and the E cores add bandwidth). Results are bit-identical for any thread count: each row is summed by one thread in a fixed order. `--benchmark_filter=Gemv` times naive, fast (at 1, 4 and 10 threads) and Accelerate on every decode weight shape, reading weights from DRAM, as % of the 69 GB/s (1 thread) and 129 GB/s (all cores) ceilings. Rate counters print as `pct_1t=14.8/s`, which means 14.8%. `--gtest_filter='OpsGemv*:ThreadPool*'` checks the kernel against the naive one (exactly on integer data, within fp32 tolerance on random data) and the pool.
- Weights: the projection matrices and the embedding are bf16 by default, read straight from the mmapped checkpoint (1.5 GB, loads in under a millisecond); the GEMV widens them in registers. `BIBBITY_WEIGHTS=f32` widens them to fp32 at load instead (3 GB, ~0.5 s), the old path. Both give bit-identical logits: bf16 → fp32 is exact and the kernels sum in the same order (`--gtest_filter='OpsBf16*:E2E.Bf16EqualsFp32'`). Prefill widens bf16 a ~4 MiB block of rows at a time for `cblas_sgemm`; the fp32 path calls sgemm in the same blocks, because Accelerate's summation order depends on N. `--benchmark_filter=Gemv/Bf16` times the bf16 GEMV.
- Prefill matmul: `ops::linear` sends more than one token to `ops::matmul_fast` (`src/ops/gemm.cpp`), which calls Accelerate's `cblas_sgemm` as a stand-in until our own GEMM is needed. It differs from the naive `matmul` by summation order only; `--gtest_filter='OpsGemm*'` checks it the same two ways as the GEMV. `bibbity generate` prints prefill tok/s separately from decode.
- Prefix cache (research R1, `docs/design/r1-prefix-cache.md`): `src/state/prefix_cache.h` is a radix tree over tokens holding attention KV per position and DeltaNet checkpoints (`src/state/checkpoint.h`, 20.2 MB each) at the positions a policy picks; `prefill_with_cache` (`src/model/prefix_prefill.h`) resumes a request at the best checkpoint. `--gtest_filter='PrefixCache*:E2E.PrefixCacheEqualsFromScratch'` checks the tree and that a cached request's logits equal computing it from scratch, bit for bit (CR-7). `bibbity prefix-bench models/Qwen3.5-0.8B <ids_file>` sweeps checkpoint policies over three workloads (shared system prompt, few-shot, multi-turn) cut from a long token file (>= 2,600 ids; e.g. `golden/long_4k/tokens.npy` written out one id per line). `bibbity prefix-evict models/Qwen3.5-0.8B <ids_file>` sweeps eviction rules (LRU, LFU, utility) and checkpoint budgets on those workloads plus a mixed stream, simulated without the model (needs >= 3,900 ids, runs in under a second); `E2E.PrefixCacheSimulationMatchesReal` checks the simulation against real runs. `bibbity lossy-ckpt models/Qwen3.5-0.8B <calib_ids> <eval_ids>` measures how far resuming from a bf16 or ragged (long-memory heads only) checkpoint drifts from an exact one (eval needs >= 3,232 ids; a few minutes).
- Sampling: greedy by default. `--recommended` is Qwen3.5's text setting with thinking off (temperature 1.0, top-k 20, top-p 1.0, presence penalty 2.0). The same seed gives the same tokens on any machine: the RNG (`src/sample/rng.h`) and its float conversion are ours, not `<random>`'s. `./build/release/bench/bibbity_bench --benchmark_filter='Sample|Sort|Nth|Argmax'` times it.
- Engine: every `src/**/*.cpp` except `main.cpp` goes into `bibbity_core`; the `bibbity` CLI builds once `src/main.cpp` exists.
- Vectorization remarks: `cmake --preset release -DBIBBITY_VEC_REPORT=ON`.
- Different target CPU: `-DBIBBITY_MCPU=...`.

### Toolchain updates

After the Command Line Tools update, delete `build/` (or configure with `--fresh`). Old build dirs keep the old clang's sanitizer runtime path, and ASan binaries then fail with `Library not loaded: libclang_rt.asan_osx_dynamic.dylib`. (Clang 17 on macOS 27.2 also had ASan hanging and TSan crashing; clang 21 fixed both.)

## Python tooling

```bash
uv sync --project tools
uv run --project tools hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
uv run --project tools python tools/inspect_weights.py models/Qwen3.5-0.8B --quiet
uv run --project tools python tools/tokenize_prompt.py models/Qwen3.5-0.8B tools/prompts/short_chat.txt --show
uv run --project tools python tools/golden_dump.py models/Qwen3.5-0.8B           # writes golden/
uv run --project tools python tools/golden_dump.py models/Qwen3.5-0.8B --verify  # byte-identical check
uv run --project tools python tools/make_op_fixtures.py                          # M1 op fixtures → tests/unit/op_fixtures.h
uv run --project tools python tools/reference.py models/Qwen3.5-0.8B --all --greedy 32   # M2 NumPy forward vs golden/
uv run --project tools python tools/precision_study.py models/Qwen3.5-0.8B       # M2 prove-it: bf16, per-op fp32, RoPE angles
```

- `tools/reference.py` is the whole text model in NumPy: weights read straight from safetensors (bf16 → fp32 by bit shift), DeltaNet in recurrent form. It compares every intermediate with `golden/`, and `--dtype float64` gives a near-exact answer for error studies.

- The reference always runs on CPU in fp32 (never MPS), single-threaded, eager attention, so dumps are reproducible.
- Golden prompts live in `tools/prompts/*.txt`: short chat, code, a ~650-token prompt, and `long_4k` (3932 tokens; only layers 0, 3, 12 and 23 are dumped for prompts over 2048 tokens). Chat template with `enable_thinking=False` (CR-5).
- Note: for multi-token inputs HF runs DeltaNet in its *chunked* form; the engine's M4 version is recurrent. Expect fp32-level differences, not bitwise equality.
- Logits are saved for the last position only by default; `--all-logits` saves every position (~1 MB per token, so ~630 MB for the long prompt).
- Current dumps: `golden/{short_chat,code,long_context,long_4k}` = 24 / 36 / 634 / 3932 tokens, about 675 MB total.
- `models/` and `golden/` are gitignored.

## Measuring

- Plugged in, Low Power Mode off, under `caffeinate -i`. Label results burst or sustained.
- `sudo powermetrics --samplers cpu_power,thermal` on long runs; `sudo purge` for cold-start numbers.
- Record every result in the results table (ER-4, ER-5).
