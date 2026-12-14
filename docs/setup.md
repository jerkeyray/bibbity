# Setup

## Requirements

- Apple clang 21 (`xcode-select --install`), CMake ≥ 3.25, Ninja (`brew install cmake ninja`)
- [uv](https://docs.astral.sh/uv/) for the Python tools
- Full Xcode only for Instruments

GoogleTest and Google Benchmark are fetched by CMake, pinned by version and SHA256.

## Model and golden data

```bash
uv sync --project tools
uv run --project tools hf download Qwen/Qwen3.5-0.8B --local-dir models/Qwen3.5-0.8B
uv run --project tools python tools/golden_dump.py models/Qwen3.5-0.8B           # writes golden/
```

`models/` and `golden/` are gitignored. Without them the golden tests skip, so a clean clone still builds and tests green.

## Build and test

```bash
cmake --workflow --preset release    # -O3 -mcpu=apple-m5
cmake --workflow --preset debug      # ASan + UBSan
cmake --workflow --preset tsan       # ThreadSanitizer
scripts/leaks.sh                     # tests under macOS leaks
scripts/check_all.sh                 # all presets, every golden prompt, leaks
```

Golden tests compare the engine with Hugging Face fp32 dumps. `Layers.*` feeds each stage the reference input; `E2E.*` runs the real forward pass and greedy decoding. By default only the short prompt runs. `BIBBITY_GOLDEN_ALL=1` adds the other prompts (~45 s in release), `BIBBITY_GOLDEN_4K=1` the 4K end-to-end run (~1 min), and `BIBBITY_REQUIRE_GOLDEN=1` turns skips into failures.

## Generate

Tokenization is in Python:

```bash
uv run --project tools python tools/tokenize_prompt.py models/Qwen3.5-0.8B tools/prompts/short_chat.txt > /tmp/ids.txt
./build/release/bibbity generate models/Qwen3.5-0.8B /tmp/ids.txt 64
./build/release/bibbity generate models/Qwen3.5-0.8B /tmp/ids.txt 64 --recommended --seed 1
uv run --project tools python tools/tokenize_prompt.py models/Qwen3.5-0.8B --decode <ids>
```

Greedy by default. `--recommended` is Qwen3.5's text setting (temperature 1.0, top-k 20, presence penalty 2.0); `--temp`, `--top-k`, `--top-p`, `--presence` and `--seed` set them one by one. `--trace` prints time, bytes and GB/s per op for the decode steps.

## Chat

```bash
uv run --project tools python tools/chat.py models/Qwen3.5-0.8B
uv run --project tools python tools/chat.py models/Qwen3.5-0.8B --sample --system "Be brief."
uv run --project tools python tools/chat.py models/Qwen3.5-0.8B --drafter lookup  # drafts: lookup, mtp, or both (default)
```

Greedy by default, with speculative decoding; `--sample` uses Qwen's recommended sampling. `--ctx` caps the conversation length (default 8192 tokens), `--max-new` the reply length. In the chat: `/reset`, `/system <text>`, `/stats`, `/quit`. After each reply a line shows the speed and how many conversation tokens were reused from earlier turns vs computed.

The script renders the conversation with the chat template and streams text; the engine runs as `bibbity chat-worker`, which keeps the model and the conversation in memory and talks a line protocol on stdin/stdout (documented in `src/main.cpp`).

## Measure

```bash
./build/release/bench/bibbity_bench --benchmark_filter=Gemv          # GEMV per weight shape vs Accelerate
./build/release/bibbity bench-decode models/Qwen3.5-0.8B 64 2048 8192   # decode tok/s vs context
./build/release/bibbity profile-decode models/Qwen3.5-0.8B --steps 256    # where a decode step goes: ops, pool, stragglers
./build/release/bibbity profile-decode models/Qwen3.5-0.8B --seconds 60   # sustained tok/s, 5 s windows
scripts/decode_sweep.sh 3 10 "BIBBITY_THREADS=7" "" "BIBBITY_THREADS=9"     # pool settings, interleaved runs
./build/release/bibbity memory models/Qwen3.5-0.8B                      # KV cache vs DeltaNet state bytes
./build/release/bibbity load models/Qwen3.5-0.8B --willneed             # load time, page faults
```

**For throughput**, plug in, check `sysctl -n vm.loadavg` and run one benchmark at a time under `caffeinate -i`. Use `profile-decode --ctx 64 --seconds 30` with the model directory before the flags. Discard the first five-second window and take the median of the remaining windows. Repeat three times and report the median run. The final window can be partial. `bench-decode` samples eight steps and is useful for quick checks.

**For a breakdown**, omit `--seconds`. The profiler warms up, then starts clean and instrumented passes from the same token and fresh state. It compares median step times and uses instrumented means for additive totals. Both `--ctx` and `--steps` accept positive integers capped at 65,536. Sustained runs ignore `--steps` and rewind the KV length every 256 steps. These are synthetic contexts with zero-filled history.

**For a sweep**, pass an odd number of repetitions so the median row represents one real run. Each quoted argument supplies environment overrides. An empty string inherits the environment, so unset existing overrides first. `SWEEP_ARGS="--ctx 2048 --steps 128"` changes the workload. Sustained output lacks the required counters.

See [decode accounting](notes/decode-accounting.md) for how to read the counters. Microbenchmark rates such as `pct_all=72/s` mean 72% of the measured ceiling.

## Prefix-cache experiments

They take a file of token ids (one per line), e.g. `golden/long_4k/tokens.npy` written out as text.

```bash
./build/release/bibbity prefix-bench models/Qwen3.5-0.8B ids.txt          # checkpoint policies, real runs
./build/release/bibbity prefix-evict models/Qwen3.5-0.8B ids.txt          # eviction rules x budgets, simulated
./build/release/bibbity lossy-ckpt models/Qwen3.5-0.8B calib.txt ids.txt  # drift from bf16 / ragged checkpoints
```

## Speculative decoding

```bash
./build/release/bibbity spec-bench models/Qwen3.5-0.8B /tmp/ids.txt 128 3 # greedy vs lookup / MTP drafts, 3 paired runs
```

To reproduce the [three-prompt comparison](notes/speculative-decoding.md), tokenize `tools/prompts/spec/edit.txt`, `tools/prompts/code.txt` and `tools/prompts/spec/chat.txt` with the [generate command](#generate). They contain 143, 36 and 30 tokens after templating. For prefill use `tools/prompts/long_context.txt` and `tools/prompts/long_4k.txt` (634 and 3,932 tokens) with `generate` and one output token.

For each workload, run the following pair three times, reversing the order in the second repetition. Leave four seconds between processes. Use `spec-bench ... 128 1` for individual repetitions so the pool settings stay interleaved. Check the final column of every row for output agreement.

```bash
unset BIBBITY_THREADS BIBBITY_SPIN_US BIBBITY_TASKS_PER_THREAD BIBBITY_WEIGHTS
unset BIBBITY_GEMV_SCHEDULE BIBBITY_CPU_CLASSES
bin=./build/release/bibbity
model=models/Qwen3.5-0.8B
BIBBITY_THREADS=10 BIBBITY_SPIN_US=2000 caffeinate -i "$bin" spec-bench "$model" /tmp/ids.txt 128 1
sleep 4
caffeinate -i "$bin" spec-bench "$model" /tmp/ids.txt 128 1
```

## Environment

| Variable | Effect |
| --- | --- |
| `BIBBITY_THREADS` | total threads including the caller, default `max(1, hw.ncpu − 2)`, override capped at 256 |
| `BIBBITY_SPIN_US` | idle spin in microseconds, default 50, maximum 1,000,000. Workers check the deadline every 1,024 polls |
| `BIBBITY_GEMV_SCHEDULE` | `guided` (default) shrinks final claims, `baseline` keeps the original size, `weighted` also shrinks E-core claims |
| `BIBBITY_CPU_CLASSES` | logical CPU map for `weighted`, from `python3 scripts/cpu_classes.py`. Missing or invalid maps use guided scheduling |
| `BIBBITY_TASKS_PER_THREAD` | initial target tasks per thread for single-token GEMV, default 4, maximum 128. Intended for profiling |
| `BIBBITY_WEIGHTS=w4a8-fit` | experimental INT4 weights with fitted scales and dynamic INT8 inputs. See [quality and speed](notes/int4.md). BF16 remains the default |
| `BIBBITY_WEIGHTS=w4a8` | same layout with faster peak scaling and higher measured error |
| `BIBBITY_WEIGHTS=f32` | widen weights to fp32 at load instead of reading bf16 from the mmap |
| `BIBBITY_MODEL_DIR` | model path for the tests |

## Python tools

- `tools/reference.py`: the whole text model in NumPy, checked against the golden dumps
- `tools/golden_dump.py`: Hugging Face fp32 forward pass on CPU, saving every intermediate
- `tools/tokenize_prompt.py`: text to token ids with the chat template, and `--decode` back
- `tools/chat.py`, `tools/chat_render.py`: the terminal chat front end and its streamed markdown
- `tools/mtp_study.py`: how well the MTP block drafts, teacher-forced in NumPy
- `tools/make_op_fixtures.py`: regenerates `tests/unit/op_fixtures.h`
- `tools/precision_study.py`, `tools/inspect_weights.py`: precision and weight inspection
- `tools/plots.py`: redraws the charts in `docs/images/` (light and dark) from the measured numbers it lists

## Toolchain updates

After updating the Command Line Tools, delete `build/`. Old build directories keep the old sanitizer runtime path, and ASan binaries then fail to load `libclang_rt.asan_osx_dynamic.dylib`.
