# Machine profile

The ceilings every speed in bibbity is reported against. Static fields come from `scripts/machine_profile.sh`; measured fields from the benchmarks in `bench/micro/`.

| Field | Command | Value |
| --- | --- | --- |
| Chip | `sysctl -n machdep.cpu.brand_string` | Apple M5 |
| RAM | `sysctl hw.memsize` | 16 GiB |
| P-cores / E-cores | `sysctl hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu` | 4 / 6 |
| Cache line | `sysctl hw.cachelinesize` | 128 bytes |
| P-core L1d / L2 | `sysctl hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize` | 128 KiB / 16384 KiB |
| E-core L1d / L2 | `sysctl hw.perflevel1.l1dcachesize hw.perflevel1.l2cachesize` | 64 KiB / 6144 KiB |
| Page size | `pagesize` | 16 KiB |
| BF16 | `sysctl hw.optional.arm.FEAT_BF16` | yes |
| Int8 dot product | `sysctl hw.optional.arm.FEAT_DotProd` | yes |
| Int8 matrix multiply | `sysctl hw.optional.arm.FEAT_I8MM` | yes |
| FP16 arithmetic | `sysctl hw.optional.arm.FEAT_FP16` | yes |
| SME / SME2 | `sysctl hw.optional.arm.FEAT_SME hw.optional.arm.FEAT_SME2` | yes / yes |
| OS | `sw_vers` | macOS 27.2.1 (26B131) |
| Compiler | `clang++ --version` | Apple clang version 21.0.0 (clang-2100.4.1.1) |

## Measured

| Field | Source | Value |
| --- | --- | --- |
| Spec memory bandwidth | Apple | 153 GB/s |
| Measured bandwidth: 1 thread / P-cores / all cores | bandwidth_bench | 64 / 76 / 121 GiB/s (69 / 82 / 129 GB/s) |
| Measured NEON fp32 peak: 1 thread / P-cores / all cores | fma_bench, 16 chains | 139 / 503 / 905 GFLOP/s |
| Ridge point (peak FLOP/s ÷ bandwidth): 1 thread / P-cores / all cores | computed | 2.0 / 6.1 / 7.0 flop/byte |
| Triad (STREAM count, 3 arrays): 1 thread / P-cores / all cores | bandwidth_bench, triad | 106 / 108 / 126 GiB/s |
| Read bandwidth vs buffer size, 1 thread | bandwidth_bench, size sweep | ≤128 KiB: ~190 GiB/s (L1) · 256 KiB–1 MiB: ~129 · 2–16 MiB: 116 → 104 (L2) · 32 MiB: 88 · ≥64 MiB: ~71 (RAM) |
| Cliffs | bandwidth_bench, size sweep | L1 at 128 → 256 KiB (matches sysctl 128 KiB); L2 at 16 → 32 MiB (matches 16 MiB); no separate SLC cliff |

## Notes

- P-core L2 is 16 MiB shared across the P-cluster; E-core L2 is 6 MiB.
