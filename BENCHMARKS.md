<!-- markdownlint-disable MD033 -->

# Benchmarks and test report

Main page: [README.md](README.md) · Build instructions: [BUILDING.md](BUILDING.md)

## Test report

*Method: `test/run.bash` (`-paranoid=false -cache /tmp -http "" -f`); 177 `.mx3` self-verification scripts + 5 `.go` tests, built with `-tags vulkan`. \* RNG stream (Vulkan Philox vs cuRAND).*

| Device | Type | OS | `.mx3` | `.go` | Non-passing | Expected / tolerance |
|---|---|---|---:|---:|---|---|
| NVIDIA GeForce RTX 2060 | discrete GPU, staged | Windows x86_64 | 174/177 | 5/5 | <ul><li>`dmibulksymm1D.mx3` (alongZ = 0.9850894)</li><li>`repeat.mx3` (m[0] = 0.51495)</li><li>`rk4temperature.mx3`* (m[2] = 0.83768)</li></ul> | <ul><li>alongZ = 0.9850900 ± 1e-7</li><li>m[0] = 0.525 ± 1e-2</li><li>m[2] = 0.8366 ± 1e-3</li></ul> |
| AMD Radeon 8060S | integrated GPU / APU, RADV, mapped | Linux x86_64 (Debian 13) | 175/177 | 5/5 | <ul><li>`demag2D_big.mx3` (kxy = 1.43e-9)</li><li>`rk4temperature.mx3`* (m[2] = 0.83768)</li></ul> | <ul><li>kxy = 0 ± 1e-9</li><li>m[2] = 0.8366 ± 1e-3</li></ul> |
| Intel UHD Graphics 770 | integrated GPU / APU, mapped | Windows x86_64 | 176/177 | 5/5 | <ul><li>`rk4temperature.mx3`* (m[2] = 0.83768)</li></ul> | <ul><li>m[2] = 0.8366 ± 1e-3</li></ul> |

Additional targeted check on Windows Intel UHD Graphics 730 (mapped): `dmibulksymm1D.mx3`,
`repeat.mx3`, and `demag2D_big.mx3` pass; `rk4temperature.mx3` still fails on the RNG
stream (m[2] = 0.83768 vs 0.8366 ± 1e-3).

## Leaderboard (2048×2048)

`bench/bench.mx3`, Heun, 2048×2048. Sorted fastest-first (rank #1 = highest throughput);
values in `bench/gpus.txt`.

| Rank | Device | Throughput (cells·evals/s) |
|---:|---|---:|
| 30 | RTX 2060 | 2.847e8 |
| 31 | GTX 1080 Ti | 2.752e8 |
| 32 | GTX TITAN X (Pascal) | 2.748e8 |
| **33** | **RTX 2060 (Vulkan)** | **2.520e8** |
| 34 | GTX 1660 Ti | 2.474e8 |
| 41 | GTX 1080 | 1.897e8 |
| **42** | **Radeon 8060S (Vulkan APU)** | **1.866e8** |
| 43 | GTX 1070 | 1.703e8 |
| 45 | Quadro M5000 | 1.421e8 |
| 46 | GTX 980 | 1.322e8 |
| 49 | GTX 970 | 1.206e8 |
| **50** | **Apple M4 (Vulkan APU, MoltenVK)** | **1.006e8** |
| 51 | GTX 1650 (mobile) | 9.754e7 |
| **52** | **Intel Arc 140T (Vulkan APU)** | **9.593e7** |
| 53 | RTX 2050 (mobile) | 8.490e7 |
| **57** | **Intel UHD Graphics 770 (Vulkan APU)** | **3.574e7** |
| 58 | MX150 | 3.497e7 |
| 59 | MX250 | 3.487e7 |
| **60** | **Intel UHD Graphics 730 (Vulkan APU)** | **3.143e7** |
| 61 | 940MX | 2.658e7 |

Vulkan positions: RTX 2060 33/61, Radeon 8060S 42/61, Apple M4 50/61,
Intel Arc 140T 52/61, UHD 770 57/61, UHD 730 60/61. Mixed vendors/backends;
a rough reference, not a CUDA parity test.

## Scaling (32²–8192²)

Full 32²–8192² sweeps for the Vulkan devices live in `bench/gpus/`. The chart is
generated from those files by `python3 bench/plot_vulkan_scaling.py`:

![Vulkan devices grid scaling](bench/vulkan-scaling.svg)

Same-host CUDA against Vulkan on the RTX 2060 and Radeon 8060S:

![CUDA vs Vulkan scaling: RTX 2060 and Radeon 8060S](bench/cuda-vs-vulkan-scaling.svg)

Numbers worth remembering:

- RTX 2060 Vulkan staged reaches **88.5%** of the CUDA reference (2.847e8) and **89.4%**
  of the same-host CUDA sweep (2.819e8) at 2048². At 8192² it is **70.3%** (1.800e8 vs
  2.561e8). At 32² it is slightly ahead of CUDA (**107%**, 4.427e6 vs 4.128e6).
- Radeon 8060S: `MUMAX3_VK_POLICY=staged` beats the auto-selected mapped path by ~3–5% on
  this unified-memory APU (1.952e8 vs 1.866e8 at 2048²; peak 2.017e8 vs 1.944e8 at
  4096²; 1.603e8 vs 1.552e8 at 8192²).
- Intel UHD 730: 3.143e7 at 2048², 2.236e7 at 8192², peak 5.220e7 at 512². Before the
  plan-A/B work it was 2.070e7 / 1.703e7.
- Intel UHD 770: 3.574e7 at 2048², 2.585e7 at 8192², peak 6.232e7 at 512² — 47% above
  its pre-optimisation sweep.
- Intel Arc 140T: 9.593e7 at 2048², 2.614e7 at 8192², peak 1.405e8 at 512². The
  plan-A/B optimisations lift it from 5.774e7 / 1.190e7, and the 8192² tier now
  completes without system-memory paging (pagefile peak 0 MB vs 2.65 GB before).
- Radeon 8060S: 1.866e8 mapped / 1.952e8 staged at 2048², 1.944e8 / 2.017e8 at 4096²,
  1.552e8 / 1.603e8 at 8192².
- Apple M4 (MoltenVK): 1.006e8 at 2048², 1.007e8 at 512², 8.415e7 at 4096², 6.628e7 at
  8192². On this 16 GB unified-memory machine the full 32²–8192² sweep completes:
  memory grows linearly with cell count — Vulkan pool 0.41 GiB at 2048², 1.64 GiB at
  4096², 6.56 GiB at 8192²; mapped-policy process RSS peaks at 1.74 GB (4096²) and
  6.89 GiB (8192²), with ~2 GB swap in use during the ~4 minute 8192² run.

Same-host CUDA sweep data: `bench/rtx2060-cuda-same-host.txt`.
