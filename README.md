<!-- markdownlint-disable MD033 -->

# mumax³ · Vulkan backend

[![Build and release](https://github.com/LadderOperator/Mumax-3-Vulkan/actions/workflows/build-release.yml/badge.svg?branch=vulkan)](https://github.com/LadderOperator/Mumax-3-Vulkan/actions/workflows/build-release.yml)

This fork adds a [Vulkan](https://www.vulkan.org/) compute backend to
[mumax³](https://mumax.github.io) v3.12: same scripts, same physics, same output, runs on
AMD, Intel, Apple Silicon (MoltenVK) and NVIDIA Vulkan GPUs without the CUDA toolkit.
The upstream CUDA backend is untouched and remains the default build; the Vulkan backend
is selected with the Go build tag `vulkan`.

- Test report and benchmark charts: [BENCHMARKS.md](BENCHMARKS.md)
- Build instructions for Linux, macOS and Windows: [BUILDING.md](BUILDING.md)

## Relationship to the original mumax³

| | |
|---|---|
| **Base version** | mumax³ `v3.12` (git tag `v3.12`) |
| **Original copyright** | Copyright (C) 2012–2014 Arne Vansteenkiste |
| **Original contributors** | Ahmad Syukri, Colin Jermain, Jonathan Leliaert, Mykola Dvornik (Dynamat LAB, Ghent University) |
| **Original license** | GNU GPL version 3 — see [LICENSE](LICENSE) |
| **Design paper** | A. Vansteenkiste *et al.*, *AIP Advances* **4**, 107133 (2014) · <http://scitation.aip.org/content/aip/journal/adva/4/10/10.1063/1.4899186> |
| **Upstream repository** | <https://github.com/mumax/3> |
| **Upstream site** | <https://mumax.github.io> |

## Download

- **Release page**: [v3.12-vulkan2 (EXPERIMENTAL)](https://github.com/LadderOperator/Mumax-3-Vulkan/releases/tag/v3.12-vulkan2)
- **Windows x64** (`mumax3.exe` + `vulkan-1.dll`): [mumax3.12_windows_vulkan.zip](https://github.com/LadderOperator/Mumax-3-Vulkan/releases/download/v3.12-vulkan2/mumax3.12_windows_vulkan.zip)
- **Linux x86_64**: [mumax3.12_linux_x86_64_vulkan.tar.gz](https://github.com/LadderOperator/Mumax-3-Vulkan/releases/download/v3.12-vulkan2/mumax3.12_linux_x86_64_vulkan.tar.gz)
- **macOS arm64** (bundled MoltenVK runtime): [mumax3.12_macos_arm64_vulkan.tar.gz](https://github.com/LadderOperator/Mumax-3-Vulkan/releases/download/v3.12-vulkan2/mumax3.12_macos_arm64_vulkan.tar.gz)

Built by GitHub Actions on `v3.12-vulkan*` tags. The Linux binary needs `libvulkan.so.1`
from the GPU driver and glibc 2.39+.

## Usage

```bash
./mumax3 -http "" script.mx3                 # run a script without the web GUI
./mumax3 script.mx3                          # run with the web GUI (http://127.0.0.1:35367)
./mumax3 -http "" -o out script.mx3          # custom output directory
./mumax3 -http "" -f script.mx3              # clean an existing output directory first
./mumax3 -vet script.mx3                     # check the input script only, do not run
./mumax3 -http "" -failfast a.mx3 b.mx3      # run several scripts as a queue
./mumax3 -i                                  # interactive session in the browser

MUMAX3_VK_DEVICE=1 ./mumax3 -http "" script.mx3                  # pick a Vulkan GPU
MUMAX3_VK_POLICY=staged ./mumax3 -http "" script.mx3             # force memory policy
MUMAX3_VK_TIMERS=1 MUMAX3_VK_MEMLOG=1 ./mumax3 -http "" script.mx3   # timing + memory log
```

A Vulkan build prints `Vulkan backend` in the startup banner.

### Command-line switches

```text
mumax3 [flags] [script.mx3 ...]
```

| Flag | Default | Meaning |
|---|---|---|
| `-http :35367` | `:35367` | Address for the web GUI. `-http ""` disables it. |
| `-o DIR` | `script.out` | Output directory override. |
| `-gpu N` | `0` | Select a single GPU by index. |
| `-cache DIR` | OS temp dir | Kernel cache directory; empty string disables caching. |
| `-f` | off | Force start: clean an existing output directory. |
| `-i` | off | Open the web GUI interactively (starts an interactive session when no script is given). |
| `-paranoid` | off | Run the demag convolution self-test when demag is set up. |
| `-sync` | off | Synchronize every GPU call (debug, very slow); also enables the timing log. |
| `-s` | off | Silent (kept for backwards compatibility). |
| `-v` | **on** | Print the version banner. `-v=false` suppresses it. |
| `-vet` | off | Check input files only, do not run them. |
| `-failfast` | off | With multiple scripts: stop the batch at the first failure. |
| `-test` | off | Internal GPU-init self-test (exit 0 if the device initialized). |

Multiple scripts run as a queue; a queue-overview page is served on `-http`.

### Environment variables

| Variable | Meaning |
|---|---|
| `MUMAX3_VK_POLICY=mapped\|staged` | Force the memory policy: `mapped` = unified/host-visible device memory (APU/iGPU, ReBAR); `staged` = device-local memory with a host-visible staging copy. Unset or `auto`: auto-detect. |
| `MUMAX3_VK_DEVICE=N\|name` | Select a Vulkan GPU by 0-based index or case-insensitive name substring (e.g. `1`, `Intel`). |
| `MUMAX3_VK_WA=auto\|off\|<name>[,<name>...]` | Workarounds (quirks) policy. `auto` (default): look up the device in the quirks table; `off`: disable all; explicit names: force-enable on any GPU. |
| `MUMAX3_VK_POOL_MB=N` | Soft budget in MiB on the sum of all allocations. Unset = unlimited. |
| `MUMAX3_VK_FREECACHE_MB=N` | Cap in MiB for the free-list buffer cache (default 1024). `0` disables caching. |
| `MUMAX3_VK_TIMERS=1` | Per-subsystem timing on exit (or use `-sync`). |
| `MUMAX3_VK_MEMLOG=1` | Memory accounting to stderr: pool usage, free-cache size, allocations ≥ 1 MiB, memory type/heap per buffer. |
| `MUMAX3_VK_SYNC_TRACE=N` | Go stack trace for the first `N` `Sync()` calls on stderr. |
| `CUDA_AVAILABLE_DEVICES` | Upstream device selection filter (used with `-gpu`). |

### Workarounds (quirks)

Some devices need a named workaround. Names live in `vulkan/vk_quirks.go` together with
the device table; applied workarounds are logged as `vk: applying workaround "<name>" (...)`.

| Name | Devices (`OS`, vendorID:deviceID) | Problem it works around |
|---|---|---|
| `fft-nswap` | Windows, `0x1002:0x699f` (Radeon RX 550 / 550 Series) | A 1×N compute dispatch only runs its first workgroup (Windows Vulkan 1.3.260), so demag init fails with `FFT kernel imaginary part: 0.0015015383`. Uses VkFFT's paired X/Y workgroup remap for axis-0 1×N plans. |

Triaging a device-specific failure: test with `MUMAX3_VK_WA=off`; add new entries to
`vulkan/vk_quirks.go`.

## Benchmark

![Vulkan devices grid scaling](bench/vulkan-scaling.svg)

Full results and test report: [BENCHMARKS.md](BENCHMARKS.md)

## Building

Prebuilt binaries are listed under [Download](#download). Full prerequisites, platform
notes and troubleshooting are in [BUILDING.md](BUILDING.md).

```bash
# Linux
cd vkfft-shim && bash build.sh && cd .. && go build -tags vulkan -o mumax3 ./cmd/mumax3/

# macOS
./build-macos.sh

# Windows (one-time vcpkg setup and build.local.props, see BUILDING.md)
msbuild build.proj
```

## Disclaimer and limitations

- **Testing on non-NVIDIA systems.** Community alternative path, not a CUDA-equivalent
  product, not NVIDIA-endorsed.
- **Not bit-identical to CUDA.** Shader division is aligned to CUDA's correctly-rounded
  arithmetic (`divCR` in `vulkan/shaders.go`), but VkFFT vs cuFFT rounding, FMA choices
  and the RNG stream (Philox vs cuRAND XORWOW) still differ. A few upstream verification
  scripts sit at the tolerance boundary for this reason — currently `rk4temperature`
  (RNG stream); see [BENCHMARKS.md](BENCHMARKS.md). Cross-check against CUDA or analytics
  where accuracy matters.
- **Academic use: judge the accuracy yourself.** You are responsible for deciding whether
  the numerical accuracy is adequate for your conclusions.
- **No warranty; hobby project.** Personal interest project, not a supported product; no
  commitment to maintain, answer issues or review merge requests. Provided "as is" under
  GNU GPL v3 (see [LICENSE](LICENSE)), without warranty of any kind. Use at your own risk.

## Credits and AI usage disclosure

Maintainer directed, reviewed and tested the work and takes responsibility for the code
and benchmark data. AI systems are not authors or copyright holders.

- **CUDA → Vulkan migration:** assisted by a locally deployed **Qwen4-35B-A3B** model.
- **Deep optimization** (command batching, descriptor caching, VkFFT batching, host-memory
  peak reduction, plan-A/B FFT): assisted by **DeepSeek-flash-v4.1-1214**.
- **Documentation and benchmark updates:** revised with AI assistance from the measured
  data in `bench/`.

## Third-party components and license

Distributed under the **GNU General Public License, version 3** (see [LICENSE](LICENSE)).

| Component | License | How it is used |
|---|---|---|
| mumax³ (original) | GPL v3 — (C) 2012–2014 Arne Vansteenkiste et al. | Base of this fork |
| Vulkan backend (this fork) | GPL v3 (inherited) | `vulkan/`, `cuda/vk_*.go`, `vulkan/shaders/`, `vkfft-shim/` shim |
| [VkFFT](https://github.com/DTolm/VkFFT) | MIT — (C) 2020–present Dmitrii Tolmachev | Vendored under `vkfft-shim/VkFFT/` |
| [Google shaderc](https://github.com/google/shaderc) | Apache License 2.0 | Build-time dependency (GLSL → SPIR-V); not redistributed here |
| Vulkan loader / `vulkan.h` | GPU driver / Vulkan SDK | Runtime + build dependency; not redistributed here |

Vulkan and the Vulkan logo are trademarks of The Khronos Group Inc. This product includes
software developed by the mumax³ project.

## Contributing

Research fork; issues and pull requests welcome. Keep upstream CUDA code paths untouched —
Vulkan-specific changes belong behind the `vulkan` build tag.
