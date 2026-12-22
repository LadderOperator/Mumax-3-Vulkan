<!-- markdownlint-disable MD033 -->

# mumax³ · Vulkan backend

**GPU-accelerated micromagnetic simulation — now with a cross-vendor Vulkan compute backend.**

This repository is a fork of [mumax³](https://mumax.github.io) **v3.12** that adds a
[Vulkan](https://www.vulkan.org/) GPU backend alongside the original NVIDIA CUDA backend.
The Vulkan backend lets mumax³ run on **any Vulkan 1.1+ device** — AMD, Intel and other
vendors' integrated (APU/iGPU) and discrete GPUs — without requiring the NVIDIA CUDA
toolkit.

## Relationship to the original mumax³

| | |
|---|---|
| **Base version** | mumax³ `v3.12` (git tag `v3.12`) |
| **Original copyright** | Copyright (C) 2012–2014 Arne Vansteenkiste |
| **Original contributors** | Ahmad Syukri, Colin Jermain, Jonathan Leliaert, Mykola Dvornik (Dynamat LAB, Ghent University) |
| **Original license** | GNU GPL version 3 — see [LICENSE](LICENSE) |
| **Design paper** | A. Vansteenkiste *et al.*, *AIP Advances* **4**, 107133 (2014) · <http://scitation.aip.org/content/aip/journal/adva/4/10/10.1063/1.4899186> |
| **Upstream repository** | <https://github.com/mumax/3> |
| **Upstream site** | <https://mumax.github.io> (pre-built binaries, documentation, examples) |

The **original CUDA backend is left unchanged** and remains the default build. The Vulkan
backend is an *addition*, selected at compile time with the Go build tag `vulkan`. Nothing
about the upstream simulation semantics, script language, or CUDA code paths is altered.

## Why a Vulkan backend?

- **Cross-vendor**: runs on AMD, Intel and other GPUs — not only NVIDIA hardware.
- **No CUDA toolkit**: only a Vulkan loader (shipped with any modern GPU driver) is needed
  at runtime; shaders are compiled from GLSL to SPIR-V at start-up via `shaderc`.
- **Same mumax³**: identical script language, physics, and output — only the GPU compute
  layer is swapped.

## Architecture of the Vulkan port

| Path | Role |
|---|---|
| `vulkan/` | Self-contained Vulkan device/queue/memory/shader layer (Go + cgo): device init, command-buffer ring dispatch, memory pool & arenas, RNG, GLSL→SPIR-V compilation. |
| `cuda/vk_*.go` | Vulkan implementation of the `cuda` package's API (memory, buffers, FFT, demag convolution, reduce, kernels glue), built with `-tags vulkan`. |
| `cuda/*_wrapper.go`, `cuda/cu/`, `cuda/cufft/`, `cuda/curand/` | Original CUDA code, gated with `//go:build !vulkan` so it is excluded from the Vulkan build. |
| `vulkan/shaders/*.comp` | GLSL compute shaders (pad/unpad, zero-fill, etc.), embedded via `go:embed`. |
| `vkfft-shim/` | A thin C++ shim around the header-only [VkFFT](https://github.com/DTolm/VkFFT) library, so Go/cgo can use it. VkFFT itself is vendored under `vkfft-shim/VkFFT/`. |

The FFT path is fully GPU-resident, dispatch uses a lock-free command-buffer ring, and the
memory pool auto-detects **unified** (APU/iGPU, host-visible device memory) versus
**non-unified** (discrete GPU) memory architectures and picks a mapped or staged policy
accordingly.

## Download

- **Release page**: [v3.12-vulkan (EXPERIMENTAL)](https://git.nju.edu.cn/ldm/mumax-3-vulkan/-/releases/v3.12-vulkan)
- **Windows binary** (`mumax3.exe` + `vulkan-1.dll`): [mumax3.12_windows_vulkan.zip](https://git.nju.edu.cn/uploads/d368791fc6eb96b5908adeec50efec6b/mumax3.12_windows_vulkan.zip)

Linux builds are currently built from source (see [Building](#building)).

## Status

- Passes the mumax³ self-verifying script suite: **173 / 177** `.mx3` scripts PASS,
  plus **5 / 5** `.go` tests (`antenna`, `custom_anisotropy`, `shifted`,
  `standardproblem4`, `thermometer`). The remaining 4 are documented as *inherent*
  cross-backend cases at the float32/RNG tolerance boundary when compared against
  CUDA-derived reference values (`cubic_full`, `dmibulksymm1D`, `repeat`,
  `rk4temperature`) — not correctness defects.
- Validated on Windows with an NVIDIA RTX 2060 (discrete GPU, staged memory path) and an
  Intel UHD Graphics 730 (integrated GPU, unified/mapped path), and on Linux with an AMD
  Ryzen AI Max+ / Radeon 8060S APU (integrated GPU, unified memory, RADV).
**Benchmark position** (`bench/bench.mx3`, Heun, 2048×2048):

| Rank | Device | Throughput (cells·evals/s) |
|---:|---|---:|
| 30 | RTX 2060 | 2.847e8 |
| 31 | GTX 1080 Ti | 2.752e8 |
| 32 | GTX TITAN X (Pascal) | 2.748e8 |
| **33** | **RTX 2060 (Vulkan)** | **2.520e8** |
| 34 | GTX 1660 Ti | 2.474e8 |
| 44 | Quadro M5000 | 1.421e8 |
| **45** | **Radeon 8060S (Vulkan APU)** | **1.384e8** |
| 46 | GTX 980 | 1.322e8 |
| **54** | **Intel Arc 140T (Vulkan APU)** | **5.774e7** |
| 55 | GTX 860M | 5.528e7 |
| **56** | **Intel UHD Graphics 770 (Vulkan APU)** | **3.574e7** |
| 57 | MX150 | 3.497e7 |
| 58 | MX250 | 3.487e7 |
| **59** | **Intel UHD Graphics 730 (Vulkan APU)** | **3.143e7** |
| 60 | 940MX | 2.658e7 |

Sorted fastest-first (rank #1 = highest throughput). The Vulkan entries place at
about **33rd / 60** (RTX 2060, discrete GPU with `MUMAX3_VK_POLICY=staged`, GTX 1660 Ti /
GTX 1080 Ti level, right behind the CUDA RTX 2060), **45th / 60** (Radeon 8060S,
GTX 980 / Quadro M5000 level), **54th / 60** (Intel Arc 140T, GTX 860M / GTX 1050 mobile
level), **56th / 60** (Intel UHD Graphics 770, integrated GPU, mapped unified memory,
MX150 / MX250 level) and **59th / 60** (Intel UHD Graphics 730, integrated GPU, mapped
unified memory) in `bench/gpus.txt`. The RTX 2060 Vulkan run also completes the
8192×8192 tier (1.800e8 cells·evals/s, ~11.6 GiB peak VRAM). This is a cross-vendor,
cross-backend reference, not a strict CUDA comparison.

**Vulkan scaling and CUDA comparison** (`bench/bench.mx3`):

Vulkan throughput across grid sizes for all Vulkan devices with full sweeps in
`bench/gpus/` (RTX 2060 staged, Radeon 8060S APU mapped, Intel UHD Graphics 730 APU mapped,
Intel Arc 140T APU, Intel UHD Graphics 770 APU mapped):

![Vulkan devices grid scaling](bench/vulkan-scaling.svg)

At 2048×2048, the RTX 2060 Vulkan staged entry (2.520e8) reaches **88.5%** of the CUDA
RTX 2060 reference in `bench/gpus.txt` (2.847e8) and **89.4%** of the same-host CUDA run
(2.819e8, used to isolate backend differences from SKU/clock/run-condition variation).
The same chart also shows the Radeon 8060S Vulkan mapped and staged sweeps on this APU:

![CUDA vs Vulkan scaling: RTX 2060 and Radeon 8060S](bench/cuda-vs-vulkan-scaling.svg)

On the Radeon 8060S, `MUMAX3_VK_POLICY=staged` is consistently ~6–8% faster than the
auto-selected mapped path on this unified-memory APU (**1.477e8** vs. **1.384e8** at
2048×2048, peaking at **1.500e8** at 4096×4096, and **1.251e8** vs. **1.127e8** at
8192×8192).

With the plan-A/B optimizations (dynamic max-reduce grids and in-place padded demag FFT),
Vulkan now slightly exceeds CUDA at 32×32 (**107%**: 4.427e6 vs 4.128e6) and reaches
**89%** at 2048×2048; at 8192×8192 Vulkan (1.800e8) is **70.3%** of same-host CUDA
(2.561e8). The plan-A/B sweep also lifts the Intel UHD Graphics 730 integrated GPU to
**3.143e7** at 2048×2048 and **2.236e7** at 8192×8192 (peaking at **5.220e7** at 512×512),
up from 2.070e7 / 1.703e7 before the optimization. The Intel UHD Graphics 770 reaches
**3.574e7** at 2048×2048 and **2.585e7** at 8192×8192 (peaking at **6.232e7** at 512×512),
i.e. 47% above its pre-optimisation sweep and now ahead of the MX150/MX250 class. The
Intel Arc 140T reaches
5.774e7 at 2048×2048 and 1.190e7 at 8192×8192 (limited by system-memory paging on
the shared-memory APU). The Radeon 8060S reaches **1.384e8** mapped / **1.477e8** staged
at 2048×2048, **1.421e8** / **1.500e8** at 4096×4096 and **1.127e8** / **1.251e8** at
8192×8192 (full sweeps in `bench/gpus/Radeon 8060S (Vulkan APU).txt` and
`bench/gpus/Radeon 8060S (Vulkan APU, staged).txt`). Same-host CUDA sweep data is in
`bench/rtx2060-cuda-same-host.txt`.

## Disclaimer and limitations

- **For testing on non-NVIDIA systems only.** This backend exists so that mumax³ can be run
  and *tested on machines without NVIDIA hardware* (AMD, Intel and other Vulkan GPUs). It is
  a community alternative compute path — not a CUDA-equivalent, nor an NVIDIA-endorsed,
  product.
- **Current precision limits.** Results are *not* bit-identical to the CUDA backend.
  Floating-point operation ordering differs, and the random-number generator produces a
  different stream than cuRAND, so stochastic/thermal runs and tightly-toleranced quantities
  can deviate slightly from CUDA-derived reference values (a few upstream verification
  scripts sit at the float32 / tolerance boundary for this reason — see
  [Status](#status)).
- **Academic use — assess the risk yourself.** If you use this fork for academic or research
  purposes (e.g. in a paper or thesis), it is *your* responsibility to judge whether its
  numerical accuracy is adequate for your conclusions. Where it matters, cross-check against
  the CUDA backend or analytical / known benchmarks before drawing or publishing conclusions.
- **No warranty — use at your own risk.** This software is provided "as is" under the GNU
  GPL v3 (see [LICENSE](LICENSE)), without warranty of any kind, including merchantability
  or fitness for a particular purpose. Always verify outputs yourself.
  **Use at your own risk.**
- **Credits / porting disclosure.**
  - CUDA→Vulkan migration: carried out with the assistance of a locally deployed
    **Qwen4-35B-A3B** language model.
  - Deep performance optimization (command submission batching, descriptor caching,
    VkFFT batching, host-memory peak reduction): **DeepSeek-flash-v4.1-1210**.

## Building

### Prerequisites

- **Go** 1.22.4 or newer (`go.mod`). On Windows the MSVC cgo path needs **Go ≥ 1.26**, and **Go 1.27+** is recommended (it avoids the `-mthreads` issue with clang).
- **A C/C++ toolchain for cgo** — on Linux `gcc`/`g++`; on Windows MSVC (Visual Studio 2022 Build Tools) with the **LLVM (clang) component**, see [Building on Windows](#building-on-windows-msvc--vcpkg--msbuild).
- **Vulkan loader + headers** — `libvulkan.so` (Linux) / `vulkan-1.dll` + import library (Windows), plus `vulkan/vulkan.h`. These ship with any recent GPU driver, the [Vulkan SDK](https://vulkan.lunarg.com/), or the vcpkg `vulkan` port on Windows.
- **shaderc** — for GLSL → SPIR-V compilation (`shaderc_combined`). Pre-built binaries are available from the [shaderc releases](https://github.com/google/shaderc/releases), build it from source, or install it through vcpkg on Windows.
- **C++17 compiler** — to build the VkFFT shim (same toolchain as cgo).

### Build tags and switches

| Switch | Effect |
|---|---|
| *(none)* | Original CUDA backend (default, unchanged upstream). |
| `-tags vulkan` | Build the Vulkan backend instead of CUDA. |
| `-ldflags "-X main.commitHash=<hash>"` | Stamps the git commit into the start-up banner's `commit hash:` line (done automatically by `build.proj`). |
| `-ldflags "-X main.vkfftShimID=<hash>"` | Content hash of the VkFFT shim library. Go's build cache does not track libraries passed via `-l`, so this forces a relink when only the shim changed (`build.proj` computes it with `git hash-object`). |

The Vulkan backend's per-OS linker flags live in `vulkan/cgo_unix.go` and `vulkan/cgo_windows.go`, so the same `-tags vulkan` build works on both platforms once the libraries in the search path match the platform.

### 1. Build the VkFFT shim

The shim is a small static library compiled from the vendored VkFFT headers:

```bash
cd vkfft-shim
# Point the build at your Vulkan and shaderc installations:
export VULKAN_INC=/path/to/vulkan/include     # directory containing vulkan/vulkan.h
export VULKAN_LIB=/path/to/vulkan/lib         # directory containing the Vulkan loader
export SHADERC_DIR=/path/to/shaderc           # shaderc install/build root
bash build.sh                                 # -> build/libvkfftshim.a
```

### 2. Build mumax³ with the Vulkan backend

```bash
go build -tags vulkan -o mumax3 ./cmd/mumax3/
```

> **Note on include/library paths.** The cgo linkage lives in `vulkan/cgo_unix.go`
> (portable library names: `-lvulkan -lshaderc_combined -lvkfftshim`) and
> `vulkan/cgo_windows.go` (the MSVC/vcpkg library set). Only `vkfft-shim/build` is
> referenced by a repo-relative path. On a Linux system where the loader or shaderc
> live in a non-standard prefix, point the build at them through environment
> variables instead of editing source: `CGO_CFLAGS=-I<prefix>/include`,
> `CGO_LDFLAGS=-L<prefix>/lib` (cgo combines these with the in-source directives),
> and the same paths via `VULKAN_INC` / `VULKAN_LIB` / `SHADERC_DIR` for
> `vkfft-shim/build.sh`. Note that `build.sh` itself ships with placeholder defaults
> pointing at a developer's local install tree — always set those variables explicitly.

### Building on Windows (MSVC + vcpkg + MSBuild)

On Windows the Vulkan backend is built end-to-end with MSBuild, using vcpkg in
manifest mode for the Vulkan/shaderc dependencies and the MSVC LLVM clang +
lld-link toolchain for cgo. `build.proj` at the repo root drives all steps.

**One-time machine setup** (vcpkg side):

```bat
set VCPKG_ROOT=C:\vcpkg
cd /d %VCPKG_ROOT% && bootstrap-vcpkg.bat && vcpkg integrate install
setx VCPKG_ROOT "%VCPKG_ROOT%"
setx PATH "%PATH%;%VCPKG_ROOT%"
```

**Prerequisites on the machine:**

- **Visual Studio 2022 Build Tools** (or VS 2022) with the **LLVM toolchain for
  C++ development** component — this provides `clang` and `lld-link`; `vcvars64.bat`
  puts `clang`/`lld-link`/`cl` on `PATH` and sets `INCLUDE`/`LIB`.
- **Go** (1.27+ recommended, see above), full path or on `PATH`.
- The repo declares its own dependencies in `vcpkg.json` (ports: `vulkan`, `shaderc`)
  and `vcpkg-configuration.json` (registry baseline); MSBuild installs them into
  `vcpkg_installed\x64-windows\` as a pre-build step of the VkFFT shim project.
  Nothing needs to be installed globally beyond vcpkg itself.

**Create `build.local.props`** in the repo root (git-ignored, machine-specific):

```xml
<Project xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
  <PropertyGroup>
    <VcpkgRoot>C:\vcpkg</VcpkgRoot>
    <VSInstallDir>C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools</VSInstallDir>
    <GoExe>C:\Program Files\Go\bin\go.exe</GoExe>
  </PropertyGroup>
</Project>
```

`VcpkgRoot` falls back to the `VCPKG_ROOT` environment variable when left empty;
`VSInstallDir` must point to the VS install that has `VC\Auxiliary\Build\vcvars64.bat`
and the LLVM component.

**Build:**

```bat
msbuild build.proj          :: Release|x64 -> mumax3.exe + vulkan-1.dll
msbuild build.proj -t:Clean :: remove mumax3.exe, vulkan-1.dll and vkfft-shim\build
```

> **Space-free build path required.** `cmd/go` splits `CGO_CFLAGS` / `CGO_LDFLAGS` on
> whitespace, so a checkout path containing spaces (e.g. `D:\Tongzhou Ji\...`) breaks
> the cgo invocation. Build through a junction instead (no admin needed):
> ```bat
> mklink /J C:\mumax-build "D:\path with spaces\mumax-3-vulkan"
> msbuild C:\mumax-build\build.proj
> ```
> `build.proj` validates this and fails with the exact command to run.

The four steps `build.proj` performs:

1. **Validate** paths and the vcpkg manifest (`build.local.props`, `vcpkg.json`,
   `vcvars64.bat`, space-free path).
2. **Build the VkFFT shim** with `cl.exe` through `vkfft-shim\build.vcxproj`
   (`VcpkgEnableManifest=true`, manifest auto-restore into `vcpkg_installed\`)
   → `vkfft-shim\build\vkfftshim.lib`.
3. **Build `mumax3.exe`** with `go build -tags vulkan`, driven by VS LLVM clang
   (`x86_64-pc-windows-msvc`) + `lld-link`. `CC=clang`, and `CGO_CFLAGS`/
   `CGO_LDFLAGS` point at the vcpkg tree; `-fuse-ld=lld` is passed through
   `-ldflags=-extldflags=...` (Go's linker otherwise injects a GNU-ld-only script
   that `lld-link` rejects). The toolchain also stamps the git commit and the shim
   hash into the binary.
4. **Deploy runtime**: copies the vcpkg `vulkan-1.dll` next to `mumax3.exe` so the
   loader version is deterministic (a warning is emitted if it is missing; the GPU
   driver's own loader would then be used).

If `go build` is run by hand on Windows instead of through `build.proj`, the same
environment is needed: `vcvars64.bat`, `CC=clang`, `CGO_CFLAGS=-I<vcpkg>\include`,
`CGO_LDFLAGS=-L<vcpkg>\lib`, and `-ldflags="-extldflags=-fuse-ld=lld"`.

### Building the CUDA backend (original, unchanged)

The default build (no `-tags vulkan`) is the original CUDA backend. For its full build
instructions (NVIDIA driver, CUDA toolkit, `make`, Windows deploy script) see the upstream
[mumax³ README](https://github.com/mumax/3/blob/master/README.md) and the
[mumax³ homepage](https://mumax.github.io).

## Running

```bash
./mumax3 -http "" your_script.mx3      # run a script without the web GUI
./mumax3 your_script.mx3               # run with the web GUI
```

The Vulkan backend is chosen automatically once built with `-tags vulkan`; `mumax3` will
report `Vulkan backend` in its start-up banner.

### Command-line switches

```text
mumax3 [flags] [script.mx3 ...]
```

| Flag | Default | Meaning |
|---|---|---|
| `-http :35367` | `:35367` | Address to serve the web GUI on. Use `-http ""` to disable it (batch runs). |
| `-o DIR` | `script.out` | Override the output directory (default is the script name without extension + `.out`). |
| `-gpu N` | `0` | Select a single GPU by index. |
| `-cache DIR` | OS temp dir | Kernel cache directory; empty string disables caching. |
| `-f` | off | Force start: clean an existing output directory. |
| `-i` | off | Open the web GUI in a browser interactively (also starts an interactive session when no script is given). |
| `-paranoid` | off | Enable the demag convolution self-test when the demag convolution is set up (`cuda.NewDemag(..., selftest=true)`). |
| `-sync` | off | Synchronize every GPU call (debug; very slow). Implies the per-call timing log. |
| `-s` | off | Silent (kept for backwards compatibility). |
| `-v` | **on** | Print the version banner. Use `-v=false` to suppress it. |
| `-vet` | off | Only check input files for errors, do not run them. |
| `-failfast` | off | When multiple scripts are given, stop the whole batch at the first failure. |
| `-test` | off | Internal GPU-init self-test (exit 0 if the device initialized). |

When several scripts are passed, they are run as a queue and a queue-overview web
page is served on `-http` (each job gets the next port).

### Environment variables (Vulkan backend)

| Variable | Meaning |
|---|---|
| `MUMAX3_VK_POLICY=mapped\|staged` | Force the memory policy instead of auto-detecting: `mapped` = unified/host-visible device memory (APU/iGPU, ReBAR), `staged` = discrete-GPU device-local memory with a host-visible staging copy for HtoD/DtoH. Mainly for testing the other path on your hardware. Unset or `auto` = auto-detect. |
| `MUMAX3_VK_POOL_MB=N` | Soft budget in MiB on the **sum** of all allocations. Unset = unlimited (recommended, the default). Each field is its own dedicated allocation, so the driver's single-allocation ceiling applies per field, not to the whole working set. |
| `MUMAX3_VK_FREECACHE_MB=N` | Cap in MiB for the free-list buffer cache (default 1024 = 1 GiB). Freed buffers are cached so their addresses/tokens are reused; the cache is naturally bounded by peak usage. Set `0` to disable caching. |
| `MUMAX3_VK_TIMERS=1` | Print per-subsystem timing on exit (or set the `-sync` flag). |
| `MUMAX3_VK_MEMLOG=1` | Print memory accounting to stderr: pool usage, free-cache size, allocations ≥ 1 MiB, and the memory type/heap chosen for each buffer. Useful for tracing VRAM retention across mesh resizes and demag allocation. Any non-empty value except a false-y boolean enables it. |
| `MUMAX3_VK_SYNC_TRACE=N` | Print a Go stack trace for the first `N` `Sync()` calls to stderr (debugging where the host waits on the GPU). |
| `MUMAX3_VK_DEVICE=N\|name` | Select a Vulkan GPU by 0-based usable-device index or case-insensitive device-name substring (e.g. `1` or `Intel`). Unset = `-gpu N` if non-zero, else automatic discrete > integrated. |
| `CUDA_AVAILABLE_DEVICES` | Device selection filter (upstream flag comment; used for advanced GPU selection with `-gpu`). |

Sample debug run with full visibility:

```bash
MUMAX3_VK_TIMERS=1 MUMAX3_VK_MEMLOG=1 ./mumax3 -http "" -o out script.mx3
```

## Third-party components and license

This fork, like mumax³, is distributed under the **GNU General Public License, version 3**
(see [LICENSE](LICENSE)). The following components are used:

| Component | License | How it is used |
|---|---|---|
| mumax³ (original) | GPL v3 — (C) 2012–2014 Arne Vansteenkiste et al. | Base of this fork |
| Vulkan backend (this fork) | GPL v3 (inherited) | `vulkan/`, `cuda/vk_*.go`, `vulkan/shaders/`, `vkfft-shim/` shim |
| [VkFFT](https://github.com/DTolm/VkFFT) | MIT — (C) 2020–present Dmitrii Tolmachev | Vendored under `vkfft-shim/VkFFT/`; its license text is preserved there |
| [Google shaderc](https://github.com/google/shaderc) | Apache License 2.0 | Build-time dependency (GLSL → SPIR-V); **not** redistributed in this repository |
| Vulkan loader / `vulkan.h` | Provided by the GPU driver / Vulkan SDK | Runtime + build dependency; not redistributed here |

The Vulkan-backend source added by this fork is copyright the mumax-3-vulkan authors and,
as a derivative work of mumax³, is licensed under the GPL v3 — see the added notice in
[LICENSE](LICENSE).

Vulkan and the Vulkan logo are trademarks of The Khronos Group Inc. and are used under
license. This product includes software developed by the mumax³ project.

## Contributing

This is a research fork; issues and pull requests are welcome. Please keep the upstream
CUDA code paths untouched — Vulkan-specific changes belong behind the `vulkan` build tag.