<!-- markdownlint-disable MD033 -->

# mumax³ · Vulkan backend

[![Build and release](https://github.com/LadderOperator/Mumax-3-Vulkan/actions/workflows/build-release.yml/badge.svg?branch=vulkan)](https://github.com/LadderOperator/Mumax-3-Vulkan/actions/workflows/build-release.yml)

This fork adds a Vulkan compute backend to [mumax³](https://mumax.github.io) v3.12. The
backend has been ported to and tested on AMD unified-memory APUs (Radeon 8060S), Intel
integrated GPUs (UHD Graphics 730 / 770 and Arc 140T), and Apple Silicon (Apple M4 via
MoltenVK), alongside discrete NVIDIA GPUs — all without the NVIDIA CUDA toolkit.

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

The CUDA backend stays as upstream shipped it and remains the default build. The Vulkan
backend is added behind the Go build tag `vulkan`. Script language, simulation semantics
and CUDA code paths are untouched.

## Why a Vulkan backend?

- Runs across AMD unified-memory APUs, Intel integrated GPUs, Apple Silicon (via MoltenVK),
  and discrete NVIDIA / other Vulkan GPUs.
- No CUDA toolkit: at runtime it needs only a Vulkan loader (part of any modern GPU
  driver). Shaders are compiled from GLSL to SPIR-V at start-up via `shaderc`.
- Same mumax³: same scripts, same physics, same output. Only the GPU compute layer
  differs.

## Architecture

| Path | Role |
|---|---|
| `vulkan/` | Vulkan device/queue/memory/shader layer (Go + cgo): init, command-buffer dispatch, memory pool and arenas, RNG, GLSL→SPIR-V compilation. |
| `cuda/vk_*.go` | Vulkan implementation of the `cuda` package API (memory, buffers, FFT, demag convolution, reduce, kernel glue), built with `-tags vulkan`. |
| `cuda/*_wrapper.go`, `cuda/cu/`, `cuda/cufft/`, `cuda/curand/` | Original CUDA code, gated with `//go:build !vulkan` so the Vulkan build excludes it. |
| `vulkan/shaders/*.comp` | GLSL compute shaders (pad/unpad, zero-fill, ...), embedded via `go:embed`. |
| `vkfft-shim/` | Thin C++ shim around header-only [VkFFT](https://github.com/DTolm/VkFFT). VkFFT is vendored under `vkfft-shim/VkFFT/`. |

The FFT path is fully GPU-resident. Dispatch uses a lock-free command-buffer ring. The
memory pool probes the device and picks **mapped** (unified memory, host-visible device
memory: APU/iGPU, ReBAR) or **staged** (discrete device-local memory with a host-visible
staging copy) at runtime.

## Download

- **Release page**: [v3.12-vulkan (EXPERIMENTAL)](https://github.com/LadderOperator/Mumax-3-Vulkan/releases/tag/v3.12-vulkan)
- **Windows x64** (`mumax3.exe` + `vulkan-1.dll`): [mumax3.12_windows_vulkan.zip](https://github.com/LadderOperator/Mumax-3-Vulkan/releases/download/v3.12-vulkan/mumax3.12_windows_vulkan.zip)
- **Linux x86_64**: [mumax3.12_linux_x86_64_vulkan.tar.gz](https://github.com/LadderOperator/Mumax-3-Vulkan/releases/download/v3.12-vulkan/mumax3.12_linux_x86_64_vulkan.tar.gz)
- **macOS arm64** (bundled MoltenVK runtime): [mumax3.12_macos_arm64_vulkan.tar.gz](https://github.com/LadderOperator/Mumax-3-Vulkan/releases/download/v3.12-vulkan/mumax3.12_macos_arm64_vulkan.tar.gz)

Prebuilt Windows x64, Linux x86_64, and macOS arm64 binaries are built and attached
automatically by GitHub Actions when a `v3.12-vulkan*` tag is pushed. The Linux binary
requires a Vulkan loader (`libvulkan.so.1`) from the GPU driver and glibc 2.39+.
Build-from-source instructions are in [Building](#building).

## Status

- Self-verifying script suite: **173 / 177** `.mx3` scripts pass on Windows/Linux and
  **174 / 177** on macOS (Apple M4 / MoltenVK), plus **5 / 5** `.go` tests (`antenna`,
  `custom_anisotropy`, `shifted`, `standardproblem4`, `thermometer`). Across platforms the
  remaining failures sit at the float32/RNG tolerance boundary against CUDA-derived
  reference values (`cubic_full`, `dmibulksymm1D`, `gammaLL`, `repeat`,
  `rk4temperature`; which subset fails depends on the device). They are not correctness
  defects.
- Tested on Windows with an NVIDIA RTX 2060 (discrete, staged) and an Intel UHD Graphics 730
  (integrated, mapped), on Linux with an AMD Ryzen AI Max+ / Radeon 8060S APU
  (integrated, RADV), and on macOS with an Apple M4 (integrated, MoltenVK).

### Benchmark position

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

In words: RTX 2060 Vulkan lands **33rd / 61**, between the GTX TITAN X (Pascal) (32nd,
2.748e8) and the GTX 1660 Ti (34th, 2.474e8) — GTX 1660 Ti class, rather than the
GTX 1080 / GTX 1070 range. This is the **first Vulkan entry to reach the middle of the
61-entry leaderboard**, a milestone worth noting for a cross-vendor backend. Radeon
8060S is 42nd (GTX 1080 / GTX 1070 range). Apple M4 via MoltenVK is 50th (between
the GTX 970 and the GTX 1650 mobile), a solid result for an integrated GPU on a 16 GB
unified-memory desktop. Intel Arc 140T is 52nd (GTX 1650 / RTX 2050 mobile range).
The two Intel integrated GPUs — UHD 770 at 57th and UHD 730 at 60th — land in the
MX150 / MX250 range. This table mixes vendors and backends; it is a rough reference, not
a CUDA parity test.

### Scaling and CUDA comparison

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

## Disclaimer and limitations

- **Testing on non-NVIDIA systems.** This backend exists so mumax³ can run on AMD, Intel
  and other Vulkan GPUs. It is a community alternative path, not a CUDA-equivalent product
  and not NVIDIA-endorsed.
- **Not bit-identical to CUDA.** Floating-point operation order differs and the RNG
  produces a different stream than cuRAND. Stochastic/thermal runs and tightly-toleranced
  quantities can deviate; a few upstream verification scripts sit at the tolerance boundary
  for this reason (see [Status](#status)).
- **Academic use: judge the accuracy yourself.** For papers or theses, it is your job to
  decide whether the numerical accuracy is adequate. Where it matters, cross-check against
  CUDA, analytics or known benchmarks before publishing conclusions.
- **No warranty; hobby project.** This fork is a personal interest project, not a
  supported product. The author does not commit to maintaining it, answering issues,
  reviewing merge requests, or providing updates and fixes. It is provided "as is" under
  GNU GPL v3 (see [LICENSE](LICENSE)), **without warranty of any kind**, express or
  implied, including but not limited to merchantability, fitness for a particular
  purpose, and non-infringement. Use at your own risk and verify outputs yourself.

## AI usage disclosure

Parts of this fork were developed with the assistance of AI coding models. The maintainer
directed the work, reviewed and tested the changes, and takes responsibility for the final
code and benchmark data.

- **CUDA → Vulkan migration:** carried out with the assistance of a locally deployed
  **Qwen4-35B-A3B** language model.
- **Deep performance optimization:** command submission batching, descriptor caching,
  VkFFT batching, host-memory peak reduction, and the plan-A/B FFT changes were developed
  with the assistance of **DeepSeek-flash-v4.1-1214**.
- **Documentation and benchmark updates:** the README, benchmark leaderboard, and scaling
  charts were revised with AI assistance using the measured data in `bench/`.

AI systems are not authors or copyright holders. All code and results remain subject to
the limitations above and should be verified independently.

## Building

### Prerequisites

- **Go** 1.22.4+ (`go.mod`). Windows MSVC cgo needs **Go ≥ 1.26**; **1.27+** recommended
  (avoids the `-mthreads` issue with clang).
- **C/C++ toolchain for cgo**: Linux `gcc`/`g++`; macOS `clang`/`clang++` (Command Line
  Tools); Windows MSVC (VS 2022 Build Tools) with the **LLVM (clang) component**.
- **Vulkan loader + headers**: `libvulkan.so` / `libvulkan.dylib` + `libMoltenVK.dylib` /
  `vulkan-1.dll` + import library and `vulkan/vulkan.h`. From the GPU driver, the
  [Vulkan SDK](https://vulkan.lunarg.com/) (on macOS the SDK is the standard source and
  packages MoltenVK), or the vcpkg `vulkan` port on Windows.
- **shaderc** for GLSL → SPIR-V (`shaderc_combined`): pre-built from
  [shaderc releases](https://github.com/google/shaderc/releases), build from source,
  install through vcpkg on Windows, or use the LunarG macOS SDK's
  `libshaderc_combined.a`.
- **C++17 compiler** for the VkFFT shim (same toolchain as cgo).

### Build tags and linker switches

| Switch | Effect |
|---|---|
| *(none)* | Original CUDA backend (default). |
| `-tags vulkan` | Build the Vulkan backend instead of CUDA. |
| `-ldflags "-X main.commitHash=<hash>"` | Stamps the git commit into the banner's `commit hash:` line (`build.proj` does this). |
| `-ldflags "-X main.vkfftShimID=<hash>"` | Content hash of the shim library. Go's build cache ignores `-l` libraries, so this forces a relink when only the shim changes (`build.proj` hashes it with `git hash-object`). |

Per-OS linker flags live in `vulkan/cgo_unix.go`, `vulkan/cgo_darwin.go` and
`vulkan/cgo_windows.go`. The same `-tags vulkan` build works on all three once the
library paths match the platform.

### Linux (or any Unix): build from source

(On macOS use `build-macos.sh` instead; see the next section.)

Build the VkFFT shim first:

```bash
cd vkfft-shim
export VULKAN_INC=/path/to/vulkan/include     # contains vulkan/vulkan.h
export VULKAN_LIB=/path/to/vulkan/lib         # contains the Vulkan loader
export SHADERC_DIR=/path/to/shaderc           # shaderc install/build root
bash build.sh                                 # -> build/libvkfftshim.a
```

Then mumax³:

```bash
go build -tags vulkan -o mumax3 ./cmd/mumax3/
```

Cgo links portable names (`-lvulkan -lshaderc_combined -lvkfftshim`); only
`vkfft-shim/build` is addressed by a repo-relative path. If the loader or shaderc live
outside the default search path, pass `CGO_CFLAGS=-I<prefix>/include` and
`CGO_LDFLAGS=-L<prefix>/lib` rather than editing source. Note that `build.sh` defaults
point at a developer's local install tree — always set the three variables explicitly.

### macOS (MoltenVK, Apple Silicon or Intel)

The Vulkan backend runs on top of MoltenVK. A one-shot script drives the build:

```bash
./build-macos.sh        # shim + go build -tags vulkan -> ./mumax3
```

It needs a macOS Vulkan SDK prefix containing `include/vulkan/vulkan.h`,
`include/glslang/Include/glslang_c_interface.h`, `lib/libshaderc_combined.a`,
`lib/libvulkan.dylib` and `lib/libMoltenVK.dylib`. Prefix resolution: `$VULKAN_SDK`
(either the SDK version directory or its `macOS/` subdirectory), then the newest
`~/VulkanSDK/*/macOS`, then `/opt/homebrew`, then `/usr/local`. `GO=/path/to/go`,
`CXX=clang++` and `OUT=mumax3` override the defaults.

The [LunarG Vulkan SDK for macOS](https://vulkan.lunarg.com/sdk/home#mac) provides all of
these in one package. It can be installed per-user without admin rights:

```bash
# The download is a Qt installer app; run it headlessly into your home directory.
./vulkansdk-macOS-<version>.app/Contents/MacOS/vulkansdk-macOS-<version> \
    --root "$HOME/VulkanSDK/<version>" \
    install --accept-licenses --default-answer --confirm-command
# Add the MoltenVK component (libMoltenVK.dylib + MoltenVK_icd.json):
"$HOME/VulkanSDK/<version>/MaintenanceTool.app/Contents/MacOS/MaintenanceTool" \
    install com.lunarg.vulkan.moltenvk \
    --accept-licenses --default-answer --confirm-command
export VULKAN_SDK="$HOME/VulkanSDK/<version>/macOS"   # optional, auto-detected
```

Manual build equivalent:

```bash
VULKAN_SDK=/path/to/sdk bash vkfft-shim/build-macos.sh   # -> vkfft-shim/build/libvkfftshim.a
export CGO_CFLAGS="-I$VULKAN_SDK/include"
export CGO_LDFLAGS="-L$VULKAN_SDK/lib -Wl,-rpath,$VULKAN_SDK/lib"
go build -tags vulkan -o mumax3 ./cmd/mumax3/
```

`vulkan/cgo_darwin.go` supplies the ld64 link flags (`-lvkfftshim -lshaderc_combined
-lvulkan -lc++`): ld64 needs no `--start-group` and macOS has no `-ldl` / `libstdc++`.
The `-rpath` lets the binary find `libvulkan.1.dylib`.

At runtime the Vulkan loader must find MoltenVK's ICD manifest. Either point at the
SDK's manifest:

```bash
export VK_ICD_FILENAMES="$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json"
```

or install a user-level manifest at `~/.local/share/vulkan/icd.d/MoltenVK_icd.json`:
copy the SDK's `MoltenVK_icd.json` there and change `library_path` from its relative
default to the absolute path of `libMoltenVK.dylib`. Then `./mumax3 -v` works without
environment variables.

Notes: MoltenVK translates to Metal, so throughput and float32/RNG results differ from
CUDA/other Vulkan drivers (see Status). The banner's `Vulkan API` shows 1.0 because
`vkCreateInstance` is called without an explicit `apiVersion`; that is harmless on
MoltenVK. Verified on an Apple M4 (16 GB): 174 / 177 `.mx3` + 5 / 5 `.go` tests pass.

### Windows (MSVC + vcpkg + MSBuild)

`build.proj` at the repo root drives the whole build: vcpkg in manifest mode for Vulkan and
shaderc, MSVC LLVM clang + lld-link for cgo, `cl.exe` for the shim.

One-time vcpkg setup:

```bat
set VCPKG_ROOT=C:\vcpkg
cd /d %VCPKG_ROOT% && bootstrap-vcpkg.bat && vcpkg integrate install
setx VCPKG_ROOT "%VCPKG_ROOT%"
setx PATH "%PATH%;%VCPKG_ROOT%"
```

Machine requirements:

- **Visual Studio 2022 Build Tools** (or VS 2022) with the **LLVM toolchain for C++
  development** component — provides `clang` and `lld-link`; `vcvars64.bat` sets up
  `PATH`, `INCLUDE` and `LIB`.
- **Go 1.27+** on `PATH` or at a known full path.
- Dependencies come from the repo's `vcpkg.json` (ports `vulkan`, `shaderc`) and
  `vcpkg-configuration.json` (registry baseline). MSBuild installs them into
  `vcpkg_installed\x64-windows\` as a pre-build step of the shim project. Nothing else
  needs to be installed globally beyond vcpkg.

Create `build.local.props` in the repo root (git-ignored, machine-specific):

```xml
<Project xmlns="http://schemas.microsoft.com/developer/msbuild/2003">
  <PropertyGroup>
    <VcpkgRoot>C:\vcpkg</VcpkgRoot>
    <VSInstallDir>C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools</VSInstallDir>
    <GoExe>C:\Program Files\Go\bin\go.exe</GoExe>
  </PropertyGroup>
</Project>
```

`VcpkgRoot` falls back to `%VCPKG_ROOT%` when empty. `VSInstallDir` must contain
`VC\Auxiliary\Build\vcvars64.bat` and the LLVM component.

Build and clean:

```bat
msbuild build.proj          :: Release|x64 -> mumax3.exe + vulkan-1.dll
msbuild build.proj -t:Clean :: remove mumax3.exe, vulkan-1.dll, vkfft-shim\build
```

**Build path must not contain spaces.** `cmd/go` splits `CGO_CFLAGS` / `CGO_LDFLAGS` on
whitespace, so a path like `D:\Tongzhou Ji\...` breaks the cgo invocation. Use a junction
(no admin needed):

```bat
mklink /J C:\mumax-build "D:\path with spaces\mumax-3-vulkan"
msbuild C:\mumax-build\build.proj
```

`build.proj` checks this up front and fails with that exact command.

What the build does, in order:

1. **Validate** paths and the manifest (`build.local.props`, `vcpkg.json`, `vcvars64.bat`,
   space-free path).
2. **Build the shim** with `cl.exe` through `vkfft-shim\build.vcxproj`
   (`VcpkgEnableManifest=true`, manifest restored into `vcpkg_installed\`) →
   `vkfft-shim\build\vkfftshim.lib`.
3. **Build `mumax3.exe`** with `go build -tags vulkan` under VS LLVM clang
   (`x86_64-pc-windows-msvc`) + `lld-link`. `CC=clang`, `CGO_CFLAGS`/`CGO_LDFLAGS` point
   at the vcpkg tree, and `-fuse-ld=lld` goes through `-ldflags=-extldflags=...` (Go's
   linker otherwise injects a GNU-ld-only script that `lld-link` rejects). Commit hash and
   shim hash are stamped in the same step.
4. **Deploy runtime**: copies vcpkg's `vulkan-1.dll` next to the exe so the loader version
   is fixed. If it is missing, you get a warning and the driver's loader is used.

Running `go build` by hand on Windows needs the same environment: `vcvars64.bat`,
`CC=clang`, `CGO_CFLAGS=-I<vcpkg>\include`, `CGO_LDFLAGS=-L<vcpkg>\lib`,
`-ldflags="-extldflags=-fuse-ld=lld"`.

### Building the CUDA backend

Default build, no `-tags vulkan`, is the original CUDA backend. Full instructions (NVIDIA
driver, CUDA toolkit, `make`, Windows deploy script): upstream
[mumax³ README](https://github.com/mumax/3/blob/master/README.md) and
[mumax³ homepage](https://mumax.github.io).

## Running

```bash
./mumax3 -http "" your_script.mx3      # no web GUI
./mumax3 your_script.mx3               # with web GUI
```

If built with `-tags vulkan`, the backend is picked automatically and the start-up banner
says `Vulkan backend`.

### Command-line switches

```text
mumax3 [flags] [script.mx3 ...]
```

| Flag | Default | Meaning |
|---|---|---|
| `-http :35367` | `:35367` | Address for the web GUI. `-http ""` disables it (batch runs). |
| `-o DIR` | `script.out` | Output directory override. Default: script name without extension + `.out`. |
| `-gpu N` | `0` | Select a single GPU by index. |
| `-cache DIR` | OS temp dir | Kernel cache directory; empty string disables caching. |
| `-f` | off | Force start: clean an existing output directory. |
| `-i` | off | Open the web GUI interactively (also starts an interactive session when no script is given). |
| `-paranoid` | off | Run the demag convolution self-test when demag is set up (`cuda.NewDemag(..., selftest=true)`). |
| `-sync` | off | Synchronize every GPU call (debug, very slow). Also turns on the per-call timing log. |
| `-s` | off | Silent (kept for backwards compatibility). |
| `-v` | **on** | Print the version banner. `-v=false` suppresses it. |
| `-vet` | off | Check input files only, do not run them. |
| `-failfast` | off | With multiple scripts: stop the batch at the first failure. |
| `-test` | off | Internal GPU-init self-test (exit 0 if the device initialized). |

Multiple scripts run as a queue; a queue-overview page is served on `-http` (each job gets
the next port).

### Environment variables (Vulkan backend)

| Variable | Meaning |
|---|---|
| `MUMAX3_VK_POLICY=mapped\|staged` | Force the memory policy instead of auto-detecting. `mapped`: unified/host-visible device memory (APU/iGPU, ReBAR). `staged`: device-local memory with a host-visible staging copy for HtoD/DtoH. Mainly for testing the other path on your hardware. Unset or `auto`: auto-detect. |
| `MUMAX3_VK_POOL_MB=N` | Soft budget in MiB on the **sum** of all allocations. Unset = unlimited (recommended). Each field is its own allocation, so the driver's single-allocation ceiling applies per field, not to the working set. |
| `MUMAX3_VK_FREECACHE_MB=N` | Cap in MiB for the free-list buffer cache (default 1024 = 1 GiB). Freed buffers are cached so tokens are reused. `0` disables caching. |
| `MUMAX3_VK_TIMERS=1` | Per-subsystem timing on exit (or use `-sync`). |
| `MUMAX3_VK_MEMLOG=1` | Memory accounting to stderr: pool usage, free-cache size, allocations ≥ 1 MiB, memory type/heap per buffer. Useful for tracing VRAM retention across mesh resizes and demag allocation. Any non-empty non-false value enables it. |
| `MUMAX3_VK_SYNC_TRACE=N` | Go stack trace for the first `N` `Sync()` calls on stderr (finds where the host waits on the GPU). |
| `MUMAX3_VK_DEVICE=N\|name` | Select a Vulkan GPU by 0-based usable-device index or case-insensitive device-name substring (e.g. `1` or `Intel`). Unset = `-gpu N` if non-zero, else automatic (discrete > integrated). |
| `CUDA_AVAILABLE_DEVICES` | Device selection filter (upstream flag comment; used with `-gpu`). |

Full debug run:

```bash
MUMAX3_VK_TIMERS=1 MUMAX3_VK_MEMLOG=1 ./mumax3 -http "" -o out script.mx3
```

## Third-party components and license

This fork is distributed under the **GNU General Public License, version 3**, like mumax³
(see [LICENSE](LICENSE)).

| Component | License | How it is used |
|---|---|---|
| mumax³ (original) | GPL v3 — (C) 2012–2014 Arne Vansteenkiste et al. | Base of this fork |
| Vulkan backend (this fork) | GPL v3 (inherited) | `vulkan/`, `cuda/vk_*.go`, `vulkan/shaders/`, `vkfft-shim/` shim |
| [VkFFT](https://github.com/DTolm/VkFFT) | MIT — (C) 2020–present Dmitrii Tolmachev | Vendored under `vkfft-shim/VkFFT/`; license text kept there |
| [Google shaderc](https://github.com/google/shaderc) | Apache License 2.0 | Build-time dependency (GLSL → SPIR-V); **not** redistributed here |
| Vulkan loader / `vulkan.h` | Provided by the GPU driver / Vulkan SDK | Runtime + build dependency; not redistributed here |

Vulkan-backend additions are copyright the mumax-3-vulkan authors, licensed under GPL v3
as a derivative of mumax³ — see the notice in [LICENSE](LICENSE).

Vulkan and the Vulkan logo are trademarks of The Khronos Group Inc. This product includes
software developed by the mumax³ project.

## Contributing

Research fork; issues and pull requests welcome. Keep upstream CUDA code paths untouched —
Vulkan-specific changes belong behind the `vulkan` build tag.
