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

## Status

- Passes the mumax³ self-verifying script suite: **171 / 176** scripts PASS.
  The remaining 5 are documented as *inherent* cross-backend cases — 4 sit at the
  float32/RNG tolerance boundary when compared against CUDA-derived reference values, and
  1 (`relax-stress.mx3`) is a deliberately heavy stress test — not correctness defects.
- Validated on an AMD Ryzen AI Max+ / Radeon 8060S APU (integrated GPU, unified memory,
  Linux/RADV). The staged (discrete-GPU) memory path is validated by policy override.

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
- **Porting disclosure.** The CUDA→Vulkan migration was carried out with the assistance of a
  locally deployed **Qwen4-35B-A3B** language model.

## Building

### Prerequisites

- **Go** 1.22 or newer.
- **A C/C++ toolchain for cgo** — on Linux `gcc`/`g++`; on Windows [mingw-w64](https://www.mingw-w64.org/) or MSVC.
- **Vulkan loader + headers** — `libvulkan.so` (Linux) / `vulkan-1.dll` + import library (Windows), plus `vulkan/vulkan.h`. These ship with any recent GPU driver and the [Vulkan SDK](https://vulkan.lunarg.com/).
- **shaderc** — for GLSL → SPIR-V compilation (`shaderc_combined`). Pre-built binaries are available from the [shaderc releases](https://github.com/google/shaderc/releases), or build it from source.
- **C++17 compiler** — to build the VkFFT shim (same toolchain as cgo).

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

> **Note on include/library paths.** The cgo directives in `vulkan/*.go` reference the
> Vulkan loader and shaderc by path. On a fresh system you may need to point the build at
> your own installations — either by editing those directives, or by exporting
> `CGO_CFLAGS` / `CGO_LDFLAGS` (cgo combines these with the in-source directives). The
> `vkfft-shim/build.sh` script above already accepts the paths via environment variables.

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
report `Vulkan backend` in its start-up banner. Useful environment variables:

- `MUMAX3_VK_POOL_MB` — override the memory-pool size.
- `MUMAX3_VK_POLICY=mapped|staged` — force the memory policy (for testing unified vs.
  discrete-GPU paths).
- `MUMAX3_VK_TIMERS=1` — print per-subsystem timing on exit.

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