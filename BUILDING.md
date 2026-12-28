<!-- markdownlint-disable MD033 -->

# Building mumax³ · Vulkan backend

Full build instructions for all platforms. Quick start and usage are in
[README.md](README.md); test/benchmark results are in [BENCHMARKS.md](BENCHMARKS.md).

## Prerequisites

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

## Build tags and linker switches

| Switch | Effect |
|---|---|
| *(none)* | Original CUDA backend (default). |
| `-tags vulkan` | Build the Vulkan backend instead of CUDA. |
| `-ldflags "-X main.commitHash=<hash>"` | Stamps the git commit into the banner's `commit hash:` line (`build.proj` does this). |
| `-ldflags "-X main.vkfftShimID=<hash>"` | Content hash of the shim library. Go's build cache ignores `-l` libraries, so this forces a relink when only the shim changes (`build.proj` hashes it with `git hash-object`). |

Per-OS linker flags live in `vulkan/cgo_unix.go`, `vulkan/cgo_darwin.go` and
`vulkan/cgo_windows.go`. The same `-tags vulkan` build works on all three once the
library paths match the platform.

## Linux (or any Unix): build from source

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

## macOS (MoltenVK, Apple Silicon or Intel)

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
CUDA/other Vulkan drivers (see [BENCHMARKS.md](BENCHMARKS.md)). The banner's `Vulkan API` shows 1.0 because
`vkCreateInstance` is called without an explicit `apiVersion`; that is harmless on
MoltenVK. Verified on an Apple M4 (16 GB): 174 / 177 `.mx3` + 5 / 5 `.go` tests pass.

## Windows (MSVC + vcpkg + MSBuild)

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

## Building the CUDA backend

Default build, no `-tags vulkan`, is the original CUDA backend. Full instructions (NVIDIA
driver, CUDA toolkit, `make`, Windows deploy script): upstream
[mumax³ README](https://github.com/mumax/3/blob/master/README.md) and
[mumax³ homepage](https://mumax.github.io).
