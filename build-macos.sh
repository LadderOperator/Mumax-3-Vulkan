#!/usr/bin/env bash
#
# build-macos.sh — build mumax3 with the Vulkan backend on macOS (MoltenVK).
#
# Counterpart of build.proj (Windows) / the Linux flow in README.md.
#
# Requirements:
#   - Go >= 1.22.4 (in PATH, or set GO=/path/to/go)
#   - Apple Command Line Tools (clang, clang++, ar)
#   - A macOS Vulkan SDK prefix with Vulkan headers, the loader, MoltenVK and
#     libshaderc_combined.a (LunarG Vulkan SDK for macOS, or the equivalent
#     Homebrew prefix). Resolution: $VULKAN_SDK, then the newest
#     ~/VulkanSDK/*/macOS, then /opt/homebrew, then /usr/local.
#
# Usage:
#   ./build-macos.sh
#   VULKAN_SDK=/path/to/sdk GO=/path/to/go ./build-macos.sh
#
# Environment overrides: VULKAN_SDK, GO, CXX, OUT (default: mumax3).
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-mumax3}"

valid_prefix() {
    local p="$1"
    [[ -n "$p" ]] &&
        [[ -f "$p/include/vulkan/vulkan.h" ]] &&
        [[ -f "$p/include/glslang/Include/glslang_c_interface.h" ]] &&
        [[ -f "$p/lib/libshaderc_combined.a" ]]
}

find_prefix() {
    local cand
    if [[ -n "${VULKAN_SDK:-}" ]]; then
        for cand in "$VULKAN_SDK" "$VULKAN_SDK/macOS"; do
            valid_prefix "$cand" && { echo "$cand"; return 0; }
        done
    fi
    for cand in "$HOME"/VulkanSDK/*/macOS; do
        valid_prefix "$cand" && last="$cand"
    done
    [[ -n "${last:-}" ]] && { echo "$last"; return 0; }
    for cand in /opt/homebrew /usr/local; do
        valid_prefix "$cand" && { echo "$cand"; return 0; }
    done
    return 1
}

if ! PREFIX="$(find_prefix)"; then
    echo "error: no macOS Vulkan SDK prefix found." >&2
    echo "Install the LunarG Vulkan SDK for macOS (with the MoltenVK component)" >&2
    echo "and re-run, or set VULKAN_SDK to a suitable prefix (see README.md)." >&2
    exit 1
fi
VULKAN_SDK="$PREFIX"
export VULKAN_SDK

if [[ -z "${GO:-}" ]]; then
    GO="$(command -v go || true)"
fi
if [[ -z "${GO:-}" || ! -x "$GO" ]]; then
    for cand in "$HOME/local/go/bin/go" /usr/local/go/bin/go /opt/homebrew/bin/go "$HOME/go/bin/go"; do
        [[ -x "$cand" ]] && GO="$cand" && break
    done
fi
if [[ -z "${GO:-}" || ! -x "$GO" ]]; then
    echo "error: go not found. Install Go or set GO=/path/to/go." >&2
    exit 1
fi

cd "$HERE"

# 1. VkFFT shim (VkFFT templates + glslang runtime compiler glue)
bash vkfft-shim/build-macos.sh

# 2. mumax3 with -tags vulkan.
#    vulkan/cgo_darwin.go supplies the ld64 link flags; include/lib paths come
#    from the SDK; the rpath lets the binary find libvulkan.1.dylib at runtime.
export CGO_ENABLED=1
export CGO_CFLAGS="-I$VULKAN_SDK/include"
export CGO_LDFLAGS="-L$VULKAN_SDK/lib -Wl,-rpath,$VULKAN_SDK/lib"

COMMIT="$(git rev-parse --short HEAD 2>/dev/null || true)"
SHIMID="$(git hash-object vkfft-shim/build/libvkfftshim.a 2>/dev/null || true)"
"$GO" build -tags vulkan \
    -ldflags "-X main.commitHash=$COMMIT -X main.vkfftShimID=$SHIMID" \
    -o "$OUT" ./cmd/mumax3/

echo "built $HERE/$OUT"
echo
echo "Runtime: the Vulkan loader must find MoltenVK's ICD manifest, e.g."
echo "  export VK_ICD_FILENAMES=$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json"
echo "or copy it to ~/.local/share/vulkan/icd.d/ with an absolute library_path."
