#!/usr/bin/env bash
#
# build-macos.sh — compile the VkFFT C shim into a static library on macOS.
# Counterpart of build.sh for the Darwin toolchain (clang++, ld64).
#
# Dependencies come from a Vulkan SDK for macOS prefix (the LunarG SDK bundles
# the Vulkan headers, the loader, MoltenVK, glslang and libshaderc_combined.a).
#
# Prefix resolution, in order:
#   1. $VULKAN_SDK (either the SDK version dir or its macOS/ subdir)
#   2. the newest ~/VulkanSDK/*/macOS
#   3. /opt/homebrew or /usr/local (if they contain the required files)
#
# Override CXX to use a different C++17 compiler.
# Outputs build/libvkfftshim.a.
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CXX="${CXX:-clang++}"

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
    echo "or set VULKAN_SDK to a prefix containing include/vulkan/vulkan.h," >&2
    echo "include/glslang/Include/glslang_c_interface.h and lib/libshaderc_combined.a." >&2
    exit 1
fi
VULKAN_SDK="$PREFIX"
export VULKAN_SDK

BUILD="$HERE/build"
mkdir -p "$BUILD"

"$CXX" -O2 -fPIC -std=c++17 -w \
    -I"$HERE" \
    -I"$HERE/VkFFT" \
    -I"$VULKAN_SDK/include" \
    -I"$VULKAN_SDK/include/glslang/Include" \
    -c "$HERE/vkfft_shim.cpp" -o "$BUILD/vkfft_shim.o"

ar rcs "$BUILD/libvkfftshim.a" "$BUILD/vkfft_shim.o"

echo "built $BUILD/libvkfftshim.a (Vulkan prefix: $VULKAN_SDK)"
