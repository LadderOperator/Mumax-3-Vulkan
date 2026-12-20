#!/usr/bin/env bash
#
# build.sh — compile the VkFFT C shim into a static library.
#
# VkFFT is header-only C++, so it is compiled *into* libvkfftshim.a here. Go
# then links that archive through cgo and never sees a C++ template.
#
# Outputs:
#   build/libvkfftshim.a
#
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- dependency locations (all local; no network, no sudo) ---
VULKAN_INC="${VULKAN_INC:-/home/escience/local/usr/include}"
VULKAN_LIB="${VULKAN_LIB:-/home/escience/local/lib}"
SHADERC_DIR="${SHADERC_DIR:-/home/escience/src/llama.cpp-master/build-vk/vk-shaderc}"
SHADERC_LIB="$SHADERC_DIR/lib/Release/libshaderc_combined.a"
GLSLANG_INC="$SHADERC_DIR/_deps/glslang-src/glslang/Include"

for f in "$VULKAN_INC/vulkan/vulkan.h" "$SHADERC_LIB" "$GLSLANG_INC"; do
    [[ -e "$f" ]] || { echo "错误: 找不到依赖 $f" >&2; exit 1; }
done

BUILD="$HERE/build"
mkdir -p "$BUILD"

# -fPIC so the archive can be linked into either a static or shared binary.
g++ -O2 -fPIC -std=c++17 \
    -I"$HERE" \
    -I"$HERE/VkFFT" \
    -I"$VULKAN_INC" \
    -I"$SHADERC_DIR/include" \
    -I"$GLSLANG_INC" \
    -c "$HERE/vkfft_shim.cpp" -o "$BUILD/vkfft_shim.o"

ar rcs "$BUILD/libvkfftshim.a" "$BUILD/vkfft_shim.o"

echo "✅ $BUILD/libvkfftshim.a"
echo
echo "链接时还需要（Go 的 cgo LDFLAGS）："
echo "  -L$VULKAN_LIB -lvulkan"
echo "  $SHADERC_LIB          # 提供 glslang 符号，VkFFT 运行时编译 shader 用"
echo "  -lstdc++ -lpthread -ldl -lm"