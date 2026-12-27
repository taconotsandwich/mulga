#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
TARGET_TRIPLE="${CARGO_BUILD_TARGET:-}"
TARGET_TAG="${TARGET_TRIPLE:-host}"
BUILD_DIR="${TMPDIR:-/tmp}/mulga_c_rtm_build_${TARGET_TAG}"
mkdir -p "${BUILD_DIR}/objs"

CC_BIN="${CC:-gcc}"
CXX_BIN="${CXX:-g++}"
NM_BIN="${NM:-nm}"
RUNNER_CMD="${TARGET_RUNNER:-}"

echo "[1/4] Building Rust C ABI staticlib & cdylib (crates/mulga-ffi, target=${TARGET_TAG})..."
if [[ -n "${TARGET_TRIPLE}" ]]; then
    cargo build --release -p mulga-ffi --target "${TARGET_TRIPLE}" --manifest-path "${WS_ROOT}/Cargo.toml"
    STATIC_LIB="${CARGO_TARGET_DIR:-${WS_ROOT}/target}/${TARGET_TRIPLE}/release/libmulga_ffi.a"
else
    cargo build --release -p mulga-ffi --manifest-path "${WS_ROOT}/Cargo.toml"
    STATIC_LIB="${CARGO_TARGET_DIR:-${WS_ROOT}/target}/release/libmulga_ffi.a"
fi
FFI_INC="${WS_ROOT}/crates/mulga-ffi/include"

case "${TARGET_TRIPLE:-$(uname -s)}" in
    *android*) LINK_LIBS=(-lm -ldl -llog) ;;
    *apple-darwin*|*apple-ios*|Darwin*) LINK_LIBS=(-lpthread -lm) ;;
    *windows-gnu*|MINGW*|MSYS*|CYGWIN*) LINK_LIBS=(-lpthread -lm -lws2_32 -luserenv -lntdll -lbcrypt -lsynchronization) ;;
    *) LINK_LIBS=(-lpthread -lm -ldl) ;;
esac

echo "[2/4] Compiling & running pure C11 ABI test (${CC_BIN} -std=c11)..."
${CC_BIN} -std=c11 -O2 -Wall -Wextra -Werror ${EXTRA_CFLAGS:-} \
    -I"${FFI_INC}" \
    "${SCRIPT_DIR}/test_pure_c_abi.c" \
    "${STATIC_LIB}" "${LINK_LIBS[@]}" \
    -o "${BUILD_DIR}/test_pure_c_abi"
if [[ "${COMPILE_ONLY:-0}" != "1" ]]; then ${RUNNER_CMD} "${BUILD_DIR}/test_pure_c_abi"; fi

echo "[3/4] Compiling 11 unmodified upstream nfrechette/rtm Catch2 test files against libmulga_ffi.a..."
CXXFLAGS=(
    -std=c++17 -O2 -Wno-deprecated-declarations ${EXTRA_CXXFLAGS:-}
    -DRTM_NO_INTRINSICS -DRTM_ON_ASSERT_THROW
    -I"${SCRIPT_DIR}/shim_includes"
    -I"${FFI_INC}"
    -I"${WS_ROOT}/cpp_rtm_oracle/includes"
    -I"${SCRIPT_DIR}/upstream_tests"
)

if [[ ! -f "${BUILD_DIR}/objs/main.o" || "${SCRIPT_DIR}/upstream_tests/main.cpp" -nt "${BUILD_DIR}/objs/main.o" ]]; then
    ${CXX_BIN} "${CXXFLAGS[@]}" -c "${SCRIPT_DIR}/upstream_tests/main.cpp" -o "${BUILD_DIR}/objs/main.o"
fi

for src in "${SCRIPT_DIR}"/upstream_tests/test_*.cpp; do
    base="$(basename "${src}" .cpp)"
    ${CXX_BIN} "${CXXFLAGS[@]}" -c "${src}" -o "${BUILD_DIR}/objs/${base}.o"
done

UNRESOLVED_MW=$(${NM_BIN} -u "${BUILD_DIR}"/objs/test_*.o | awk '$1 == "U" && $2 ~ /^_?mg_/ { sub(/^_/, "", $2); print $2 }' | sort -u | wc -l)
echo "      Verified ${UNRESOLVED_MW} distinct extern \"C\" mg_* symbols referenced by Catch2 object files."

${CXX_BIN} ${EXTRA_CXXFLAGS:-} "${BUILD_DIR}"/objs/*.o "${STATIC_LIB}" "${LINK_LIBS[@]}" -o "${BUILD_DIR}/mulga_rtm_catch2"

echo "[4/4] Running upstream nfrechette/rtm Catch2 test binary..."
if [[ "${COMPILE_ONLY:-0}" != "1" ]]; then ${RUNNER_CMD} "${BUILD_DIR}/mulga_rtm_catch2" --durations yes; fi
