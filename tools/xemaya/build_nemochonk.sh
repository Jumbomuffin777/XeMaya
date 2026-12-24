#!/bin/bash
# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# Builds XeMaya's NemoChonk engine: sheigl Strata fork's strata-nemochonk SYCL port
# (third_party/main/strata-nemochonk, MIT) for Intel Arc, as its own CMake project beside XeMaya's engine.
#   tools/xemaya/build_nemochonk.sh [BUILD_DIR] [SYCL_TARGETS]
# BUILD_DIR defaults to build-nemochonk. SYCL_TARGETS defaults to intel_gpu_bmg_g21,intel_gpu_bmg_g31
# (ahead-of-time for Arc Pro B65+B70, grouped-XMX prefill on). spir64 selects the JIT
# fallback: the driver compiles the kernels at first start (SYCL_CACHE_PERSISTENT=1 keeps them) and the
# grouped-XMX prefill path is off. See third_party/main/strata-nemochonk/UPSTREAM.md.
set -euo pipefail
T=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$T/../.." && pwd)
B=${1:-$X/build-nemochonk}
TARGETS=${2:-intel_gpu_bmg_g21,intel_gpu_bmg_g31}
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
cmake -S "$X/third_party/main/strata-nemochonk" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  "-DNEMOCHONK_SYCL_TARGETS=$TARGETS"
ninja -C "$B" -j "${XEMAYA_JOBS:-4}" strata-nemochonk
cp -f "$B/strata-nemochonk" "$B/xemaya-nemochonk"
# Bundle the runtime libraries the binary needs at start outside a setvars shell: its direct
# DT_NEEDED oneMKL components (the -qmkl=sequential group; the loader requires every NEEDED entry
# present, and the vision path's CPU dispatch runs on them) plus libsycl. ldd resolves them from the
# oneAPI install; copies follow symlinks. See UPSTREAM.md for what was copied and why.
mkdir -p "$B/lib"
for soname in $(readelf -d "$B/xemaya-nemochonk" | awk '/NEEDED/ {n=$5; gsub(/[\[\]]/, "", n); print n}'); do
  case "$soname" in
    libmkl*|libsycl.so*)
      src=$(ldd "$B/xemaya-nemochonk" | awk -v s="$soname" '$1 == s {print $3}')
      if [ -n "$src" ] && [ -f "$src" ]; then cp -L -f "$src" "$B/lib/$soname"; fi
      ;;
  esac
done
if command -v patchelf >/dev/null 2>&1; then
  OLD_RPATH=$(patchelf --print-rpath "$B/xemaya-nemochonk" 2>/dev/null || true)
  patchelf --set-rpath '$ORIGIN/lib:$ORIGIN'"${OLD_RPATH:+:$OLD_RPATH}" "$B/xemaya-nemochonk" || true
fi
"$B/xemaya-nemochonk" --version
