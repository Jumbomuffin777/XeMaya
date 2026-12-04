#!/bin/bash
# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
# Builds XeMaya's Inkling engine: upstream Strata's strata-inkling (third_party/main/strata-inkling, MIT) with its SYCL
# backend for Intel Arc, as its own CMake project beside XeMaya's engine.
#   tools/xemaya/build_inkling.sh [BUILD_DIR] [SYCL_TARGETS]
# BUILD_DIR defaults to build-inkling.  SYCL_TARGETS defaults to spir64: the driver compiles the kernels at the first
# start (SYCL_CACHE_PERSISTENT=1 keeps them).  intel_gpu_bmg_g31 ahead of time is refused by the IGC of ocloc
# 26.40 ("SmallVector unable to grow" on one kernel), so it is not the default.
set -euo pipefail
T=$(cd "$(dirname "$0")" && pwd)
X=$(cd "$T/../.." && pwd)
B=${1:-$X/build-inkling}
TARGETS=${2:-spir64}
set +u; source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; set -u
cmake -S "$X/third_party/main/strata-inkling/engine/src/inkling2" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx -DSTRATA_ENABLE_SYCL=ON -DSTRATA_SYCL_NO_ONEMKL=ON \
  "-DSTRATA_SYCL_TARGETS=$TARGETS"
ninja -C "$B" -j "${XEMAYA_JOBS:-4}" strata-inkling
cp -f "$B/strata-inkling" "$B/xemaya-inkling"
"$B/xemaya-inkling" --version
