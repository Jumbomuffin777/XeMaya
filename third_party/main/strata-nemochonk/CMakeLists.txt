# SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
#
# XeMaya: standalone CMake project for the vendored SYCL NemoChonk engine
# (third_party/main/strata-nemochonk, sheigl's Strata fork feat/nemochonk-sycl at b28d3f708; see UPSTREAM.md).
#
# Upstream builds engine/src/nemochonk/sycl/CMakeLists.txt inside the full engine project, which
# provides the strata_includes / strata_spec / strata_quant targets and the SYCL compile/link flags
# (engine/sycl/CMakeLists.txt, engine/cmake/backends/quant.cmake, engine/cmake/backends/cpu.cmake).
# This file provides the same targets and flags for the vendored subset only, then adds the vendored
# sycl/CMakeLists.txt (XeMaya item 9 in UPSTREAM.md: compiler-portable flags + free-mode fallback
# selection). Deviations from the full upstream build, kept minimal on purpose:
#   - strata_spec compiles suffix_drafter.cpp only (the one spec TU the nemochonk engine links;
#     upstream's five-TU lib also serves the main engine, which is not vendored here).
#   - SYCL targets are passed straight to icpx as -fsycl-targets=<NEMOCHONK_SYCL_TARGETS>
#     (default: intel_gpu_bmg_g21,intel_gpu_bmg_g31 AOT for Arc Pro B65+B70; spir64: JIT fallback).
#     A pure-Xe2 AOT target list also defines STRATA_XMX_SG16, as upstream does, which selects the
#     grouped-XMX prefill kernels in nc_mxfp4_xmx_sycl.cpp; without it that call returns false and
#     the engine falls back (upstream's spir64 behaviour).
cmake_minimum_required(VERSION 3.20)
project(strata-nemochonk-standalone VERSION 0.1.84 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(Threads REQUIRED)

set(NEMOCHONK_SYCL_TARGETS "intel_gpu_bmg_g21,intel_gpu_bmg_g31" CACHE STRING
  "SYCL targets for -fsycl-targets (AOT intel_gpu_bmg_g21,intel_gpu_bmg_g31 default; spir64 for JIT)")

# XeMaya: STRATA_SYCL_NO_ONEMKL=ON is the free build. It must actually remove the oneMKL
# dependency (U3): engine/src/nemochonk/sycl/CMakeLists.txt then compiles
# cublas_compat_free.cpp (vendored SYCL fallback GEMM, no oneMKL headers or libraries)
# instead of cublas_compat.cpp, and nc_mmproj.hpp uses its own CPU SGEMM fallback
# instead of MKL's cblas_sgemm. OFF (default) keeps the upstream oneMKL path unchanged.
option(STRATA_SYCL_NO_ONEMKL
  "Build without oneMKL (free mode): use the vendored SYCL fallback GEMM" OFF)

# XeMaya: the floating-point-model flag spelling is compiler-specific. icpx accepts
# -fp-model=precise and rejects the clang spelling; intel/llvm clang++ does the opposite
# (it errors with "unknown argument '-fp-model=precise'"). Probe at configure time rather
# than guessing from the compiler path: the -fp-model probe result also identifies an
# icpx-like driver for the -qmkl=sequential gate in the sycl/ CMakeLists (icpx production
# builds keep -fp-model=precise, so their compile flags are unchanged).
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-fp-model=precise" NEMOCHONK_CXX_ACCEPTS_FP_MODEL)
if(NEMOCHONK_CXX_ACCEPTS_FP_MODEL)
  set(NEMOCHONK_FP_MODEL_FLAG "-fp-model=precise")
  set(NEMOCHONK_COMPILER_IS_ICPX_LIKE ON)
else()
  check_cxx_compiler_flag("-ffp-model=precise" NEMOCHONK_CXX_ACCEPTS_FFP_MODEL)
  if(NOT NEMOCHONK_CXX_ACCEPTS_FFP_MODEL)
    message(FATAL_ERROR
      "strata-nemochonk: neither -fp-model=precise (icpx) nor -ffp-model=precise "
      "(clang++) is accepted by ${CMAKE_CXX_COMPILER}")
  endif()
  set(NEMOCHONK_FP_MODEL_FLAG "-ffp-model=precise")
  set(NEMOCHONK_COMPILER_IS_ICPX_LIKE OFF)
endif()

# --- strata_includes: upstream engine/sycl/CMakeLists.txt (include dirs only in effect here) ---
add_library(strata_includes INTERFACE)
target_include_directories(strata_includes INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/engine/sycl/include
  ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
target_compile_options(strata_includes INTERFACE -Wall -Wextra)

# --- strata_spec: upstream engine/cmake/backends/cpu.cmake, reduced to the linked TU ---
add_library(strata_spec STATIC ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/spec/suffix_drafter.cpp)
target_link_libraries(strata_spec PUBLIC strata_includes)

# --- strata_quant: upstream engine/cmake/backends/quant.cmake, x86 branch verbatim ---
set(_sq ${CMAKE_CURRENT_SOURCE_DIR}/engine)
add_library(strata_quant STATIC
  ${_sq}/src/quant/types.cpp ${_sq}/src/quant/isa.cpp ${_sq}/src/quant/dispatch.cpp
  ${_sq}/src/quant/selfcheck.cpp ${_sq}/src/quant/act_ref.cpp ${_sq}/src/quant/dot_generic.cpp
  ${_sq}/src/quant/dequant.cpp
  ${_sq}/src/quant/x86/dot_avx2.cpp ${_sq}/src/quant/x86/act_avx2.cpp
  ${_sq}/src/quant/x86/dot_avx.cpp ${_sq}/src/quant/x86/act_avx.cpp
  ${_sq}/src/quant/x86/dot_avx512.cpp ${_sq}/src/quant/x86/act_avx512.cpp
  ${_sq}/src/quant/sk_dispatch.cpp ${_sq}/src/quant/sk_codecs_base.cpp
  ${_sq}/src/quant/x86/sk_codecs_avx2.cpp ${_sq}/src/quant/x86/sk_codecs_avx512.cpp)
target_include_directories(strata_quant PUBLIC ${_sq}/include PRIVATE ${_sq}/src/quant)
target_compile_definitions(strata_quant PRIVATE STRATA_QUANT_X86_TIERS=1 STRATA_SK_X86_TIERS=1)
set_source_files_properties(${_sq}/src/quant/dot_generic.cpp ${_sq}/src/quant/act_ref.cpp
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_source_files_properties(${_sq}/src/quant/sk_codecs_base.cpp PROPERTIES
  COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
set_source_files_properties(${_sq}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties(${_sq}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
set_source_files_properties(${_sq}/src/quant/x86/dot_avx2.cpp ${_sq}/src/quant/x86/act_avx2.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=fast")
set_source_files_properties(${_sq}/src/quant/x86/dot_avx.cpp ${_sq}/src/quant/x86/act_avx.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx;-mno-avx2;-mno-fma;-mno-f16c;-ffp-contract=fast")
set_source_files_properties(${_sq}/src/quant/x86/dot_avx512.cpp ${_sq}/src/quant/x86/act_avx512.cpp PROPERTIES
  COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=fast")

# --- SYCL flags: upstream engine/sycl/CMakeLists.txt essentials ---
add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-fsycl;-fsycl-targets=${NEMOCHONK_SYCL_TARGETS};-fsycl-default-sub-group-size=32;-fsycl-device-code-split=per_kernel;${NEMOCHONK_FP_MODEL_FLAG};-Wno-unused-parameter>")
add_link_options(-fsycl -fsycl-targets=${NEMOCHONK_SYCL_TARGETS})
# XeMaya: icpx spells the Arc AOT targets intel_gpu_bmg_g21 / intel_gpu_lnl_* while upstream's
# STRATA_AOT list is unprefixed (bmg-g31, lnl-*); strip the intel_gpu_ prefix from each target so
# the upstream ^(bmg|lnl) match fires for both spellings (N2-Q1). spir64 never matches, and a
# list containing spir64 keeps the no-XMX behaviour unchanged.
string(REGEX REPLACE "intel_gpu_" "" _nemochonk_xmx_targets "${NEMOCHONK_SYCL_TARGETS}")
if(_nemochonk_xmx_targets MATCHES "^(bmg|lnl)" AND NOT _nemochonk_xmx_targets MATCHES "spir64")
  add_compile_definitions(STRATA_XMX_SG16=1)
endif()
unset(_nemochonk_xmx_targets)

# Engine version for NEMOCHONK_VERSION: upstream reads engine/CMakeLists.txt; here it is the project version.
set(NEMOCHONK_SYCL_VERSION "${PROJECT_VERSION}" CACHE STRING "" FORCE)

add_subdirectory(engine/src/nemochonk/sycl)
# Put the program at the build root, where tools/xemaya/build_nemochonk.sh expects it (upstream's
# full-engine build leaves it in the sycl/ subdirectory of that build tree).
set_target_properties(strata-nemochonk PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
