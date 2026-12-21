# SYCL (Intel Arc / oneAPI) port of strata-nemochonk for the Mistral 5 NemoChonk architecture.
get_filename_component(_nc_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(NEMOCHONK_SYCL_VERSION "" CACHE STRING "override engine version (empty: read engine/CMakeLists.txt)")
if(NOT NEMOCHONK_SYCL_VERSION)
  file(READ "${_nc_root}/../../CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(NEMOCHONK_SYCL_VERSION "${CMAKE_MATCH_1}")
endif()
if(NOT NEMOCHONK_SYCL_VERSION)
  set(NEMOCHONK_SYCL_VERSION "0.1.83")
endif()

# XeMaya: free mode (STRATA_SYCL_NO_ONEMKL=ON, declared in the root CMakeLists)
# compiles the vendored fallback GEMM TU instead of the oneMKL cublas_compat.cpp,
# so the free build needs no oneMKL headers or libraries anywhere (the flag-only
# behaviour this replaces left the unconditional oneMKL TU in place).
if(STRATA_SYCL_NO_ONEMKL)
  set(_nc_cublas_src cublas_compat_free.cpp)
else()
  set(_nc_cublas_src cublas_compat.cpp)
endif()

add_executable(strata-nemochonk
  ${_nc_root}/nc_main.cpp
  nc_engine_sycl.cpp
  nc_kernels_sycl.cpp
  ${_nc_cublas_src}
  nc_kquant_stubs.cpp
  nc_f32_linear_sycl.cpp
  nc_mxfp4_xmx_sycl.cpp
  ${_nc_root}/nc_cpu_mxfp4.cpp
  ${_nc_root}/nc_cpu_mxfp4_avx2.cpp
)
target_compile_definitions(strata-nemochonk PRIVATE
  NEMOCHONK_SYCL=1
  STRATA_USE_SYCL=1
  NC_HAVE_AVX2_TU=1
  NEMOCHONK_VERSION="${NEMOCHONK_SYCL_VERSION}")
if(STRATA_SYCL_NO_ONEMKL)
  # XeMaya: also switches nc_mmproj.hpp's CPU path off <mkl.h>/cblas_sgemm.
  target_compile_definitions(strata-nemochonk PRIVATE NC_SYCL_NO_ONEMKL=1)
endif()
target_include_directories(strata-nemochonk BEFORE PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}"
  "${_nc_root}"
  "${_nc_root}/../quant"
  "${_nc_root}/../.."
)
target_link_libraries(strata-nemochonk PRIVATE strata_includes strata_spec strata_quant Threads::Threads)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set_source_files_properties(${_nc_root}/nc_cpu_mxfp4.cpp PROPERTIES
    COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
  set_source_files_properties(${_nc_root}/nc_cpu_mxfp4_avx2.cpp PROPERTIES
    COMPILE_OPTIONS "-O3;-mavx2;-mfma;-mf16c")
endif()
if(NOT STRATA_SYCL_NO_ONEMKL)
  if(NEMOCHONK_COMPILER_IS_ICPX_LIKE)
    # XeMaya: icpx only (identified by the -fp-model=precise probe in the root
    # CMakeLists). Unchanged from upstream: production icpx flags stay as they were.
    target_compile_options(strata-nemochonk PRIVATE -qmkl=sequential)
    target_link_options(strata-nemochonk PRIVATE -qmkl=sequential)
  else()
    # XeMaya: clang++ (intel/llvm, contrib) has no -qmkl driver flag, so link MKL
    # explicitly -- the same component set the U2 -qmkl wrapper emulated
    # (mkl_sycl_blas/lapack for the dpct BLAS calls, sequential ILP64 CPU BLAS for
    # nc_mmproj.hpp's cblas_sgemm). A missing MKL is a configure FATAL, never a
    # silent wrong link; free builds use -DSTRATA_SYCL_NO_ONEMKL=ON instead.
    set(_nc_mkl_hints "")
    if(DEFINED ENV{MKLROOT})
      list(APPEND _nc_mkl_hints "$ENV{MKLROOT}")
    endif()
    if(DEFINED ENV{ONEAPI_ROOT})
      list(APPEND _nc_mkl_hints "$ENV{ONEAPI_ROOT}/mkl/latest" "$ENV{ONEAPI_ROOT}/mkl" "$ENV{ONEAPI_ROOT}")
    endif()
    list(APPEND _nc_mkl_hints "/opt/intel/oneapi/mkl/latest" "/opt/intel/oneapi/mkl" "/opt/intel/oneapi")
    get_filename_component(_nc_cxx_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(_nc_tc_root "${_nc_cxx_dir}/.." ABSOLUTE)
    list(APPEND _nc_mkl_hints "${_nc_tc_root}" "${_nc_tc_root}/..")
    unset(_nc_cxx_dir)
    find_path(NEMOCHONK_MKL_INCLUDE_DIR NAMES mkl.h oneapi/mkl.hpp
      HINTS ${_nc_mkl_hints}
      PATH_SUFFIXES include mkl/latest/include mkl/include)
    if(NOT NEMOCHONK_MKL_INCLUDE_DIR)
      message(FATAL_ERROR
        "strata-nemochonk: oneMKL headers (mkl.h / oneapi/mkl.hpp) not found for "
        "the contrib clang++ build. Install oneAPI MKL (or set MKLROOT / ONEAPI_ROOT), "
        "or configure with -DSTRATA_SYCL_NO_ONEMKL=ON for the free build.")
    endif()
    set(_nc_mkl_libs "")
    foreach(_nc_mkl_lib mkl_sycl_blas mkl_sycl_lapack mkl_core mkl_intel_ilp64 mkl_sequential)
      find_library(NEMOCHONK_MKL_LIB_${_nc_mkl_lib} NAMES ${_nc_mkl_lib}
        HINTS ${_nc_mkl_hints} ${NEMOCHONK_MKL_INCLUDE_DIR}/..
        PATH_SUFFIXES lib lib/intel64 mkl/latest/lib mkl/lib)
      if(NOT NEMOCHONK_MKL_LIB_${_nc_mkl_lib})
        message(FATAL_ERROR
          "strata-nemochonk: oneMKL library lib${_nc_mkl_lib} not found for the "
          "contrib clang++ build (looked under: ${_nc_mkl_hints}). Install oneAPI "
          "MKL (or set MKLROOT / ONEAPI_ROOT), or configure with "
          "-DSTRATA_SYCL_NO_ONEMKL=ON for the free build.")
      endif()
      list(APPEND _nc_mkl_libs ${NEMOCHONK_MKL_LIB_${_nc_mkl_lib}})
    endforeach()
    target_include_directories(strata-nemochonk PRIVATE ${NEMOCHONK_MKL_INCLUDE_DIR})
    target_link_libraries(strata-nemochonk PRIVATE ${_nc_mkl_libs})
    unset(_nc_mkl_hints)
    unset(_nc_mkl_libs)
    unset(_nc_tc_root)
  endif()
endif()
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-nemochonk)
endif()
