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

add_executable(strata-nemochonk
  ${_nc_root}/nc_main.cpp
  nc_engine_sycl.cpp
  nc_kernels_sycl.cpp
  cublas_compat.cpp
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
  target_compile_options(strata-nemochonk PRIVATE -qmkl=sequential)
  target_link_options(strata-nemochonk PRIVATE -qmkl=sequential)
endif()
if(COMMAND strata_utf8_manifest)
  strata_utf8_manifest(strata-nemochonk)
endif()
