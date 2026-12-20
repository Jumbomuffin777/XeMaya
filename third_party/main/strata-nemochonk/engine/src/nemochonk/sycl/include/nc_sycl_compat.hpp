// Shared compatibility definitions for the SYCL build of strata-nemochonk.
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

// The CUDA sources spell the BF16/half types __nv_bfloat16 / __half.  In the
// SYCL port they are the native SYCL types (same 2-byte representation), so
// both migrated kernels and host-side pointer arithmetic keep working.
#ifndef NC_NV_BF16_DEFINED
using __nv_bfloat16 = sycl::ext::oneapi::bfloat16;
#define NC_NV_BF16_DEFINED
#endif
#ifndef NC_NV_HALF_DEFINED
using __half = sycl::half;
#define NC_NV_HALF_DEFINED
#endif

// CUDA vector aliases used by the migrated kernels.
using float2 = sycl::float2;
using float4 = sycl::float4;
using int2 = sycl::int2;
using int4 = sycl::int4;
using uint2 = sycl::uint2;
using uint4 = sycl::uint4;
using short2 = sycl::short2;
using ushort2 = sycl::ushort2;
using uchar4 = sycl::uchar4;
using char4 = sycl::char4;
using dim3 = dpct::dim3;

template <typename T>
inline T __ldg(const T* p) { return *p; }

#include "cublas_v2.h"
#include "strata/sycl_queue.hpp"
#include "nc_cuda_compat.hpp"

namespace strata::nemochonk::syclone {
inline dpct::queue_ptr queue_of(dpct::queue_ptr s) { return s ? s : &dpct::get_in_order_queue(); }
}
