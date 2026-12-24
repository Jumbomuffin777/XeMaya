#pragma once
#include <sycl/sycl.hpp>
#ifndef NC_NV_BF16_DEFINED
using __nv_bfloat16 = sycl::ext::oneapi::bfloat16;
#define NC_NV_BF16_DEFINED
#endif
