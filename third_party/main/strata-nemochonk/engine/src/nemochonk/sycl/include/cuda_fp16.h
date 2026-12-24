#pragma once
#include <sycl/sycl.hpp>
#ifndef NC_NV_HALF_DEFINED
using __half = sycl::half;
#define NC_NV_HALF_DEFINED
#endif
