// Stubs for the K-quant / Strata S_K GPU kernels that the Q8 (BF16 + MXFP4)
// path never calls.  Keeping them out keeps the first SYCL port small; a call
// aborts with a clear message instead of silently producing wrong output.
#include "nc_sycl_compat.hpp"
#include "nc_kernels_sycl.hpp"

#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

static void nc_unsupported_gpu_kquant(const char* what) {
    std::fprintf(stderr, "[nc-sycl] GPU K-quant path '%s' is not ported; use a BF16/MXFP4 GGUF\n", what);
    std::fflush(stderr);
    std::abort();
}

void nc_quant_bf16_to_act_img(const __nv_bfloat16*, uint8_t*, int, int, dpct::queue_ptr) {
    nc_unsupported_gpu_kquant("nc_quant_bf16_to_act_img");
}

void nc_dequant_to_bf16(NcQuantType, const uint8_t*, __nv_bfloat16*, int64_t, dpct::queue_ptr) {
    nc_unsupported_gpu_kquant("nc_dequant_to_bf16");
}

void nc_dequant_to_f16(NcQuantType, const uint8_t*, __half*, int64_t, dpct::queue_ptr) {
    nc_unsupported_gpu_kquant("nc_dequant_to_f16");
}

void nc_dequant_to_f32(NcQuantType, const uint8_t*, float*, int64_t, dpct::queue_ptr) {
    nc_unsupported_gpu_kquant("nc_dequant_to_f32");
}

void nc_kquant_experts_gpu_batched(NcQuantType, NcQuantType,
                                   const __nv_bfloat16*, int,
                                   const uint8_t* const*, const uint8_t* const*,
                                   const int32_t*, const float*,
                                   __nv_bfloat16*, uint8_t*, uint8_t*, float*,
                                   int, int, int, float, dpct::queue_ptr, const uint8_t*) {
    nc_unsupported_gpu_kquant("nc_kquant_experts_gpu_batched");
}

void nc_kquant_experts_gpu_grouped(NcQuantType, NcQuantType,
                                   const __nv_bfloat16*, int,
                                   const GpuExpertGroup*, int, int,
                                   const int32_t*, const float*,
                                   __nv_bfloat16*, uint8_t*, uint8_t*, uint8_t*, float*,
                                   int, int, float, dpct::queue_ptr) {
    nc_unsupported_gpu_kquant("nc_kquant_experts_gpu_grouped");
}

}  // namespace strata::nemochonk
