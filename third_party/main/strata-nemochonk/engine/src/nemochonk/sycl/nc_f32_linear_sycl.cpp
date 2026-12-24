// F32 dense-linear path for the SYCL port (router gates and the small indexer
// projection are stored as GGUF F32 in UD-Q8_K_XL).  Everything else stays on
// the BF16/MXFP4 paths; K-quant GPU kernels are still stubs.
#include "nc_sycl_compat.hpp"
#include "nc_kernels_sycl.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

namespace {

template <typename OutT> class nc_f32_gemv_kname;
template <typename OutT>
void launch_f32_gemv(const __nv_bfloat16* A, const float* W, OutT* C,
                     int M, int N, int K, dpct::queue_ptr stream) {
    if (M <= 0 || N <= 0) return;
    dim3 grid((N + 3) / 4);
    nc_q(stream)->parallel_for<nc_f32_gemv_kname<OutT>>(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 128), sycl::range<3>(1, 1, 128)),
        [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
            const int warp_id = it.get_local_id(2) >> 5;
            const int lane = it.get_local_id(2) & 31;
            const int row = it.get_group(2) * 4 + warp_id;
            if (row >= N) return;
            auto sg = it.get_sub_group();
            const int K4 = K >> 2;
            const int Ktail = K & 3;
            const float4* wr = reinterpret_cast<const float4*>(W + (int64_t)row * K);
            float acc[6] = {0, 0, 0, 0, 0, 0};
            for (int i = lane; i < K4; i += 32) {
                const float4 wv = wr[i];
                for (int m = 0; m < 6; ++m) {
                    if (m >= M) break;
                    const uint2 av = *reinterpret_cast<const uint2*>(
                        A + (int64_t)m * K + i * 4);
                    __nv_bfloat16 ab[4];
                    memcpy(ab, &av, 8);
                    float s = acc[m];
                    s = sycl::fma(static_cast<float>(ab[0]), wv.x(), s);
                    s = sycl::fma(static_cast<float>(ab[1]), wv.y(), s);
                    s = sycl::fma(static_cast<float>(ab[2]), wv.z(), s);
                    s = sycl::fma(static_cast<float>(ab[3]), wv.w(), s);
                    acc[m] = s;
                }
            }
            if (Ktail && lane == 0) {
                for (int m = 0; m < 6; ++m) {
                    if (m >= M) break;
                    float s = acc[m];
                    for (int j = K4 * 4; j < K; ++j)
                        s = sycl::fma(static_cast<float>(A[(int64_t)m * K + j]),
                                      W[(int64_t)row * K + j], s);
                    acc[m] = s;
                }
            }
            for (int m = 0; m < 6; ++m) {
                if (m >= M) break;
                float s = acc[m];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    s += dpct::experimental::permute_sub_group_by_xor(
                        0xFFFFFFFFu, sg, s, off);
                if (lane == 0) {
                    if constexpr (sizeof(OutT) == 4)
                        C[(int64_t)m * N + row] = static_cast<OutT>(s);
                    else
                        C[(int64_t)m * N + row] = static_cast<OutT>(s);
                }
            }
        });
}

class nc_bf16_to_f32_kname;
void launch_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, dpct::queue_ptr stream) {
    if (n <= 0) return;
    nc_q(stream)->parallel_for<nc_bf16_to_f32_kname>(
        sycl::nd_range<3>(sycl::range<3>(1, 1, (n + 255) / 256) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> it) {
            const int64_t i = (int64_t)it.get_group(2) * it.get_local_range(2) +
                              it.get_local_id(2);
            if (i < n) out[i] = static_cast<float>(in[i]);
        });
}

class nc_f32_to_bf16_kname;
void launch_f32_to_bf16(const float* in, __nv_bfloat16* out, int64_t n, dpct::queue_ptr stream) {
    if (n <= 0) return;
    nc_q(stream)->parallel_for<nc_f32_to_bf16_kname>(
        sycl::nd_range<3>(sycl::range<3>(1, 1, (n + 255) / 256) * sycl::range<3>(1, 1, 256),
                          sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> it) {
            const int64_t i = (int64_t)it.get_group(2) * it.get_local_range(2) +
                              it.get_local_id(2);
            if (i < n) out[i] = __nv_bfloat16(in[i]);
        });
}

}  // namespace

void nc_kquant_linear(cublasHandle_t handle, const __nv_bfloat16* A,
                      const uint8_t* /*A_act_img*/, const NcLinearWeight& W,
                      __nv_bfloat16* C, int M, __nv_bfloat16* deq_scratch,
                      uint8_t* /*act_scratch*/, dpct::queue_ptr stream,
                      size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype != NcQuantType::F32) {
        std::fprintf(stderr, "[nc-sycl] GPU dense quant=%s is not ported (BF16/F32 only)\n",
                     nc_qtype_name(W.qtype));
        std::fflush(stderr);
        std::abort();
    }
    const float* Wf = reinterpret_cast<const float*>(W.raw);
    if (M <= 6) {
        for (int m = 0; m < M; m += 6) {
            const int mc = (M - m < 6) ? (M - m) : 6;
            launch_f32_gemv<__nv_bfloat16>(A + (int64_t)m * K, Wf, C + (int64_t)m * N,
                                           mc, N, K, stream);
        }
        return;
    }
    const size_t need_f32 = (size_t)2 * (size_t)M * ((size_t)K + (size_t)N);
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
        for (int m = 0; m < M; m += 6) {
            const int mc = (M - m < 6) ? (M - m) : 6;
            launch_f32_gemv<__nv_bfloat16>(A + (int64_t)m * K, Wf, C + (int64_t)m * N,
                                           mc, N, K, stream);
        }
        return;
    }
    float* a_f32 = reinterpret_cast<float*>(deq_scratch);
    float* c_f32 = a_f32 + (int64_t)M * K;
    launch_bf16_to_f32(A, a_f32, (int64_t)M * K, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                 Wf, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                                 c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT), "nc_kquant_linear F32");
    launch_f32_to_bf16(c_f32, C, (int64_t)M * N, stream);
}

void nc_kquant_linear_f32(cublasHandle_t handle, const __nv_bfloat16* A,
                          const uint8_t* /*A_act_img*/, const NcLinearWeight& W,
                          float* C, int M, __nv_bfloat16* deq_scratch,
                          uint8_t* /*act_scratch*/, dpct::queue_ptr stream,
                          size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype != NcQuantType::F32) {
        std::fprintf(stderr, "[nc-sycl] GPU dense quant=%s is not ported (BF16/F32 only)\n",
                     nc_qtype_name(W.qtype));
        std::fflush(stderr);
        std::abort();
    }
    const float* Wf = reinterpret_cast<const float*>(W.raw);
    if (M <= 6) {
        for (int m = 0; m < M; m += 6) {
            const int mc = (M - m < 6) ? (M - m) : 6;
            launch_f32_gemv<float>(A + (int64_t)m * K, Wf, C + (int64_t)m * N,
                                   mc, N, K, stream);
        }
        return;
    }
    const size_t need_f32 = (size_t)2 * (size_t)M * (size_t)K;
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
        for (int m = 0; m < M; m += 6) {
            const int mc = (M - m < 6) ? (M - m) : 6;
            launch_f32_gemv<float>(A + (int64_t)m * K, Wf, C + (int64_t)m * N,
                                   mc, N, K, stream);
        }
        return;
    }
    float* a_f32 = reinterpret_cast<float*>(deq_scratch);
    launch_bf16_to_f32(A, a_f32, (int64_t)M * K, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                                 Wf, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                                 C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                 CUBLAS_GEMM_DEFAULT), "nc_kquant_linear_f32 F32");
}

}  // namespace strata::nemochonk
