// SPDX-FileCopyrightText: 2026 the XeMaya contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// XeMaya: free-mode (STRATA_SYCL_NO_ONEMKL=ON) replacement for cublas_compat.cpp.
//
// The upstream TU hard-calls oneMKL BLAS through dpct::blas and only compiles
// and links with oneMKL headers/libraries present. This file provides the same
// cublas_v2.h entry points with no oneMKL include or link at all: a straightforward
// tiled SYCL GEMM (16x16 output tiles, K in 16-wide slabs staged through local
// memory) accumulating in float. Column-major semantics match cublasGemmEx and
// oneMKL's column_major::gemm_batch exactly:
//
//   C(m x n) = alpha * op(A)(m x k) * op(B)(k x n) + beta * C
//
// with op() = transpose for CUBLAS_OP_T/C (all element types here are real, so
// conjtrans == transpose) and identity for CUBLAS_OP_N. alpha/beta are host
// float scalars at every engine call site (the dpct wrapper copies them the
// same way), so they are dereferenced on the host. Only the dtype combinations
// the engine actually calls are instantiated (BF16/FP16/F32 inputs, BF16/FP16/
// F32 outputs, CUBLAS_COMPUTE_32F accumulation); anything else returns
// CUBLAS_STATUS_NOT_SUPPORTED instead of silently computing the wrong thing.
//
// Numerics: the K accumulation order (sequential over 16-wide slabs, float
// throughout) differs from oneMKL's blocked/vectorised order, so free-mode
// results are correct to float accumulation error but not bit-identical to
// the oneMKL path. Correctness over speed is the point of this fallback;
// the contrib icpx/clang++ oneMKL path above stays the production path.
#include "nc_sycl_compat.hpp"

#include <cstdio>

struct nc_cublas_handle {
    sycl::queue* queue = nullptr;
};

namespace {

// XeMaya: element access under cuBLAS column-major layout. op(A) is m x k and
// op(B) is k x n; when transposed, the stored matrix swaps its dimensions.
template <typename T>
inline float nc_fb_a_elem(const T* a, bool trans_a, int lda, int i, int k) {
    return trans_a ? static_cast<float>(a[(std::size_t)i * lda + k])
                   : static_cast<float>(a[(std::size_t)k * lda + i]);
}

template <typename T>
inline float nc_fb_b_elem(const T* b, bool trans_b, int ldb, int k, int j) {
    return trans_b ? static_cast<float>(b[(std::size_t)k * ldb + j])
                   : static_cast<float>(b[(std::size_t)j * ldb + k]);
}

template <typename A_t, typename B_t, typename C_t>
class nc_free_gemm_kernel;

template <typename A_t, typename B_t, typename C_t>
cublasStatus_t nc_fb_launch(sycl::queue& q, bool trans_a, bool trans_b,
                            int m, int n, int k,
                            const A_t* a, int lda, const B_t* b, int ldb,
                            C_t* c, int ldc, float alpha, float beta) {
    if (m <= 0 || n <= 0) return CUBLAS_STATUS_SUCCESS;
    if (k < 0 || lda <= 0 || ldb <= 0 || ldc <= 0) return CUBLAS_STATUS_INVALID_VALUE;
    constexpr int tm = 16, tn = 16, tk = 16;
    const sycl::range<2> global(((n + tn - 1) / tn) * tn, ((m + tm - 1) / tm) * tm);
    const sycl::range<2> local(tn, tm);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 2> tile_a(sycl::range<2>(tm, tk), h);
        sycl::local_accessor<float, 2> tile_b(sycl::range<2>(tk, tn), h);
        h.parallel_for<dpct_kernel_name<nc_free_gemm_kernel<A_t, B_t, C_t>>>(
            sycl::nd_range<2>(global, local),
            [=](sycl::nd_item<2> it) {
                const int col = (int)it.get_global_id(0);
                const int row = (int)it.get_global_id(1);
                const int lc = (int)it.get_local_id(0);
                const int lr = (int)it.get_local_id(1);
                float acc = 0.0f;
                for (int k0 = 0; k0 < k; k0 += tk) {
                    tile_a[lr][lc] = (row < m && k0 + lc < k)
                                         ? nc_fb_a_elem(a, trans_a, lda, row, k0 + lc)
                                         : 0.0f;
                    tile_b[lr][lc] = (k0 + lr < k && col < n)
                                         ? nc_fb_b_elem(b, trans_b, ldb, k0 + lr, col)
                                         : 0.0f;
                    sycl::group_barrier(it.get_group());
                    if (row < m && col < n) {
                        for (int t = 0; t < tk; ++t) acc += tile_a[lr][t] * tile_b[t][lc];
                    }
                    sycl::group_barrier(it.get_group());
                }
                if (row < m && col < n) {
                    const std::size_t idx = (std::size_t)col * ldc + row;
                    const float prev = (beta != 0.0f) ? static_cast<float>(c[idx]) : 0.0f;
                    c[idx] = static_cast<C_t>(alpha * acc + beta * prev);
                }
            });
    });
    return CUBLAS_STATUS_SUCCESS;
}

inline bool nc_fb_trans(cublasOperation_t op) { return op != CUBLAS_OP_N; }

inline float nc_fb_scalar(const void* p, float fallback) {
    return p ? *static_cast<const float*>(p) : fallback;
}

} // namespace

cublasStatus_t cublasCreate(cublasHandle_t* handle) {
    if (!handle) return CUBLAS_STATUS_INVALID_VALUE;
    try {
        *handle = new nc_cublas_handle();
        return CUBLAS_STATUS_SUCCESS;
    } catch (...) {
        *handle = nullptr;
        return CUBLAS_STATUS_ALLOC_FAILED;
    }
}

cublasStatus_t cublasDestroy(cublasHandle_t handle) {
    delete handle;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetStream(cublasHandle_t handle, dpct::queue_ptr stream) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    handle->queue = stream ? stream : &dpct::get_in_order_queue();
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasSetMathMode(cublasHandle_t, int) {
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t cublasGemmEx(cublasHandle_t handle,
                            cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k,
                            const void* alpha,
                            const void* A, cudaDataType_t Atype, int lda,
                            const void* B, cudaDataType_t Btype, int ldb,
                            const void* beta,
                            void* C, cudaDataType_t Ctype, int ldc,
                            cublasComputeType_t computeType,
                            cublasGemmAlgo_t) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (computeType != CUBLAS_COMPUTE_32F) return CUBLAS_STATUS_NOT_SUPPORTED;
    const float a_s = nc_fb_scalar(alpha, 1.0f);
    const float b_s = nc_fb_scalar(beta, 0.0f);
    const bool ta = nc_fb_trans(transa), tb = nc_fb_trans(transb);
    sycl::queue& q = handle->queue ? *handle->queue : dpct::get_in_order_queue();
    try {
        if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_16BF) {
            return nc_fb_launch<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16>(
                q, ta, tb, m, n, k,
                static_cast<const __nv_bfloat16*>(A), lda,
                static_cast<const __nv_bfloat16*>(B), ldb,
                static_cast<__nv_bfloat16*>(C), ldc, a_s, b_s);
        }
        if (Atype == CUDA_R_16BF && Btype == CUDA_R_16BF && Ctype == CUDA_R_32F) {
            return nc_fb_launch<__nv_bfloat16, __nv_bfloat16, float>(
                q, ta, tb, m, n, k,
                static_cast<const __nv_bfloat16*>(A), lda,
                static_cast<const __nv_bfloat16*>(B), ldb,
                static_cast<float*>(C), ldc, a_s, b_s);
        }
        if (Atype == CUDA_R_32F && Btype == CUDA_R_32F && Ctype == CUDA_R_32F) {
            return nc_fb_launch<float, float, float>(
                q, ta, tb, m, n, k,
                static_cast<const float*>(A), lda,
                static_cast<const float*>(B), ldb,
                static_cast<float*>(C), ldc, a_s, b_s);
        }
        if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_16F) {
            return nc_fb_launch<__half, __half, __half>(
                q, ta, tb, m, n, k,
                static_cast<const __half*>(A), lda,
                static_cast<const __half*>(B), ldb,
                static_cast<__half*>(C), ldc, a_s, b_s);
        }
        if (Atype == CUDA_R_16F && Btype == CUDA_R_16F && Ctype == CUDA_R_32F) {
            return nc_fb_launch<__half, __half, float>(
                q, ta, tb, m, n, k,
                static_cast<const __half*>(A), lda,
                static_cast<const __half*>(B), ldb,
                static_cast<float*>(C), ldc, a_s, b_s);
        }
        std::fprintf(stderr,
                     "[nc] free-mode fallback GEMM: unsupported dtype combination "
                     "(A=%d B=%d C=%d)\n",
                     (int)Atype, (int)Btype, (int)Ctype);
        return CUBLAS_STATUS_NOT_SUPPORTED;
    } catch (const sycl::exception& ex) {
        std::fprintf(stderr, "[nc] fallback GEMM failed: %s\n", ex.what());
        return CUBLAS_STATUS_EXECUTION_FAILED;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[nc] fallback GEMM failed: %s\n", ex.what());
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}

cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle,
                                         cublasOperation_t transa, cublasOperation_t transb,
                                         int m, int n, int k,
                                         const float* alpha,
                                         const float* A, int lda, long long strideA,
                                         const float* B, int ldb, long long strideB,
                                         const float* beta,
                                         float* C, int ldc, long long strideC,
                                         int batchCount) {
    if (!handle) return CUBLAS_STATUS_NOT_INITIALIZED;
    if (batchCount <= 0) return CUBLAS_STATUS_SUCCESS;
    const float a_s = alpha ? *alpha : 1.0f;
    const float b_s = beta ? *beta : 0.0f;
    const bool ta = nc_fb_trans(transa), tb = nc_fb_trans(transb);
    sycl::queue& q = handle->queue ? *handle->queue : dpct::get_in_order_queue();
    try {
        for (int b = 0; b < batchCount; ++b) {
            const cublasStatus_t st = nc_fb_launch<float, float, float>(
                q, ta, tb, m, n, k,
                A + (std::size_t)b * (std::size_t)strideA, lda,
                B + (std::size_t)b * (std::size_t)strideB, ldb,
                C + (std::size_t)b * (std::size_t)strideC, ldc, a_s, b_s);
            if (st != CUBLAS_STATUS_SUCCESS) return st;
        }
        return CUBLAS_STATUS_SUCCESS;
    } catch (const sycl::exception& ex) {
        std::fprintf(stderr, "[nc] fallback SGEMM batched failed: %s\n", ex.what());
        return CUBLAS_STATUS_EXECUTION_FAILED;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[nc] fallback SGEMM batched failed: %s\n", ex.what());
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}
