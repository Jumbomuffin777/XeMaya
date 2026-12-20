// cuBLAS compatibility implementation on oneMKL / SYCL.
#include "nc_sycl_compat.hpp"

#include <dpct/blas_utils.hpp>
#include <iostream>

struct nc_cublas_handle {
    dpct::blas::descriptor desc;
};

static dpct::library_data_t nc_to_lib_data(cudaDataType_t t) {
    switch (t) {
        case CUDA_R_16F: return dpct::library_data_t::real_half;
        case CUDA_R_16BF: return dpct::library_data_t::real_bfloat16;
        case CUDA_R_32F: return dpct::library_data_t::real_float;
        case CUDA_R_64F: return dpct::library_data_t::real_double;
        case CUDA_R_8I: return dpct::library_data_t::real_int8;
        default: return dpct::library_data_t::real_float;
    }
}

static oneapi::mkl::transpose nc_to_trans(cublasOperation_t op) {
    switch (op) {
        case CUBLAS_OP_T: return oneapi::mkl::transpose::trans;
        case CUBLAS_OP_C: return oneapi::mkl::transpose::conjtrans;
        default: return oneapi::mkl::transpose::nontrans;
    }
}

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
    handle->desc.set_queue(stream ? stream : &dpct::get_in_order_queue());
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
    try {
        dpct::blas::gemm(&handle->desc, nc_to_trans(transa), nc_to_trans(transb),
                         m, n, k, alpha, A, nc_to_lib_data(Atype), lda,
                         B, nc_to_lib_data(Btype), ldb, beta,
                         C, nc_to_lib_data(Ctype), ldc,
                         dpct::blas::compute_type::f32);
        return CUBLAS_STATUS_SUCCESS;
    } catch (const sycl::exception& ex) {
        std::fprintf(stderr, "[nc] oneMKL GEMM failed: %s\n", ex.what());
        return CUBLAS_STATUS_EXECUTION_FAILED;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[nc] GEMM failed: %s\n", ex.what());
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
    try {
        auto& q = handle->desc.get_queue();
        const float a = *alpha;
        const float b = *beta;
        const auto ta = nc_to_trans(transa);
        const auto tb = nc_to_trans(transb);
        if (batchCount <= 0) return CUBLAS_STATUS_SUCCESS;
        oneapi::mkl::blas::column_major::gemm_batch(
            q, ta, tb, (std::int64_t)m, (std::int64_t)n, (std::int64_t)k,
            a, A, (std::int64_t)lda, (std::int64_t)strideA,
            B, (std::int64_t)ldb, (std::int64_t)strideB,
            b, C, (std::int64_t)ldc, (std::int64_t)strideC,
            (std::int64_t)batchCount);
        return CUBLAS_STATUS_SUCCESS;
    } catch (const sycl::exception& ex) {
        std::fprintf(stderr, "[nc] oneMKL SGEMM batched failed: %s\n", ex.what());
        return CUBLAS_STATUS_EXECUTION_FAILED;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[nc] SGEMM batched failed: %s\n", ex.what());
        return CUBLAS_STATUS_EXECUTION_FAILED;
    }
}
