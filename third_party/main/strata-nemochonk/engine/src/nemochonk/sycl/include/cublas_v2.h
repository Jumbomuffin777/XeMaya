// Minimal cuBLAS compatibility layer for the SYCL port of strata-nemochonk.
// Only the calls the engine uses are provided; the BF16/FP32 GEMMs run through
// oneMKL BLAS via dpct::blas (the same path the main Strata SYCL engine uses).
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

enum cublasStatus_t {
    CUBLAS_STATUS_SUCCESS = 0,
    CUBLAS_STATUS_NOT_INITIALIZED = 1,
    CUBLAS_STATUS_ALLOC_FAILED = 3,
    CUBLAS_STATUS_INVALID_VALUE = 7,
    CUBLAS_STATUS_ARCH_MISMATCH = 8,
    CUBLAS_STATUS_EXECUTION_FAILED = 13,
    CUBLAS_STATUS_INTERNAL_ERROR = 14,
    CUBLAS_STATUS_NOT_SUPPORTED = 15,
};

enum cublasOperation_t {
    CUBLAS_OP_N = 0,
    CUBLAS_OP_T = 1,
    CUBLAS_OP_C = 2,
};

// Values only need to be distinct and recognised by cublas_compat.cpp.
enum cudaDataType_t {
    CUDA_R_16F = 0,
    CUDA_R_32F = 1,
    CUDA_R_64F = 2,
    CUDA_R_16BF = 3,
    CUDA_R_8I = 4,
};

enum cublasComputeType_t {
    CUBLAS_COMPUTE_16F = 0,
    CUBLAS_COMPUTE_32F = 1,
    CUBLAS_COMPUTE_64F = 2,
    CUBLAS_COMPUTE_32I = 3,
};

enum cublasMathMode_t { CUBLAS_DEFAULT_MATH = 0, CUBLAS_TENSOR_OP_MATH = 1 };

enum cublasGemmAlgo_t {
    CUBLAS_GEMM_DEFAULT = 0,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP = 1,
};

struct nc_cublas_handle;
typedef nc_cublas_handle* cublasHandle_t;

cublasStatus_t cublasCreate(cublasHandle_t* handle);
cublasStatus_t cublasDestroy(cublasHandle_t handle);
cublasStatus_t cublasSetStream(cublasHandle_t handle, dpct::queue_ptr stream);
cublasStatus_t cublasSetMathMode(cublasHandle_t handle, int mode);
cublasStatus_t cublasGemmEx(cublasHandle_t handle,
                            cublasOperation_t transa, cublasOperation_t transb,
                            int m, int n, int k,
                            const void* alpha,
                            const void* A, cudaDataType_t Atype, int lda,
                            const void* B, cudaDataType_t Btype, int ldb,
                            const void* beta,
                            void* C, cudaDataType_t Ctype, int ldc,
                            cublasComputeType_t computeType,
                            cublasGemmAlgo_t algo);
cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle,
                                         cublasOperation_t transa, cublasOperation_t transb,
                                         int m, int n, int k,
                                         const float* alpha,
                                         const float* A, int lda, long long strideA,
                                         const float* B, int ldb, long long strideB,
                                         const float* beta,
                                         float* C, int ldc, long long strideC,
                                         int batchCount);
