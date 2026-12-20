// Small CUDA-runtime compatibility layer for the parts of nc_engine that
// SYCLomatic left as CUDA calls (peer path, stream/event setup, probes).
#pragma once

#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>

using cudaError_t = dpct::err0;
using cudaStream_t = dpct::queue_ptr;
using cudaEvent_t = dpct::event_ptr;
static const dpct::err0 cudaSuccess = 0;
static const dpct::err0 cudaErrorInvalidValue = 1;
static const dpct::err0 cudaErrorMemoryAllocation = 2;
static const dpct::err0 cudaErrorNotReady = 600;
static const dpct::err0 cudaErrorPeerAccessAlreadyEnabled = 704;
static const dpct::err0 cudaErrorNoKernelImageForDevice = 209;

enum cudaMemcpyKind {
    cudaMemcpyHostToHost = 0,
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3,
    cudaMemcpyDefault = 4,
};

enum cudaStreamFlags {
    cudaStreamDefault = 0,
    cudaStreamNonBlocking = 1,
};

enum cudaEventFlags {
    cudaEventDefault = 0,
    cudaEventDisableTiming = 2,
};

enum cudaHostAllocFlags {
    cudaHostAllocDefault = 0,
    cudaHostAllocPortable = 1,
    cudaHostAllocMapped = 2,
    cudaHostAllocWriteCombined = 4,
};

struct cudaDeviceProp {
    char name[256] = {};
    size_t totalGlobalMem = 0;
    int major = 8;
    int minor = 0;
    int multiProcessorCount = 1;
};

inline const char* cudaGetErrorString(dpct::err0) { return "SYCL error"; }

inline cudaError_t cudaGetDeviceCount(int* n) {
    if (!n) return cudaErrorInvalidValue;
    *n = (int)dpct::dev_mgr::instance().device_count();
    return cudaSuccess;
}
inline cudaError_t cudaGetDevice(int* d) {
    if (!d) return cudaErrorInvalidValue;
    *d = (int)dpct::get_current_device_id();
    return cudaSuccess;
}
inline cudaError_t cudaSetDevice(int d) {
    try {
        if (d < 0 || (unsigned)d >= dpct::dev_mgr::instance().device_count()) return cudaErrorInvalidValue;
        dpct::select_device((unsigned)d);
        return cudaSuccess;
    } catch (...) {
        return cudaErrorInvalidValue;
    }
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int d) {
    if (!p) return cudaErrorInvalidValue;
    try {
        auto info = dpct::get_device((unsigned)d).get_device_info();
        std::memset(p, 0, sizeof(*p));
        const char* name = info.get_name();
        if (name) std::strncpy(p->name, name, sizeof(p->name) - 1);
        try { p->totalGlobalMem = info.get_global_mem_size(); } catch (...) {}
        p->major = 8;
        p->minor = 0;
        try { p->multiProcessorCount = info.get_max_compute_units(); } catch (...) {}
        return cudaSuccess;
    } catch (...) {
        return cudaErrorInvalidValue;
    }
}
enum cudaDeviceAttr {
    cudaDevAttrComputeCapabilityMajor = 75,
    cudaDevAttrComputeCapabilityMinor = 76,
    cudaDevAttrMultiProcessorCount = 16,
    cudaDevAttrMaxSharedMemoryPerBlockOptin = 97,
};
inline cudaError_t cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int d) {
    cudaDeviceProp p{};
    cudaError_t e = cudaGetDeviceProperties(&p, d);
    if (e != cudaSuccess) return e;
    if (!v) return cudaErrorInvalidValue;
    switch (a) {
        case cudaDevAttrComputeCapabilityMajor: *v = 8; break;
        case cudaDevAttrComputeCapabilityMinor: *v = 0; break;
        case cudaDevAttrMultiProcessorCount: *v = p.multiProcessorCount; break;
        case cudaDevAttrMaxSharedMemoryPerBlockOptin: *v = 65536; break;
    }
    return cudaSuccess;
}
inline cudaError_t cudaMemGetInfo(size_t* free_b, size_t* total_b) {
    try {
        size_t f = 0, t = 0;
        dpct::get_current_device().get_memory_info(f, t);
        if (free_b) *free_b = f;
        if (total_b) *total_b = t;
        return cudaSuccess;
    } catch (...) {
        if (free_b) *free_b = 0;
        if (total_b) *total_b = 0;
        return cudaErrorInvalidValue;
    }
}

inline dpct::queue_ptr nc_q(dpct::queue_ptr s) {
    return s ? s : &dpct::get_in_order_queue();
}

inline cudaError_t cudaStreamCreate(dpct::queue_ptr* s) {
    if (!s) return cudaErrorInvalidValue;
    try { *s = dpct::get_current_device().create_in_order_queue(false); return cudaSuccess; }
    catch (...) { return cudaErrorMemoryAllocation; }
}
inline cudaError_t cudaStreamCreateWithFlags(dpct::queue_ptr* s, unsigned) { return cudaStreamCreate(s); }
inline cudaError_t cudaStreamDestroy(dpct::queue_ptr) { return cudaSuccess; }  // owned by dpct device manager / process lifetime
inline cudaError_t cudaDeviceSynchronize() {
    try { dpct::get_current_device().queues_wait_and_throw(); return cudaSuccess; } catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaStreamSynchronize(dpct::queue_ptr s) {
    try { nc_q(s)->wait_and_throw(); return cudaSuccess; } catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaStreamWaitEvent(dpct::queue_ptr, dpct::event_ptr ev, unsigned = 0) {
    if (ev) { try { ev->wait(); } catch (...) {} }
    return cudaSuccess;
}

inline cudaError_t cudaEventCreate(dpct::event_ptr* ev) {
    if (!ev) return cudaErrorInvalidValue;
    *ev = new sycl::event{};
    return cudaSuccess;
}
inline cudaError_t cudaEventCreateWithFlags(dpct::event_ptr* ev, unsigned) { return cudaEventCreate(ev); }
inline cudaError_t cudaEventDestroy(dpct::event_ptr ev) { delete ev; return cudaSuccess; }
inline cudaError_t cudaEventRecord(dpct::event_ptr ev, dpct::queue_ptr s) {
    if (!ev) return cudaErrorInvalidValue;
    try {
        sycl::event barrier = nc_q(s)->ext_oneapi_submit_barrier();
        *ev = barrier;
        return cudaSuccess;
    } catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaEventRecord(dpct::event_ptr ev) {
    return cudaEventRecord(ev, &dpct::get_in_order_queue());
}
inline cudaError_t cudaEventSynchronize(dpct::event_ptr ev) {
    if (!ev) return cudaErrorInvalidValue;
    try { ev->wait_and_throw(); return cudaSuccess; } catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaEventQuery(dpct::event_ptr ev) {
    if (!ev) return cudaSuccess;
    try {
        ev->wait_and_throw();
        return cudaSuccess;
    } catch (...) { return cudaErrorNotReady; }
}
inline cudaError_t cudaEventElapsedTime(float* ms, dpct::event_ptr, dpct::event_ptr) {
    if (ms) *ms = 0.0f;   // only used by the PCIe cold-prefill probe; 0 disables it
    return cudaSuccess;
}

template <typename T>
inline cudaError_t cudaMallocHost(T** p, size_t bytes) {
    if (!p) return cudaErrorInvalidValue;
    try {
        void* q = sycl::malloc_host(bytes ? bytes : 1, dpct::get_in_order_queue());
        if (!q) return cudaErrorMemoryAllocation;
        *p = static_cast<T*>(q);
        return cudaSuccess;
    } catch (...) { return cudaErrorMemoryAllocation; }
}
template <typename T>
inline cudaError_t cudaHostAlloc(T** p, size_t bytes, unsigned) { return cudaMallocHost(p, bytes); }
template <typename T>
inline cudaError_t cudaMalloc(T** p, size_t bytes) {
    if (!p) return cudaErrorInvalidValue;
    try {
        void* q = sycl::malloc_device(bytes ? bytes : 1, dpct::get_in_order_queue());
        if (!q) return cudaErrorMemoryAllocation;
        *p = static_cast<T*>(q);
        return cudaSuccess;
    } catch (...) { return cudaErrorMemoryAllocation; }
}
inline cudaError_t cudaFree(void* p) {
    if (!p) return cudaSuccess;
    try { sycl::free(p, dpct::get_in_order_queue()); return cudaSuccess; } catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaFreeHost(void* p) {
    if (!p) return cudaSuccess;
    try { sycl::free(p, dpct::get_in_order_queue()); return cudaSuccess; } catch (...) { return cudaErrorInvalidValue; }
}
template <typename T>
inline cudaError_t cudaHostGetDevicePointer(T** dptr, void* hptr, unsigned) {
    if (dptr) *dptr = static_cast<T*>(hptr);
    return cudaSuccess;
}

inline cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t count,
                                   cudaMemcpyKind, dpct::queue_ptr s) {
    try { nc_q(s)->memcpy(dst, src, count); return cudaSuccess; }
    catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind) {
    try { dpct::get_in_order_queue().memcpy(dst, src, count).wait(); return cudaSuccess; }
    catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaMemsetAsync(void* dst, int val, size_t count, dpct::queue_ptr s) {
    try { nc_q(s)->memset(dst, val, count); return cudaSuccess; }
    catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaMemset(void* dst, int val, size_t count) {
    try { dpct::get_in_order_queue().memset(dst, val, count).wait(); return cudaSuccess; }
    catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaMemcpyPeerAsync(void* dst, int dst_dev, const void* src, int src_dev,
                                       size_t count, dpct::queue_ptr) {
    try {
        auto& qd = dpct::get_device((unsigned)dst_dev).in_order_queue();
        auto& qs = dpct::get_device((unsigned)src_dev).in_order_queue();
        if (dst_dev == src_dev) {
            qd.memcpy(dst, src, count).wait();
        } else {
            void* h = sycl::malloc_host(count ? count : 1, qd);
            qs.memcpy(h, src, count).wait();
            qd.memcpy(dst, h, count).wait();
            sycl::free(h, qd);
        }
        return cudaSuccess;
    } catch (...) { return cudaErrorInvalidValue; }
}
inline cudaError_t cudaDeviceCanAccessPeer(int* can, int, int) {
    if (can) *can = 0;
    return cudaSuccess;
}
inline cudaError_t cudaDeviceEnablePeerAccess(int, unsigned) {
    return cudaErrorPeerAccessAlreadyEnabled;
}

inline __nv_bfloat16 __float2bfloat16(float x) { return __nv_bfloat16(x); }
inline __half __float2half(float x) { return sycl::half(x); }
inline float __half2float(__half x) { return static_cast<float>(x); }
inline float __bfloat162float(__nv_bfloat16 x) { return static_cast<float>(x); }
