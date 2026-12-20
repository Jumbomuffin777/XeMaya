// engine/src/nemochonk/nc_kernels.cu - Multi-SM (sm_75..sm_120) roofline CUDA kernels for Mistral 5 NemoChonk.
#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include "nc_kernels_sycl.hpp"
#include "strata/kernels/dp4a.hpp"

#if !defined(STRATA_USE_HIP)
#endif

#include <cmath>
#include <cstdio>
#include <cstring>
#include <float.h>
#include <time.h>

namespace strata::nemochonk {

// ---- Runtime per-device SM capability cache ----
static int g_dev_sm_cache[32] = {};

int nc_device_sm_version(int dev_id) {
    (void)dev_id;
    return 80;   // SYCL/Level Zero device: use the BF16 dense path, not Turing/Pascal fallbacks
}

bool nc_device_has_bf16_tc(int dev_id) {
    (void)dev_id;
    return true;
}

bool nc_use_fp32_prefill(int dev_id) {
    (void)dev_id;
    return false;
}

static int current_device_sm() {
    int dev = 0;
    dev = dpct::get_current_device_id();
    return nc_device_sm_version(dev);
}

// ---- Cross-SM (sm_75..sm_120) bit-exact BF16 device helpers ----
__dpct_inline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(DPCT_COMPATIBILITY_TEMP) && (DPCT_COMPATIBILITY_TEMP >= 800)
    return static_cast<float>(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__dpct_inline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(DPCT_COMPATIBILITY_TEMP) && (DPCT_COMPATIBILITY_TEMP >= 800)
    return sycl::ext::oneapi::bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__dpct_inline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
    uint16_t lo = static_cast<uint16_t>(pair_bits & 0xFFFFu);
    uint16_t hi = static_cast<uint16_t>(pair_bits >> 16);
    __nv_bfloat16 b0, b1;
    memcpy(&b0, &lo, 2);
    memcpy(&b1, &hi, 2);
    return float2(static_cast<float>(b0), static_cast<float>(b1));
}

__dpct_inline__ uint32_t nc_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = nc_f32_to_bf16_dev(a);
    __nv_bfloat16 bb = nc_f32_to_bf16_dev(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

// ---- Device math helpers ----
__dpct_inline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + sycl::native::exp(-x));
}

__dpct_inline__ float d_silu(float x) {
    return x / (1.0f + sycl::native::exp(-x));
}

__dpct_inline__ float d_softplus(float x) {
    return (x <= 20.0f) ? sycl::log1p(sycl::native::exp(x)) : x;
}

__dpct_inline__ float d_bf16_round(float x) {
    return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x));
}

__dpct_inline__ float d_clamped_relu2(float x, float clamp_scale,
                                      float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * sycl::tanh(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__dpct_inline__ float d_clamped_relu2_fp32(float x, float clamp_scale,
                                           float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * sycl::tanh(x * inv_clamp);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__dpct_inline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return sycl::bit_cast<float>(static_cast<uint32_t>(e) << 23);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
// Packing 2*|E2M1(0..7)| = {0,1,2,3,4,6,8,12} into one 32-bit literal 0xC8643210u (scale by 0.5f once per 32-weight block!).
__dpct_inline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = sycl::vec<unsigned int, 1>{mag}
                  .convert<float, sycl::rounding_mode::rte>()[0];
    uint32_t bits = sycl::bit_cast<unsigned int>(v) | ((nib & 8u) << 28);
    return sycl::bit_cast<float>(bits);
}

__dpct_inline__ float warp_reduce_sum(float v) {
#pragma unroll
    /*
    DPCT1108:37: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    for (int off = 16; off > 0; off >>= 1) v +=
        dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), v,
            off);
    return v;
}

__dpct_inline__ float warp_reduce_max(float v) {
#pragma unroll
    /*
    DPCT1108:38: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    for (int off = 16; off > 0; off >>= 1) v = sycl::fmax(
        v, dpct::experimental::permute_sub_group_by_xor(
               0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
               v, off));
    return v;
}

// ============================================================================
// 1. Wide Residual (3 FP32 streams) - Single-Pass float4 Vectorized Roofline
// ============================================================================

// Fused Q8_1 block epilogue helpers (100% bit-exact match with k_quant_bf16_to_act_img!)
// Group of 8 contiguous threads (sub8 = 0..7), each holding 4 consecutive BF16-rounded floats -> 1 Q8_1 block (32 elems)
__dpct_inline__ void d_store_q8_block_8x4(float y0, float y1, float y2,
                                          float y3, int blk, int sub8,
                                          uint8_t *__restrict__ act_q8, int K,
                                          size_t dsz) {
    float amax = sycl::fmax(sycl::fmax(sycl::fabs(y0), sycl::fabs(y1)),
                            sycl::fmax(sycl::fabs(y2), sycl::fabs(y3)));
    /*
    DPCT1108:39: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    amax = sycl::fmax(
        amax, dpct::experimental::permute_sub_group_by_xor(
                  0xFFFFFFFFu,
                  sycl::ext::oneapi::this_work_item::get_sub_group(), amax, 4));
    /*
    DPCT1108:40: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    amax = sycl::fmax(
        amax, dpct::experimental::permute_sub_group_by_xor(
                  0xFFFFFFFFu,
                  sycl::ext::oneapi::this_work_item::get_sub_group(), amax, 2));
    /*
    DPCT1108:41: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    amax = sycl::fmax(
        amax, dpct::experimental::permute_sub_group_by_xor(
                  0xFFFFFFFFu,
                  sycl::ext::oneapi::this_work_item::get_sub_group(), amax, 1));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q0 = sycl::max(
        -127, sycl::min(127, sycl::vec<float, 1>{(y0 * id)}
                                 .convert<int, sycl::rounding_mode::rte>()[0]));
    const int q1 = sycl::max(
        -127, sycl::min(127, sycl::vec<float, 1>{(y1 * id)}
                                 .convert<int, sycl::rounding_mode::rte>()[0]));
    const int q2 = sycl::max(
        -127, sycl::min(127, sycl::vec<float, 1>{(y2 * id)}
                                 .convert<int, sycl::rounding_mode::rte>()[0]));
    const int q3 = sycl::max(
        -127, sycl::min(127, sycl::vec<float, 1>{(y3 * id)}
                                 .convert<int, sycl::rounding_mode::rte>()[0]));
    const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(act_q8)[blk * 8 + sub8] = packed;
    int sq = q0 + q1 + q2 + q3;
    /*
    DPCT1108:42: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    sq += dpct::experimental::permute_sub_group_by_xor(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), sq, 4);
    /*
    DPCT1108:43: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    sq += dpct::experimental::permute_sub_group_by_xor(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), sq, 2);
    /*
    DPCT1108:44: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    sq += dpct::experimental::permute_sub_group_by_xor(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), sq, 1);
    if (sub8 == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__dpct_inline__ void d_store_q8_block_32x1(float y, int blk, int lane,
                                           uint8_t *__restrict__ act_q8, int K,
                                           size_t dsz) {
    float amax = sycl::fabs(y);
#pragma unroll
    /*
    DPCT1108:45: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    for (int off = 16; off > 0; off >>= 1) amax =
        sycl::fmax(amax, dpct::experimental::permute_sub_group_by_xor(
                             0xFFFFFFFFu,
                             sycl::ext::oneapi::this_work_item::get_sub_group(),
                             amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = sycl::max(
        -127, sycl::min(127, sycl::vec<float, 1>{(y * id)}
                                 .convert<int, sycl::rounding_mode::rte>()[0]));
    reinterpret_cast<int8_t*>(act_q8)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    /*
    DPCT1108:46: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    for (int off = 16; off > 0; off >>= 1) sq +=
        dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), sq,
            off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

__dpct_inline__ void
k_embed_to_wide_streams(const __nv_bfloat16 *__restrict__ emb_rows,
                        float *__restrict__ streams, int T, int H, int R) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)T * R * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int t = (int)(idx / ((int64_t)R * H));
    streams[idx] = nc_bf16_to_f32_dev(emb_rows[(int64_t)t * H + h]);
}

void nc_embed_to_wide_streams(const __nv_bfloat16 *emb_rows, float *streams,
                              int T, int H, int R, dpct::queue_ptr stream) {
    int64_t total = (int64_t)T * R * H;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<
            dpct_kernel_name<class k_embed_to_wide_streams_dd23f7>>(
            sycl::nd_range<3>(sycl::range(1, 1, (int)((total + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_embed_to_wide_streams(emb_rows, streams, T, H, R);
            });
    }
}

// Fast single-pass float4 WideResidual read+RMSNorm for H%4==0 && H<=6144 && R==3 (Nano H=3072, Flash H=5632)
// Reads the 3 FP32 streams ONCE (2x less memory traffic!), caches up to 6 float4s in registers (0 spills!).
/*
DPCT1110:47: The total declared local variable size in device function
k_wide_read_rmsnorm_v4 exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void k_wide_read_rmsnorm_v4(
    const float *__restrict__ streams, const float *__restrict__ read_param,
    const __nv_bfloat16 *__restrict__ norm_w, __nv_bfloat16 *__restrict__ out,
    int H, float eps, bool prebaked, uint8_t *__restrict__ out_act_q8,
    size_t col_bytes, size_t dsz) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    const int tid = item_ct1.get_local_id(2); // 0..255
    const int H4 = H >> 2;       // 768 for Nano, 1408 for Flash
    auto &s_warp =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

    const float f0 = prebaked ? read_param[0] : d_sigmoid(read_param[0]);
    const float f1 = prebaked ? read_param[1] : d_sigmoid(read_param[1]);
    const float f2 = prebaked ? read_param[2] : d_sigmoid(read_param[2]);

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[6];
    float sumsq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            float4 m;
            m.x() = d_bf16_round(sycl::fma(
                a.x(), (float)f0, sycl::fma(b.x(), (float)f1, c.x() * f2)));
            m.y() = d_bf16_round(sycl::fma(
                a.y(), (float)f0, sycl::fma(b.y(), (float)f1, c.y() * f2)));
            m.z() = d_bf16_round(sycl::fma(
                a.z(), (float)f0, sycl::fma(b.z(), (float)f1, c.z() * f2)));
            m.w() = d_bf16_round(sycl::fma(
                a.w(), (float)f0, sycl::fma(b.w(), (float)f1, c.w() * f2)));
            xr[k] = m;
            sumsq =
                sycl::fma(m.x(), m.x(),
                          sycl::fma(m.y(), m.y(),
                                    sycl::fma(m.z(), m.z(),
                                              sycl::fma(m.w(), m.w(), sumsq))));
        }
    }

    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = sycl::rsqrt(total / (float)H + eps);
    item_ct1.barrier(sycl::access::fence_space::local_space);
    const float inv_rms = s_warp[0];

    const uint2* nw4 = reinterpret_cast<const uint2*>(norm_w);
    uint2* out4 = reinterpret_cast<uint2*>(out + (int64_t)t * H);
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            uint2 wbits = nw4[i];
            float2 w01 = nc_bf162_to_f32x2_dev(wbits.x());
            float2 w23 = nc_bf162_to_f32x2_dev(wbits.y());
            float4 m = xr[k];
            uint2 ob;
            ob.x() = nc_f32x2_to_bf162_bits(m.x() * inv_rms * w01.x(),
                                            m.y() * inv_rms * w01.y());
            ob.y() = nc_f32x2_to_bf162_bits(m.z() * inv_rms * w23.x(),
                                            m.w() * inv_rms * w23.y());
            out4[i] = ob;
            if (out_act_q8 != nullptr) {
                float2 y01 = nc_bf162_to_f32x2_dev(ob.x());
                float2 y23 = nc_bf162_to_f32x2_dev(ob.y());
                d_store_q8_block_8x4(y01.x(), y01.y(), y23.x(), y23.y(), i >> 3,
                                     i & 7, out_act_q8 + (size_t)t * col_bytes,
                                     H, dsz);
            }
        }
    }
}

__dpct_inline__ void k_wide_read_rmsnorm(
    const float *__restrict__ streams, const float *__restrict__ read_param,
    const __nv_bfloat16 *__restrict__ norm_w, __nv_bfloat16 *__restrict__ out,
    int H, int R, float eps, bool prebaked) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int t = item_ct1.get_group(2);
    int tid = item_ct1.get_local_id(2);
    auto &s_factors =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_warp =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (tid < R) s_factors[tid] = prebaked ? read_param[tid] : d_sigmoid(read_param[tid]);
    item_ct1.barrier(sycl::access::fence_space::local_space);

    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += item_ct1.get_local_range(2)) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix =
                sycl::fma((float)(st[(int64_t)r * H + h]), s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        sumsq = sycl::fma(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = sycl::rsqrt(total / (float)H + eps);
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (int64_t)t * H;
    for (int h = tid; h < H; h += item_ct1.get_local_range(2)) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix =
                sycl::fma((float)(st[(int64_t)r * H + h]), s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        out_row[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
    }
}

void nc_wide_read_rmsnorm(const float *streams, const float *d_read_param,
                          const __nv_bfloat16 *norm_w, __nv_bfloat16 *out,
                          int T, int H, int R, float eps,
                          dpct::queue_ptr stream, bool prebaked,
                          uint8_t *out_act_q8) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 127) == 0);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->submit([&](sycl::handler &cgh) {
                auto fuse_q8_nc_act_img_col_bytes_H_ct8 =
                    fuse_q8 ? nc_act_img_col_bytes(H) : 0;
                auto fuse_q8_nc_act_img_dsz_H_ct9 =
                    fuse_q8 ? nc_act_img_dsz(H) : 0;

                cgh.parallel_for<
                    dpct_kernel_name<class k_wide_read_rmsnorm_v4_fee43e>>(
                    sycl::nd_range<3>(sycl::range(1, 1, T) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            k_wide_read_rmsnorm_v4(
                                streams, d_read_param, norm_w, out, H, eps,
                                prebaked, fuse_q8 ? out_act_q8 : nullptr,
                                fuse_q8_nc_act_img_col_bytes_H_ct8,
                                fuse_q8_nc_act_img_dsz_H_ct9);
                        });
            });
        }
    } else {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_wide_read_rmsnorm_d04274>>(
                sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_wide_read_rmsnorm(streams, d_read_param, norm_w, out,
                                            H, R, eps, prebaked);
                    });
        }
        if (out_act_q8 != nullptr && T <= 6) nc_quant_bf16_to_act_img(out, out_act_q8, T, H, stream);
    }
}

/*
DPCT1110:48: The total declared local variable size in device function
k_wide_write_v4 exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void k_wide_write_v4(
    float *__restrict__ streams, const __nv_bfloat16 *__restrict__ update,
    const __nv_bfloat16 *__restrict__ extra_update,
    const float *__restrict__ write_param, const float *__restrict__ ret_param,
    float max_forget, int T, int H, bool prebaked) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int H4 = H >> 2;
    const int64_t idx =
        (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
        item_ct1.get_local_id(2);
    const int64_t total = (int64_t)T * H4;
    if (idx >= total) return;

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    const int t = (int)(idx / H4);
    const int i = (int)(idx % H4);

    uint2 u = reinterpret_cast<const uint2*>(update)[idx];
    float2 u01 = nc_bf162_to_f32x2_dev(u.x());
    float2 u23 = nc_bf162_to_f32x2_dev(u.y());
    if (extra_update != nullptr) {
        uint2 e = reinterpret_cast<const uint2*>(extra_update)[idx];
        float2 e01 = nc_bf162_to_f32x2_dev(e.x());
        float2 e23 = nc_bf162_to_f32x2_dev(e.y());
        u01.x() += e01.x(); u01.y() += e01.y();
        u23.x() += e23.x(); u23.y() += e23.y();
    }

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H) + i;
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    auto upd = [&](float4* ptr, float rf, float wf) {
        float4 s = *ptr;
        s.x() = sycl::fma(s.x(), rf, wf * u01.x());
        s.y() = sycl::fma(s.y(), rf, wf * u01.y());
        s.z() = sycl::fma(s.z(), rf, wf * u23.x());
        s.w() = sycl::fma(s.w(), rf, wf * u23.y());
        *ptr = s;
    };
    upd(st0, r0, w0);
    upd(st1, r1, w1);
    upd(st2, r2, w2);
}

__dpct_inline__ void k_wide_write(
    float *__restrict__ streams, const __nv_bfloat16 *__restrict__ update,
    const __nv_bfloat16 *__restrict__ extra_update,
    const float *__restrict__ write_param, const float *__restrict__ ret_param,
    float max_forget, int T, int H, int R, bool prebaked) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_wf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_rf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) < R) {
        s_wf[item_ct1.get_local_id(2)] =
            prebaked
                ? write_param[item_ct1.get_local_id(2)]
                : (2.0f * d_sigmoid(write_param[item_ct1.get_local_id(2)]));
        s_rf[item_ct1.get_local_id(2)] =
            prebaked
                ? ret_param[item_ct1.get_local_id(2)]
                : (1.0f - max_forget +
                   max_forget * d_sigmoid(ret_param[item_ct1.get_local_id(2)]));
    }
    /*
    DPCT1065:352: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();

    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)T * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx % H);

    float u = nc_bf16_to_f32_dev(update[idx]);
    if (extra_update != nullptr) u += nc_bf16_to_f32_dev(extra_update[idx]);

    float* st = streams + (int64_t)t * R * H + h;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) {
            int64_t off = (int64_t)r * H;
            st[off] = sycl::fma(st[off], s_rf[r], s_wf[r] * u);
        }
    }
}

void nc_wide_write(float *streams, const __nv_bfloat16 *update,
                   const __nv_bfloat16 *extra_update,
                   const float *d_write_param, const float *d_ret_param,
                   float max_forget, int T, int H, int R,
                   dpct::queue_ptr stream, bool prebaked) {
    if (R == 3 && (H & 3) == 0) {
        int64_t total = (int64_t)T * (H >> 2);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_wide_write_v4_430ba8>>(
                    sycl::nd_range<3>(
                        sycl::range(1, 1, (int)((total + 255) / 256)) *
                            sycl::range(1, 1, 256),
                        sycl::range(1, 1, 256)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        k_wide_write_v4(streams, update, extra_update,
                                        d_write_param, d_ret_param, max_forget,
                                        T, H, prebaked);
                    });
        }
    } else {
        int64_t total = (int64_t)T * H;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_wide_write_7a0e93>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_wide_write(streams, update, extra_update, d_write_param,
                                 d_ret_param, max_forget, T, H, R, prebaked);
                });
        }
    }
}

// ============================================================================
// 2. RMSNorm, LayerNorm, ClampedReLU2, Elementwise & Fused Projection Splitters
// ============================================================================
template <typename InT>
void k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int t = item_ct1.get_group(2);
    int tid = item_ct1.get_local_id(2);
    auto &s_warp =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const InT* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += item_ct1.get_local_range(2)) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        sumsq = sycl::fma(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    /*
    DPCT1065:353: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = sycl::rsqrt(tot / (float)H + eps);
    /*
    DPCT1065:354: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += item_ct1.get_local_range(2)) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31,
                                  out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

template <typename InT> class nc_rmsnorm_kname;
template <typename InT>
static void nc_launch_rmsnorm_tmpl(dpct::queue_ptr stream, int T, const InT* in,
                                   const __nv_bfloat16* w, __nv_bfloat16* out,
                                   int H, float eps, uint8_t* out_act_q8,
                                   size_t cs, size_t dsz) {
    dim3 grid(T);
    nc_q(stream)->parallel_for<nc_rmsnorm_kname<InT>>(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 256), sycl::range<3>(1, 1, 256)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            k_rmsnorm_tmpl<InT>(in, w, out, H, eps, out_act_q8, cs, dsz);
        });
}

template <typename OutT> void k_fp8_block32_gemv_m1(const __nv_bfloat16*, const uint8_t*, const uint8_t*, OutT*, int, int);
template <typename OutT> void k_fp8_block32_gemv_vec(const __nv_bfloat16*, const uint8_t*, const uint8_t*, OutT*, int, int, int);

template <typename OutT> class nc_fp8_m1_kname;
template <typename OutT>
static void nc_launch_fp8_m1(dpct::queue_ptr stream, const __nv_bfloat16* A,
                             const uint8_t* W_fp8, const uint8_t* W_e8m0,
                             OutT* C, int N, int K) {
    dim3 grid((N + 3) / 4);
    nc_q(stream)->parallel_for<nc_fp8_m1_kname<OutT>>(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 128), sycl::range<3>(1, 1, 128)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            k_fp8_block32_gemv_m1<OutT>(A, W_fp8, W_e8m0, C, N, K);
        });
}

template <typename OutT> class nc_fp8_vec_kname;
template <typename OutT>
static void nc_launch_fp8_vec(dpct::queue_ptr stream, const __nv_bfloat16* A,
                              const uint8_t* W_fp8, const uint8_t* W_e8m0,
                              OutT* C, int M, int N, int K) {
    dim3 grid((N + 3) / 4);
    nc_q(stream)->parallel_for<nc_fp8_vec_kname<OutT>>(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 128), sycl::range<3>(1, 1, 128)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            k_fp8_block32_gemv_vec<OutT>(A, W_fp8, W_e8m0, C, M, N, K);
        });
}

void nc_rmsnorm_bf16(const __nv_bfloat16 *in, const __nv_bfloat16 *w,
                     __nv_bfloat16 *out, int T, int H, float eps,
                     dpct::queue_ptr stream) {
    nc_launch_rmsnorm_tmpl(stream, T, in, w, out, H, eps, nullptr, 0, 0);
}

void nc_rmsnorm_f32_to_bf16(const float *in, const __nv_bfloat16 *w,
                            __nv_bfloat16 *out, int T, int H, float eps,
                            dpct::queue_ptr stream, uint8_t *out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    nc_launch_rmsnorm_tmpl(stream, T, in, w, out, H, eps,
        fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__dpct_inline__ void k_layernorm_bf16(
    const __nv_bfloat16 *__restrict__ in, const __nv_bfloat16 *__restrict__ w,
    const __nv_bfloat16 *__restrict__ b, __nv_bfloat16 *__restrict__ out, int H,
    float eps, uint8_t *__restrict__ out_act_q8, size_t cs, size_t dsz) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int t = item_ct1.get_group(2);
    int tid = item_ct1.get_local_id(2);
    auto &s_sum =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sq = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += item_ct1.get_local_range(2)) {
        float x = nc_bf16_to_f32_dev(row[h]);
        sum += x;
        sumsq = sycl::fma(x, x, sumsq);
    }
    sum = warp_reduce_sum(sum);
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sumsq; }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float ts = (tid < 8) ? s_sum[tid] : 0.0f;
    float tq = (tid < 8) ? s_sq[tid] : 0.0f;
    if (wid == 0) { ts = warp_reduce_sum(ts); tq = warp_reduce_sum(tq); }
    if (tid == 0) {
        float mean = ts / (float)H;
        float var = sycl::fmax(0.0f, tq / (float)H - mean * mean);
        s_sum[0] = mean;
        s_sq[0] = sycl::rsqrt(var + eps);
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += item_ct1.get_local_range(2)) {
        float x = (nc_bf16_to_f32_dev(row[h]) - mean) * inv_std;
        float y = sycl::fma(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h]));
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(y);
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_layernorm_bf16(const __nv_bfloat16 *in, const __nv_bfloat16 *w,
                       const __nv_bfloat16 *b, __nv_bfloat16 *out, int T, int H,
                       float eps, dpct::queue_ptr stream, uint8_t *out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto fuse_q8_nc_act_img_col_bytes_H_ct7 =
                fuse_q8 ? nc_act_img_col_bytes(H) : 0;
            auto fuse_q8_nc_act_img_dsz_H_ct8 = fuse_q8 ? nc_act_img_dsz(H) : 0;

            cgh.parallel_for<dpct_kernel_name<class k_layernorm_bf16_838398>>(
                sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_layernorm_bf16(in, w, b, out, H, eps,
                                         fuse_q8 ? out_act_q8 : nullptr,
                                         fuse_q8_nc_act_img_col_bytes_H_ct7,
                                         fuse_q8_nc_act_img_dsz_H_ct8);
                    });
        });
    }
}

__dpct_inline__ void k_clamped_relu2_inplace(__nv_bfloat16 *__restrict__ x,
                                             int64_t n, float clamp_scale,
                                             float inv_clamp,
                                             uint8_t *__restrict__ out_act_q8,
                                             int K_per_tok, size_t cs,
                                             size_t dsz) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(x[i]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(d_clamped_relu2_fp32(v, clamp_scale, inv_clamp));
    x[i] = ob;
    if (out_act_q8 != nullptr) {
        const int row = (int)(i / K_per_tok);
        const int col = (int)(i % K_per_tok);
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, col & 31,
                              out_act_q8 + (size_t)row * cs, K_per_tok, dsz);
    }
}

void nc_clamped_relu2_inplace(__nv_bfloat16 *x, int64_t n, float clamp_scale,
                              dpct::queue_ptr stream, uint8_t *out_act_q8,
                              int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto clamp_scale_ct3 = 1.0f / clamp_scale;
            auto fuse_q8_nc_act_img_col_bytes_K_ct6 =
                fuse_q8 ? nc_act_img_col_bytes(K) : 0;
            auto fuse_q8_nc_act_img_dsz_K_ct7 = fuse_q8 ? nc_act_img_dsz(K) : 0;

            cgh.parallel_for<
                dpct_kernel_name<class k_clamped_relu2_inplace_33f3f0>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((n + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_clamped_relu2_inplace(
                            x, n, clamp_scale, clamp_scale_ct3,
                            fuse_q8 ? out_act_q8 : nullptr, K,
                            fuse_q8_nc_act_img_col_bytes_K_ct6,
                            fuse_q8_nc_act_img_dsz_K_ct7);
                    });
        });
    }
}

__dpct_inline__ void k_add_bf16(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                                __nv_bfloat16 *out, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
    if (i < n) out[i] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(a[i]) + nc_bf16_to_f32_dev(b[i]));
}

void nc_add_bf16(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                 __nv_bfloat16 *out, int64_t n, dpct::queue_ptr stream) {
    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    nc_q(stream)->parallel_for<dpct_kernel_name<class k_add_bf16_25cfe7>>(
        sycl::nd_range<3>(sycl::range(1, 1, (int)((n + 255) / 256)) *
                              sycl::range(1, 1, 256),
                          sycl::range(1, 1, 256)),
        exp_props, [=](sycl::nd_item<3> item_ct1) {
            k_add_bf16(a, b, out, n);
        });
}

__dpct_inline__ void k_add_f32(float *dst, const float *src, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
    if (i < n) dst[i] += src[i];
}

void nc_add_f32(float *dst, const float *src, int64_t n,
                dpct::queue_ptr stream) {
    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    nc_q(stream)->parallel_for<dpct_kernel_name<class k_add_f32_1c04a6>>(
        sycl::nd_range<3>(sycl::range(1, 1, (int)((n + 255) / 256)) *
                              sycl::range(1, 1, 256),
                          sycl::range(1, 1, 256)),
        exp_props, [=](sycl::nd_item<3> item_ct1) {
            k_add_f32(dst, src, n);
        });
}

__dpct_inline__ void k_bf16_to_f32(const __nv_bfloat16 *__restrict__ in,
                                   float *__restrict__ out, int64_t n,
                                   uint8_t *__restrict__ out_act_q8,
                                   int K_per_tok, size_t col_bytes,
                                   size_t dsz) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(in[i]);
    out[i] = v;
    if (out_act_q8 != nullptr) {
        int t = (int)(i / K_per_tok);
        int c = (int)(i - (int64_t)t * K_per_tok);
        d_store_q8_block_32x1(v, c >> 5, c & 31, out_act_q8 + (size_t)t * col_bytes, K_per_tok, dsz);
    }
}

void nc_bf16_to_f32(const __nv_bfloat16 *in, float *out, int64_t n,
                    dpct::queue_ptr stream, uint8_t *out_act_q8,
                    int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto fuse_q8_nc_act_img_col_bytes_K_ct5 =
                fuse_q8 ? nc_act_img_col_bytes(K) : 0;
            auto fuse_q8_nc_act_img_dsz_K_ct6 = fuse_q8 ? nc_act_img_dsz(K) : 0;

            cgh.parallel_for<dpct_kernel_name<class k_bf16_to_f32_13d016>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((n + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_bf16_to_f32(in, out, n,
                                      fuse_q8 ? out_act_q8 : nullptr, K,
                                      fuse_q8_nc_act_img_col_bytes_K_ct5,
                                      fuse_q8_nc_act_img_dsz_K_ct6);
                    });
        });
    }
}

__dpct_inline__ void k_concat_bf16(const __nv_bfloat16 *a,
                                   const __nv_bfloat16 *b, __nv_bfloat16 *out,
                                   int T, int H) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)T * 2 * H;
    if (idx >= total) return;
    int t = (int)(idx / (2 * H));
    int c = (int)(idx % (2 * H));
    out[idx] = (c < H) ? a[(int64_t)t * H + c] : b[(int64_t)t * H + (c - H)];
}

void nc_concat_bf16(const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                    __nv_bfloat16 *out, int T, int H, dpct::queue_ptr stream) {
    int64_t total = (int64_t)T * 2 * H;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_concat_bf16_65164b>>(
            sycl::nd_range<3>(sycl::range(1, 1, (int)((total + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_concat_bf16(a, b, out, T, H);
            });
    }
}

__dpct_inline__ void k_split_6_bf16(const __nv_bfloat16 *__restrict__ fused,
                                    __nv_bfloat16 *__restrict__ o0, int d0,
                                    __nv_bfloat16 *__restrict__ o1, int d1,
                                    __nv_bfloat16 *__restrict__ o2, int d2,
                                    __nv_bfloat16 *__restrict__ o3, int d3,
                                    __nv_bfloat16 *__restrict__ o4, int d4,
                                    __nv_bfloat16 *__restrict__ o5, int d5,
                                    int T, int total_d) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    if (c < d4) { o4[(int64_t)t * d4 + c] = v; return; }
    c -= d4;
    o5[(int64_t)t * d5 + c] = v;
}

void nc_split_6_bf16(const __nv_bfloat16 *fused, __nv_bfloat16 *o0, int d0,
                     __nv_bfloat16 *o1, int d1, __nv_bfloat16 *o2, int d2,
                     __nv_bfloat16 *o3, int d3, __nv_bfloat16 *o4, int d4,
                     __nv_bfloat16 *o5, int d5, int T, dpct::queue_ptr stream) {
    int total_d = d0 + d1 + d2 + d3 + d4 + d5;
    int64_t total = (int64_t)T * total_d;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_split_6_bf16_927bab>>(
            sycl::nd_range<3>(sycl::range(1, 1, (int)((total + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_split_6_bf16(fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4,
                               o5, d5, T, total_d);
            });
    }
}

__dpct_inline__ void k_split_5_bf16(const __nv_bfloat16 *__restrict__ fused,
                                    __nv_bfloat16 *__restrict__ o0, int d0,
                                    __nv_bfloat16 *__restrict__ o1, int d1,
                                    __nv_bfloat16 *__restrict__ o2, int d2,
                                    __nv_bfloat16 *__restrict__ o3, int d3,
                                    __nv_bfloat16 *__restrict__ o4, int d4,
                                    int T, int total_d) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    o4[(int64_t)t * d4 + c] = v;
}

void nc_split_5_bf16(const __nv_bfloat16 *fused, __nv_bfloat16 *o0, int d0,
                     __nv_bfloat16 *o1, int d1, __nv_bfloat16 *o2, int d2,
                     __nv_bfloat16 *o3, int d3, __nv_bfloat16 *o4, int d4,
                     int T, dpct::queue_ptr stream) {
    int total_d = d0 + d1 + d2 + d3 + d4;
    int64_t total = (int64_t)T * total_d;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_split_5_bf16_6168a4>>(
            sycl::nd_range<3>(sycl::range(1, 1, (int)((total + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_split_5_bf16(fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, T,
                               total_d);
            });
    }
}

__dpct_inline__ void k_split_4_bf16(const __nv_bfloat16 *__restrict__ fused,
                                    __nv_bfloat16 *__restrict__ o0, int d0,
                                    __nv_bfloat16 *__restrict__ o1, int d1,
                                    __nv_bfloat16 *__restrict__ o2, int d2,
                                    __nv_bfloat16 *__restrict__ o3, int d3,
                                    int T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tot = d0 + d1 + d2 + d3;
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    o3[(int64_t)t * d3 + c] = v;
}

void nc_split_4_bf16(const __nv_bfloat16 *fused, __nv_bfloat16 *o0, int d0,
                     __nv_bfloat16 *o1, int d1, __nv_bfloat16 *o2, int d2,
                     __nv_bfloat16 *o3, int d3, int T, dpct::queue_ptr stream) {
    int64_t total = (int64_t)T * (d0 + d1 + d2 + d3);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_split_4_bf16_b9010b>>(
            sycl::nd_range<3>(sycl::range(1, 1, (int)((total + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_split_4_bf16(fused, o0, d0, o1, d1, o2, d2, o3, d3, T);
            });
    }
}

__dpct_inline__ void k_split_2_bf16(const __nv_bfloat16 *__restrict__ fused,
                                    __nv_bfloat16 *__restrict__ o0, int d0,
                                    __nv_bfloat16 *__restrict__ o1, int d1,
                                    int T) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tot = d0 + d1;
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) o0[(int64_t)t * d0 + c] = v;
    else        o1[(int64_t)t * d1 + (c - d0)] = v;
}

void nc_split_2_bf16(const __nv_bfloat16 *fused, __nv_bfloat16 *o0, int d0,
                     __nv_bfloat16 *o1, int d1, int T, dpct::queue_ptr stream) {
    int64_t total = (int64_t)T * (d0 + d1);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_split_2_bf16_fb0b65>>(
            sycl::nd_range<3>(sycl::range(1, 1, (int)((total + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_split_2_bf16(fused, o0, d0, o1, d1, T);
            });
    }
}

// ---- Turing sm_75 (FP16-TC) and Pascal sm_61 (FP32-SIMT) conversion helpers ----
__dpct_inline__ void k_bf16_to_f16(const __nv_bfloat16 *__restrict__ in,
                                   __half *__restrict__ out, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
    if (i < n) out[i] =
        sycl::vec<float, 1>(nc_bf16_to_f32_dev(in[i]))
            .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

__dpct_inline__ void k_f16_to_bf16(const __half *__restrict__ in,
                                   __nv_bfloat16 *__restrict__ out, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
    if (i < n) out[i] = nc_f32_to_bf16_dev(
        sycl::vec<sycl::half, 1>(in[i])
            .convert<float, sycl::rounding_mode::automatic>()[0]);
}

__dpct_inline__ void k_bf16_to_f32_cvt(const __nv_bfloat16 *__restrict__ in,
                                       float *__restrict__ out, int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
    if (i < n) out[i] = nc_bf16_to_f32_dev(in[i]);
}

__dpct_inline__ void k_f32_to_bf16_cvt(const float *__restrict__ in,
                                       __nv_bfloat16 *__restrict__ out,
                                       int64_t n) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t i = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                item_ct1.get_local_id(2);
    if (i < n) out[i] = nc_f32_to_bf16_dev(in[i]);
}

// ============================================================================
// 3. Vectorized BF16 GEMV (M=1 streaming fast path + templated M=2..6) + Multi-SM cuBLAS TC GEMM
// ============================================================================
__dpct_inline__ uint4 nc_ld_cs_u4(const uint4 *src) {
    return *src;
}

template <typename OutT>
/*
DPCT1110:49: The total declared local variable size in device function
k_bf16_gemv_m1 exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void k_bf16_gemv_m1(const __nv_bfloat16 *__restrict__ A,
                                    const __nv_bfloat16 *__restrict__ W,
                                    OutT *__restrict__ C, int N, int K) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int warp_in_blk = item_ct1.get_local_id(2) >> 5;
    const int lane = item_ct1.get_local_id(2) & 31;
    const int row = item_ct1.get_group(2) * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = nc_ld_cs_u4(w_row + j);
        /*
        DPCT1098:355: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        uint4 av = *(a_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x()),
               a0 = nc_bf162_to_f32x2_dev(av.x());
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y()),
               a1 = nc_bf162_to_f32x2_dev(av.y());
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z()),
               a2 = nc_bf162_to_f32x2_dev(av.z());
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w()),
               a3 = nc_bf162_to_f32x2_dev(av.w());
        acc0 = sycl::fma(w0.x(), a0.x(),
                         sycl::fma(w0.y(), a0.y(),
                                   sycl::fma(w1.x(), a1.x(),
                                             sycl::fma(w1.y(), a1.y(), acc0))));
        acc1 = sycl::fma(w2.x(), a2.x(),
                         sycl::fma(w2.y(), a2.y(),
                                   sycl::fma(w3.x(), a3.x(),
                                             sycl::fma(w3.y(), a3.y(), acc1))));
    }
    float s = warp_reduce_sum(acc0 + acc1);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT, int M_CONST>
/*
DPCT1110:50: The total declared local variable size in device function
k_bf16_gemv_m exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void k_bf16_gemv_m(const __nv_bfloat16 *__restrict__ A,
                                   const __nv_bfloat16 *__restrict__ W,
                                   OutT *__restrict__ C, int N, int K) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int warp_in_blk = item_ct1.get_local_id(2) >> 5;
    const int lane = item_ct1.get_local_id(2) & 31;
    const int row = item_ct1.get_group(2) * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    // XeMaya: the SAME accumulation as k_bf16_gemv_m1 (two chains of four products per 8 values, summed at the
    // end), so a row's result does not depend on how many rows share the launch: a verify window gives the bits
    // a plain step gives. Ported from upstream mainline 6c43b3b37.
    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = nc_ld_cs_u4(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x());
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y());
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z());
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w());

#pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            /*
            DPCT1098:356: The '*' expression is used instead of the __ldg call.
            These two expressions do not provide the exact same functionality.
            Check the generated code for potential precision and/or performance
            issues.
            */
            const uint4 av = *(
                reinterpret_cast<const sycl::uint4 *>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x());
            float2 a1 = nc_bf162_to_f32x2_dev(av.y());
            float2 a2 = nc_bf162_to_f32x2_dev(av.z());
            float2 a3 = nc_bf162_to_f32x2_dev(av.w());
            acc[m]  = fmaf(w0.x(), a0.x(), fmaf(w0.y(), a0.y(), fmaf(w1.x(), a1.x(), fmaf(w1.y(), a1.y(), acc[m]))));
            accb[m] = fmaf(w2.x(), a2.x(), fmaf(w2.y(), a2.y(), fmaf(w3.x(), a3.x(), fmaf(w3.y(), a3.y(), accb[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float s = warp_reduce_sum(acc[m] + accb[m]);  // XeMaya: 6c43b3b37 two-chain sum, as k_bf16_gemv_m1
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

template <typename OutT>
static void launch_bf16_gemv_small(const __nv_bfloat16 *A,
                                   const __nv_bfloat16 *W, OutT *C, int M,
                                   int N, int K, dpct::queue_ptr stream) {
    const int blocks = (N + 3) / 4;
    switch (M) {
    case 1: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_gemv_m1_b46e3f, OutT>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_bf16_gemv_m1<OutT>(A, W, C, N, K);
                    });
    } break;
    case 2: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_gemv_m_b4cbe8, OutT,
                                              dpct_kernel_scalar<2>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_bf16_gemv_m<OutT, 2>(A, W, C, N, K);
            });
    } break;
    case 3: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_gemv_m_de56d0, OutT,
                                              dpct_kernel_scalar<3>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_bf16_gemv_m<OutT, 3>(A, W, C, N, K);
            });
    } break;
    case 4: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_gemv_m_270ec3, OutT,
                                              dpct_kernel_scalar<4>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_bf16_gemv_m<OutT, 4>(A, W, C, N, K);
            });
    } break;
    case 5: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_gemv_m_a46358, OutT,
                                              dpct_kernel_scalar<5>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_bf16_gemv_m<OutT, 5>(A, W, C, N, K);
            });
    } break;
    case 6: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_gemv_m_5e0ef9, OutT,
                                              dpct_kernel_scalar<6>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_bf16_gemv_m<OutT, 6>(A, W, C, N, K);
            });
    } break;
    // XeMaya: up to 8 rows stay on the row-invariant GEMV (upstream mainline 6c43b3b37); cases 7/8 follow the
    // DPCT pattern above with fresh kernel-name tags.
    case 7: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_gemv_m_7f3a10, OutT,
                                              dpct_kernel_scalar<7>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_bf16_gemv_m<OutT, 7>(A, W, C, N, K);
            });
    } break;
    default: {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_gemv_m_8b21c4, OutT,
                                              dpct_kernel_scalar<8>>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_bf16_gemv_m<OutT, 8>(A, W, C, N, K);
            });
    } break;
    }
}

void nc_bf16_linear(cublasHandle_t handle, const __nv_bfloat16 *A,
                    const __nv_bfloat16 *W, __nv_bfloat16 *C, int M, int N,
                    int K, dpct::queue_ptr stream,
                    __nv_bfloat16 *sm75_scratch) {
    if (M <= 8 && (K & 7) == 0) {  // XeMaya: up to 8 rows (a verify window) stay on the row-invariant GEMV (6c43b3b37)
        launch_bf16_gemv_small<__nv_bfloat16>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        float* c_f32 = a_f32 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_bf16_to_f32_cvt_a21bd1>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((nw + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f32_cvt(W, w_f32, nw);
                });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_bf16_to_f32_cvt_c0aee4>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((na + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f32_cvt(A, a_f32, na);
                });
        }
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f32, CUDA_R_32F, K,
                     a_f32, CUDA_R_32F, K,
                     &beta,
                     c_f32, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_bf16_linear f32");
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_f32_to_bf16_cvt_5966a3>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((nc + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_f32_to_bf16_cvt(c_f32, C, nc);
                });
        }
    } else if (sm75_scratch != nullptr) {
        // Turing sm_75: FP16 Tensor Cores with FP32 accumulation (avoids CUBLAS_STATUS_ARCH_MISMATCH on BF16)
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_to_f16_25d866>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((nw + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f16(W, w_f16, nw);
                });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_to_f16_23756d>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((na + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f16(A, a_f16, na);
                });
        }
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     c_f16, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_f16_to_bf16_aa4916>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((nc + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_f16_to_bf16(c_f16, C, nc);
                });
        }
    } else {
        // Safe fallback if no sm_75 scratch supplied
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            launch_bf16_gemv_small<__nv_bfloat16>(A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K, stream);
        }
    }
}

void nc_bf16_linear_f32(cublasHandle_t handle, const __nv_bfloat16 *A,
                        const __nv_bfloat16 *W, float *C, int M, int N, int K,
                        dpct::queue_ptr stream, __nv_bfloat16 *sm75_scratch) {
    if (M <= 8 && (K & 7) == 0) {  // XeMaya: up to 8 rows stay on the row-invariant GEMV (6c43b3b37)
        launch_bf16_gemv_small<float>(A, W, C, M, N, K, stream);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    const int sm = current_device_sm();
    if (sm >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr && sm < 70) {
        float* w_f32 = reinterpret_cast<float*>(sm75_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_bf16_to_f32_cvt_d863a4>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((nw + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f32_cvt(W, w_f32, nw);
                });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_bf16_to_f32_cvt_21fdef>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((na + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f32_cvt(A, a_f32, na);
                });
        }
        nc_check_cublas(cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f32, CUDA_R_32F, K,
                     a_f32, CUDA_R_32F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_bf16_linear_f32 f32");
    } else if (sm75_scratch != nullptr) {
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_to_f16_82fe80>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((nw + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f16(W, w_f16, nw);
                });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_to_f16_e9aea7>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((na + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f16(A, a_f16, na);
                });
        }
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            launch_bf16_gemv_small<float>(A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K, stream);
        }
    }
}

// ============================================================================
// 3b. Native FP8-E4M3FN block-32 UE8M0 Linear (M=1 fast path + M<=4 + Prefill)
// ============================================================================
__dpct_inline__ float d_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) {
        float v = (float)m * (1.0f / 512.0f);
        return (b & 0x80u) ? -v : v;
    }
    uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return sycl::bit_cast<float>(bits);
}

template <typename OutT>
/*
DPCT1110:51: The total declared local variable size in device function
k_fp8_block32_gemv_m1 exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void k_fp8_block32_gemv_m1(const __nv_bfloat16 *__restrict__ A,
                           const uint8_t *__restrict__ W_fp8,
                           const uint8_t *__restrict__ W_e8m0,
                           OutT *__restrict__ C, int N, int K) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int warp_in_blk = item_ct1.get_local_id(2) >> 5;
    const int lane = item_ct1.get_local_id(2) & 31;
    const int row = item_ct1.get_group(2) * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        /*
        DPCT1098:357: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        uint4 wv = *(w_row + j);
        /*
        DPCT1098:358: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        float sc = d_e8m0_to_f32(*(s_row + (j >> 1)));
        /*
        DPCT1098:359: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        uint4 av0 = *(a_row + (j << 1) + 0);
        /*
        DPCT1098:360: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        uint4 av1 = *(a_row + (j << 1) + 1);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);

        float bacc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
            bacc = sycl::fma(
                d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x(),
                sycl::fma(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y(),
                          sycl::fma(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu),
                                    a23.x(),
                                    sycl::fma(d_fp8_e4m3_to_f32(wp >> 24),
                                              a23.y(), bacc))));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[2 + u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
            bacc = sycl::fma(
                d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x(),
                sycl::fma(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y(),
                          sycl::fma(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu),
                                    a23.x(),
                                    sycl::fma(d_fp8_e4m3_to_f32(wp >> 24),
                                              a23.y(), bacc))));
        }
        acc = sycl::fma(bacc, sc, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
/*
DPCT1110:52: The total declared local variable size in device function
k_fp8_block32_gemv_vec exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
void k_fp8_block32_gemv_vec(const __nv_bfloat16 *__restrict__ A,
                            const uint8_t *__restrict__ W_fp8,
                            const uint8_t *__restrict__ W_e8m0,
                            OutT *__restrict__ C, int M, int N, int K) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int warp_in_blk = item_ct1.get_local_id(2) >> 5;
    const int lane = item_ct1.get_local_id(2) & 31;
    const int row = item_ct1.get_group(2) * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K16; j += 32) {
        /*
        DPCT1098:361: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        uint4 wv = *(w_row + j);
        /*
        DPCT1098:362: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        float sc = d_e8m0_to_f32(*(s_row + (j >> 1)));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = d_fp8_e4m3_to_f32(wb[u]) * sc;

        const int kbase = j << 4;
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m >= M) break;
            const uint4* a_ptr = reinterpret_cast<const uint4*>(A + (int64_t)m * K + kbase);
            /*
            DPCT1098:363: The '*' expression is used instead of the __ldg call.
            These two expressions do not provide the exact same functionality.
            Check the generated code for potential precision and/or performance
            issues.
            */
            uint4 av0 = *(a_ptr + 0);
            /*
            DPCT1098:364: The '*' expression is used instead of the __ldg call.
            These two expressions do not provide the exact same functionality.
            Check the generated code for potential precision and/or performance
            issues.
            */
            uint4 av1 = *(a_ptr + 1);
            const uint32_t* a0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a1 = reinterpret_cast<const uint32_t*>(&av1);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a0[u]);
                acc[m] = sycl::fma(wf[2 * u], af.x(),
                                   sycl::fma(wf[2 * u + 1], af.y(), acc[m]));
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float2 af = nc_bf162_to_f32x2_dev(a1[u]);
                acc[m] =
                    sycl::fma(wf[8 + 2 * u], af.x(),
                              sycl::fma(wf[8 + 2 * u + 1], af.y(), acc[m]));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__dpct_inline__ void
k_fp8_block32_dequant_bf16(const uint8_t *__restrict__ W_fp8,
                           const uint8_t *__restrict__ W_e8m0,
                           __nv_bfloat16 *__restrict__ W_bf16, int N, int K) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_bf16[idx] = nc_f32_to_bf16_dev(v);
}

__dpct_inline__ void
k_fp8_block32_dequant_f16(const uint8_t *__restrict__ W_fp8,
                          const uint8_t *__restrict__ W_e8m0,
                          __half *__restrict__ W_f16, int N, int K) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_f16[idx] = sycl::vec<float, 1>(v)
                     .convert<sycl::half, sycl::rounding_mode::automatic>()[0];
}

__dpct_inline__ void
k_fp8_block32_dequant_f32(const uint8_t *__restrict__ W_fp8,
                          const uint8_t *__restrict__ W_e8m0,
                          float *__restrict__ W_f32, int N, int K) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    W_f32[idx] = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
}

void nc_linear(cublasHandle_t handle, const __nv_bfloat16 *A,
               const NcLinearWeight &W, __nv_bfloat16 *C, int M,
               __nv_bfloat16 *scratch, dpct::queue_ptr stream,
               const uint8_t *A_act_img, uint8_t *act_scratch,
               size_t scratch_elems) {
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        nc_launch_fp8_m1(stream, A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        nc_launch_fp8_vec(stream, A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const int sm = current_device_sm();
    const bool has_bf16_tc = (sm >= 80);
    const bool fp32_pf = (sm < 70);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : (fp32_pf ? (size_t)2 * ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N)
                   : ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N));
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                nc_launch_fp8_vec(stream, A + (int64_t)m * W.K, W.fp8, W.e8m0,
                                  C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_fp8_block32_dequant_bf16_3037bf>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_fp8_block32_dequant_bf16(W.fp8, W.e8m0, scratch, W.N,
                                               W.K);
                });
        }
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(scratch);
        float* a_f32 = w_f32 + total;
        float* c_f32 = a_f32 + (int64_t)M * W.K;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_fp8_block32_dequant_f32_3cc4b4>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_fp8_block32_dequant_f32(W.fp8, W.e8m0, w_f32, W.N, W.K);
                });
        }
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_bf16_to_f32_cvt_704a5d>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((na + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f32_cvt(A, a_f32, na);
                });
        }
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f32, CUDA_R_32F, W.K, a_f32, CUDA_R_32F, W.K, &beta,
                     c_f32, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_linear fp8 f32");
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_f32_to_bf16_cvt_2e8750>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((nc + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_f32_to_bf16_cvt(c_f32, C, nc);
                });
        }
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        __half* c_f16 = a_f16 + (int64_t)M * W.K;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_fp8_block32_dequant_f16_2266fc>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_fp8_block32_dequant_f16(W.fp8, W.e8m0, w_f16, W.N, W.K);
                });
        }
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_to_f16_2e5a43>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((na + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f16(A, a_f16, na);
                });
        }
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     c_f16, CUDA_R_16F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_f16_to_bf16_eaf988>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((nc + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_f16_to_bf16(c_f16, C, nc);
                });
        }
    }
}

bool nc_can_cache_linear_bf16(const NcLinearWeight& W) {
    if (W.bf16 != nullptr || W.N <= 0 || W.K <= 0) return false;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) return W.fp8 != nullptr && W.e8m0 != nullptr;
    return W.raw != nullptr && (
        W.qtype == NcQuantType::Q4_K || W.qtype == NcQuantType::Q6_K ||
        W.qtype == NcQuantType::Q5_K || W.qtype == NcQuantType::Q3_K ||
        W.qtype == NcQuantType::Q8_0);
}

void nc_cache_linear_bf16(const NcLinearWeight &W, __nv_bfloat16 *dst_bf16,
                          dpct::queue_ptr stream) {
    if (!dst_bf16 || !nc_can_cache_linear_bf16(W)) return;
    const int64_t total = (int64_t)W.N * W.K;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<
            dpct_kernel_name<class k_fp8_block32_dequant_bf16_913ce5>>(
            sycl::nd_range<3>(sycl::range(1, 1, (int)((total + 255) / 256)) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_fp8_block32_dequant_bf16(W.fp8, W.e8m0, dst_bf16, W.N, W.K);
            });
    } else {
        nc_dequant_to_bf16(W.qtype, W.raw, dst_bf16, total, stream);
    }
}

void nc_linear_f32(cublasHandle_t handle, const __nv_bfloat16 *A,
                   const NcLinearWeight &W, float *C, int M,
                   __nv_bfloat16 *scratch, dpct::queue_ptr stream,
                   const uint8_t *A_act_img, uint8_t *act_scratch,
                   size_t scratch_elems) {
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear_f32(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        nc_launch_fp8_m1(stream, A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        nc_launch_fp8_vec(stream, A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const int sm = current_device_sm();
    const bool has_bf16_tc = (sm >= 80);
    const bool fp32_pf = (sm < 70);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : (fp32_pf ? (size_t)2 * ((size_t)total + (size_t)M * (size_t)W.K)
                   : ((size_t)total + (size_t)M * (size_t)W.K));
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                nc_launch_fp8_vec(stream, A + (int64_t)m * W.K, W.fp8, W.e8m0,
                                  C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear_f32 FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_fp8_block32_dequant_bf16_ea40e8>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_fp8_block32_dequant_bf16(W.fp8, W.e8m0, scratch, W.N,
                                               W.K);
                });
        }
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(scratch);
        float* a_f32 = w_f32 + total;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_fp8_block32_dequant_f32_79bbb2>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_fp8_block32_dequant_f32(W.fp8, W.e8m0, w_f32, W.N, W.K);
                });
        }
        int64_t na = (int64_t)M * W.K;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_bf16_to_f32_cvt_d9cc4f>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((na + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f32_cvt(A, a_f32, na);
                });
        }
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f32, CUDA_R_32F, W.K, a_f32, CUDA_R_32F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_linear_f32 fp8 f32");
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_fp8_block32_dequant_f16_1ecb4a>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_fp8_block32_dequant_f16(W.fp8, W.e8m0, w_f16, W.N, W.K);
                });
        }
        int64_t na = (int64_t)M * W.K;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};
            dpct::has_capability_or_fail(nc_q(stream)->get_device(),
                                         {sycl::aspect::fp16});

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_bf16_to_f16_cadb54>>(
                sycl::nd_range<3>(sycl::range(1, 1, (int)((na + 255) / 256)) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_bf16_to_f16(A, a_f16, na);
                });
        }
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
// ============================================================================
__dpct_inline__ void k_gdp_conv1d_silu(const __nv_bfloat16 *__restrict__ in,
                                       __nv_bfloat16 *__restrict__ out,
                                       __nv_bfloat16 *__restrict__ conv_state,
                                       const __nv_bfloat16 *__restrict__ conv_w,
                                       int T, int C,
                                       __nv_bfloat16 *__restrict__ conv_hist) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int c = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
            item_ct1.get_local_id(2);
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = sycl::fma(s0, w0, sycl::fma(s1, w1, sycl::fma(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16 *in, __nv_bfloat16 *out,
                        __nv_bfloat16 *conv_state, const __nv_bfloat16 *conv_w,
                        int T, int C, dpct::queue_ptr stream,
                        __nv_bfloat16 *conv_hist) {
    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    nc_q(stream)->parallel_for<dpct_kernel_name<class k_gdp_conv1d_silu_2d68ab>>(
        sycl::nd_range<3>(sycl::range(1, 1, (C + 255) / 256) *
                              sycl::range(1, 1, 256),
                          sycl::range(1, 1, 256)),
        exp_props, [=](sycl::nd_item<3> item_ct1) {
            k_gdp_conv1d_silu(in, out, conv_state, conv_w, T, C, conv_hist);
        });
}
__dpct_inline__ void k_gdp_conv1d_silu_qkv(
    const __nv_bfloat16 *__restrict__ q_in, __nv_bfloat16 *__restrict__ q_out,
    __nv_bfloat16 *__restrict__ q_st, const __nv_bfloat16 *__restrict__ q_w,
    int dq, const __nv_bfloat16 *__restrict__ k_in,
    __nv_bfloat16 *__restrict__ k_out, __nv_bfloat16 *__restrict__ k_st,
    const __nv_bfloat16 *__restrict__ k_w, int dk,
    const __nv_bfloat16 *__restrict__ v_in, __nv_bfloat16 *__restrict__ v_out,
    __nv_bfloat16 *__restrict__ v_st, const __nv_bfloat16 *__restrict__ v_w,
    int dv, int T, __nv_bfloat16 *__restrict__ q_hist,
    __nv_bfloat16 *__restrict__ k_hist, __nv_bfloat16 *__restrict__ v_hist) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int g = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
            item_ct1.get_local_id(2);
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_hist;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = sycl::fma(s0, w0, sycl::fma(s1, w1, sycl::fma(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu_qkv(
    const __nv_bfloat16 *q_in, __nv_bfloat16 *q_out, __nv_bfloat16 *q_st,
    const __nv_bfloat16 *q_w, int dq, const __nv_bfloat16 *k_in,
    __nv_bfloat16 *k_out, __nv_bfloat16 *k_st, const __nv_bfloat16 *k_w, int dk,
    const __nv_bfloat16 *v_in, __nv_bfloat16 *v_out, __nv_bfloat16 *v_st,
    const __nv_bfloat16 *v_w, int dv, int T, dpct::queue_ptr stream,
    __nv_bfloat16 *q_hist, __nv_bfloat16 *k_hist, __nv_bfloat16 *v_hist) {
    int tot = dq + dk + dv;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<
            dpct_kernel_name<class k_gdp_conv1d_silu_qkv_9113cf>>(
            sycl::nd_range<3>(sycl::range(1, 1, (tot + 255) / 256) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_gdp_conv1d_silu_qkv(q_in, q_out, q_st, q_w, dq, k_in, k_out,
                                      k_st, k_w, dk, v_in, v_out, v_st, v_w, dv,
                                      T, q_hist, k_hist, v_hist);
            });
    }
}


// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
/*
DPCT1110:53: The total declared local variable size in device function
k_gdp_recurrence_128x8 exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16 *__restrict__ q,         // [T, H, 128]
    const __nv_bfloat16 *__restrict__ k,         // [T, H, n_hh, 128]
    const __nv_bfloat16 *__restrict__ v,         // [T, H, n_hh, 64]
    const __nv_bfloat16 *__restrict__ decay_raw, // [T, H]
    const __nv_bfloat16 *__restrict__ beta_raw,  // [T, H, n_hh]
    const float *__restrict__ A_log,             // [H]
    const float *__restrict__ dt_bias,           // [H]
    float *__restrict__ ssm_state,               // [H, 64, 128]
    __nv_bfloat16 *__restrict__ out,             // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float *__restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {

    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int h = item_ct1.get_group(2);
    const int dv_base = item_ct1.get_group(1) * 8;
    const int dk = item_ct1.get_local_id(2); // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    auto &s_red =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8][4]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_norm =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a =
        neg_exp_a_prebaked ? A_log[h] : -sycl::native::exp(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale = sycl::rsqrt(128.0f);

    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = sycl::fmax(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = sycl::native::exp(g_log);
#pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            /*
            DPCT1118:57: SYCL group functions and algorithms must be encountered
            in converged control flow. You may need to adjust the code.
            */
            /*
            DPCT1065:368: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();
            float k_hat = kv_val * sycl::rsqrt(s_norm[0] + s_norm[1] +
                                               s_norm[2] + s_norm[3] + 1e-6f);

#pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            /*
            DPCT1118:58: SYCL group functions and algorithms must be encountered
            in converged control flow. You may need to adjust the code.
            */
            /*
            DPCT1065:369: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = sycl::fma(delta, k_hat, s[r]);
            }
            /*
            DPCT1118:59: SYCL group functions and algorithms must be encountered
            in converged control flow. You may need to adjust the code.
            */
            /*
            DPCT1065:370: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        /*
        DPCT1118:54: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:365: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        float q_hat =
            q_val *
            sycl::rsqrt(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) *
            q_scale;

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        /*
        DPCT1118:55: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:366: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        /*
        DPCT1118:56: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:367: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

// Zero-barrier, zero-shared-mem, float4/uint2 vectorized 1-warp-per-2-dv-rows GDP recurrence
// (same 192/320-block grid as k_gdp_recurrence_128x8, eliminates 12 __syncthreads()/token).
/*
DPCT1110:60: The total declared local variable size in device function
k_gdp_recurrence_warp128x8 exceeds 128 bytes and may cause high register
pressure. Consult with your hardware vendor to find the total register size
available and adjust the code, or use smaller sub-group size to avoid high
register pressure.
*/
__dpct_inline__ void k_gdp_recurrence_warp128x8(
    const __nv_bfloat16 *__restrict__ q, // [T, H, 128]
    const __nv_bfloat16
        *__restrict__ k, // [T, H, n_hh, 128] or [T, n_hh, H, 128]
    const __nv_bfloat16 *__restrict__ v, // [T, H, n_hh, dv] or [T, n_hh, H, dv]
    const __nv_bfloat16 *__restrict__ decay_raw, // [T, H]
    const __nv_bfloat16 *__restrict__ beta_raw,  // [T, H, n_hh] or [T, n_hh, H]
    const float *__restrict__ A_log,             // [H]
    const float *__restrict__ dt_bias,           // [H]
    float *__restrict__ ssm_state,               // [H, dv, 128]
    __nv_bfloat16 *__restrict__ out,             // [T, H, dv]
    int T, int H, int dv, int n_hh, float decay_lower_bound,
    float *__restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {

    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int h = item_ct1.get_group(2);
    const int wid = item_ct1.get_local_id(2) >>
                    5; // 0..3: 4 warps/block x 2 dv rows = 8 dv rows/block
    const int lane = item_ct1.get_local_id(2) &
                     31; // 0..31: each lane owns 4 consecutive dk elems
    const int dv0 = item_ct1.get_group(1) * 8 + wid * 2;

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (int64_t)h * dv * 128);
    float4 s0 = head_state4[(int64_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(int64_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a =
        neg_exp_a_prebaked ? A_log[h] : -sycl::native::exp(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale = sycl::rsqrt(128.0f);

    for (int t = 0; t < T; ++t) {
        const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        const float decay_f = sycl::native::exp(
            sycl::fmax(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        s0.x() *= decay_f; s0.y() *= decay_f; s0.z() *= decay_f; s0.w() *= decay_f;
        s1.x() *= decay_f; s1.y() *= decay_f; s1.z() *= decay_f; s1.w() *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            const uint2 kb = reinterpret_cast<const uint2*>(k + kh_idx * 128)[lane];
            const float2 k01 = nc_bf162_to_f32x2_dev(kb.x());
            const float2 k23 = nc_bf162_to_f32x2_dev(kb.y());
            const float ksq =
                warp_reduce_sum(k01.x() * k01.x() + k01.y() * k01.y() +
                                k23.x() * k23.x() + k23.y() * k23.y());
            const float kinv = sycl::rsqrt(ksq + 1e-6f);
            const float kx = k01.x() * kinv, ky = k01.y() * kinv,
                        kz = k23.x() * kinv, kw = k23.y() * kinv;

            const float kv0 = warp_reduce_sum(s0.x() * kx + s0.y() * ky +
                                              s0.z() * kz + s0.w() * kw);
            const float kv1 = warp_reduce_sum(s1.x() * kx + s1.y() * ky +
                                              s1.z() * kz + s1.w() * kw);
            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            const float2 vf = nc_bf162_to_f32x2_dev(*reinterpret_cast<const uint32_t*>(v + kh_idx * dv + dv0));
            const float d0 = (vf.x() - kv0) * beta_f;
            const float d1 = (vf.y() - kv1) * beta_f;

            s0.x() = sycl::fma((float)d0, (float)kx, s0.x());
                s0.y() = sycl::fma((float)d0, (float)ky, s0.y());
                s0.z() = sycl::fma((float)d0, (float)kz, s0.z());
                s0.w() = sycl::fma((float)d0, (float)kw, s0.w());
            s1.x() = sycl::fma((float)d1, (float)kx, s1.x());
                s1.y() = sycl::fma((float)d1, (float)ky, s1.y());
                s1.z() = sycl::fma((float)d1, (float)kz, s1.z());
                s1.w() = sycl::fma((float)d1, (float)kw, s1.w());
        }

        const uint2 qb = reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128)[lane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x());
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y());
        const float qsq =
            warp_reduce_sum(q01.x() * q01.x() + q01.y() * q01.y() +
                            q23.x() * q23.x() + q23.y() * q23.y());
        const float qinv = sycl::rsqrt(qsq + 1e-6f) * q_scale;
        const float qx = q01.x() * qinv, qy = q01.y() * qinv,
                    qz = q23.x() * qinv, qw = q23.y() * qinv;

        const float o0 = warp_reduce_sum(s0.x() * qx + s0.y() * qy +
                                         s0.z() * qz + s0.w() * qw);
        const float o1 = warp_reduce_sum(s1.x() * qx + s1.y() * qy +
                                         s1.z() * qz + s1.w() * qw);
        if (lane == 0) {
            *reinterpret_cast<uint32_t*>(out + ((int64_t)t * H + h) * dv + dv0) = nc_f32x2_to_bf162_bits(o0, o1);
        }
        if (ssm_hist != nullptr) {
            float4* hist4 = reinterpret_cast<float4*>(ssm_hist + ((int64_t)t * H + h) * dv * 128);
            hist4[(int64_t)dv0 * 32 + lane] = s0;
            hist4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
        }
    }

    head_state4[(int64_t)dv0 * 32 + lane] = s0;
    head_state4[(int64_t)(dv0 + 1) * 32 + lane] = s1;
}

void nc_gdp_recurrence(const __nv_bfloat16 *q, const __nv_bfloat16 *k,
                       const __nv_bfloat16 *v, const __nv_bfloat16 *decay_raw,
                       const __nv_bfloat16 *beta_raw, const float *A_log,
                       const float *dt_bias, float *ssm_state,
                       __nv_bfloat16 *out, int T, int n_heads, int dk, int dv,
                       int n_hh, float decay_lower_bound,
                       dpct::queue_ptr stream, float *ssm_hist,
                       bool neg_exp_a_prebaked, bool hh_outer) {
    dim3 grid(n_heads, dv / 8);
    const bool aligned =
        ((((uintptr_t)ssm_state | (ssm_hist ? (uintptr_t)ssm_hist : 0u)) & 15u) == 0u) &&
        ((((uintptr_t)q | (uintptr_t)k) & 7u) == 0u) &&
        ((((uintptr_t)v | (uintptr_t)out) & 3u) == 0u);
    if (dk == 128 && (dv & 7) == 0 && aligned) {
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_gdp_recurrence_warp128x8_adab86>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_gdp_recurrence_warp128x8(
                            q, k, v, decay_raw, beta_raw, A_log, dt_bias,
                            ssm_state, out, T, n_heads, dv, n_hh,
                            decay_lower_bound, ssm_hist, neg_exp_a_prebaked,
                            hh_outer);
                    });
        }
        return;
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<
            dpct_kernel_name<class k_gdp_recurrence_128x8_4fee3d>>(
            sycl::nd_range<3>(grid * sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_gdp_recurrence_128x8(q, k, v, decay_raw, beta_raw, A_log,
                                       dt_bias, ssm_state, out, T, n_heads,
                                       n_hh, decay_lower_bound, ssm_hist,
                                       neg_exp_a_prebaked, hh_outer);
            });
    }
}

// ============================================================================
// Exact FP32 WY Chunked Prefill for Householder-3 Gated Delta Product (C=32)
// Exact algebraic identity in FP32 across all SMs (sm_75..sm_120a), zero divergence.
// ============================================================================
struct alignas(128) GdpWyBlock {
    float qk[128][128];
    float gram[128][96];
    float rhs[96][192];
    float wu[128][192];
    float r[160][96];
    float y[160][64];
    float beta[96];
    float g[32];
    float total;
};

__dpct_inline__ float4 d_gdp_wy_norm4(const __nv_bfloat16 *x, int lane) {
    const __nv_bfloat16* p = x + lane * 4;
    float4 a = sycl::float4(nc_bf16_to_f32_dev(p[0]), nc_bf16_to_f32_dev(p[1]),
                            nc_bf16_to_f32_dev(p[2]), nc_bf16_to_f32_dev(p[3]));
    float sq = a.x() * a.x() + a.y() * a.y() + a.z() * a.z() + a.w() * a.w();
    sq = warp_reduce_sum(sq);
    float inv = sycl::rsqrt(sq + 1e-6f);
    return sycl::float4(a.x() * inv, a.y() * inv, a.z() * inv, a.w() * inv);
}

__dpct_inline__ void k_gdp_wy_prepare(
    const __nv_bfloat16 *__restrict__ q, const __nv_bfloat16 *__restrict__ k,
    const __nv_bfloat16 *__restrict__ v,
    const __nv_bfloat16 *__restrict__ decay_raw,
    const __nv_bfloat16 *__restrict__ beta_raw, const float *__restrict__ A_log,
    const float *__restrict__ dt_bias, GdpWyBlock *__restrict__ blocks, int T,
    int H, float decay_lower_bound, bool neg_exp_a_prebaked, bool hh_outer) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int b = item_ct1.get_group(1);
    const int h = b % H;
    const int t0 = (b / H) * 32;
    const int i = item_ct1.get_group(2) * 4 + (item_ct1.get_local_id(2) >> 5);
    const int l = item_ct1.get_local_id(2) & 31;
    const int t = t0 + (i < 96 ? (i / 3) : (i - 96));
    const int th = t * H + h;
    GdpWyBlock& z = blocks[b];

    float4 x = sycl::float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (t < T) {
        if (i < 96) {
            const int u = i % 3;
            const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                            : ((((int64_t)t * H + h) * 3) + u);
            x = d_gdp_wy_norm4(k + kh_idx * 128, l);
        } else {
            float4 qn = d_gdp_wy_norm4(q + (int64_t)th * 128, l);
            const float qs = sycl::rsqrt(128.0f);
            x = sycl::float4(qn.x() * qs, qn.y() * qs, qn.z() * qs, qn.w() * qs);
        }
    }
    reinterpret_cast<float4*>(z.qk[i])[l] = x;

    if (i < 96) {
        const int u = i % 3;
        const int64_t kh_idx = hh_outer ? (((int64_t)t * 3 + u) * H + h)
                                        : ((((int64_t)t * H + h) * 3) + u);
        if (l == 0) {
            z.beta[i] = (t < T) ? d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx])) : 0.0f;
            if (u == 0) {
                if (t < T) {
                    const float neg_exp_a = neg_exp_a_prebaked
                                                ? A_log[h]
                                                : -sycl::native::exp(A_log[h]);
                    const float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + dt_bias[h];
                    z.g[i / 3] = sycl::native::exp(sycl::fmax(
                        neg_exp_a * d_softplus(d_in), decay_lower_bound));
                } else {
                    z.g[i / 3] = 1.0f;
                }
            }
        }
#pragma unroll
        for (int d = l; d < 64; d += 32) {
            z.rhs[i][128 + d] = (t < T) ? nc_bf16_to_f32_dev(v[kh_idx * 64 + d]) : 0.0f;
        }
    }
}

template <int M> __dpct_inline__ void d_gdp_wy_invert(float (&L)[96][97]) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int bottom = (M == 64) ? 32 : M;
    constexpr int items = ((96 + 2 * M - 1) / (2 * M)) * M * bottom;
    constexpr int count = (items + 255) / 256;
    float v[count];
    #pragma unroll
    for (int phase = 0; phase < 2; ++phase) {
        #pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + item_ct1.get_local_id(2);
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            float x = 0.0f;
            if (row < 96) {
                #pragma unroll 4
                for (int kk = 0; kk < (phase ? bottom : M); ++kk) {
                    const int p = base + (phase ? M : 0) + kk;
                    x = sycl::fma(L[row][p], L[p][col], x);
                }
            }
            v[j] = phase ? -x : x;
        }
        /*
        DPCT1118:61: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:371: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
#pragma unroll
        for (int j = 0; j < count; ++j) {
            const int id = j * 256 + item_ct1.get_local_id(2);
            const int base = (id / (M * bottom)) * (2 * M);
            const int row = base + M + (id / M) % bottom;
            const int col = base + (id % M);
            if (row < 96) L[row][col] = v[j];
        }
        /*
        DPCT1118:62: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:372: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
}

__dpct_inline__ void k_gdp_wy_factor(GdpWyBlock *__restrict__ blocks) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    GdpWyBlock &z = blocks[item_ct1.get_group(2)];
    auto &L =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[96][97]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &g =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32][33]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int id = item_ct1.get_local_id(2);
    if (id < 32) {
        float f = 1.0f;
#pragma unroll
        for (int j = id; j >= 0; --j) {
            g[id][j + 1] = f;
            f *= z.g[j];
        }
        g[id][0] = f;
    }
    /*
    DPCT1065:373: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        L[i][j] = (j == i) ? 1.0f : ((j < i) ? (z.beta[i] * z.gram[i][j] * g[i / 3][j / 3 + 1]) : 0.0f);
    }
    /*
    DPCT1065:374: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    d_gdp_wy_invert<1>(L);
    d_gdp_wy_invert<2>(L);
    d_gdp_wy_invert<4>(L);
    d_gdp_wy_invert<8>(L);
    d_gdp_wy_invert<16>(L);
    d_gdp_wy_invert<32>(L);
    d_gdp_wy_invert<64>(L);
    for (int p = id; p < 96 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.gram[i][j] = L[i][j] * z.beta[j];
    }
    for (int p = id; p < 128 * 96; p += 256) {
        const int i = p / 128, j = p % 128;
        const float kk = z.qk[i][j];
        z.rhs[i][j] = -g[i / 3][0] * kk;
        z.r[32 + j][i] = g[31][i / 3 + 1] * kk;
    }
    for (int p = id; p < 32 * 96; p += 256) {
        const int i = p / 96, j = p % 96;
        z.r[i][j] = ((j / 3) <= i) ? (g[i][j / 3 + 1] * z.gram[96 + i][j]) : 0.0f;
    }
    if (id == 0) z.total = g[31][0];
    for (int p = id; p < 32 * 192; p += 256) {
        const int i = p / 192, j = p % 192;
        z.wu[96 + i][j] = (j < 128) ? (g[i][0] * z.qk[96 + i][j]) : 0.0f;
    }
}

__dpct_inline__ void k_gdp_wy_store(float *__restrict__ ssm_state,
                                    __nv_bfloat16 *__restrict__ out,
                                    const GdpWyBlock *__restrict__ blocks,
                                    int T, int H, int start) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int h = item_ct1.get_group(1);
    const GdpWyBlock& z = blocks[h];
    for (int p = item_ct1.get_group(2) * 256 + item_ct1.get_local_id(2);
         p < 160 * 64; p += item_ct1.get_group_range(2) * 256) {
        const int i = p / 64, j = p % 64;
        const float y = z.y[i][j];
        if (i < 32) {
            if (start + i < T) {
                out[((int64_t)(start + i) * H + h) * 64 + j] = nc_f32_to_bf16_dev(y + z.wu[96 + i][128 + j]);
            }
        } else {
            const int64_t idx = ((int64_t)h * 64 + j) * 128 + (i - 32);
            ssm_state[idx] = sycl::fma((float)(z.total), ssm_state[idx], (float)y);
        }
    }
}

size_t nc_gdp_wy_workspace_bytes(int max_sub_T, int n_heads) {
    const int chunks = (max_sub_T + 31) / 32;
    return (size_t)chunks * (size_t)n_heads * sizeof(GdpWyBlock);
}

bool nc_gdp_wy_prefill(cublasHandle_t cublas, void *workspace,
                       size_t workspace_bytes, const __nv_bfloat16 *q,
                       const __nv_bfloat16 *k, const __nv_bfloat16 *v,
                       const __nv_bfloat16 *decay_raw,
                       const __nv_bfloat16 *beta_raw, const float *A_log,
                       const float *dt_bias, float *ssm_state,
                       __nv_bfloat16 *out, int T, int n_heads,
                       float decay_lower_bound, dpct::queue_ptr stream,
                       bool neg_exp_a_prebaked, bool hh_outer) {
    if (!cublas || !workspace || T <= 0 || n_heads <= 0) return false;
    const size_t per_chunk_bytes = (size_t)n_heads * sizeof(GdpWyBlock);
    const int max_chunks = (int)(workspace_bytes / per_chunk_bytes);
    if (max_chunks < 1) return false;
    const int max_sub_T = max_chunks * 32;

    cublasSetStream(cublas, stream);
    constexpr long long stride = (long long)(sizeof(GdpWyBlock) / sizeof(float));
    const float one = 1.0f, zero = 0.0f;
    auto mm = [&](int M, int N, int K, const float* A, int lda, const float* Bp, int ldb,
                  float* C, int ldc, int batch, bool tr, bool add, bool state) -> cublasStatus_t {
        return cublasSgemmStridedBatched(
            cublas, tr ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
            N, M, K, &one,
            Bp, ldb, state ? 8192LL : stride,
            A, lda, stride,
            add ? &one : &zero,
            C, ldc, stride, batch);
    };

    GdpWyBlock* blocks = static_cast<GdpWyBlock*>(workspace);
    for (int t_off = 0; t_off < T; t_off += max_sub_T) {
        const int sub_T = (T - t_off < max_sub_T) ? (T - t_off) : max_sub_T;
        const int count = ((sub_T + 31) / 32) * n_heads;
        const __nv_bfloat16* q_sub = q + (int64_t)t_off * n_heads * 128;
        const __nv_bfloat16* k_sub = k + (int64_t)t_off * 3 * n_heads * 128;
        const __nv_bfloat16* v_sub = v + (int64_t)t_off * 3 * n_heads * 64;
        const __nv_bfloat16* d_sub = decay_raw + (int64_t)t_off * n_heads;
        const __nv_bfloat16* b_sub = beta_raw + (int64_t)t_off * 3 * n_heads;
        __nv_bfloat16* o_sub = out + (int64_t)t_off * n_heads * 64;

        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_gdp_wy_prepare_49a963>>(
                    sycl::nd_range<3>(sycl::range(1, count, 32) *
                                          sycl::range(1, 1, 128),
                                      sycl::range(1, 1, 128)),
                    exp_props,
                    [=](sycl::nd_item<3> item_ct1)
                        [[sycl::reqd_sub_group_size(32)]] {
                            k_gdp_wy_prepare(q_sub, k_sub, v_sub, d_sub, b_sub,
                                             A_log, dt_bias, blocks, sub_T,
                                             n_heads, decay_lower_bound,
                                             neg_exp_a_prebaked, hh_outer);
                        });
        }

        GdpWyBlock* z = blocks;
        if (mm(128, 96, 128, &z->qk[0][0], 128, &z->qk[0][0], 128, &z->gram[0][0], 96, count, true, false, false) != CUBLAS_STATUS_SUCCESS)
            return false;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_gdp_wy_factor_a589bd>>(
                    sycl::nd_range<3>(sycl::range(1, 1, count) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        k_gdp_wy_factor(z);
                    });
        }
        if (mm(96, 192, 96, &z->gram[0][0], 96, &z->rhs[0][0], 192, &z->wu[0][0], 192, count, false, false, false) != CUBLAS_STATUS_SUCCESS)
            return false;

        for (int start = 0; start < sub_T; start += 32, z += n_heads) {
            if (mm(128, 64, 128, &z->wu[0][0], 192, ssm_state, 128, &z->wu[0][0] + 128, 192, n_heads, true, true, true) != CUBLAS_STATUS_SUCCESS)
                return false;
            if (mm(160, 64, 96, &z->r[0][0], 96, &z->wu[0][0] + 128, 192, &z->y[0][0], 64, n_heads, false, false, false) != CUBLAS_STATUS_SUCCESS)
                return false;
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                nc_q(stream)->parallel_for<
                    dpct_kernel_name<class k_gdp_wy_store_9a5e0a>>(
                    sycl::nd_range<3>(sycl::range(1, n_heads, 40) *
                                          sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        k_gdp_wy_store(ssm_state, o_sub, z, sub_T, n_heads,
                                       start);
                    });
            }
        }
    }
    return true;
}

__dpct_inline__ void k_gdp_o_norm_gated(const __nv_bfloat16 *__restrict__ x,
                                        const __nv_bfloat16 *__restrict__ z,
                                        const __nv_bfloat16 *__restrict__ w,
                                        __nv_bfloat16 *__restrict__ out,
                                        int n_heads, int dv, float eps,
                                        uint8_t *__restrict__ out_act_q8,
                                        int K_tot, size_t cs, size_t dsz) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int th = item_ct1.get_group(2);
    int t   = th / n_heads;
    int h   = th % n_heads;
    int tid = item_ct1.get_local_id(2); // 0..63

    auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    int64_t idx = (int64_t)th * dv + tid;
    float g = nc_bf16_to_f32_dev(x[idx]) * d_silu(nc_bf16_to_f32_dev(z[idx]));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float inv_rms = sycl::rsqrt((s_w[0] + s_w[1]) / (float)dv + eps);
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        const int col = h * dv + tid;
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, tid & 31,
                              out_act_q8 + (size_t)t * cs, K_tot, dsz);
    }
}

// Zero-barrier, zero-shared-mem 4-warps/block bf162 gated RMSNorm for prefill (dv == 64, T >= 16).
__dpct_inline__ void k_gdp_o_norm_gated_warp64(
    const __nv_bfloat16 *__restrict__ x, const __nv_bfloat16 *__restrict__ z,
    const __nv_bfloat16 *__restrict__ w, __nv_bfloat16 *__restrict__ out,
    int total_heads, int n_heads, float eps) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int th = item_ct1.get_group(2) * 4 + (item_ct1.get_local_id(2) >> 5);
    if (th >= total_heads) return;
    const int h = th % n_heads;
    const int lane = item_ct1.get_local_id(2) & 31;
    const int64_t base = (int64_t)th * 64;
    const int64_t wbase = (int64_t)h * 64;
    const float2 xv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(x + base)[lane]);
    const float2 zv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(z + base)[lane]);
    const float2 wv = nc_bf162_to_f32x2_dev(reinterpret_cast<const uint32_t*>(w + wbase)[lane]);
    const float g0 = xv.x() * d_silu(zv.x());
    const float g1 = xv.y() * d_silu(zv.y());
    const float inv_rms =
        sycl::rsqrt(warp_reduce_sum(g0 * g0 + g1 * g1) * (1.0f / 64.0f) + eps);
    reinterpret_cast<uint32_t *>(out + base)[lane] =
        nc_f32x2_to_bf162_bits(g0 * inv_rms * wv.x(), g1 * inv_rms * wv.y());
}

void nc_gdp_o_norm_gated(const __nv_bfloat16 *x, const __nv_bfloat16 *z,
                         const __nv_bfloat16 *w, __nv_bfloat16 *out, int T,
                         int n_heads, int head_v_dim, float eps,
                         dpct::queue_ptr stream, uint8_t *out_act_q8) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (head_v_dim & 31) == 0);
    if (!fuse_q8 && head_v_dim == 64 && T >= 16 &&
        ((((uintptr_t)x | (uintptr_t)z | (uintptr_t)w | (uintptr_t)out) & 3u) == 0u)) {
        const int total_heads = T * n_heads;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_gdp_o_norm_gated_warp64_562213>>(
                sycl::nd_range<3>(sycl::range(1, 1, (total_heads + 3) / 4) *
                                      sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_gdp_o_norm_gated_warp64(x, z, w, out, total_heads,
                                                  n_heads, eps);
                    });
        }
        return;
    }
    /*
    DPCT1049:63: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto fuse_q8_nc_act_img_col_bytes_K_tot_ct9 =
                fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0;
            auto fuse_q8_nc_act_img_dsz_K_tot_ct10 =
                fuse_q8 ? nc_act_img_dsz(K_tot) : 0;

            cgh.parallel_for<dpct_kernel_name<class k_gdp_o_norm_gated_d2dd9c>>(
                sycl::nd_range<3>(sycl::range(1, 1, T * n_heads) *
                                      sycl::range(1, 1, head_v_dim),
                                  sycl::range(1, 1, head_v_dim)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_gdp_o_norm_gated(
                            x, z, w, out, n_heads, head_v_dim, eps,
                            fuse_q8 ? out_act_q8 : nullptr, K_tot,
                            fuse_q8_nc_act_img_col_bytes_K_tot_ct9,
                            fuse_q8_nc_act_img_dsz_K_tot_ct10);
                    });
        });
    }
}

// ============================================================================
// 5. DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, KV=1, D=256)
// ============================================================================
__dpct_inline__ void k_kv_cache_append(const __nv_bfloat16 *__restrict__ k,
                                       const __nv_bfloat16 *__restrict__ v,
                                       __nv_bfloat16 *__restrict__ k_cache,
                                       __nv_bfloat16 *__restrict__ v_cache,
                                       int pos_start, int T, int D) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int64_t dst = (int64_t)(pos_start + t) * D + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

__dpct_inline__ void k_kv_cache_append_q8_0(const __nv_bfloat16 *__restrict__ k,
                                            const __nv_bfloat16 *__restrict__ v,
                                            uint8_t *__restrict__ k_cache,
                                            uint8_t *__restrict__ v_cache,
                                            int pos_start, int T, int D) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t b =
        ((int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
         item_ct1.get_local_id(2)) >>
        5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = item_ct1.get_local_id(2) & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(pos_start + t) * (blocks_per_tok * 34) + blk * 34;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float amax = sycl::fabs(xf);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            /*
            DPCT1108:64: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            amax = sycl::fmax(
                amax, dpct::experimental::permute_sub_group_by_xor(
                          0xffffffffu,
                          sycl::ext::oneapi::this_work_item::get_sub_group(),
                          amax, off));
        }
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = sycl::vec<float, 1>{(xf * id)}
                    .convert<int, sycl::rounding_mode::rte>()[0];
        q = sycl::max(-127, sycl::min(127, q));
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t *>(dst) = sycl::bit_cast<unsigned short,
                                                                sycl::half>(
                sycl::vec<float, 1>(d)
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0]);
        }
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

__dpct_inline__ void k_kv_cache_append_q4_0(const __nv_bfloat16 *__restrict__ k,
                                            const __nv_bfloat16 *__restrict__ v,
                                            uint8_t *__restrict__ k_cache,
                                            uint8_t *__restrict__ v_cache,
                                            int pos_start, int T, int D) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t b =
        ((int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
         item_ct1.get_local_id(2)) >>
        5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = item_ct1.get_local_id(2) & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(pos_start + t) * (blocks_per_tok * 18) + blk * 18;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float vmax = xf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            /*
            DPCT1108:65: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            const float o = dpct::experimental::permute_sub_group_by_xor(
                0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                vmax, off);
            if (sycl::fabs(o) > sycl::fabs(vmax) ||
                (sycl::fabs(o) == sycl::fabs(vmax) && o > vmax)) vmax = o;
        }
        const float d  = vmax * (-0.125f);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int xi = sycl::vec<float, 1>{(xf * id + 8.0f)}
                     .convert<int, sycl::rounding_mode::rte>()[0];
        xi = sycl::max(0, sycl::min(15, xi));
        /*
        DPCT1108:66: '__shfl_down_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        const int xi_hi = dpct::experimental::shift_sub_group_left(
            0xffffffffu, sycl::ext::oneapi::this_work_item::get_sub_group(), xi,
            16);
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t *>(dst) = sycl::bit_cast<unsigned short,
                                                                sycl::half>(
                sycl::vec<float, 1>(d)
                    .convert<sycl::half, sycl::rounding_mode::automatic>()[0]);
        }
        if (lane < 16) {
            dst[2 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
        }
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

void nc_kv_cache_append(const __nv_bfloat16 *k, const __nv_bfloat16 *v,
                        void *k_cache, void *v_cache, int pos_start, int T,
                        int head_dim, dpct::queue_ptr stream,
                        NcKvType kv_type) {
    if (T <= 0) return;
    if (kv_type == NcKvType::BF16) {
        int64_t total = (int64_t)T * head_dim;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_kv_cache_append_f3c841>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_kv_cache_append(
                        k, v,
                        static_cast<sycl::ext::oneapi::bfloat16 *>(k_cache),
                        static_cast<sycl::ext::oneapi::bfloat16 *>(v_cache),
                        pos_start, T, head_dim);
                });
        }
    } else if (kv_type == NcKvType::Q8_0) {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_kv_cache_append_q8_0_487e06>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total_blocks + 7) / 8)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_kv_cache_append_q8_0(k, v,
                                               static_cast<uint8_t *>(k_cache),
                                               static_cast<uint8_t *>(v_cache),
                                               pos_start, T, head_dim);
                    });
        }
    } else {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_kv_cache_append_q4_0_1804fc>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total_blocks + 7) / 8)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_kv_cache_append_q4_0(k, v,
                                               static_cast<uint8_t *>(k_cache),
                                               static_cast<uint8_t *>(v_cache),
                                               pos_start, T, head_dim);
                    });
        }
    }
}

__dpct_inline__ void
k_idx_k_cache_append(const __nv_bfloat16 *__restrict__ k_idx,
                     __nv_bfloat16 *__restrict__ idx_k_cache, int pos_start,
                     int T, int D) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    int64_t idx = (int64_t)item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                  item_ct1.get_local_id(2);
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    idx_k_cache[(int64_t)(pos_start + t) * D + d] = k_idx[idx];
}

void nc_idx_k_cache_append(const __nv_bfloat16 *k_idx,
                           __nv_bfloat16 *idx_k_cache, int pos_start, int T,
                           int idx_dim, dpct::queue_ptr stream) {
    int64_t total = (int64_t)T * idx_dim;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_idx_k_cache_append_8ea18e>>(
                sycl::nd_range<3>(
                    sycl::range(1, 1, (int)((total + 255) / 256)) *
                        sycl::range(1, 1, 256),
                    sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_idx_k_cache_append(k_idx, idx_k_cache, pos_start, T,
                                         idx_dim);
                });
    }
}

// Vectorized 128-bit LDG.E.128 DSA Lightning Indexer scorer (8 keys/block, shared Q_idx, ~850 GB/s at 256K!)
/*
DPCT1110:67: The total declared local variable size in device function
k_dsa_indexer_scores_vec exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void
k_dsa_indexer_scores_vec(const __nv_bfloat16 *__restrict__ q_idx,
                         const __nv_bfloat16 *__restrict__ w_idx,
                         const __nv_bfloat16 *__restrict__ idx_k_cache,
                         float *__restrict__ scores, int pos_start,
                         int score_stride, int idx_heads, float w_scale) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(1);
    const int q_pos = pos_start + t;
    const int tid = item_ct1.get_local_id(2);
    const int hw = tid >> 4;     // 0..7 (8 keys per 128-thread block)
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 BF16s = 128 dims)

    auto &s_q = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::uint4[8][16]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_w = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());

    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4;
        const int v = tid & 15;
        /*
        DPCT1098:375: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        s_q[h][v] =
            *(reinterpret_cast<const sycl::uint4 *>(q_tok + (int64_t)h * 128) +
              v);
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);

    const int j = item_ct1.get_group(2) * 8 + hw;
    const bool valid = (j <= q_pos);
    const uint4 kb = valid
                         /*
                         DPCT1098:376: The '*' expression is used instead of the
                         __ldg call. These two expressions do not provide the
                         exact same functionality. Check the generated code for
                         potential precision and/or performance issues.
                         */
                         ? *(reinterpret_cast<const sycl::uint4 *>(
                                 idx_k_cache + (int64_t)j * 128) +
                             slane)
                         : sycl::uint4(0u, 0u, 0u, 0u);
    const float2 k01 = nc_bf162_to_f32x2_dev(kb.x());
    const float2 k23 = nc_bf162_to_f32x2_dev(kb.y());
    const float2 k45 = nc_bf162_to_f32x2_dev(kb.z());
    const float2 k67 = nc_bf162_to_f32x2_dev(kb.w());

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x());
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y());
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z());
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w());
        float dot = q01.x() * k01.x() + q01.y() * k01.y() + q23.x() * k23.x() +
                    q23.y() * k23.y() + q45.x() * k45.x() + q45.y() * k45.y() +
                    q67.x() * k67.x() + q67.y() * k67.y();
        /*
        DPCT1108:68: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        dot += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            dot, 8);
        /*
        DPCT1108:69: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        dot += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            dot, 4);
        /*
        DPCT1108:70: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        dot += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            dot, 2);
        /*
        DPCT1108:71: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        dot += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            dot, 1);
        if (slane == 0) {
            total = sycl::fma(s_w[h], sycl::fmax(0.0f, dot), total);
        }
    }
    if (valid && slane == 0) {
        scores[(int64_t)t * score_stride + j] = total;
    }
}

// Tensor Core (sm_80+/sm_89/sm_120a) DSA Lightning Indexer prefill scorer:
// 32 query tokens x 32 keys per CTA (64 threads = 2 warps), 32x less K-cache DRAM traffic + BF16 WMMA TC.
#if 0  // CUDA-only Tensor Core kernel: not used on SYCL
__dpct_inline__ void
k_dsa_indexer_scores_tc(const __nv_bfloat16 *__restrict__ q_idx,
                        const __nv_bfloat16 *__restrict__ w_idx,
                        const __nv_bfloat16 *__restrict__ idx_k_cache,
                        float *__restrict__ scores, int pos_start, int T,
                        int score_stride, int idx_heads, float w_scale) {
#if !defined(STRATA_USE_HIP) && defined(DPCT_COMPATIBILITY_TEMP) &&            \
    (DPCT_COMPATIBILITY_TEMP >= 800)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int j0 = item_ct1.get_group(2) * 32;
    const int t0 = item_ct1.get_group(1) * 32;
    const int tid = item_ct1.get_local_id(2); // 0..63
    const int wid = tid >> 5;          // 0..1 (16 query tokens each)
    const int tc = sycl::min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = sycl::min(32, (pos_start + t0 + tc) - j0);

    auto &s_Q = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::ext::oneapi::bfloat16[32][128]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_K = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::ext::oneapi::bfloat16[32][128]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_W =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32][8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_dot =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32][32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_tot =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32][32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

#pragma unroll
    for (int idx = tid; idx < 32 * 32; idx += 64) {
        s_tot[idx >> 5][idx & 31] = 0.0f;
    }
    if (tid < 32) {
#pragma unroll
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(__ldg(w_idx + (int64_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+31][0..127] once into s_K (32 * 16 uint4s = 512 uint4s -> 8 uint4s/thread)
    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4;       // 0..31
        const int kc = (idx & 15) << 3;
        *reinterpret_cast<uint4 *>(&s_K[jr][kc]) =
            (jr < jc)
                /*
                DPCT1098:377: The '*' expression is used instead of the __ldg
                call. These two expressions do not provide the exact same
                functionality. Check the generated code for potential precision
                and/or performance issues.
                */
                ? *(idx_k_cache + (int64_t)(j0 + jr) * 128 + kc)
                : sycl::uint4(0u, 0u, 0u, 0u);
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            *reinterpret_cast<uint4 *>(&s_Q[qr][kc]) =
                (qr < tc)
                    /*
                    DPCT1098:378: The '*' expression is used instead of the
                    __ldg call. These two expressions do not provide the exact
                    same functionality. Check the generated code for potential
                    precision and/or performance issues.
                    */
                    ? *(q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * 128 + kc)
                    : sycl::uint4(0u, 0u, 0u, 0u);
        }
        /*
        DPCT1118:72: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c0, c1;
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), (c0).get(),
            0.0f);
        nvcuda::wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            /*
            DPCT1135:75: Please check if joint_matrix implementations support
            the combination of data type and matrix shape type in the target
            hardware.
            */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::a, 16, 16, 16,
                sycl::ext::oneapi::bfloat16,
                dpct::experimental::matrix::row_major>
                a;
            /*
            DPCT1135:76: Please check if joint_matrix implementations support
            the combination of data type and matrix shape type in the target
            hardware.
            */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::b, 16, 16, 16,
                sycl::ext::oneapi::bfloat16,
                dpct::experimental::matrix::col_major>
                b0, b1;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), a.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_Q[wid * 16][k0]),
                128);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), b0.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_K[0][k0]),
                128);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), b1.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_K[16][k0]),
                128);
            nvcuda::wmma::mma_sync(c0, a, b0, c0);
            nvcuda::wmma::mma_sync(c1, a, b1, c1);
        }
        nvcuda::wmma::store_matrix_sync(
            &s_dot[wid * 16][0], c0, 32,
            sycl::ext::oneapi::experimental::matrix::layout::row_major);
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][16], c1, 32, nvcuda::wmma::mem_row_major);
        /*
        DPCT1118:73: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);

        for (int idx = tid; idx < 32 * 32; idx += 64) {
            const int qr = idx >> 5;
            const int jr = idx & 31;
            s_tot[qr][jr] = sycl::fma(
                s_W[qr][h], sycl::fmax(0.0f, s_dot[qr][jr]), s_tot[qr][jr]);
        }
        /*
        DPCT1118:74: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int qr = idx >> 5;
        const int jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) {
            scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}
#endif

__dpct_inline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = sycl::bit_cast<unsigned int>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__dpct_inline__ void k_dsa_radix_topk(const float *__restrict__ scores,
                                      int score_stride,
                                      int32_t *__restrict__ topk_out,
                                      int pos_start, int topk) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    const int tid = item_ct1.get_local_id(2);
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (kv_len <= topk) {
#pragma unroll
        for (int i = tid; i < topk; i += item_ct1.get_local_range(2))
            dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (int64_t)t * score_stride;
    auto &hist =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_prefix =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_rem =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_write_cnt =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_write_cnt = 0; }
    /*
    DPCT1065:379: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();

    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        /*
        DPCT1118:77: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:381: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        uint32_t pref = s_prefix;
        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += item_ct1.get_local_range(2)) {
            uint32_t key = float_to_ordered_u32(s_row[j]);
            if ((key & mask) == pref) {
                dpct::atomic_fetch_add<
                    sycl::access::address_space::generic_space>(
                    &hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        /*
        DPCT1118:78: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:382: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        /*
        DPCT1118:79: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:383: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }

    const uint32_t thresh = s_prefix;
    for (int j = tid; j < kv_len; j += item_ct1.get_local_range(2)) {
        if (float_to_ordered_u32(s_row[j]) > thresh) {
            uint32_t pos = dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
    /*
    DPCT1065:380: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (int j = tid; j < kv_len; j += item_ct1.get_local_range(2)) {
        if (float_to_ordered_u32(s_row[j]) == thresh) {
            uint32_t pos = dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
}

// Multi-block 11-bit parallel radix Top-K for long-context decode (kv_len up to 262,144+ in ~20 us!)
// topk_scratch layout: [0..2047] g_hist, [2048..2051] g_meta {bound_bin, rem, out_cnt, cand_cnt}, [2052..] g_cand_idx
__dpct_inline__ void k_dsa_hist11(const float *__restrict__ scores, int kv_len,
                                  uint32_t *__restrict__ g_hist) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_hist =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[2048]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
#pragma unroll
    for (int b = item_ct1.get_local_id(2); b < 2048;
         b += item_ct1.get_local_range(2)) s_hist[b] = 0;
    /*
    DPCT1065:384: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();

    const int stride = item_ct1.get_group_range(2) * item_ct1.get_local_range(2);
    for (int j = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         j < kv_len; j += stride) {
        /*
        DPCT1098:386: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        uint32_t bin = float_to_ordered_u32(*(scores + j)) >> 21;
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &s_hist[bin], 1u);
    }
    /*
    DPCT1065:385: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();

    for (int b = item_ct1.get_local_id(2); b < 2048;
         b += item_ct1.get_local_range(2)) {
        uint32_t c = s_hist[b];
        if (c)
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                &g_hist[b], c);
    }
}

__dpct_inline__ void k_dsa_find_bin11(const uint32_t *__restrict__ g_hist,
                                      uint32_t *__restrict__ g_meta, int topk) {
    // 256-thread parallel coalesced load of 2048 bins (8 bins/thread, descending) -> ~2.5 us vs 62.5 us serial!
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_h =
    *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[2048]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_grp =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2);
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    /*
    DPCT1098:387: The '*' expression is used instead of the __ldg call. These
    two expressions do not provide the exact same functionality. Check the
    generated code for potential precision and/or performance issues.
    */
    s4[tid] = *(g4 + tid);
    /*
    DPCT1098:388: The '*' expression is used instead of the __ldg call. These
    two expressions do not provide the exact same functionality. Check the
    generated code for potential precision and/or performance issues.
    */
    s4[tid + 256] = *(g4 + tid + 256);
    item_ct1.barrier(sycl::access::fence_space::local_space);

    // Group tid covers bins [2047 - tid*8 .. 2040 - tid*8] in descending order
    const int b_hi = 2047 - tid * 8;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) gsum += s_h[b_hi - k];
    s_grp[tid] = gsum;
    item_ct1.barrier(sycl::access::fence_space::local_space);

    if (tid == 0) {
        uint32_t rem = (uint32_t)topk;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            uint32_t gs = s_grp[g];
            if (gs >= rem) {
                int bh = 2047 - g * 8;
                for (int k = 0; k < 8; ++k) {
                    uint32_t c = s_h[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        g_meta[0] = chosen;
        g_meta[1] = rem;
        g_meta[2] = 0; // out_cnt
        g_meta[3] = 0; // cand_cnt
    }
}

__dpct_inline__ void k_dsa_emit11(const float *__restrict__ scores, int kv_len,
                                  int topk, uint32_t *__restrict__ g_meta,
                                  int32_t *__restrict__ topk_out,
                                  uint32_t *__restrict__ g_cand) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const uint32_t bound_bin = g_meta[0];
    const int stride = item_ct1.get_group_range(2) * item_ct1.get_local_range(2);
    for (int j = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                 item_ct1.get_local_id(2);
         j < kv_len; j += stride) {
        /*
        DPCT1098:389: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        uint32_t bin = float_to_ordered_u32(*(scores + j)) >> 21;
        if (bin > bound_bin) {
            uint32_t pos = dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(&g_meta[2], 1u);
            if ((int)pos < topk) topk_out[pos] = j;
        } else if (bin == bound_bin) {
            uint32_t cpos = dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(&g_meta[3], 1u);
            g_cand[cpos] = (uint32_t)j;
        }
    }
}

__dpct_inline__ void k_dsa_finish11(const float *__restrict__ scores, int topk,
                                    uint32_t *__restrict__ g_meta,
                                    int32_t *__restrict__ topk_out,
                                    const uint32_t *__restrict__ g_cand) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int tid = item_ct1.get_local_id(2);
    const uint32_t bound_bin = g_meta[0];
    const uint32_t rem0      = g_meta[1];
    const uint32_t out_base  = g_meta[2];
    const uint32_t n_cand    = g_meta[3];
    if (rem0 == 0 || n_cand == 0 || (int)out_base >= topk) return;

    auto &hist =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[256]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_prefix =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_rem =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_wcnt =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

    if (tid == 0) {
        s_prefix = bound_bin << 21;
        s_rem    = rem0;
        s_wcnt   = out_base;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);

    // 3 radix passes covering remaining 21 bits: [20..14] (7b), [13..7] (7b), [6..0] (7b)
    const int shifts[3] = {14, 7, 0};
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p];
        const uint32_t mask = ~0u << (shift + 7);
        if (tid < 128) hist[tid] = 0;
        /*
        DPCT1118:80: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        const uint32_t pref = s_prefix;
        for (uint32_t i = (uint32_t)tid; i < n_cand;
             i += item_ct1.get_local_range(2)) {
            /*
            DPCT1098:391: The '*' expression is used instead of the __ldg call.
            These two expressions do not provide the exact same functionality.
            Check the generated code for potential precision and/or performance
            issues.
            */
            uint32_t key = float_to_ordered_u32(*(scores + g_cand[i]));
            if ((key & mask) == pref) {
                dpct::atomic_fetch_add<
                    sycl::access::address_space::generic_space>(
                    &hist[(key >> shift) & 0x7Fu], 1u);
            }
        }
        /*
        DPCT1118:81: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 127; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        /*
        DPCT1118:82: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }

    const uint32_t thresh = s_prefix;
    for (uint32_t i = (uint32_t)tid; i < n_cand;
         i += item_ct1.get_local_range(2)) {
        uint32_t j = g_cand[i];
        /*
        DPCT1098:392: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        if (float_to_ordered_u32(*(scores + j)) > thresh) {
            uint32_t pos = dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
    /*
    DPCT1065:390: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    for (uint32_t i = (uint32_t)tid; i < n_cand;
         i += item_ct1.get_local_range(2)) {
        uint32_t j = g_cand[i];
        /*
        DPCT1098:393: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        if (float_to_ordered_u32(*(scores + j)) == thresh) {
            uint32_t pos = dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
}

void nc_dsa_indexer_topk(const __nv_bfloat16 *q_idx, const __nv_bfloat16 *w_idx,
                         const __nv_bfloat16 *idx_k_cache, float *score_scratch,
                         int32_t *topk_out, int pos_start, int T, int idx_heads,
                         int idx_dim, int topk, dpct::queue_ptr stream,
                         uint32_t *topk_scratch, bool use_tc) {
    int max_kv = pos_start + T;
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
    (void)use_tc;

    {
        dim3 grid((max_kv + 7) / 8, T);
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<
                dpct_kernel_name<class k_dsa_indexer_scores_vec_fc9979>>(
                sycl::nd_range<3>(grid * sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_dsa_indexer_scores_vec(q_idx, w_idx, idx_k_cache,
                                                 score_scratch, pos_start,
                                                 max_kv, idx_heads, w_scale);
                    });
        }
    }

    if (T == 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        nc_q(stream)->memset(g_hist, 0, 2048 * sizeof(uint32_t));
        int nb = (max_kv + 4095) / 4096;
        if (nb > 82) nb = 82;
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_dsa_hist11_46c0d7>>(
                sycl::nd_range<3>(sycl::range(1, 1, nb) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_dsa_hist11(score_scratch, max_kv, g_hist);
                });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_dsa_find_bin11_aed403>>(
                    sycl::nd_range<3>(sycl::range(1, 1, 256),
                                      sycl::range(1, 1, 256)),
                    exp_props, [=](sycl::nd_item<3> item_ct1) {
                        k_dsa_find_bin11(g_hist, g_meta, topk);
                    });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_dsa_emit11_b904ea>>(
                sycl::nd_range<3>(sycl::range(1, 1, nb) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_dsa_emit11(score_scratch, max_kv, topk, g_meta, topk_out,
                                 g_cand);
                });
        }
        {
            auto exp_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::oneapi::experimental::use_root_sync};

            nc_q(stream)->parallel_for<dpct_kernel_name<class k_dsa_finish11_673a2a>>(
                sycl::nd_range<3>(sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_dsa_finish11(score_scratch, topk, g_meta, topk_out,
                                   g_cand);
                });
        }
    } else {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_dsa_radix_topk_4a15ba>>(
            sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_dsa_radix_topk(score_scratch, max_kv, topk_out, pos_start,
                                 topk);
            });
    }
}

template <NcKvType KV>
__dpct_inline__ void d_unpack_smem_kv8(const uint4 *smem_row, int lane,
                                       float out[8]) {
    if constexpr (KV == NcKvType::BF16) {
        const uint4 kb = smem_row[lane];
        const float2 p01 = nc_bf162_to_f32x2_dev(kb.x());
        const float2 p23 = nc_bf162_to_f32x2_dev(kb.y());
        const float2 p45 = nc_bf162_to_f32x2_dev(kb.z());
        const float2 p67 = nc_bf162_to_f32x2_dev(kb.w());
        out[0] = p01.x(); out[1] = p01.y();
        out[2] = p23.x(); out[3] = p23.y();
        out[4] = p45.x(); out[5] = p45.y();
        out[6] = p67.x(); out[7] = p67.y();
    } else if constexpr (KV == NcKvType::Q8_0) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 34;
        const float d =
            sycl::vec<sycl::half, 1>(
                sycl::bit_cast<sycl::half, unsigned short>(
                    *reinterpret_cast<const uint16_t *>(bp)))
                .convert<float, sycl::rounding_mode::automatic>()[0];
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + ((lane & 3) << 3));
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = d * static_cast<float>(qs[i]);
    } else {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 18;
        const float d =
            sycl::vec<sycl::half, 1>(
                sycl::bit_cast<sycl::half, unsigned short>(
                    *reinterpret_cast<const uint16_t *>(bp)))
                .convert<float, sycl::rounding_mode::automatic>()[0];
        const uint8_t* qs = bp + 2 + ((lane & 1) << 3);
        const int shift = (lane & 2) << 1; // 0 for low nibble (0..15), 4 for high nibble (16..31)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = d * static_cast<float>(((qs[i] >> shift) & 0xF) - 8);
        }
    }
}

// Roofline 16-Warp Shared-KV MQA FlashAttention (reads K,V ONCE across all 16 Q heads via LDG.E.128!)
// 16 warps (512 threads) = 16 Q heads; 32 lanes x 8 dims = 256 head_dim; 8 KV vectors per tile in smem!
template <NcKvType KV>
/*
DPCT1110:83: The total declared local variable size in device function
k_mqa_attn_mqa16 exceeds 128 bytes and may cause high register pressure. Consult
with your hardware vendor to find the total register size available and adjust
the code, or use smaller sub-group size to avoid high register pressure.
*/
void k_mqa_attn_mqa16(const __nv_bfloat16 *__restrict__ q,
                      const void *__restrict__ k_cache,
                      const void *__restrict__ v_cache,
                      const int32_t *__restrict__ sparse_idx, int topk,
                      __nv_bfloat16 *__restrict__ direct_out,
                      float *__restrict__ partial_out,
                      float *__restrict__ partial_ml, int pos_start,
                      int n_heads, int n_splits) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int n_hg = n_heads >> 4; // 1 for Nano-95B (16h), 2 for Flash-422B (32h)
    const int t = item_ct1.get_group(2) / n_hg;
    const int hg = item_ct1.get_group(2) % n_hg;
    const int sp = item_ct1.get_group(1);
    const int tid = item_ct1.get_local_id(2); // 0..511
    const int wid  = tid >> 5;     // 0..15 (local Q head)
    const int lane = tid & 31;     // 0..31 (8 dims/lane)
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1 = sycl::min(i0 + chunk, kv_len);

    constexpr int ROW_BYTES = (KV == NcKvType::BF16) ? 512 : ((KV == NcKvType::Q8_0) ? 272 : 144);
    constexpr int ROW_U4    = ROW_BYTES / 16; // 32 (BF16), 17 (Q8_0), 9 (Q4_0)
    constexpr int SMEM_U4   = (KV == NcKvType::BF16) ? 32 : ((KV == NcKvType::Q8_0) ? 18 : 10);
    auto &s_k = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::uint4[8][SMEM_U4]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::uint4[8][SMEM_U4]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());

    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    /*
    DPCT1098:394: The '*' expression is used instead of the __ldg call. These
    two expressions do not provide the exact same functionality. Check the
    generated code for potential precision and/or performance issues.
    */
    const uint4 qb =
        *(reinterpret_cast<const sycl::uint4 *>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x());
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y());
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z());
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w());
    const float q0 = q01.x() * scale, q1 = q01.y() * scale;
    const float q2 = q23.x() * scale, q3 = q23.y() * scale;
    const float q4 = q45.x() * scale, q5 = q45.y() * scale;
    const float q6 = q67.x() * scale, q7 = q67.y() * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;        // 0 -> K, 1 -> V
    const int ld_tk       = (tid >> 5) & 7;  // 0..7
    const int ld_d8       = tid & 31;        // 0..31
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_cache);

    for (int base = i0; base < i1; base += 8) {
        const int cnt = sycl::min(8, i1 - base);
        int kv_pos = -1;
        if (ld_tk < cnt) {
            /*
            DPCT1098:395: The '*' expression is used instead of the __ldg call.
            These two expressions do not provide the exact same functionality.
            Check the generated code for potential precision and/or performance
            issues.
            */
            kv_pos = sp_row ? *(sp_row + base + ld_tk) : (base + ld_tk);
        }
        if (kv_pos >= 0 && ld_d8 < ROW_U4) {
            if (!is_v_loader) {
                /*
                DPCT1098:396: The '*' expression is used instead of the __ldg
                call. These two expressions do not provide the exact same
                functionality. Check the generated code for potential precision
                and/or performance issues.
                */
                s_k[ld_tk][ld_d8] =
                    *(reinterpret_cast<const sycl::uint4 *>(
                          k_bytes + (int64_t)kv_pos * ROW_BYTES) +
                      ld_d8);
            } else {
                /*
                DPCT1098:397: The '*' expression is used instead of the __ldg
                call. These two expressions do not provide the exact same
                functionality. Check the generated code for potential precision
                and/or performance issues.
                */
                s_v[ld_tk][ld_d8] =
                    *(reinterpret_cast<const sycl::uint4 *>(
                          v_bytes + (int64_t)kv_pos * ROW_BYTES) +
                      ld_d8);
            }
        }
        /*
        DPCT1118:84: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);

#pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            /*
            DPCT1098:398: The '*' expression is used instead of the __ldg call.
            These two expressions do not provide the exact same functionality.
            Check the generated code for potential precision and/or performance
            issues.
            */
            int pos = sp_row ? *(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            float kv[8];
            d_unpack_smem_kv8<KV>(s_k[tk], lane, kv);
            float dot = q0 * kv[0] + q1 * kv[1]
                      + q2 * kv[2] + q3 * kv[3]
                      + q4 * kv[4] + q5 * kv[5]
                      + q6 * kv[6] + q7 * kv[7];
            float qk = warp_reduce_sum(dot);

            float new_max = sycl::fmax(m_max, qk);
            float alpha =
                (m_max == -FLT_MAX) ? 0.0f : sycl::native::exp(m_max - new_max);
            float p = sycl::native::exp(qk - new_max);

            float vv[8];
            d_unpack_smem_kv8<KV>(s_v[tk], lane, vv);

            a0 = sycl::fma(a0, alpha, p * vv[0]);
            a1 = sycl::fma(a1, alpha, p * vv[1]);
            a2 = sycl::fma(a2, alpha, p * vv[2]);
            a3 = sycl::fma(a3, alpha, p * vv[3]);
            a4 = sycl::fma(a4, alpha, p * vv[4]);
            a5 = sycl::fma(a5, alpha, p * vv[5]);
            a6 = sycl::fma(a6, alpha, p * vv[6]);
            a7 = sycl::fma(a7, alpha, p * vv[7]);
            l_sum = sycl::fma(l_sum, alpha, p);
            m_max = new_max;
        }
        /*
        DPCT1118:85: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x() = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y() = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z() = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w() = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4 *>(po)[0] = sycl::float4(a0, a1, a2, a3);
        reinterpret_cast<float4 *>(po)[1] = sycl::float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

template <NcKvType KV>
__dpct_inline__ float d_load_kv_elem(const void *cache, int kv_pos, int d,
                                     int head_dim) {
    if constexpr (KV == NcKvType::BF16) {
        return nc_bf16_to_f32_dev(static_cast<const __nv_bfloat16*>(cache)[(int64_t)kv_pos * head_dim + d]);
    } else if constexpr (KV == NcKvType::Q8_0) {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 34) + blk * 34;
        const float scale =
            sycl::vec<sycl::half, 1>(
                sycl::bit_cast<sycl::half, unsigned short>(
                    *reinterpret_cast<const uint16_t *>(bp)))
                .convert<float, sycl::rounding_mode::automatic>()[0];
        return scale * static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[sub]);
    } else {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 18) + blk * 18;
        const float scale =
            sycl::vec<sycl::half, 1>(
                sycl::bit_cast<sycl::half, unsigned short>(
                    *reinterpret_cast<const uint16_t *>(bp)))
                .convert<float, sycl::rounding_mode::automatic>()[0];
        const uint8_t b = bp[2 + (sub & 15)];
        const int q = ((sub < 16) ? (b & 0xF) : (b >> 4)) - 8;
        return scale * static_cast<float>(q);
    }
}

template <NcKvType KV>
void k_mqa_attn_split(const __nv_bfloat16* __restrict__ q,
                                 const void* __restrict__ k_cache,
                                 const void* __restrict__ v_cache,
                                 const int32_t* __restrict__ sparse_idx,
                                 int topk,
                                 float* __restrict__ partial_out,
                                 float* __restrict__ partial_ml,
                                 int pos_start, int n_heads, int n_splits) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int th = item_ct1.get_group(2);
    const int sp = item_ct1.get_group(1);
    const int t     = th / n_heads;
    const int d = item_ct1.get_local_id(2); // 0..255
    const int lane  = d & 31;
    const int wid   = d >> 5;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1 = sycl::min(i0 + chunk, kv_len);

    auto &s_dot =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const float scale = sycl::rsqrt(256.0f);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * 256 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int kv_pos = sp_row ? sp_row[i] : i;
        if (kv_pos < 0) continue;
        float k_val = d_load_kv_elem<KV>(k_cache, kv_pos, d, 256);
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        /*
        DPCT1118:86: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);
        float qk = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                 + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];

        float new_max = sycl::fmax(m_max, qk);
        float alpha =
            (m_max == -FLT_MAX) ? 0.0f : sycl::native::exp(m_max - new_max);
        float p = sycl::native::exp(qk - new_max);
        float v_val   = d_load_kv_elem<KV>(v_cache, kv_pos, d, 256);
        acc = sycl::fma(acc, alpha, p * v_val);
        l_sum = sycl::fma(l_sum, alpha, p);
        m_max = new_max;
        /*
        DPCT1118:87: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * 256 + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

__dpct_inline__ void k_mqa_attn_merge(const float *__restrict__ partial_out,
                                      const float *__restrict__ partial_ml,
                                      __nv_bfloat16 *__restrict__ out,
                                      int n_splits,
                                      uint8_t *__restrict__ out_act_q8,
                                      int K_tot, size_t dsz) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int th = item_ct1.get_group(2);
    const int d = item_ct1.get_local_id(2);

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = sycl::native::exp(m - g_max);
            g_sum = sycl::fma(l, w, g_sum);
            g_acc = sycl::fma(
                (float)(partial_out[((int64_t)th * n_splits + sp) * 256 + d]),
                w, g_acc);
        }
    }
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
    int64_t idx = (int64_t)th * 256 + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(idx >> 5), d & 31, out_act_q8, K_tot, dsz);
    }
}

__dpct_inline__ void nc_mma_m16n8k16_bf16(float *x, const uint32_t *, uint32_t, uint32_t) {
    (void)x;   // CUDA TC intrinsic: SYCL build uses the fallback paths
}

__dpct_inline__ uint32_t nc_pack_bf16_pair_dev(float x, float y) {
    __nv_bfloat16 bx = nc_f32_to_bf16_dev(x);
    __nv_bfloat16 by = nc_f32_to_bf16_dev(y);
    uint16_t ux = 0, uy = 0;
    memcpy(&ux, &bx, 2);
    memcpy(&uy, &by, 2);
    return (uint32_t)ux | ((uint32_t)uy << 16);
}

// Exact Tiled cp.async + BF16 mma.sync.m16n8k16 MQA Prefill (sm_80..sm_120a)
// Two-pass hi+lo probability residual preserves full FP32 softmax precision (zero BF16 truncation).
/*
DPCT1110:89: The total declared local variable size in device function
k_mqa_attn_tiled_tc exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
#if 0  // CUDA-only Tensor Core kernel: not used on SYCL
void k_mqa_attn_tiled_tc(const __nv_bfloat16 *__restrict__ q,
                         const __nv_bfloat16 *__restrict__ k,
                         const __nv_bfloat16 *__restrict__ v,
                         const int32_t *__restrict__ idx, int top,
                         __nv_bfloat16 *__restrict__ o, int pos, int H, int T) {
#if !defined(STRATA_USE_HIP) && defined(DPCT_COMPATIBILITY_TEMP) &&            \
    (DPCT_COMPATIBILITY_TEMP >= 800)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    constexpr int stride = 264;
    auto &sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::ext::oneapi::bfloat16[2][2][16][stride]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int id = item_ct1.get_local_id(2);
    const int w  = id >> 5;
    const int l  = id & 31;
    const int r  = l >> 2;
    const int c  = l & 3;
    const int base =
        Sparse ? (item_ct1.get_group(2) * H) : (item_ct1.get_group(2) * W * 16);
    const int end = Sparse ? (base + H) : sycl::min(T * H, base + W * 16);
    const int first = base + w * 16;
    const int start = pos + 1;
    const int n = Sparse ? top : (start + (end - 1) / H);

    auto stage = [&](int offset, int buf) {
        for (int j = id; j < 512; j += W * 32) {
            const int i = offset + (j >> 5);
            const int p =
                (i < n) ? (Sparse ? idx[(int64_t)sycl::ext::oneapi::
                                                this_work_item::get_nd_item<3>()
                                                    .get_group(2) *
                                            top +
                                        i]
                                  : i)
                        : -1;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                auto addr = &sm[buf][b][j >> 5][(j & 31) * 8];
                const __nv_bfloat16 *src =
                    (b ? v : k) + (int64_t)sycl::max(p, 0) * 256 + (j & 31) * 8;
                /*
                DPCT1053:92: Migration of device assembly code is not supported.
                */
                asm volatile(
                    "cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr),
                    "l"(src), "r"(p < 0 ? 0 : 16));
            }
        }
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
        asm volatile("cp.async.commit_group;");
#else

#endif
    };

    float acc[32][4] = {};
    float m[2] = {-FLT_MAX, -FLT_MAX};
    float s[2] = {0.0f, 0.0f};
    stage(0, 0);
    for (int tile = 0; tile < n; tile += 16) {
        const int b = (tile >> 4) & 1;
        stage(tile + 16, b ^ 1);
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
        asm volatile("cp.async.wait_group 1;" ::: "memory");
#else

#endif
        /*
        DPCT1118:94: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);

        float z[2][4] = {};
        #pragma unroll 2
        for (int d = 0; d < 256; d += 16) {
            uint32_t a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = *reinterpret_cast<const uint32_t *>(
                    q +
                    (int64_t)sycl::min(first + r + (j & 1) * 8, end - 1) * 256 +
                    d + 2 * c + (j >> 1) * 8);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(&sm[b][0][r + j * 8][d + 2 * c]);
                nc_mma_m16n8k16_bf16(z[j], a, p[0], p[4]);
            }
        }

        uint32_t hi[4], lo[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int th = first + r + u * 8;
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = tile + (j >> 1) * 8 + 2 * c + (j & 1);
                float& x = z[j >> 1][u * 2 + (j & 1)];
                const bool ok =
                    Sparse
                        ? (p < top &&
                           idx[(int64_t)item_ct1.get_group(2) * top + p] >= 0)
                        : (p < start + th / H);
                x = ok ? (x * 0.0625f) : -FLT_MAX;
                mx = sycl::fmax(mx, x);
            }
            /*
            DPCT1108:96: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            mx = sycl::fmax(
                mx,
                dpct::experimental::permute_sub_group_by_xor(
                    0xFFFFFFFFu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), mx, 1));
            /*
            DPCT1108:97: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            mx = sycl::fmax(
                mx,
                dpct::experimental::permute_sub_group_by_xor(
                    0xFFFFFFFFu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), mx, 2));
            scale[u] = (m[u] == -FLT_MAX) ? 0.0f : sycl::native::exp(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = z[j][u * 2];
                float y = z[j][u * 2 + 1];
                x = (x == -FLT_MAX) ? 0.0f : sycl::native::exp(x - mx);
                y = (y == -FLT_MAX) ? 0.0f : sycl::native::exp(y - mx);
                den += x + y;
                hi[j * 2 + u] = nc_pack_bf16_pair_dev(x, y);
                lo[j * 2 + u] = nc_pack_bf16_pair_dev(
                    x - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x)),
                    y - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(y)));
            }
            /*
            DPCT1108:98: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            den += dpct::experimental::permute_sub_group_by_xor(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                den, 1);
            /*
            DPCT1108:99: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            den += dpct::experimental::permute_sub_group_by_xor(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                den, 2);
            s[u] = sycl::fma(s[u], scale[u], den);
        }

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t v0, v1;
            auto addr = &sm[b][1][l & 15][j * 8];
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
            asm volatile(
                "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                : "=r"(v0), "=r"(v1)
                : "r"(addr));
#else
            dpct::experimental::matrix::ldmatrix((uintptr_t)addr, &v0, &v1,
                                                 true);
#endif
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            nc_mma_m16n8k16_bf16(acc[j], hi, v0, v1);
            nc_mma_m16n8k16_bf16(acc[j], lo, v0, v1);
        }
        /*
        DPCT1118:95: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#else

#endif

#pragma unroll
    for (int j = 0; j < 32; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int th = first + r + (i >> 1) * 8;
            if (th < end) {
                const int64_t d = (int64_t)th * 256 + j * 8 + c * 2 + (i & 1);
                const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
                o[d] = nc_f32_to_bf16_dev(y);
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}
#endif

template <NcKvType KV> class nc_mqa16_kname;
template <NcKvType KV>
static void nc_launch_mqa16(dpct::queue_ptr stream, int gx, int gy,
                            const __nv_bfloat16* q, const void* k_cache,
                            const void* v_cache, const int32_t* sparse_idx,
                            int topk, __nv_bfloat16* out, float* split_o,
                            float* split_ml, int pos_start, int n_heads,
                            int n_splits) {
    dim3 grid(gx, gy);
    nc_q(stream)->parallel_for<nc_mqa16_kname<KV>>(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, 512), sycl::range<3>(1, 1, 512)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            k_mqa_attn_mqa16<KV>(q, k_cache, v_cache, sparse_idx, topk, out,
                                 split_o, split_ml, pos_start, n_heads, n_splits);
        });
}

template <NcKvType KV> class nc_mqa_split_kname;
template <NcKvType KV>
static void nc_launch_mqa_split(dpct::queue_ptr stream, int gx, int gy, int block,
                                const __nv_bfloat16* q, const void* k_cache,
                                const void* v_cache, const int32_t* sparse_idx,
                                int topk, float* split_o, float* split_ml,
                                int pos_start, int n_heads, int n_splits) {
    dim3 grid(gx, gy);
    nc_q(stream)->parallel_for<nc_mqa_split_kname<KV>>(
        sycl::nd_range<3>(grid * sycl::range<3>(1, 1, block), sycl::range<3>(1, 1, block)),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            k_mqa_attn_split<KV>(q, k_cache, v_cache, sparse_idx, topk,
                                 split_o, split_ml, pos_start, n_heads, n_splits);
        });
}

void nc_mqa_attention(const __nv_bfloat16 *q, const void *k_cache,
                      const void *v_cache, const int32_t *sparse_idx, int topk,
                      __nv_bfloat16 *out, float *split_out_scratch,
                      float *split_ml_scratch, int pos_start, int T,
                      int n_heads, int head_dim, dpct::queue_ptr stream,
                      uint8_t *out_act_q8, NcKvType kv_type, bool use_tc) {
    int max_kv = sparse_idx ? topk : (pos_start + T);
    const int K_tot = n_heads * head_dim;
    (void)use_tc;

    if (head_dim == 256 && (n_heads & 15) == 0) {
        int n_splits = 1;
        if (T <= 8) n_splits = 32;  // XeMaya: one split count for every row of a decode window, so a row gives
                                    // the bits it gives alone (upstream mainline 6c43b3b37; SYCL has no TC-tiled
                                    // path here, use_tc is ignored above)
        else if (T == 1 && max_kv >= 512) n_splits = 32;
        else if (T <= 4 && max_kv >= 256) n_splits = 16;
        else if (T <= 6 && max_kv >= 256) n_splits = 8;
        else if (T <= 16 && max_kv >= 512) n_splits = 4;
        dim3 grid(T * (n_heads >> 4), n_splits);
        if (kv_type == NcKvType::BF16) {
            nc_launch_mqa16<NcKvType::BF16>(stream, grid.x, grid.y, q, k_cache, v_cache, sparse_idx, topk, out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        } else if (kv_type == NcKvType::Q8_0) {
            nc_launch_mqa16<NcKvType::Q8_0>(stream, grid.x, grid.y, q, k_cache, v_cache, sparse_idx, topk, out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        } else {
            nc_launch_mqa16<NcKvType::Q4_0>(stream, grid.x, grid.y, q, k_cache, v_cache, sparse_idx, topk, out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        }
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
            {
                auto exp_props = sycl::ext::oneapi::experimental::properties{
                    sycl::ext::oneapi::experimental::use_root_sync};

                nc_q(stream)->submit([&](sycl::handler &cgh) {
                    auto fuse_q8_nc_act_img_dsz_K_tot_ct6 =
                        fuse_q8 ? nc_act_img_dsz(K_tot) : 0;

                    cgh.parallel_for<
                        dpct_kernel_name<class k_mqa_attn_merge_97ee20>>(
                        sycl::nd_range<3>(sycl::range(1, 1, T * n_heads) *
                                              sycl::range(1, 1, 256),
                                          sycl::range(1, 1, 256)),
                        exp_props,
                        [=](sycl::nd_item<3> item_ct1)
                            [[sycl::reqd_sub_group_size(32)]] {
                                k_mqa_attn_merge(
                                    split_out_scratch, split_ml_scratch, out,
                                    n_splits, fuse_q8 ? out_act_q8 : nullptr,
                                    K_tot, fuse_q8_nc_act_img_dsz_K_tot_ct6);
                            });
                });
            }
        }
        return;
    }

    int n_splits = 1;
    if (T <= 4 && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    if (kv_type == NcKvType::BF16) {
        nc_launch_mqa_split<NcKvType::BF16>(stream, grid.x, grid.y, head_dim, q, k_cache, v_cache, sparse_idx, topk, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else if (kv_type == NcKvType::Q8_0) {
        nc_launch_mqa_split<NcKvType::Q8_0>(stream, grid.x, grid.y, head_dim, q, k_cache, v_cache, sparse_idx, topk, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else {
        nc_launch_mqa_split<NcKvType::Q4_0>(stream, grid.x, grid.y, head_dim, q, k_cache, v_cache, sparse_idx, topk, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (head_dim & 31) == 0);
    /*
    DPCT1049:100: The work-group size passed to the SYCL kernel may exceed the
    limit. To get the device limit, query info::device::max_work_group_size.
    Adjust the work-group size if needed.
    */
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto fuse_q8_nc_act_img_dsz_K_tot_ct6 =
                fuse_q8 ? nc_act_img_dsz(K_tot) : 0;

            cgh.parallel_for<dpct_kernel_name<class k_mqa_attn_merge_3a9504>>(
                sycl::nd_range<3>(sycl::range(1, 1, T * n_heads) *
                                      sycl::range(1, 1, head_dim),
                                  sycl::range(1, 1, head_dim)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_mqa_attn_merge(split_out_scratch, split_ml_scratch,
                                         out, n_splits,
                                         fuse_q8 ? out_act_q8 : nullptr, K_tot,
                                         fuse_q8_nc_act_img_dsz_K_tot_ct6);
                    });
        });
    }
}

// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__dpct_inline__ bool nc_f32_isnan_bits(float x) {
    return (sycl::bit_cast<unsigned int>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__dpct_inline__ bool nc_f32_isfinite_bits(float x) {
    return (sycl::bit_cast<unsigned int>(x) & 0x7F800000u) != 0x7F800000u;
}

__dpct_inline__ float nc_sanitize_router_key(float v) {
    if (nc_f32_isnan_bits(v)) return -FLT_MAX;
    if (!nc_f32_isfinite_bits(v)) return (sycl::bit_cast<unsigned int>(v) &
                                          0x80000000u)
        ? -FLT_MAX
        : FLT_MAX;
    return v;
}

__dpct_inline__ float nc_safe_sigmoid(float lg) {
    if (nc_f32_isnan_bits(lg)) return 0.0f;
    if (!nc_f32_isfinite_bits(lg)) return (sycl::bit_cast<unsigned int>(lg) &
                                           0x80000000u)
        ? 0.0f
        : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f)  return 1.0f;
    float s = d_sigmoid(lg);
    return nc_f32_isfinite_bits(s) ? s : 0.0f;
}

__dpct_inline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    const bool va = (i_a != 0x7FFFFFFF);
    const bool vb = (i_b != 0x7FFFFFFF);
    if (va != vb) return va;
    if (!va) return false;
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

/*
DPCT1110:101: The total declared local variable size in device function
k_moe_router_topk_par exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void k_moe_router_topk_par(const float *__restrict__ logits,
                                           const float *__restrict__ biases,
                                           int32_t *__restrict__ topk_ids,
                                           float *__restrict__ topk_weights,
                                           int E, int K, float routed_scale,
                                           bool bias_in_score_space) {
    // 1 block of 256 threads per token; each thread holds 2 experts in registers (E <= 512)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int t = item_ct1.get_group(2);
    const int tid = item_ct1.get_local_id(2);
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid;
    const int e1 = tid + 256;

    int32_t id0 = (e0 < E) ? e0 : 0x7FFFFFFF;
    int32_t id1 = (e1 < E) ? e1 : 0x7FFFFFFF;
    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (e0 < E) {
        float lg = l_row[e0];
        sc0 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        ky0 = nc_sanitize_router_key(bias_in_score_space ? (sc0 + b) : (lg + b));
    }
    if (e1 < E) {
        float lg = l_row[e1];
        sc1 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        ky1 = nc_sanitize_router_key(bias_in_score_space ? (sc1 + b) : (lg + b));
    }

    auto &s_val =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_idx =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_sc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_win = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_out_w =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float*   wts = topk_weights + (int64_t)t * K;

    for (int k = 0; k < K; ++k) {
        float   bv = ky0;
        int32_t bi = id0;
        float   bs = sc0;
        if (better_pair(ky1, id1, bv, bi)) { bv = ky1; bi = id1; bs = sc1; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            /*
            DPCT1108:104: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            float ov = dpct::experimental::permute_sub_group_by_xor(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bv, off);
            /*
            DPCT1108:105: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            int32_t oi = dpct::experimental::permute_sub_group_by_xor(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bi, off);
            /*
            DPCT1108:106: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            float os = dpct::experimental::permute_sub_group_by_xor(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_sc[wid] = bs; }
        /*
        DPCT1118:102: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:401: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();

        if (wid == 0) {
            float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
            float   ws = (lane < 8) ? s_sc[lane]  : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                /*
                DPCT1108:107: '__shfl_xor_sync' was migrated with the
                experimental feature masked sub_group function which may not be
                supported by all compilers or runtimes. You may need to adjust
                the code.
                */
                float ov = dpct::experimental::permute_sub_group_by_xor(
                    0xFFFFFFFFu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), wv,
                    off);
                /*
                DPCT1108:108: '__shfl_xor_sync' was migrated with the
                experimental feature masked sub_group function which may not be
                supported by all compilers or runtimes. You may need to adjust
                the code.
                */
                int32_t oi = dpct::experimental::permute_sub_group_by_xor(
                    0xFFFFFFFFu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), wi,
                    off);
                /*
                DPCT1108:109: '__shfl_xor_sync' was migrated with the
                experimental feature masked sub_group function which may not be
                supported by all compilers or runtimes. You may need to adjust
                the code.
                */
                float os = dpct::experimental::permute_sub_group_by_xor(
                    0xFFFFFFFFu,
                    sycl::ext::oneapi::this_work_item::get_sub_group(), ws,
                    off);
                if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (lane == 0) {
                s_win = wi;
                const bool valid_win = (wi >= 0 && wi < E);
                ids[k] = valid_win ? wi : 0;
                const float safe_ws = valid_win ? ws : 0.0f;
                s_out_w[k] = safe_ws;
                sum_w += safe_ws;
            }
        }
        /*
        DPCT1118:103: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:402: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();

        int32_t win = s_win;
        if (id0 == win) { id0 = 0x7FFFFFFF; ky0 = -FLT_MAX; sc0 = 0.0f; }
        if (id1 == win) { id1 = 0x7FFFFFFF; ky1 = -FLT_MAX; sc1 = 0.0f; }
    }

    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}

void nc_moe_router_topk(const float *router_logits, const float *router_biases,
                        int32_t *topk_ids, float *topk_weights, int T, int E,
                        int K, float routed_scale, bool bias_in_score_space,
                        dpct::queue_ptr stream) {
    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    nc_q(stream)->parallel_for<dpct_kernel_name<class k_moe_router_topk_par_bcc725>>(
        sycl::nd_range<3>(sycl::range(1, 1, T) * sycl::range(1, 1, 256),
                          sycl::range(1, 1, 256)),
        exp_props,
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
            k_moe_router_topk_par(router_logits, router_biases, topk_ids,
                                  topk_weights, E, K, routed_scale,
                                  bias_in_score_space);
        });
}

// ============================================================================
// 6b. Roofline 0B-SMEM, 128-bit uint4, Register-Only E2M1 Native CUDA MXFP4 Experts
//     - Zero constant-memory serialization (3-instruction 0xC8643210u ALU decode)
//     - Zero shared memory (100% SM occupancy), L2-cached uint4 activations
//     - W1 (L=768/1536): 8 lanes/row (16 rows/block, exact 128B cache-line coalescing)
//     - W2 (I=4096/7168): 32 lanes/row (4 rows/block, 512B coalesced loads)
// ============================================================================
#if !defined(STRATA_USE_HIP) && defined(DPCT_COMPATIBILITY_TEMP)
__dpct_inline__ uint32_t nc_prmt_u32(uint32_t a, uint32_t b, uint32_t sel) {
    // PTX prmt.b32: byte select from {b,a}; selector bit 3 replicates the
    // sign bit of the selected byte (the sign nibble LUT relies on this).
    const uint64_t ab = ((uint64_t)b << 32) | (uint64_t)a;
    uint32_t v = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (4 * i)) & 0xFu;
        uint32_t byte;
        if (s & 8u) {
            const uint32_t sb = (uint32_t)((ab >> (8 * (s & 7u))) & 0xFFu);
            byte = (sb & 0x80u) ? 0xFFu : 0x00u;
        } else {
            byte = (uint32_t)((ab >> (8 * s)) & 0xFFu);
        }
        v |= byte << (8 * i);
    }
    return v;
}
#endif

__dpct_inline__ float dot8_mxfp4_2x_bf16x8(uint32_t packed, uint4 xv) {
#if 0  // fallback E2M1 arithmetic is faster on Xe2 than software prmt emulation
    // Exact 3-instruction prmt.b32 branchless E2M1 -> 2*BF16 LUT (0 divergence across all 16 nibbles)
    float s = 0.0f;
    const uint32_t xw[4] = {xv.x(), xv.y(), xv.z(), xv.w()};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const uint32_t n = packed >> (16 * j);
        const uint32_t k = n & 0x7777u;
        const uint32_t lo = nc_prmt_u32(0x40008000u, 0x4000c080u, k);
        uint32_t hi = nc_prmt_u32(0x40403f00u, 0x41414040u, k);
        const uint32_t sign = nc_prmt_u32(0x80808080u, 0x80808080u, n);
        hi |= (sign << 1) & 0x80808080u;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t p =
                dpct::byte_level_permute(lo, hi, u ? 0x7362u : 0x5140u);
            const uint32_t b = xw[2 * j + u];
            s = sycl::fma(sycl::bit_cast<float>(p << 16),
                          sycl::bit_cast<float>(b << 16), s);
            s = sycl::fma(sycl::bit_cast<float>(p & 0xffff0000u),
                          sycl::bit_cast<float>(b & 0xffff0000u), s);
        }
    }
    return s;
#else
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x());
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y());
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z());
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w());
    float s = d_e2m1_2x_reg(packed) * x0.x();
    s = sycl::fma(d_e2m1_2x_reg(packed >> 4),  x0.y(), s);
    s = sycl::fma(d_e2m1_2x_reg(packed >> 8),  x1.x(), s);
    s = sycl::fma(d_e2m1_2x_reg(packed >> 12), x1.y(), s);
    s = sycl::fma(d_e2m1_2x_reg(packed >> 16), x2.x(), s);
    s = sycl::fma(d_e2m1_2x_reg(packed >> 20), x2.y(), s);
    s = sycl::fma(d_e2m1_2x_reg(packed >> 24), x3.x(), s);
    s = sycl::fma(d_e2m1_2x_reg(packed >> 28), x3.y(), s);
    return s;
#endif
}

__dpct_inline__ float dot32_mxfp4_bf16(uint4 wv, float sc_half,
                                       const uint4 *x_blk4) {
    /*
    DPCT1098:403: The '*' expression is used instead of the __ldg call. These
    two expressions do not provide the exact same functionality. Check the
    generated code for potential precision and/or performance issues.
    */
    float b =
        dot8_mxfp4_2x_bf16x8(wv.x(), *(x_blk4 + 0))
        /*
        DPCT1098:404: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        + dot8_mxfp4_2x_bf16x8(wv.y(), *(x_blk4 + 1))
        /*
        DPCT1098:405: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        + dot8_mxfp4_2x_bf16x8(wv.z(), *(x_blk4 + 2))
        /*
        DPCT1098:406: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        + dot8_mxfp4_2x_bf16x8(wv.w(), *(x_blk4 + 3));
    return b * sc_half;
}

__dpct_inline__ void
k_mxfp4_w1_act_batched(const __nv_bfloat16 *__restrict__ latent_in,
                       const uint8_t *const *__restrict__ w1_ptrs,
                       const uint8_t *const *__restrict__ s1_ptrs,
                       const int32_t *__restrict__ tok_idx,
                       __nv_bfloat16 *__restrict__ inter_out, int inter_dim,
                       int latent_dim, float clamp_scale, float inv_clamp) {

    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int task_i = item_ct1.get_group(1);
    const int sub_wid =
        item_ct1.get_local_id(2) >> 3; // 0..15 (16 rows per 128-thread block)
    const int sub_lane = item_ct1.get_local_id(2) &
                         7; // 0..7 (8 lanes/row = 128B coalesced line)
    const int row = item_ct1.get_group(2) * 16 + sub_wid;
    if (row >= inter_dim) return;

    const int tok = tok_idx[task_i];
    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_ptrs[task_i] + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = s1_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);

    float acc = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        /*
        DPCT1098:407: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        float sc_half = 0.5f * d_e8m0_to_f32(*(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    /*
    DPCT1108:110: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    acc += dpct::experimental::permute_sub_group_by_xor(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), acc,
        4);
    /*
    DPCT1108:111: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    acc += dpct::experimental::permute_sub_group_by_xor(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), acc,
        2);
    /*
    DPCT1108:112: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    acc += dpct::experimental::permute_sub_group_by_xor(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), acc,
        1);
    if (sub_lane == 0) {
        inter_out[(int64_t)task_i * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

__dpct_inline__ void k_mxfp4_w2_accum_batched(
    const __nv_bfloat16 *__restrict__ inter_in,
    const uint8_t *const *__restrict__ w2_ptrs,
    const uint8_t *const *__restrict__ s2_ptrs,
    const int32_t *__restrict__ tok_idx, const float *__restrict__ weights,
    float *__restrict__ latent_accum, int latent_dim, int inter_dim) {

    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int task_i = item_ct1.get_group(1);
    const int wid = item_ct1.get_local_id(2) >> 5;
    const int lane = item_ct1.get_local_id(2) & 31;
    const int row = item_ct1.get_group(2) * 4 + wid;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_ptrs[task_i] + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = s2_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = nc_ld_cs_u4(wp + blk);
        /*
        DPCT1098:408: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        float sc_half = 0.5f * d_e8m0_to_f32(*(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        int tok = tok_idx[task_i];
        dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
            &latent_accum[(int64_t)tok * latent_dim + row],
            acc * weights[task_i]);
    }
}

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16 *latent_in, const uint8_t *const *d_w1_ptrs,
    const uint8_t *const *d_s1_ptrs, const uint8_t *const *d_w2_ptrs,
    const uint8_t *const *d_s2_ptrs, const int32_t *d_tok_idx,
    const float *d_weights, __nv_bfloat16 *inter_scratch, float *latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    dpct::queue_ptr stream) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_tasks);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto clamp_scale_ct8 = 1.0f / clamp_scale;

            cgh.parallel_for<
                dpct_kernel_name<class k_mxfp4_w1_act_batched_3a827f>>(
                sycl::nd_range<3>(g1 * sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_mxfp4_w1_act_batched(latent_in, d_w1_ptrs, d_s1_ptrs,
                                               d_tok_idx, inter_scratch,
                                               inter_dim, latent_dim,
                                               clamp_scale, clamp_scale_ct8);
                    });
        });
    }

    dim3 g2((latent_dim + 3) / 4, n_tasks);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<
            dpct_kernel_name<class k_mxfp4_w2_accum_batched_ee94a9>>(
            sycl::nd_range<3>(g2 * sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_mxfp4_w2_accum_batched(inter_scratch, d_w2_ptrs, d_s2_ptrs,
                                         d_tok_idx, d_weights, latent_accum,
                                         latent_dim, inter_dim);
            });
    }
}

// Grouped Prefill W1: decodes each 8-weight word ONCE into 8 regs, multiplies across cnt<=8 tokens (low regs, 0 spills, 0B smem!)
/*
DPCT1110:113: The total declared local variable size in device function
k_mxfp4_w1_act_grouped exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void
k_mxfp4_w1_act_grouped(const __nv_bfloat16 *__restrict__ latent_in,
                       const GpuExpertGroup *__restrict__ groups,
                       const int32_t *__restrict__ group_tok_ids,
                       __nv_bfloat16 *__restrict__ inter_out, int inter_dim,
                       int latent_dim, float clamp_scale, float inv_clamp) {

    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const GpuExpertGroup grp = groups[item_ct1.get_group(1)];
    const int sub_wid = item_ct1.get_local_id(2) >> 3;
    const int sub_lane = item_ct1.get_local_id(2) & 7;
    const int row = item_ct1.get_group(2) * 16 + sub_wid;
    const int cnt      = grp.count;

    auto &s_toks =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) < cnt) s_toks[item_ct1.get_local_id(2)] =
        group_tok_ids[grp.tok_offset + item_ct1.get_local_id(2)];
    /*
    DPCT1065:409: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();
    if (row >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        /*
        DPCT1098:410: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        uint4 wv = *(wp + blk);
        /*
        DPCT1098:411: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        float sc_half = 0.5f * d_e8m0_to_f32(*(sp + blk));
        const uint32_t wwords[4] = {wv.x(), wv.y(), wv.z(), wv.w()};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
#if 0  // fallback E2M1 arithmetic is faster on Xe2 than software prmt emulation
            const uint32_t k0 = p & 0x7777u;
            const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
            uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
            hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
            const uint32_t p01 = dpct::byte_level_permute(lo0, hi0, 0x5140u);
            const uint32_t p23 = dpct::byte_level_permute(lo0, hi0, 0x7362u);
            const uint32_t n1 = p >> 16;
            const uint32_t k1 = n1 & 0x7777u;
            const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
            uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
            hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
            const uint32_t p45 = dpct::byte_level_permute(lo1, hi1, 0x5140u);
            const uint32_t p67 = dpct::byte_level_permute(lo1, hi1, 0x7362u);
            float w0 = sycl::bit_cast<float>(p01 << 16) * sc_half;
            float w1 = sycl::bit_cast<float>(p01 & 0xffff0000u) * sc_half;
            float w2 = sycl::bit_cast<float>(p23 << 16) * sc_half;
            float w3 = sycl::bit_cast<float>(p23 & 0xffff0000u) * sc_half;
            float w4 = sycl::bit_cast<float>(p45 << 16) * sc_half;
            float w5 = sycl::bit_cast<float>(p45 & 0xffff0000u) * sc_half;
            float w6 = sycl::bit_cast<float>(p67 << 16) * sc_half;
            float w7 = sycl::bit_cast<float>(p67 & 0xffff0000u) * sc_half;
#else
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
#endif
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                /*
                DPCT1098:412: The '*' expression is used instead of the __ldg
                call. These two expressions do not provide the exact same
                functionality. Check the generated code for potential precision
                and/or performance issues.
                */
                uint4 xv = *(reinterpret_cast<const sycl::uint4 *>(
                                 latent_in + (int64_t)s_toks[m] * latent_dim) +
                             xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x());
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y());
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z());
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w());
                acc[m] = sycl::fma(
                    w0, x0.x(),
                    sycl::fma(
                        w1, x0.y(),
                        sycl::fma(
                            w2, x1.x(),
                            sycl::fma(
                                w3, x1.y(),
                                sycl::fma(
                                    w4, x2.x(),
                                    sycl::fma(
                                        w5, x2.y(),
                                        sycl::fma(w6, x3.x(),
                                                  sycl::fma(w7, x3.y(),
                                                            acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        /*
        DPCT1108:114: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        s += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), s,
            4);
        /*
        DPCT1108:115: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        s += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), s,
            2);
        /*
        DPCT1108:116: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        s += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), s,
            1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

/*
DPCT1110:117: The total declared local variable size in device function
k_mxfp4_w2_accum_grouped exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
__dpct_inline__ void
k_mxfp4_w2_accum_grouped(const __nv_bfloat16 *__restrict__ inter_in,
                         const GpuExpertGroup *__restrict__ groups,
                         const int32_t *__restrict__ group_tok_ids,
                         const float *__restrict__ group_weights,
                         float *__restrict__ latent_accum, int latent_dim,
                         int inter_dim) {

    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const GpuExpertGroup grp = groups[item_ct1.get_group(1)];
    const int wid = item_ct1.get_local_id(2) >> 5;
    const int lane = item_ct1.get_local_id(2) & 31;
    const int row = item_ct1.get_group(2) * 4 + wid;
    const int cnt  = grp.count;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        /*
        DPCT1098:413: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        uint4 wv = *(wp + blk);
        /*
        DPCT1098:414: The '*' expression is used instead of the __ldg call.
        These two expressions do not provide the exact same functionality. Check
        the generated code for potential precision and/or performance issues.
        */
        float sc_half = 0.5f * d_e8m0_to_f32(*(sp + blk));
        const uint32_t wwords[4] = {wv.x(), wv.y(), wv.z(), wv.w()};
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
#if 0  // fallback E2M1 arithmetic is faster on Xe2 than software prmt emulation
            const uint32_t k0 = p & 0x7777u;
            const uint32_t lo0 = nc_prmt_u32(0x40008000u, 0x4000c080u, k0);
            uint32_t hi0 = nc_prmt_u32(0x40403f00u, 0x41414040u, k0);
            hi0 |= (nc_prmt_u32(0x80808080u, 0x80808080u, p) << 1) & 0x80808080u;
            const uint32_t p01 = dpct::byte_level_permute(lo0, hi0, 0x5140u);
            const uint32_t p23 = dpct::byte_level_permute(lo0, hi0, 0x7362u);
            const uint32_t n1 = p >> 16;
            const uint32_t k1 = n1 & 0x7777u;
            const uint32_t lo1 = nc_prmt_u32(0x40008000u, 0x4000c080u, k1);
            uint32_t hi1 = nc_prmt_u32(0x40403f00u, 0x41414040u, k1);
            hi1 |= (nc_prmt_u32(0x80808080u, 0x80808080u, n1) << 1) & 0x80808080u;
            const uint32_t p45 = dpct::byte_level_permute(lo1, hi1, 0x5140u);
            const uint32_t p67 = dpct::byte_level_permute(lo1, hi1, 0x7362u);
            float w0 = sycl::bit_cast<float>(p01 << 16) * sc_half;
            float w1 = sycl::bit_cast<float>(p01 & 0xffff0000u) * sc_half;
            float w2 = sycl::bit_cast<float>(p23 << 16) * sc_half;
            float w3 = sycl::bit_cast<float>(p23 & 0xffff0000u) * sc_half;
            float w4 = sycl::bit_cast<float>(p45 << 16) * sc_half;
            float w5 = sycl::bit_cast<float>(p45 & 0xffff0000u) * sc_half;
            float w6 = sycl::bit_cast<float>(p67 << 16) * sc_half;
            float w7 = sycl::bit_cast<float>(p67 & 0xffff0000u) * sc_half;
#else
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
#endif
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                /*
                DPCT1098:415: The '*' expression is used instead of the __ldg
                call. These two expressions do not provide the exact same
                functionality. Check the generated code for potential precision
                and/or performance issues.
                */
                uint4 xv = *(
                    reinterpret_cast<const sycl::uint4 *>(
                        inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) +
                    xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x());
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y());
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z());
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w());
                acc[m] = sycl::fma(
                    w0, x0.x(),
                    sycl::fma(
                        w1, x0.y(),
                        sycl::fma(
                            w2, x1.x(),
                            sycl::fma(
                                w3, x1.y(),
                                sycl::fma(
                                    w4, x2.x(),
                                    sycl::fma(
                                        w5, x2.y(),
                                        sycl::fma(w6, x3.x(),
                                                  sycl::fma(w7, x3.y(),
                                                            acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space>(
                &latent_accum[(int64_t)tok * latent_dim + row], s * wt);
        }
    }
}

void nc_mxfp4_w1_act_grouped(const __nv_bfloat16 *latent_in,
                             const GpuExpertGroup *d_groups, int n_groups,
                             const int32_t *d_group_tok_ids,
                             __nv_bfloat16 *inter_out, int latent_dim,
                             int inter_dim, float clamp_scale,
                             dpct::queue_ptr stream) {
    if (n_groups <= 0 || inter_dim <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_groups);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto clamp_scale_ct7 = 1.0f / clamp_scale;

            cgh.parallel_for<
                dpct_kernel_name<class k_mxfp4_w1_act_grouped_3c5cfe>>(
                sycl::nd_range<3>(g1 * sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_mxfp4_w1_act_grouped(latent_in, d_groups,
                                               d_group_tok_ids, inter_out,
                                               inter_dim, latent_dim,
                                               clamp_scale, clamp_scale_ct7);
                    });
        });
    }
}

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ uint32_t nc_smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void nc_ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = nc_smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void nc_mma_mxfp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4],
                                                      uint32_t b0, uint32_t b1,
                                                      uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ uint32_t nc_pack_e4m3x4(float f0, float f1, float f2, float f3) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void nc_amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = (int)((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = (uint8_t)(e + 127);
        inv = __uint_as_float((uint32_t)(127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}
__device__ __forceinline__ uint8_t nc_e2m1_to_e4m3_u8(uint32_t nib) {
    static constexpr uint8_t LUT[16] = {
        0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
        0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC
    };
    return LUT[nib & 15u];
}
#endif

// Tensor Core Grouped Prefill W1+ReLU^2 (sm_120a native mxf8f6f4 block-scaled MMA, sm_80..sm_90 WMMA BF16)
/*
DPCT1110:118: The total declared local variable size in device function
k_mxfp4_w1_tc_grouped exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
#if 0  // CUDA-only Tensor Core kernel: not used on SYCL
__dpct_inline__ void
k_mxfp4_w1_tc_grouped(const __nv_bfloat16 *__restrict__ latent_in,
                      const GpuExpertGroup *__restrict__ groups,
                      const int32_t *__restrict__ group_tok_ids,
                      __nv_bfloat16 *__restrict__ inter_out, int inter_dim,
                      int latent_dim, float clamp_scale, float inv_clamp) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = latent_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[0], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[1], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[0], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[1], clamp_scale, inv_clamp));
        }
        if (r1 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[2], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[3], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[2], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[3], clamp_scale, inv_clamp));
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(DPCT_COMPATIBILITY_TEMP) &&          \
    (DPCT_COMPATIBILITY_TEMP >= 800)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const GpuExpertGroup grp = groups[item_ct1.get_group(1)];
    const int row0 = item_ct1.get_group(2) * 32;
    const int tid = item_ct1.get_local_id(2); // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    auto &s_toks =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[64]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    /*
    DPCT1065:416: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();

    auto &s_A = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::ext::oneapi::bfloat16[16][32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_W = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::ext::oneapi::bfloat16[32][32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_C =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16][32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

    const int n_blocks = latent_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), (c_frag).get(),
            0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            // 1. Load s_A[16][32] (64 threads -> 8 uint4s/warp = 16x32 BF16)
            {
                const int r = tid >> 2;          // 0..15 (token)
                const int c = (tid & 3) << 3;    // 0,8,16,24
                if (r < tc) {
                    /*
                    DPCT1098:421: The '*' expression is used instead of the
                    __ldg call. These two expressions do not provide the exact
                    same functionality. Check the generated code for potential
                    precision and/or performance issues.
                    */
                    const uint4 v =
                        *(latent_in + (int64_t)s_toks[t0 + r] * latent_dim +
                          blk * 32 + c);
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4 *>(&s_A[r][c]) = sycl::uint4(0, 0, 0, 0);
                }
            }
            // 2. Dequantize 32 rows x 32 MXFP4 weights into s_W[32][32] (2 threads per row -> 16 weights/thread)
            {
                const int rr = tid >> 1;         // 0..31 (row)
                const int half = tid & 1;        // 0 or 1 (16 weights = 8 bytes)
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    /*
                    DPCT1098:422: The '*' expression is used instead of the
                    __ldg call. These two expressions do not provide the exact
                    same functionality. Check the generated code for potential
                    precision and/or performance issues.
                    */
                    const float sc_half =
                        0.5f * d_e8m0_to_f32(*(grp.w1_scale +
                                               (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x(), w2.y()};
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4 *>(&s_W[rr][half * 16]) =
                        sycl::uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(&s_W[rr][half * 16 + 8]) =
                        sycl::uint4(0, 0, 0, 0);
                }
            }
            /*
            DPCT1118:121: SYCL group functions and algorithms must be
            encountered in converged control flow. You may need to adjust the
            code.
            */
            /*
            DPCT1065:419: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();

            /*
            DPCT1135:123: Please check if joint_matrix implementations support
            the combination of data type and matrix shape type in the target
            hardware.
            */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::a, 16, 16, 16,
                sycl::ext::oneapi::bfloat16,
                dpct::experimental::matrix::row_major>
                a0, a1;
            /*
            DPCT1135:124: Please check if joint_matrix implementations support
            the combination of data type and matrix shape type in the target
            hardware.
            */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::b, 16, 16, 16,
                sycl::ext::oneapi::bfloat16,
                dpct::experimental::matrix::col_major>
                b0, b1;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), a0.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_A[0][0]),
                32);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), b0.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_W[wid * 16][0]),
                32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), a1.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_A[0][16]),
                32);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), b1.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_W[wid * 16][16]),
                32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            /*
            DPCT1118:122: SYCL group functions and algorithms must be
            encountered in converged control flow. You may need to adjust the
            code.
            */
            /*
            DPCT1065:420: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();
        }

        nvcuda::wmma::store_matrix_sync(
            &s_C[0][wid * 16], c_frag, 32,
            sycl::ext::oneapi::experimental::matrix::layout::row_major);
        /*
        DPCT1118:119: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:417: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < inter_dim) {
                inter_out[(int64_t)(grp.tok_offset + t0 + r) * inter_dim + row0 + c] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s_C[r][c], clamp_scale, inv_clamp));
            }
        }
        /*
        DPCT1118:120: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:418: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}
#endif

/*
DPCT1110:125: The total declared local variable size in device function
k_mxfp4_w2_tc_grouped exceeds 128 bytes and may cause high register pressure.
Consult with your hardware vendor to find the total register size available and
adjust the code, or use smaller sub-group size to avoid high register pressure.
*/
#if 0  // CUDA-only Tensor Core kernel: not used on SYCL
__dpct_inline__ void
k_mxfp4_w2_tc_grouped(const __nv_bfloat16 *__restrict__ inter_in,
                      const GpuExpertGroup *__restrict__ groups,
                      const int32_t *__restrict__ group_tok_ids,
                      const float *__restrict__ group_weights,
                      float *__restrict__ latent_accum, int latent_dim,
                      int inter_dim) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = inter_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r0], s_wts[t0 + c0] * acc0[0]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r0], s_wts[t0 + c1] * acc0[1]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r0], s_wts[t0 + 8 + c0] * acc1[0]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r0], s_wts[t0 + 8 + c1] * acc1[1]);
        }
        if (r1 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r1], s_wts[t0 + c0] * acc0[2]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r1], s_wts[t0 + c1] * acc0[3]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r1], s_wts[t0 + 8 + c0] * acc1[2]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r1], s_wts[t0 + 8 + c1] * acc1[3]);
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(DPCT_COMPATIBILITY_TEMP) &&          \
    (DPCT_COMPATIBILITY_TEMP >= 800)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const GpuExpertGroup grp = groups[item_ct1.get_group(1)];
    const int row0 = item_ct1.get_group(2) * 32;
    const int tid = item_ct1.get_local_id(2); // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    auto &s_toks =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[64]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_wts =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    /*
    DPCT1065:423: Consider replacing sycl::nd_item::barrier() with
    sycl::nd_item::barrier(sycl::access::fence_space::local_space) for better
    performance if there is no access to global memory.
    */
    item_ct1.barrier();

    auto &s_A = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::ext::oneapi::bfloat16[16][32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_W = *sycl::ext::oneapi::group_local_memory_for_overwrite<
        sycl::ext::oneapi::bfloat16[32][32]>(
        sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_C =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16][32]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());

    const int n_blocks = inter_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        sycl::ext::oneapi::experimental::matrix::joint_matrix_fill(
            sycl::ext::oneapi::this_work_item::get_sub_group(), (c_frag).get(),
            0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    /*
                    DPCT1098:428: The '*' expression is used instead of the
                    __ldg call. These two expressions do not provide the exact
                    same functionality. Check the generated code for potential
                    precision and/or performance issues.
                    */
                    const uint4 v =
                        *(inter_in +
                          (int64_t)(grp.tok_offset + t0 + r) * inter_dim +
                          blk * 32 + c);
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4 *>(&s_A[r][c]) = sycl::uint4(0, 0, 0, 0);
                }
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    /*
                    DPCT1098:429: The '*' expression is used instead of the
                    __ldg call. These two expressions do not provide the exact
                    same functionality. Check the generated code for potential
                    precision and/or performance issues.
                    */
                    const float sc_half =
                        0.5f * d_e8m0_to_f32(*(grp.w2_scale +
                                               (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x(), w2.y()};
#pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4 *>(&s_W[rr][half * 16]) =
                        sycl::uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4 *>(&s_W[rr][half * 16 + 8]) =
                        sycl::uint4(0, 0, 0, 0);
                }
            }
            /*
            DPCT1118:128: SYCL group functions and algorithms must be
            encountered in converged control flow. You may need to adjust the
            code.
            */
            /*
            DPCT1065:426: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();

            /*
            DPCT1135:130: Please check if joint_matrix implementations support
            the combination of data type and matrix shape type in the target
            hardware.
            */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::a, 16, 16, 16,
                sycl::ext::oneapi::bfloat16,
                dpct::experimental::matrix::row_major>
                a0, a1;
            /*
            DPCT1135:131: Please check if joint_matrix implementations support
            the combination of data type and matrix shape type in the target
            hardware.
            */
            dpct::experimental::matrix::joint_matrix<
                dpct::experimental::matrix::b, 16, 16, 16,
                sycl::ext::oneapi::bfloat16,
                dpct::experimental::matrix::col_major>
                b0, b1;
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), a0.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_A[0][0]),
                32);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), b0.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_W[wid * 16][0]),
                32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), a1.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_A[0][16]),
                32);
            sycl::ext::oneapi::experimental::matrix::joint_matrix_load(
                sycl::ext::oneapi::this_work_item::get_sub_group(), b1.get(),
                sycl::address_space_cast<
                    sycl::access::address_space::generic_space,
                    sycl::access::decorated::no, sycl::ext::oneapi::bfloat16>(
                    &s_W[wid * 16][16]),
                32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            /*
            DPCT1118:129: SYCL group functions and algorithms must be
            encountered in converged control flow. You may need to adjust the
            code.
            */
            /*
            DPCT1065:427: Consider replacing sycl::nd_item::barrier() with
            sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
            better performance if there is no access to global memory.
            */
            item_ct1.barrier();
        }

        nvcuda::wmma::store_matrix_sync(
            &s_C[0][wid * 16], c_frag, 32,
            sycl::ext::oneapi::experimental::matrix::layout::row_major);
        /*
        DPCT1118:126: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:424: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < latent_dim) {
                dpct::atomic_fetch_add<
                    sycl::access::address_space::generic_space>(
                    &latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 +
                                  c],
                    s_wts[t0 + r] * s_C[r][c]);
            }
        }
        /*
        DPCT1118:127: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:425: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}
#endif

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16 *latent_in, const GpuExpertGroup *d_groups,
    int n_groups, const int32_t *d_group_tok_ids, const float *d_group_weights,
    __nv_bfloat16 *inter_scratch, float *latent_accum, int latent_dim,
    int inter_dim, float clamp_scale, dpct::queue_ptr stream, bool use_tc, int tokens_hint) {
    if (n_groups <= 0) return;
    if (use_tc && nc_mxfp4_grouped_xmx(latent_in, d_groups, n_groups,
                                       d_group_tok_ids, d_group_weights,
                                       inter_scratch, latent_accum,
                                       latent_dim, inter_dim, clamp_scale, stream,
                                       tokens_hint))
        return;
    dim3 g1((inter_dim + 15) / 16, n_groups);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto clamp_scale_ct7 = 1.0f / clamp_scale;

            cgh.parallel_for<
                dpct_kernel_name<class k_mxfp4_w1_act_grouped_5792eb>>(
                sycl::nd_range<3>(g1 * sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_mxfp4_w1_act_grouped(latent_in, d_groups,
                                               d_group_tok_ids, inter_scratch,
                                               inter_dim, latent_dim,
                                               clamp_scale, clamp_scale_ct7);
                    });
        });
    }

    dim3 g2((latent_dim + 3) / 4, n_groups);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<
            dpct_kernel_name<class k_mxfp4_w2_accum_grouped_bb5820>>(
            sycl::nd_range<3>(g2 * sycl::range(1, 1, 128),
                              sycl::range(1, 1, 128)),
            exp_props,
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(32)]] {
                k_mxfp4_w2_accum_grouped(inter_scratch, d_groups,
                                         d_group_tok_ids, d_group_weights,
                                         latent_accum, latent_dim, inter_dim);
            });
    }
}

// ============================================================================
// 6c. Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + STRATA_DP4A
//     Bit-compatible with engine/src/quant/sk_codecs.cpp for Flash-422B!
// ============================================================================
__dpct_inline__ void k_fwht64_quant_q8_1(const float *__restrict__ x,
                                         NcBlockQ8_1_G64 *__restrict__ out,
                                         int n_blocks_total) {
    // 1 warp (32 lanes) per 64-element block (2 elements per lane: v0 = idx, v1 = idx + 32)
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int blk = item_ct1.get_group(2) * (item_ct1.get_local_range(2) >> 5) +
                    (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    if (blk >= n_blocks_total) return;

    const float* xb = x + (int64_t)blk * 64;
    float v0 = xb[lane];
    float v1 = xb[lane + 32];

    // Stage 0..4 (stride 1, 2, 4, 8, 16) within each half [0..31] and [32..63]
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        /*
        DPCT1108:132: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        float o0 = dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), v0,
            stride);
        /*
        DPCT1108:133: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        float o1 = dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), v1,
            stride);
        bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    // Stage 5 (stride 32 between v0 and v1) + normalize by 1/sqrt(64) = 0.125
    float t0 = (v0 + v1) * 0.125f;
    float t1 = (v0 - v1) * 0.125f;

    float amax = warp_reduce_max(sycl::fmax(sycl::fabs(t0), sycl::fabs(t1)));
    const bool live = (amax >= 1e-30f);
    const float d = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = live ? (127.0f / amax) : 0.0f;
    int q0 = sycl::max(
        -127, sycl::min(127, sycl::vec<float, 1>{(t0 * inv_d)}
                                 .convert<int, sycl::rounding_mode::rte>()[0]));
    int q1 = sycl::max(
        -127, sycl::min(127, sycl::vec<float, 1>{(t1 * inv_d)}
                                 .convert<int, sycl::rounding_mode::rte>()[0]));

    float s_part = (float)(q0 + q1) * d;
    float s_tot  = warp_reduce_sum(s_part);

    NcBlockQ8_1_G64& dst = out[blk];
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

void nc_fwht64_quant_q8_1_gpu(const float *x, NcBlockQ8_1_G64 *out, int T,
                              int K, dpct::queue_ptr stream) {
    int n_blocks = T * (K >> 6);
    int warps_per_blk = 4;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_fwht64_quant_q8_1_87e83e>>(
                sycl::nd_range<3>(sycl::range(1, 1, grid) *
                                      sycl::range(1, 1, 128),
                                  sycl::range(1, 1, 128)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_fwht64_quant_q8_1(x, out, n_blocks);
                    });
    }
}

template <int SK_BITS>
void k_sk_gemv_dp4a(const uint8_t* __restrict__ weights,
                               const NcBlockQ8_1_G64* __restrict__ x_q8,
                               float* __restrict__ out,
                               int nrows, int ncols) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int row = item_ct1.get_group(2) * 4 + (item_ct1.get_local_id(2) >> 5);
    const int lane = item_ct1.get_local_id(2) & 31;
    if (row >= nrows) return;

    constexpr int SB_BYTES = (SK_BITS == 4) ? 134 : (SK_BITS == 3 ? 102 : 70);
    constexpr float HALF_OFF = (SK_BITS == 4) ? 7.5f : (SK_BITS == 3 ? 3.5f : 1.5f);

    const int n_sb = ncols >> 8; // / 256
    const uint8_t* row_ptr = weights + (int64_t)row * n_sb * SB_BYTES;

    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights per lane)
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * SB_BYTES;
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D =
            sycl::vec<sycl::half, 1>(D_h)
                .convert<float, sycl::rounding_mode::automatic>()[0];
        const uint8_t* u  = blk + 2;
        const uint8_t* pl = blk + 6;

        const NcBlockQ8_1_G64& xb = x_q8[s * 4 + g];
        const float eff = D * ((float)u[g] * (1.0f / 255.0f));

        int w4_0 = 0, w4_1 = 0;
        if constexpr (SK_BITS == 4) {
            const int bo = g * 32 + (in_g >> 1);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1], b2 = pl[bo + 2], b3 = pl[bo + 3];
            w4_0 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            w4_1 = (int)(b2 & 0x0F) | ((int)(b2 >> 4) << 8) | ((int)(b3 & 0x0F) << 16) | ((int)(b3 >> 4) << 24);
        } else if constexpr (SK_BITS == 2) {
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            w4_0 = (int)(b0 & 3) | ((int)((b0 >> 2) & 3) << 8) | ((int)((b0 >> 4) & 3) << 16) | ((int)(b0 >> 6) << 24);
            w4_1 = (int)(b1 & 3) | ((int)((b1 >> 2) & 3) << 8) | ((int)((b1 >> 4) & 3) << 16) | ((int)(b1 >> 6) << 24);
        } else {
            // S3_K: 64 bytes low 2 bits + 32 bytes high 1 bit
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            uint8_t hb = pl[64 + g * 8 + (in_g >> 3)];
            w4_0 = (int)((b0 & 3)        | (((hb >> 0) & 1) << 2))
                 | ((int)(((b0 >> 2) & 3) | (((hb >> 1) & 1) << 2)) << 8)
                 | ((int)(((b0 >> 4) & 3) | (((hb >> 2) & 1) << 2)) << 16)
                 | ((int)((b0 >> 6)       | (((hb >> 3) & 1) << 2)) << 24);
            w4_1 = (int)((b1 & 3)        | (((hb >> 4) & 1) << 2))
                 | ((int)(((b1 >> 2) & 3) | (((hb >> 5) & 1) << 2)) << 8)
                 | ((int)(((b1 >> 4) & 3) | (((hb >> 6) & 1) << 2)) << 16)
                 | ((int)((b1 >> 6)       | (((hb >> 7) & 1) << 2)) << 24);
        }

        int x4_0, x4_1;
        memcpy(&x4_0, xb.qs + in_g + 0, 4);
        memcpy(&x4_1, xb.qs + in_g + 4, 4);
        int isum = STRATA_DP4A(w4_0, x4_0, 0);
        isum     = STRATA_DP4A(w4_1, x4_1, isum);

        /*
        DPCT1108:134: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        isum += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            isum, 4);
        /*
        DPCT1108:135: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        isum += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            isum, 2);
        /*
        DPCT1108:136: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        isum += dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
            isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * (float)isum - HALF_OFF * xb.s);
        }
    }
    /*
    DPCT1108:137: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    acc += dpct::experimental::permute_sub_group_by_xor(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), acc,
        8);
    /*
    DPCT1108:138: '__shfl_xor_sync' was migrated with the experimental feature
    masked sub_group function which may not be supported by all compilers or
    runtimes. You may need to adjust the code.
    */
    acc += dpct::experimental::permute_sub_group_by_xor(
        0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), acc,
        16);
    if (lane == 0) out[row] = acc;
}

void nc_sk_gemv_gpu(const uint8_t *, int, const NcBlockQ8_1_G64 *, float *, int, int, dpct::queue_ptr) {
    std::fprintf(stderr, "[nc-sycl] S_K GPU GEMV is not ported\n");
    std::abort();
}

// ============================================================================
// 7. Fast GPU Argmax over FP32 logits [V=262144]
// ============================================================================
__dpct_inline__ void k_argmax_f32_p1(const float *__restrict__ logits, int V,
                                     float *__restrict__ blk_val,
                                     int32_t *__restrict__ blk_idx) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_val = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_idx =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    int tid = item_ct1.get_local_id(2);
    int gid = item_ct1.get_group(2) * item_ct1.get_local_range(2) + tid;
    int stride = item_ct1.get_group_range(2) * item_ct1.get_local_range(2);

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        /*
        DPCT1108:139: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        float ov = dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), bv,
            off);
        /*
        DPCT1108:140: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        int32_t oi = dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), bi,
            off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            /*
            DPCT1108:141: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            float ov = dpct::experimental::permute_sub_group_by_xor(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                wv, off);
            /*
            DPCT1108:142: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            int32_t oi = dpct::experimental::permute_sub_group_by_xor(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
          blk_val[item_ct1.get_group(2)] = wv;
          blk_idx[item_ct1.get_group(2)] = wi;
        }
    }
}

__dpct_inline__ void k_argmax_f32_p2(const float *__restrict__ blk_val,
                                     const int32_t *__restrict__ blk_idx, int n,
                                     int32_t *__restrict__ out_id,
                                     float *__restrict__ out_val) {
    int tid = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_id(2);
    float bv = (tid < n) ? blk_val[tid] : -FLT_MAX;
    int32_t bi = (tid < n) ? blk_idx[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        /*
        DPCT1108:143: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        float ov = dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), bv,
            off);
        /*
        DPCT1108:144: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        int32_t oi = dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), bi,
            off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) { *out_id = bi; *out_val = bv; }
}

void nc_argmax_f32(const float *logits, int V, int32_t *d_out_id,
                   float *d_out_val, dpct::queue_ptr stream) {
    int blocks = 32;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto d_out_val_ct2 = d_out_val + 1;
            auto d_out_id_ct3 = d_out_id + 1;

            cgh.parallel_for<dpct_kernel_name<class k_argmax_f32_p1_b2291b>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_argmax_f32_p1(logits, V, d_out_val_ct2, d_out_id_ct3);
                    });
        });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            const float *d_out_val_ct0 = d_out_val + 1;
            const int32_t *d_out_id_ct1 = d_out_id + 1;

            cgh.parallel_for<dpct_kernel_name<class k_argmax_f32_p2_1a2e58>>(
                sycl::nd_range<3>(sycl::range(1, 1, 32), sycl::range(1, 1, 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_argmax_f32_p2(d_out_val_ct0, d_out_id_ct1, blocks,
                                        d_out_id, d_out_val);
                    });
        });
    }
}

__dpct_inline__ float nc_splitmix_u01(uint64_t seed, uint32_t idx) {
    uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Open interval (0, 1) so logf(-logf(u)) is always finite
    // XeMaya: 0xFFFFFF + 0.5 rounds to 2^24 in float, so the top draw would be exactly 1.0 and
    // -logf(-logf(1)) = +inf: clamp below 1 (upstream mainline aa4ca3ba0, manual port to the SYCL copy).
    return fminf(((float)((z >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f);
}

__dpct_inline__ void k_sample_gumbel_f32_p1(
    const float *__restrict__ logits, int V,
    const float *__restrict__ d_max_val, float inv_temp, float min_log_cut_off,
    uint64_t seed, float *__restrict__ blk_val, int32_t *__restrict__ blk_idx) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
auto &s_val = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(
    sycl::ext::oneapi::this_work_item::get_work_group<3>());
    auto &s_idx =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[8]>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    const int tid = item_ct1.get_local_id(2);
    const int gid = item_ct1.get_group(2) * item_ct1.get_local_range(2) + tid;
    const int stride = item_ct1.get_group_range(2) * item_ct1.get_local_range(2);
    const float max_l = d_max_val[0];
    const float cut = max_l + min_log_cut_off;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const float u = nc_splitmix_u01(seed, (uint32_t)i);
            const float g = -sycl::log(-sycl::log((float)u));
            const float sc = (l - max_l) * inv_temp + g;
            if (sc > bv) { bv = sc; bi = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        /*
        DPCT1108:145: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        float ov = dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), bv,
            off);
        /*
        DPCT1108:146: '__shfl_xor_sync' was migrated with the experimental
        feature masked sub_group function which may not be supported by all
        compilers or runtimes. You may need to adjust the code.
        */
        int32_t oi = dpct::experimental::permute_sub_group_by_xor(
            0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(), bi,
            off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            /*
            DPCT1108:147: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            float ov = dpct::experimental::permute_sub_group_by_xor(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                wv, off);
            /*
            DPCT1108:148: '__shfl_xor_sync' was migrated with the experimental
            feature masked sub_group function which may not be supported by all
            compilers or runtimes. You may need to adjust the code.
            */
            int32_t oi = dpct::experimental::permute_sub_group_by_xor(
                0xFFFFFFFFu, sycl::ext::oneapi::this_work_item::get_sub_group(),
                wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
          blk_val[item_ct1.get_group(2)] = wv;
          blk_idx[item_ct1.get_group(2)] = wi;
        }
    }
}

void nc_sample_gumbel_f32(const float *logits, int V, float temp, float min_p,
                          uint64_t seed, int32_t *d_out_id, float *d_out_val,
                          dpct::queue_ptr stream) {
    nc_argmax_f32(logits, V, d_out_id, d_out_val, stream);
    const float inv_t = 1.0f / fmaxf(temp, 1e-6f);
    const float min_off = (min_p > 0.0f && min_p < 1.0f) ? (temp * logf(min_p)) : -1e30f;
    constexpr int blocks = 32;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            auto d_out_val_ct6 = d_out_val + 1;
            auto d_out_id_ct7 = d_out_id + 1;

            cgh.parallel_for<
                dpct_kernel_name<class k_sample_gumbel_f32_p1_61f813>>(
                sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_sample_gumbel_f32_p1(logits, V, d_out_val, inv_t,
                                               min_off, seed, d_out_val_ct6,
                                               d_out_id_ct7);
                    });
        });
    }
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->submit([&](sycl::handler &cgh) {
            const float *d_out_val_ct0 = d_out_val + 1;
            const int32_t *d_out_id_ct1 = d_out_id + 1;

            cgh.parallel_for<dpct_kernel_name<class k_argmax_f32_p2_2bc2ac>>(
                sycl::nd_range<3>(sycl::range(1, 1, 32), sycl::range(1, 1, 32)),
                exp_props,
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(32)]] {
                        k_argmax_f32_p2(d_out_val_ct0, d_out_id_ct1, blocks,
                                        d_out_id, d_out_val);
                    });
        });
    }
}

__dpct_inline__ void
k_filter_logits_f32(const float *__restrict__ logits, int V,
                    const float *__restrict__ d_max_val, float min_log_cut_off,
                    int32_t *__restrict__ d_cand_cnt,
                    float *__restrict__ d_cand_val,
                    int32_t *__restrict__ d_cand_id, int max_cands) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int gid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    const int stride = item_ct1.get_group_range(2) * item_ct1.get_local_range(2);
    const float cut = d_max_val[0] + min_log_cut_off;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const int slot = dpct::atomic_fetch_add<
                sycl::access::address_space::generic_space>(d_cand_cnt, 1);
            if (slot < max_cands) {
                d_cand_val[slot] = l;
                d_cand_id[slot] = i;
            }
        }
    }
}

void nc_filter_logits_f32(const float *logits, int V, float temp, float min_p,
                          float *d_max_val, int32_t *d_cand_cnt,
                          float *d_cand_val, int32_t *d_cand_id, int max_cands,
                          dpct::queue_ptr stream) {
    nc_argmax_f32(logits, V, d_cand_id + max_cands, d_max_val, stream);
    nc_q(stream)->memset(d_cand_cnt, 0, sizeof(int32_t));
    const float eff_min_p = (min_p > 0.0f && min_p < 1.0f) ? min_p : 1e-6f;
    const float min_off = temp * logf(eff_min_p);
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<dpct_kernel_name<class k_filter_logits_f32_9425d8>>(
                sycl::nd_range<3>(sycl::range(1, 1, 32) *
                                      sycl::range(1, 1, 256),
                                  sycl::range(1, 1, 256)),
                exp_props, [=](sycl::nd_item<3> item_ct1) {
                    k_filter_logits_f32(logits, V, d_max_val, min_off,
                                        d_cand_cnt, d_cand_val, d_cand_id,
                                        max_cands);
                });
    }
}

// ---- Asymmetric Peer Experts Direct Hardware Signaling (PTX system-scope release/acquire + bounded timeout) ----
__dpct_inline__ void nc_st_release_sys_u32(uint32_t *ptr, uint32_t val) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(DPCT_COMPATIBILITY_TEMP) &&      \
    (DPCT_COMPATIBILITY_TEMP >= 700)
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(ptr), "r"(val)
                 : "memory");
#else
    *ptr = val;
#endif
#else
    __threadfence_system();
    atomicExch_system(ptr, val);
#endif
}

__dpct_inline__ uint32_t nc_ld_acquire_sys_u32(const volatile uint32_t *ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(DPCT_COMPATIBILITY_TEMP) &&      \
    (DPCT_COMPATIBILITY_TEMP >= 700)
    uint32_t v;
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__)
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr)
                 : "memory");
#else
    v = *ptr;
#endif
    return v;
#else
    uint32_t v = *ptr;
    __threadfence_system();
    return v;
#endif
}

__dpct_inline__ uint64_t nc_globaltimer_ns() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(DPCT_COMPATIBILITY_TEMP)
    return 0ULL;   // no nanosecond globaltimer on SYCL; peer-direct is CUDA-only
#else
    return 0ULL;
#endif
}

__dpct_inline__ void k_peer_copy_and_signal(const float *__restrict__ src,
                                            float *__restrict__ dst_mapped,
                                            int n_floats,
                                            int *__restrict__ d_blocks_finished,
                                            uint32_t *__restrict__ d_flag_dev,
                                            uint32_t val) {

    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = item_ct1.get_group(2) * item_ct1.get_local_range(2) +
                    item_ct1.get_local_id(2);
    const int stride = item_ct1.get_group_range(2) * item_ct1.get_local_range(2);
#pragma unroll
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    const int tail_start = n4 << 2;
#pragma unroll
    for (int i = tail_start + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }

    item_ct1.barrier(sycl::access::fence_space::local_space);
    auto &is_last_block =
        *sycl::ext::oneapi::group_local_memory_for_overwrite<bool>(
            sycl::ext::oneapi::this_work_item::get_work_group<3>());
    if (item_ct1.get_local_id(2) == 0) {
        /*
        DPCT1078:150: Consider replacing memory_order::acq_rel with
        memory_order::seq_cst for correctness if strong memory order
        restrictions are needed.
        */
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        int ticket =
            dpct::atomic_fetch_add<sycl::access::address_space::generic_space,
                                   sycl::memory_order::relaxed,
                                   sycl::memory_scope::system>(
                d_blocks_finished, 1);
        is_last_block = (ticket == (int)item_ct1.get_group_range(2) - 1);
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    if (is_last_block && item_ct1.get_local_id(2) == 0) {
        nc_st_release_sys_u32(reinterpret_cast<uint32_t*>(d_blocks_finished), 0u);
        /*
        DPCT1078:151: Consider replacing memory_order::acq_rel with
        memory_order::seq_cst for correctness if strong memory order
        restrictions are needed.
        */
        sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
        nc_st_release_sys_u32(d_flag_dev, val);
    }
}

__dpct_inline__ void
k_wait_flag_ge(const volatile uint32_t *__restrict__ d_flag_dev,
               uint32_t want_val,
               const volatile uint32_t *__restrict__ d_abort_dev,
               uint64_t timeout_ns, uint32_t *__restrict__ d_timed_out) {
    const uint64_t t0 = nc_globaltimer_ns();
    uint64_t iters = 0;
    constexpr uint64_t kMaxSpinIters = 100000000ULL;
    while (nc_ld_acquire_sys_u32(d_flag_dev) < want_val) {
        if (d_abort_dev && nc_ld_acquire_sys_u32(d_abort_dev) != 0u) {
            if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 2u);
            return;
        }
        if (timeout_ns > 0ULL) {
            const uint64_t now = nc_globaltimer_ns();
            if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 1u);
                return;
            }
        }
#if !defined(__HIP_PLATFORM_AMD__) && defined(DPCT_COMPATIBILITY_TEMP) &&      \
    (DPCT_COMPATIBILITY_TEMP >= 700)
        /*
        DPCT1008:430: __nanosleep function is not defined in SYCL. This is a
        hardware-specific feature. Consult with your hardware vendor to find a
        replacement.
        */
        /* no __nanosleep on SYCL */
#endif
    }
    /*
    DPCT1078:152: Consider replacing memory_order::acq_rel with
    memory_order::seq_cst for correctness if strong memory order restrictions
    are needed.
    */
    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::system);
}

void nc_peer_copy_and_signal(const float *src, float *dst_mapped, int n_floats,
                             int *d_blocks_finished, uint32_t *d_flag_dev,
                             uint32_t val, dpct::queue_ptr stream) {
    const int n4 = n_floats >> 2;
    const int work = (n4 > 0) ? n4 : n_floats;
    int blocks = (work + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    {
        auto exp_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::use_root_sync};

        nc_q(stream)->parallel_for<
            dpct_kernel_name<class k_peer_copy_and_signal_282d9b>>(
            sycl::nd_range<3>(sycl::range(1, 1, blocks) *
                                  sycl::range(1, 1, 256),
                              sycl::range(1, 1, 256)),
            exp_props, [=](sycl::nd_item<3> item_ct1) {
                k_peer_copy_and_signal(src, dst_mapped, n_floats,
                                       d_blocks_finished, d_flag_dev, val);
            });
    }
}

void nc_wait_flag_ge(const volatile uint32_t *d_flag_dev, uint32_t want_val,
                     dpct::queue_ptr stream,
                     const volatile uint32_t *d_abort_dev, uint64_t timeout_ns,
                     uint32_t *d_timed_out) {
    auto exp_props = sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::use_root_sync};

    nc_q(stream)->parallel_for<dpct_kernel_name<class k_wait_flag_ge_601cbf>>(
        sycl::nd_range<3>(sycl::range(1, 1, 1), sycl::range(1, 1, 1)),
        exp_props, [=](sycl::nd_item<3> item_ct1) {
            k_wait_flag_ge(d_flag_dev, want_val, d_abort_dev, timeout_ns,
                           d_timed_out);
        });
}

}  // namespace strata::nemochonk
