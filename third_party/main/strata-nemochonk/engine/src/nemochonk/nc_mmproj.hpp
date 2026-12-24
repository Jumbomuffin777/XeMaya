// engine/src/nemochonk/nc_mmproj.hpp - Native Zero-GGML Pixtral GGUF vision encoder (mmproj) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
// XeMaya: free mode (NC_SYCL_NO_ONEMKL, set by STRATA_SYCL_NO_ONEMKL=ON) must not
// include oneMKL headers; cpu_sgemm_rm() below falls back to a plain CPU loop.
#if defined(NEMOCHONK_SYCL) && !defined(NC_SYCL_NO_ONEMKL)
#include <mkl.h>
#endif

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

#ifdef __CUDACC__
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();  // all threads must read row_max before s_red is reused for the sum

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}
#endif

#ifdef NEMOCHONK_SYCL
// GPU row softmax used by the SYCL vision encoder. One work-group per row (the
// same shape as the CUDA kernel above); all rows stay on the device, avoiding a
// per-head D2H/H2D round trip of the N x N attention scores.
inline void nc_mmproj_softmax_rows_sycl(float* scores, int N, float scale) {
    sycl::queue* q = &dpct::get_in_order_queue();
    q->submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(256), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)N * 256), sycl::range<1>(256)),
            [=](sycl::nd_item<1> it) {
                const int row = (int)it.get_group(0);
                const int tid = (int)it.get_local_id(0);
                float* r = scores + (size_t)row * N;

                float local_max = -1e30f;
                for (int j = tid; j < N; j += 256) {
                    const float v = r[j] * scale;
                    r[j] = v;
                    local_max = sycl::fmax(local_max, v);
                }
                red[tid] = local_max;
                it.barrier(sycl::access::fence_space::local_space);
                for (int stride = 128; stride > 0; stride >>= 1) {
                    if (tid < stride) red[tid] = sycl::fmax(red[tid], red[tid + stride]);
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float row_max = red[0];
                it.barrier(sycl::access::fence_space::local_space);

                float local_sum = 0.0f;
                for (int j = tid; j < N; j += 256) {
                    const float e = sycl::exp(r[j] - row_max);
                    r[j] = e;
                    local_sum += e;
                }
                red[tid] = local_sum;
                it.barrier(sycl::access::fence_space::local_space);
                for (int stride = 128; stride > 0; stride >>= 1) {
                    if (tid < stride) red[tid] += red[tid + stride];
                    it.barrier(sycl::access::fence_space::local_space);
                }
                const float inv = 1.0f / sycl::fmax(red[0], 1e-12f);
                for (int j = tid; j < N; j += 256) r[j] *= inv;
            });
    });
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    const NcMmprojConfig& config() const { return cfg_; }

    bool load(const std::string& path, int cuda_dev, std::string& err, int cpu_threads = 0) {
        unload();
        cuda_dev_ = cuda_dev;
        const int hw = (int)std::thread::hardware_concurrency();
        cpu_threads_ = std::max(1, cpu_threads > 0 ? cpu_threads : (hw > 0 ? hw : 1));
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, patch_embd, img_break); stream quantized block weights on demand
        if (!gguf_.read_tensor_f32("v.patch_embd.weight", patch_embd_, err)) return false;
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.patch_merger.weight", mm_patch_merger_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        gguf_.close();
        patch_embd_.clear();
        pre_ln_.clear();
        mm_input_norm_.clear();
        mm_patch_merger_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
        f32_cache_.clear();
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err) const {
        int w = 0, h = 0, ch = 0;
        uint8_t* rgb = stbi_load(path.c_str(), &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + path;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
        stbi_image_free(rgb);
        return ok;
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err) const {
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            std::vector<uint8_t> raw = decode_base64(url.data() + comma + 1, url.size() - comma - 1);
            int w = 0, h = 0, ch = 0;
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        // Matches llama.cpp mtmd (Pixtral, image_resize_algo=bicubic_opencv): cap longest edge at image_size,
        // round to nearest, align UP to patch*merge, OpenCV bicubic (a=-0.75, half-pixel centres), no clipping.
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg_.image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        struct Tap { int p[4]; float w[4]; };
        auto taps = [](int n, int m) {
            std::vector<Tap> t((size_t)m);
            constexpr float A = -0.75f;
            for (int i = 0; i < m; ++i) {
                const double z = (i + 0.5) * ((double)n / m) - 0.5;
                const int b0 = (int)std::floor(z);
                const float x = (float)(z - b0), y = 1.0f - x;
                for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
                float* w = t[(size_t)i].w;
                w[0] = A * x * y * y;
                w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
                w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
                w[3] = 1 - w[0] - w[1] - w[2];
            }
            return t;
        };
        const auto TX = taps(src_w, dst_w), TY = taps(src_h, dst_h);

        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

#ifdef NEMOCHONK_SYCL
        // Opt-in CPU fallback (also used automatically if the card has no room).
        if (const char* force_cpu = std::getenv("STRATA_MMPROJ_CPU");
            force_cpu != nullptr && force_cpu[0] != '\0' && force_cpu[0] != '0') {
            (void)cuda_dev_;
            return encode_cpu(img, dst_w, dst_h, out_bf16, out_tokens, err);
        }
#endif
        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        // Patch embedding conv2d: [N, H]
        const int patch_elems = 3 * ps * ps;
#ifdef NEMOCHONK_SYCL
        std::vector<float> patches((size_t)N * patch_elems);
        cpu_parallel_rows(N, [&](int r0, int r1) {
            for (int n = r0; n < r1; ++n) {
                const int py = n / nw, px = n % nw;
                float* dst = patches.data() + (size_t)n * patch_elems;
                for (int c = 0; c < 3; ++c) {
                    for (int ky = 0; ky < ps; ++ky) {
                        const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                        for (int kx = 0; kx < ps; ++kx)
                            dst[(c * ps + ky) * ps + kx] = im_row[kx];
                    }
                }
            }
        });
        std::vector<float> x((size_t)N * H);
        cpu_gemm_nt(N, H, patch_elems, patches.data(), patch_elems,
                    patch_embd_.data(), patch_elems, x.data(), H);
#else
        std::vector<float> x((size_t)N * H, 0.0f);
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* dst = x.data() + (size_t)(py * nw + px) * H;
                for (int oc = 0; oc < H; ++oc) {
                    const float* w_oc = patch_embd_.data() + (size_t)oc * patch_elems;
                    double acc = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        for (int ky = 0; ky < ps; ++ky) {
                            const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                            const float* wk_row = w_oc + ((size_t)c * ps + ky) * ps;
                            for (int kx = 0; kx < ps; ++kx) acc += (double)im_row[kx] * wk_row[kx];
                        }
                    }
                    dst[oc] = (float)acc;
                }
            }
        }
#endif
#ifdef NEMOCHONK_SYCL
        cpu_rmsnorm_rows(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps, x.data());
#else
        rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);
#endif

        // Precompute 2D RoPE cos/sin [N, hd]
        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        // Set CUDA device and cuBLAS handle for fast linear projections (BF16-TC on sm_80+, FP32 on sm_75; 0 permanent VRAM)
        cudaSetDevice(cuda_dev_);
        int cc_major = 8;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, cuda_dev_);
        const bool use_bf16_tc = (cc_major >= 8);
        cublasHandle_t cublas = nullptr;
        if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
#ifdef NEMOCHONK_SYCL
            err.clear();
            return encode_cpu(img, dst_w, dst_h, out_bf16, out_tokens, err);
#else
            err = "mmproj cublasCreate failed";
            return false;
#endif
        }
#ifdef NEMOCHONK_SYCL
        if (cublasSetStream(cublas, &dpct::get_in_order_queue()) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(cublas);
            err.clear();
            return encode_cpu(img, dst_w, dst_h, out_bf16, out_tokens, err);
        }
#endif
        const int gpu_row_tile = std::min(N, 2048);
        // Only the tensors actually used: H*F (FFN gate/up/down), H*proj (mm.1),
        // proj*proj (mm.2), H*H (attention). Do not reserve max(H,F)^2.
        const size_t max_w_elems = std::max({
            (size_t)H * F, (size_t)H * cfg_.projection_dim,
            (size_t)cfg_.projection_dim * cfg_.projection_dim, (size_t)H * H });
        const size_t max_act_elems = (size_t)gpu_row_tile * std::max(H, std::max(F, cfg_.projection_dim));
        const size_t elem_sz = use_bf16_tc ? 2u : 4u;
#ifdef NEMOCHONK_SYCL
        const size_t gpu_need = max_w_elems * elem_sz + 2 * max_act_elems * elem_sz +
                                4 * (size_t)N * hd * sizeof(float) + (size_t)N * N * sizeof(float);
        size_t free_b = 0, total_b = 0;
        const bool mem_ok = cudaMemGetInfo(&free_b, &total_b) == cudaSuccess;
        if (std::getenv("STRATA_MMPROJ_DEBUG") != nullptr)
            std::fprintf(stderr, "[mmproj] GPU path need %.1f MiB, free %.1f MiB (total %.1f MiB)\n",
                         (double)gpu_need / (1024.0 * 1024.0),
                         (double)free_b / (1024.0 * 1024.0), (double)total_b / (1024.0 * 1024.0));
        if (mem_ok && free_b < gpu_need + (256ULL << 20)) {
            cublasDestroy(cublas);
            err.clear();
            return encode_cpu(img, dst_w, dst_h, out_bf16, out_tokens, err);
        }
#endif
        void* d_w = nullptr;
        void* d_a = nullptr;
        void* d_b = nullptr;
        float* d_qh = nullptr;
        float* d_kh = nullptr;
        float* d_vh = nullptr;
        float* d_oh = nullptr;
        float* d_scores = nullptr;
        if (cudaMalloc(&d_w, max_w_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_a, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_b, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_qh, (size_t)N * hd * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_kh, (size_t)N * hd * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_vh, (size_t)N * hd * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_oh, (size_t)N * hd * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scores, (size_t)N * N * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w);
            if (d_a) cudaFree(d_a);
            if (d_b) cudaFree(d_b);
            if (d_qh) cudaFree(d_qh);
            if (d_kh) cudaFree(d_kh);
            if (d_vh) cudaFree(d_vh);
            if (d_oh) cudaFree(d_oh);
            if (d_scores) cudaFree(d_scores);
            cublasDestroy(cublas);
#ifdef NEMOCHONK_SYCL
            if (std::getenv("STRATA_MMPROJ_DEBUG") != nullptr)
                std::fprintf(stderr, "[mmproj] GPU temporary allocation failed, falling back to CPU\n");
            err.clear();
            return encode_cpu(img, dst_w, dst_h, out_bf16, out_tokens, err);
#else
            err = "mmproj temporary CUDA alloc failed";
            return false;
#endif
        }

        auto gpu_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
#ifdef NEMOCHONK_SYCL
            const float* wf_ptr = cpu_weight(tname, in_d, out_d, err);
            if (!wf_ptr) return false;
            const size_t wf_size = (size_t)out_d * in_d;
#else
            std::vector<float> wf;
            if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
            if ((int)wf.size() != out_d * in_d) {
                err = "mmproj linear dim mismatch for " + tname;
                return false;
            }
            const float* wf_ptr = wf.data();
            const size_t wf_size = wf.size();
#endif
            float alpha = 1.0f, beta = 0.0f;
            out.resize((size_t)rows * out_d);
            if (use_bf16_tc) {
                std::vector<uint16_t> wb(wf_size);
#ifdef NEMOCHONK_SYCL
                cpu_parallel_rows(out_d, [&](int r0, int r1) {
                    for (int r = r0; r < r1; ++r)
                        for (int c = 0; c < in_d; ++c) {
                            const size_t i = (size_t)r * in_d + c;
                            wb[i] = nc_dq::f32_to_bf16_rn(wf_ptr[i]);
                        }
                });
#else
                for (size_t i = 0; i < wf_size; ++i) wb[i] = nc_dq::f32_to_bf16_rn(wf_ptr[i]);
#endif
                cudaMemcpy(d_w, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice);
                std::vector<uint16_t> ab((size_t)gpu_row_tile * in_d);
                std::vector<uint16_t> bb((size_t)gpu_row_tile * out_d);
                for (int r0 = 0; r0 < rows; r0 += gpu_row_tile) {
                    const int rt = std::min(gpu_row_tile, rows - r0);
                    const float* in_tile = in.data() + (size_t)r0 * in_d;
                    float* out_tile = out.data() + (size_t)r0 * out_d;
#ifdef NEMOCHONK_SYCL
                    cpu_parallel_rows(rt, [&](int a, int b) {
                        for (int r = a; r < b; ++r)
                            for (int c = 0; c < in_d; ++c) {
                                const size_t j = (size_t)r * in_d + c;
                                ab[j] = nc_dq::f32_to_bf16_rn(in_tile[j]);
                            }
                    });
#else
                    for (size_t j = 0; j < (size_t)rt * in_d; ++j) ab[j] = nc_dq::f32_to_bf16_rn(in_tile[j]);
#endif
                    cudaMemcpy(d_a, ab.data(), (size_t)rt * in_d * 2, cudaMemcpyHostToDevice);
                    cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                     out_d, rt, in_d, &alpha,
                                                     d_w, CUDA_R_16BF, in_d,
                                                     d_a, CUDA_R_16BF, in_d, &beta,
                                                     d_b, CUDA_R_16BF, out_d,
                                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed"; return false; }
                    cudaMemcpy(bb.data(), d_b, (size_t)rt * out_d * 2, cudaMemcpyDeviceToHost);
#ifdef NEMOCHONK_SYCL
                    cpu_parallel_rows(rt, [&](int a, int b) {
                        for (int r = a; r < b; ++r)
                            for (int c = 0; c < out_d; ++c) {
                                const size_t i = (size_t)r * out_d + c;
                                const uint32_t u = (uint32_t)bb[i] << 16;
                                std::memcpy(&out_tile[i], &u, 4);
                            }
                    });
#else
                    for (size_t i = 0; i < (size_t)rt * out_d; ++i) {
                        uint32_t u = (uint32_t)bb[i] << 16;
                        std::memcpy(&out_tile[i], &u, 4);
                    }
#endif
                }
            } else {
                cudaMemcpy(d_w, wf_ptr, wf_size * 4, cudaMemcpyHostToDevice);
                for (int r0 = 0; r0 < rows; r0 += gpu_row_tile) {
                    const int rt = std::min(gpu_row_tile, rows - r0);
                    const float* in_tile = in.data() + (size_t)r0 * in_d;
                    float* out_tile = out.data() + (size_t)r0 * out_d;
                    cudaMemcpy(d_a, in_tile, (size_t)rt * in_d * 4, cudaMemcpyHostToDevice);
                    cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                     out_d, rt, in_d, &alpha,
                                                     d_w, CUDA_R_32F, in_d,
                                                     d_a, CUDA_R_32F, in_d, &beta,
                                                     d_b, CUDA_R_32F, out_d,
                                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
                    cudaMemcpy(out_tile, d_b, (size_t)rt * out_d * 4, cudaMemcpyDeviceToHost);
                }
            }
            return true;
        };

        std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), proj, gate, up, ff_in((size_t)N * F), ff_out;
        bool ok = true;
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
#ifdef NEMOCHONK_SYCL
            cpu_rmsnorm_rows(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps, hnorm.data());
#else
            rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);
#endif

            ok = gpu_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                 gpu_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                 gpu_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
            if (!ok) break;

#ifdef NEMOCHONK_SYCL
            cpu_parallel_rows(N, [&](int t0, int t1) {
                const int half = hd / 2;
                for (int tok = t0; tok < t1; ++tok) {
                    const float* c = rope_cos.data() + (size_t)tok * hd;
                    const float* s = rope_sin.data() + (size_t)tok * hd;
                    for (int which = 0; which < 2; ++which) {
                        float* t = (which == 0 ? q.data() : k.data()) + (size_t)tok * H;
                        for (int h = 0; h < n_heads; ++h) {
                            float* vp = t + (size_t)h * hd;
                            for (int i = 0; i < half; ++i) {
                                const float x0 = vp[2 * i];
                                const float x1 = vp[2 * i + 1];
                                vp[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                                vp[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                            }
                        }
                    }
                }
            });
#else
            apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
#endif

            // Bidirectional multi-head attention on GPU (per-head cublasGemmEx + softmax).
            // Only one head's Q/K/V/O lives in VRAM at a time: 4*N*hd floats instead of 4*N*H.
            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            std::vector<float> hq((size_t)N * hd), hk((size_t)N * hd), hv((size_t)N * hd), ho((size_t)N * hd);
            float alpha = 1.0f, beta = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    const size_t src = ((size_t)i * n_heads + h) * hd;
                    const size_t dst = (size_t)i * hd;
                    std::memcpy(&hq[dst], &q[src], (size_t)hd * sizeof(float));
                    std::memcpy(&hk[dst], &k[src], (size_t)hd * sizeof(float));
                    std::memcpy(&hv[dst], &v[src], (size_t)hd * sizeof(float));
                }
                cudaMemcpy(d_qh, hq.data(), hq.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_kh, hk.data(), hk.size() * sizeof(float), cudaMemcpyHostToDevice);
                cudaMemcpy(d_vh, hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice);
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, N, hd, &alpha,
                             d_kh, CUDA_R_32F, hd,
                             d_qh, CUDA_R_32F, hd, &beta,
                             d_scores, CUDA_R_32F, N,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#ifdef __CUDACC__
                k_mmproj_softmax_rows<<<N, 256>>>(d_scores, N, inv_sqrt_d);
#elif defined(NEMOCHONK_SYCL)
                nc_mmproj_softmax_rows_sycl(d_scores, N, inv_sqrt_d);
#else
                std::vector<float> h_sc((size_t)N * N);
                cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int r = 0; r < N; ++r) {
                    float* rowp = h_sc.data() + (size_t)r * N;
                    float mx = -1e30f;
                    for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                    float se = 0.0f;
                    for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                    const float isum = 1.0f / std::max(se, 1e-12f);
                    for (int j = 0; j < N; ++j) rowp[j] *= isum;
                }
                cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
#endif
                cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             hd, N, N, &alpha,
                             d_vh, CUDA_R_32F, hd,
                             d_scores, CUDA_R_32F, N, &beta,
                             d_oh, CUDA_R_32F, hd,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                cudaMemcpy(ho.data(), d_oh, ho.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &ho[(size_t)i * hd], (size_t)hd * sizeof(float));
                }
            }

            if (!gpu_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
#ifdef NEMOCHONK_SYCL
            cpu_parallel_rows(N, [&](int r0, int r1) {
                for (size_t i = (size_t)r0 * H; i < (size_t)r1 * H; ++i) x[i] += proj[i];
            });
#else
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
#endif

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
#ifdef NEMOCHONK_SYCL
            cpu_rmsnorm_rows(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps, hnorm.data());
#else
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);
#endif

            ok = gpu_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                 gpu_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
            if (!ok) break;
#ifdef NEMOCHONK_SYCL
            cpu_parallel_rows(N, [&](int r0, int r1) {
                for (size_t i = (size_t)r0 * F; i < (size_t)r1 * F; ++i) {
                    const float g = gate[i];
                    ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
                }
            });
#else
            for (size_t i = 0; i < ff_in.size(); ++i) {
                float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
#endif
            if (!gpu_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
#ifdef NEMOCHONK_SYCL
            cpu_parallel_rows(N, [&](int r0, int r1) {
                for (size_t i = (size_t)r0 * H; i < (size_t)r1 * H; ++i) x[i] += ff_out[i];
            });
#else
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
#endif
        }

        if (ok) {
#ifdef NEMOCHONK_SYCL
            cpu_rmsnorm_rows(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps, x.data());
#else
            rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
#endif
            const int sm = cfg_.spatial_merge_size;
            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            const int merge_in_dim = sm * sm * H;
#ifdef NEMOCHONK_SYCL
            std::vector<float> merged_in((size_t)M * merge_in_dim);
            cpu_parallel_rows(M, [&](int r0, int r1) {
                for (int m = r0; m < r1; ++m) {
                    const int my = m / mw, mx = m % mw;
                    float* dst = merged_in.data() + (size_t)m * merge_in_dim;
                    for (int c = 0; c < H; ++c) {
                        for (int dy = 0; dy < sm; ++dy) {
                            for (int dx = 0; dx < sm; ++dx) {
                                const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                                dst[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                            }
                        }
                    }
                }
            });
            std::vector<float> merged((size_t)M * H);
            cpu_gemm_nt(M, H, merge_in_dim, merged_in.data(), merge_in_dim,
                        mm_patch_merger_.data(), merge_in_dim, merged.data(), H);
#else
            std::vector<float> merged((size_t)M * H, 0.0f);
            for (int my = 0; my < mh; ++my) {
                for (int mx = 0; mx < mw; ++mx) {
                    float* dst = merged.data() + (size_t)(my * mw + mx) * H;
                    std::vector<float> cat((size_t)merge_in_dim);
                    for (int c = 0; c < H; ++c) {
                        for (int dy = 0; dy < sm; ++dy) {
                            for (int dx = 0; dx < sm; ++dx) {
                                const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                                cat[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                            }
                        }
                    }
                    for (int o = 0; o < H; ++o) {
                        const float* wrow = mm_patch_merger_.data() + (size_t)o * merge_in_dim;
                        double acc = 0.0;
                        for (int k_i = 0; k_i < merge_in_dim; ++k_i) acc += (double)cat[(size_t)k_i] * wrow[k_i];
                        dst[o] = (float)acc;
                    }
                }
            }
#endif

            std::vector<float> p1, p2;
            ok = gpu_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                for (float& v_i : p1) {
                    v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                }
                ok = gpu_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
#ifdef NEMOCHONK_SYCL
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d, gpu)\n",
                             dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
#else
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d)\n",
                             dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
#endif
            }
        }

        cudaFree(d_w);
        cudaFree(d_a);
        cudaFree(d_b);
        cudaFree(d_qh);
        cudaFree(d_kh);
        cudaFree(d_vh);
        cudaFree(d_oh);
        cudaFree(d_scores);
        cublasDestroy(cublas);
        return ok;
    }

private:
#ifdef NEMOCHONK_SYCL
    template <class Fn>
    void cpu_parallel_rows(int rows, Fn&& fn) const {
        const int nt = std::min(std::max(1, cpu_threads_), std::max(1, rows));
        if (nt <= 1) {
            fn(0, rows);
            return;
        }
        std::vector<std::thread> workers;
        workers.reserve((size_t)nt);
        for (int t = 0; t < nt; ++t) {
            const int r0 = (int)((long long)rows * t / nt);
            const int r1 = (int)((long long)rows * (t + 1) / nt);
            if (r0 < r1) workers.emplace_back([&, r0, r1]() { fn(r0, r1); });
        }
        for (auto& th : workers) th.join();
    }

    void cpu_rmsnorm_rows(const float* src, const float* w, int rows, int dim,
                          float eps, float* dst) const {
        cpu_parallel_rows(rows, [&](int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* srow = src + (size_t)r * dim;
                float* drow = dst + (size_t)r * dim;
                double ss = 0.0;
                for (int c = 0; c < dim; ++c) ss += (double)srow[c] * srow[c];
                const float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
                for (int c = 0; c < dim; ++c) drow[c] = srow[c] * inv * w[c];
            }
        });
    }

    // XeMaya: row-major SGEMM with alpha=1, beta=0 (every mmproj CPU call site).
    // Contrib builds keep MKL's cblas_sgemm; free builds (NC_SYCL_NO_ONEMKL) use
    // the plain ikj loop below -- sequential-k float accumulation, so results
    // differ from MKL's blocked order by accumulation error, not bit-exactly.
    static void cpu_sgemm_rm(bool trans_b, int M, int N, int K,
                             const float* A, int lda, const float* B, int ldb,
                             float* C, int ldc) {
#if defined(NC_SYCL_NO_ONEMKL)
        for (int i = 0; i < M; ++i) {
            float* crow = C + (size_t)i * ldc;
            for (int j = 0; j < N; ++j) crow[j] = 0.0f;
            const float* arow = A + (size_t)i * lda;
            for (int kk = 0; kk < K; ++kk) {
                const float a = arow[kk];
                if (trans_b) {
                    for (int j = 0; j < N; ++j) crow[j] += a * B[(size_t)j * ldb + kk];
                } else {
                    const float* brow = B + (size_t)kk * ldb;
                    for (int j = 0; j < N; ++j) crow[j] += a * brow[j];
                }
            }
        }
#else
        cblas_sgemm(CblasRowMajor, CblasNoTrans, trans_b ? CblasTrans : CblasNoTrans,
                    M, N, K, 1.0f, A, lda, B, ldb, 0.0f, C, ldc);
#endif
    }

    // Row-major C = A * B^T, A[M, K] (lda), B[N, K] (ldb), C[M, N] (ldc).
    // Splits M across the host threads and runs the CPU SGEMM in each slice.
    void cpu_gemm_nt(int M, int N, int K, const float* A, int lda,
                     const float* B, int ldb, float* C, int ldc) const {
        if (M <= 0 || N <= 0 || K <= 0) return;
        cpu_parallel_rows(M, [&](int r0, int r1) {
            cpu_sgemm_rm(true, r1 - r0, N, K,
                         A + (size_t)r0 * lda, lda, B, ldb,
                         C + (size_t)r0 * ldc, ldc);
        });
    }

    const float* cpu_weight(const std::string& name, int in_d, int out_d,
                            std::string& err) const {
        auto it = f32_cache_.find(name);
        if (it == f32_cache_.end()) {
            std::vector<float> wf;
            if (!gguf_.read_tensor_f32(name, wf, err)) return nullptr;
            if (wf.size() != (size_t)in_d * (size_t)out_d) {
                err = "mmproj linear dim mismatch for " + name;
                return nullptr;
            }
            it = f32_cache_.emplace(name, std::move(wf)).first;
        }
        if (it->second.size() != (size_t)in_d * (size_t)out_d) {
            err = "mmproj linear dim mismatch for " + name;
            return nullptr;
        }
        return it->second.data();
    }

    bool cpu_linear(const std::string& name, const float* in, int rows,
                    int in_d, int out_d, float* out, std::string& err) const {
        const float* W = cpu_weight(name, in_d, out_d, err);
        if (!W) return false;
        cpu_gemm_nt(rows, out_d, in_d, in, in_d, W, in_d, out, out_d);
        return true;
    }

    bool encode_cpu(const std::vector<float>& img, int dst_w, int dst_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens,
                    std::string& err) const {
        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        // Patch embedding as a CPU GEMM: [N, 3*ps*ps] * [H, 3*ps*ps]^T.
        const int patch_elems = 3 * ps * ps;
        std::vector<float> patches((size_t)N * patch_elems);
        cpu_parallel_rows(N, [&](int r0, int r1) {
            for (int n = r0; n < r1; ++n) {
                const int py = n / nw, px = n % nw;
                float* dst = patches.data() + (size_t)n * patch_elems;
                for (int c = 0; c < 3; ++c) {
                    for (int ky = 0; ky < ps; ++ky) {
                        const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                        for (int kx = 0; kx < ps; ++kx)
                            dst[(c * ps + ky) * ps + kx] = im_row[kx];
                    }
                }
            }
        });
        std::vector<float> x((size_t)N * H);
        cpu_gemm_nt(N, H, patch_elems, patches.data(), patch_elems,
                    patch_embd_.data(), patch_elems, x.data(), H);
        cpu_rmsnorm_rows(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps, x.data());

        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        const int n_heads_workers = [&]() {
            int nt = std::min(std::max(1, cpu_threads_), n_heads);
            const size_t score_bytes = (size_t)N * (size_t)N * sizeof(float);
            const size_t budget = (size_t)4 * 1024 * 1024 * 1024;
            const int max_mem = (int)std::max<size_t>(1, budget / std::max<size_t>(1, score_bytes));
            return std::max(1, std::min(nt, max_mem));
        }();
        std::vector<std::unique_ptr<float[]>> attn_scores((size_t)n_heads_workers);
        for (int w = 0; w < n_heads_workers; ++w)
            attn_scores[(size_t)w] = std::make_unique<float[]>((size_t)N * (size_t)N);

        std::vector<float> hnorm((size_t)N * H), q((size_t)N * H), k((size_t)N * H), v((size_t)N * H);
        std::vector<float> attn_out((size_t)N * H), proj((size_t)N * H);
        std::vector<float> gate((size_t)N * F), up((size_t)N * F), ff_in((size_t)N * F), ff_out((size_t)N * H);

        for (int bi = 0; bi < cfg_.block_count; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            cpu_rmsnorm_rows(x.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps, hnorm.data());
            if (!cpu_linear(bp + ".attn_q.weight", hnorm.data(), N, H, H, q.data(), err) ||
                !cpu_linear(bp + ".attn_k.weight", hnorm.data(), N, H, H, k.data(), err) ||
                !cpu_linear(bp + ".attn_v.weight", hnorm.data(), N, H, H, v.data(), err)) return false;

            cpu_parallel_rows(N, [&](int r0, int r1) {
                const int half = hd / 2;
                for (int tok = r0; tok < r1; ++tok) {
                    const float* c = rope_cos.data() + (size_t)tok * hd;
                    const float* s = rope_sin.data() + (size_t)tok * hd;
                    for (int which = 0; which < 2; ++which) {
                        float* t = (which == 0 ? q.data() : k.data()) + (size_t)tok * H;
                        for (int h = 0; h < n_heads; ++h) {
                            float* vp = t + (size_t)h * hd;
                            for (int i = 0; i < half; ++i) {
                                const float x0 = vp[2 * i];
                                const float x1 = vp[2 * i + 1];
                                vp[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                                vp[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                            }
                        }
                    }
                }
            });

            std::vector<std::thread> aw;
            aw.reserve((size_t)n_heads_workers);
            for (int w = 0; w < n_heads_workers; ++w) {
                const int h0 = n_heads * w / n_heads_workers;
                const int h1 = n_heads * (w + 1) / n_heads_workers;
                if (h0 >= h1) continue;
                aw.emplace_back([&, w, h0, h1]() {
                    float* scores = attn_scores[(size_t)w].get();
                    const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
                    for (int h = h0; h < h1; ++h) {
                        const float* qh = q.data() + (size_t)h * hd;
                        const float* kh = k.data() + (size_t)h * hd;
                        cpu_sgemm_rm(true, N, N, hd, qh, H, kh, H, scores, N);
                        for (int r = 0; r < N; ++r) {
                            float* rowp = scores + (size_t)r * N;
                            float mx = -1e30f;
                            for (int j = 0; j < N; ++j) {
                                const float val = rowp[j] * inv_sqrt_d;
                                rowp[j] = val;
                                if (val > mx) mx = val;
                            }
                            float se = 0.0f;
                            for (int j = 0; j < N; ++j) {
                                const float e = std::exp(rowp[j] - mx);
                                rowp[j] = e;
                                se += e;
                            }
                            const float isum = 1.0f / std::max(se, 1e-12f);
                            for (int j = 0; j < N; ++j) rowp[j] *= isum;
                        }
                        const float* vh = v.data() + (size_t)h * hd;
                        float* oh = attn_out.data() + (size_t)h * hd;
                        cpu_sgemm_rm(false, N, hd, N, scores, N, vh, H, oh, H);
                    }
                });
            }
            for (auto& th : aw) th.join();

            if (!cpu_linear(bp + ".attn_out.weight", attn_out.data(), N, H, H, proj.data(), err)) return false;
            cpu_parallel_rows(N, [&](int r0, int r1) {
                for (size_t i = (size_t)r0 * H; i < (size_t)r1 * H; ++i) x[i] += proj[i];
            });

            cpu_rmsnorm_rows(x.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps, hnorm.data());
            if (!cpu_linear(bp + ".ffn_gate.weight", hnorm.data(), N, H, F, gate.data(), err) ||
                !cpu_linear(bp + ".ffn_up.weight", hnorm.data(), N, H, F, up.data(), err)) return false;
            cpu_parallel_rows(N, [&](int r0, int r1) {
                for (size_t i = (size_t)r0 * F; i < (size_t)r1 * F; ++i) {
                    const float g = gate[i];
                    ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
                }
            });
            if (!cpu_linear(bp + ".ffn_down.weight", ff_in.data(), N, F, H, ff_out.data(), err)) return false;
            cpu_parallel_rows(N, [&](int r0, int r1) {
                for (size_t i = (size_t)r0 * H; i < (size_t)r1 * H; ++i) x[i] += ff_out[i];
            });
        }

        cpu_rmsnorm_rows(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps, x.data());

        const int sm = cfg_.spatial_merge_size;
        const int mh = nh / sm;
        const int mw = nw / sm;
        const int M = mh * mw;
        const int merge_in_dim = sm * sm * H;
        std::vector<float> merged_in((size_t)M * merge_in_dim);
        cpu_parallel_rows(M, [&](int r0, int r1) {
            for (int m = r0; m < r1; ++m) {
                const int my = m / mw, mx = m % mw;
                float* dst = merged_in.data() + (size_t)m * merge_in_dim;
                for (int c = 0; c < H; ++c) {
                    for (int dy = 0; dy < sm; ++dy) {
                        for (int dx = 0; dx < sm; ++dx) {
                            const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                            dst[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                        }
                    }
                }
            }
        });
        std::vector<float> merged((size_t)M * H);
        cpu_gemm_nt(M, H, merge_in_dim, merged_in.data(), merge_in_dim,
                    mm_patch_merger_.data(), merge_in_dim, merged.data(), H);

        const int proj_dim = cfg_.projection_dim;
        std::vector<float> p1((size_t)M * proj_dim), p2((size_t)M * proj_dim);
        if (!cpu_linear("mm.1.weight", merged.data(), M, H, proj_dim, p1.data(), err)) return false;
        for (float& val : p1) val = 0.5f * val * (1.0f + std::erff(val * 0.7071067811865475f));
        if (!cpu_linear("mm.2.weight", p1.data(), M, proj_dim, proj_dim, p2.data(), err)) return false;

        const bool has_brk = !img_break_.empty() && (int)img_break_.size() == proj_dim;
        out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
        out_bf16.resize((size_t)out_tokens * proj_dim);
        size_t wpos = 0;
        for (int my = 0; my < mh; ++my) {
            for (int mx = 0; mx < mw; ++mx) {
                const float* src = p2.data() + (size_t)(my * mw + mx) * proj_dim;
                for (int d = 0; d < proj_dim; ++d) out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
            }
            if (has_brk && my + 1 < mh) {
                for (int d = 0; d < proj_dim; ++d) out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
            }
        }
        double sum2 = 0.0; int nans = 0;
        for (float val : p2) {
            if (!std::isfinite(val)) nans++;
            else sum2 += (double)val * val;
        }
        std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d, cpu=%d thr)\n",
                     dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans,
                     cpu_threads_);
        return true;
    }
#endif

    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        for (int r = 0; r < rows; ++r) {
            float* row = x + (size_t)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        }
    }

    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        // Matches llama.cpp pixtral.cpp: build_rope_2d(ctx0, cur, pos_h, pos_w, rope_theta, interleave_freq=true)
        // Normal (non-NeoX) adjacent pairs (2*i, 2*i+1) in each half:
        //   first half  [0, hd/2):    pos_h (py), inv_freq_even = base^(-4*i / hd)
        //   second half [hd/2, hd):   pos_w (px), inv_freq_odd  = base^(-(4*i + 2) / hd)
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        for (int tok = 0; tok < N; ++tok) {
            const float* c = rcos + (size_t)tok * hd;
            const float* s = rsin + (size_t)tok * hd;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[2 * i];
                    const float x1 = v[2 * i + 1];
                    v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                    v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                }
            }
        }
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const int8_t T[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool loaded_ = false;
    int cuda_dev_ = 0;
    int cpu_threads_ = 1;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> patch_embd_, pre_ln_, mm_input_norm_, mm_patch_merger_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
    mutable std::unordered_map<std::string, std::vector<float>> f32_cache_;
};

} // namespace strata::nemochonk
