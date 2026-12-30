// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/qwen4.cpp - Qwen 4's element-wise steps (include/strata/kernels/qwen4.hpp).
#include "strata/kernels/qwen4.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/qsa.hpp"
#include "q8_1_finite.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_qwen4
#include "strata/kernels/device_arch_tag.hpp"

#include <cfloat>
#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::kernels {

class Q4PleGateKernel;
class Q4AttendRowsKernel;

namespace {
sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
void sync_if_needed(void* stream, const sycl::event& event) {
    if (!stream) core::Runtime::get().wait(event, "synchronous qwen4 kernel");
}
inline float sigmoidf(float v) { return 1.0f / (1.0f + sycl::exp(-v)); }
struct Q81 { sycl::half2 ds; int8_t qs[32]; };
static_assert(sizeof(Q81) == 36, "a q8_1 block is 36 bytes");
inline float warp_sum(const sycl::sub_group& sg, float v) {
    for (int o = 16; o; o >>= 1) v += sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline float warp_max(const sycl::sub_group& sg, float v) {
    for (int o = 16; o; o >>= 1) v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, o));
    return v;
}
}  // namespace

void q4_hc_init(const float* e, float* x, int64_t N, int64_t hc, int64_t T, void* stream) {
    const int64_t n = T * hc * N;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / (hc * N), j = i % N;
        x[i] = e[t * N + j];
    });
    sync_if_needed(stream, ev);
}

void q4_hc_split(const float* li, int64_t LR, int64_t hc, float scale, float* lo, float* inject, int64_t T,
                 void* stream) {
    const int64_t W = LR + (inject != nullptr ? hc : 0), n = T * W;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / W, j = i % W;
        const float v = scale * li[t * W + j];
        if (j < LR) lo[t * LR + j] = v * sigmoidf(v);
        else inject[t * hc + (j - LR)] = v;
    });
    sync_if_needed(stream, ev);
}

void q4_hc_split_q8_1(const float* li, int64_t LR, int64_t hc, float scale, float* lo, float* inject, void* x_q8_1,
                      int64_t T, void* stream) {
    const int64_t n_blocks = T * (LR / 32);
    if (n_blocks <= 0) return;
    const int64_t W = LR + (inject != nullptr ? hc : 0);
    auto* blocks = static_cast<Q81*>(x_q8_1);
    constexpr int WG = 256;
    const size_t n_groups = (size_t) ((n_blocks + 7) / 8);
    const auto ev = queue_for(stream).parallel_for(
        sycl::nd_range<1>(n_groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t b = (int64_t) it.get_group(0) * 8 + (int64_t) sg.get_group_linear_id();
            if (b >= n_blocks) return;
            const int lane = (int) sg.get_local_linear_id();
            const int64_t bpr = LR / 32;
            const int64_t t = b / bpr, j = (b % bpr) * 32 + lane;
            const float raw = scale * li[t * W + j];
            const float v = raw * sigmoidf(raw);
            if (lo != nullptr) lo[t * LR + j] = v;
            const float amax = warp_max(sg, sycl::fabs(v));
            const float sum = warp_sum(sg, v);
            const float d = xe::q8_1_finite(amax / 127.0f);
            blocks[b].qs[lane] = xe::q8_1_quant(v, d, amax);
            if (lane == 0) blocks[b].ds = sycl::half2(sycl::half(d), sycl::half(xe::q8_1_finite(sum)));
            if (inject != nullptr && (b % bpr) == 0 && lane < hc)
                inject[t * hc + lane] = scale * li[t * W + LR + lane];
        });
    sync_if_needed(stream, ev);
}

void q4_hc_mix(const float* xn, const float* g, float* mixed, int64_t N, int64_t hc, int64_t T, void* stream) {
    const int64_t n = T * N;
    if (n <= 0) return;
    const float inv = 1.0f / (float) hc;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / N, j = i % N;
        float acc = 0.0f;
        for (int64_t c = 0; c < hc; ++c) {
            const int64_t at = (t * hc + c) * N + j;
            acc += xn[at] * sigmoidf(g[at]);
        }
        mixed[i] = acc * inv;
    });
    sync_if_needed(stream, ev);
}

void q4_hc_mix_q8_1(const float* xn, const float* g, float* mixed, void* x_q8_1, int64_t N, int64_t hc, int64_t T,
                    void* stream) {
    const int64_t n_blocks = T * (N / 32);
    if (n_blocks <= 0) return;
    const float inv = 1.0f / (float) hc;
    auto* blocks = static_cast<Q81*>(x_q8_1);
    constexpr int WG = 256;
    const size_t n_groups = (size_t) ((n_blocks + 7) / 8);
    const auto ev = queue_for(stream).parallel_for(
        sycl::nd_range<1>(n_groups * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t b = (int64_t) it.get_group(0) * 8 + (int64_t) sg.get_group_linear_id();
            if (b >= n_blocks) return;
            const int lane = (int) sg.get_local_linear_id();
            const int64_t i = b * 32 + lane, t = i / N, j = i % N;
            float acc = 0.0f;
            for (int64_t c = 0; c < hc; ++c) {
                const int64_t at = (t * hc + c) * N + j;
                acc += xn[at] * sigmoidf(g[at]);
            }
            const float v = acc * inv;
            mixed[i] = v;
            const float amax = warp_max(sg, sycl::fabs(v));
            const float sum = warp_sum(sg, v);
            const float d = xe::q8_1_finite(amax / 127.0f);
            blocks[b].qs[lane] = xe::q8_1_quant(v, d, amax);
            if (lane == 0) blocks[b].ds = sycl::half2(sycl::half(d), sycl::half(xe::q8_1_finite(sum)));
        });
    sync_if_needed(stream, ev);
}

void q4_hc_combine(float* x, const float* out, const float* inject, int64_t N, int64_t hc, int64_t T, void* stream) {
    const int64_t n = T * hc * N;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], tc = i / N, t = tc / hc, j = i % N;
        x[i] += 2.0f * sigmoidf(inject[tc]) * out[t * N + j];
    });
    sync_if_needed(stream, ev);
}

void q4_swap_parts(const float* src, int64_t A, int64_t B, float* dst, int64_t T, void* stream) {
    const int64_t W = A + B, n = T * W;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / W, j = i % W;
        dst[t * W + (j < A ? B + j : j - A)] = src[i];
    });
    sync_if_needed(stream, ev);
}

void q4_split_rows(const float* src, float* a, int64_t A, float* b, int64_t B, int64_t T, void* stream) {
    const int64_t W = A + B, n = T * W;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / W, j = i % W;
        if (j < A) a[t * A + j] = src[i];
        else b[t * B + (j - A)] = src[i];
    });
    sync_if_needed(stream, ev);
}

void q4_ple_gate(const float* kn, const float* qn, float* gate, int64_t N, int64_t hc, int64_t T, void* stream) {
    const int64_t rows = T * hc;
    if (rows <= 0) return;
    constexpr int WG = 256;
    const float inv_sqrt = 1.0f / std::sqrt((float) N);
    const auto ev = queue_for(stream).parallel_for<Q4PleGateKernel>(
        sycl::nd_range<1>((size_t) rows * WG, WG), [=](sycl::nd_item<1> it) {
            const int64_t r = (int64_t) it.get_group(0);
            const int tid = (int) it.get_local_id(0);
            const float* k = kn + r * N;
            const float* q = qn + r * N;
            float part = 0.0f;
            for (int64_t j = tid; j < N; j += WG) part += k[j] * q[j];
            const float dot = sycl::reduce_over_group(it.get_group(), part, sycl::plus<float>());
            if (tid == 0) {
                const float s = dot * inv_sqrt;
                const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(s), 1e-6f));
                const float sg = s > 0.0f ? 1.0f : s < 0.0f ? -1.0f : 0.0f;
                gate[r] = sigmoidf(sg * mag);
            }
        });
    sync_if_needed(stream, ev);
}

void q4_ple_gated(const float* value, const float* gate, float* gated, int64_t N, int64_t hc, int64_t T,
                  void* stream) {
    const int64_t n = T * hc * N;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], tc = i / N, t = tc / hc, j = i % N;
        gated[i] = value[t * N + j] * gate[tc];
    });
    sync_if_needed(stream, ev);
}

void q4_ple_ring_store(const float* rows, float* ring, int64_t R, const int32_t* pos, int64_t W, int64_t T,
                       void* stream) {
    const int64_t n = T * W;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / W, j = i % W;
        const int64_t slot = (int64_t) pos[t] % R;
        ring[slot * W + j] = rows[i];
    });
    sync_if_needed(stream, ev);
}

void q4_ple_conv(const float* ring, int64_t R, const int32_t* pos, const float* w, int64_t K, int64_t dil,
                 const float* gated, float* x, int64_t W, int64_t T, void* stream) {
    const int64_t n = T * W;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / W, j = i % W;
        const int64_t p = (int64_t) pos[t];
        float acc = 0.0f;
        for (int64_t k = 0; k < K; ++k) {
            const int64_t q = p - (K - 1 - k) * dil;
            if (q < 0) continue;
            acc += w[j * K + k] * ring[(q % R) * W + j];
        }
        x[i] += gated[i] + acc * sigmoidf(acc);
    });
    sync_if_needed(stream, ev);
}

void q4_idx_pool_mean(const float* ring, int64_t R, const int32_t* pos, int64_t ID, int64_t r, int64_t T, float* out,
                      void* stream) {
    const int64_t n = T * ID;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / ID, j = i % ID;
        const int64_t p = (int64_t) pos[t];
        float acc = 0.0f;
        int64_t cnt = 0;
        for (int64_t m = 0; m < r; ++m) {
            const int64_t q = p - m;
            if (q < 0) break;
            acc += ring[(q % R) * ID + j];
            ++cnt;
        }
        out[i] = cnt > 0 ? acc / (float) cnt : 0.0f;
    });
    sync_if_needed(stream, ev);
}

void q4_idx_pool_store(const float* rows, const int32_t* pos, int64_t ID, int64_t r, int64_t T, float* pooled,
                       void* stream) {
    const int64_t n = T * ID;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / ID, j = i % ID;
        const int64_t p = (int64_t) pos[t];
        if (p % r == r - 1) pooled[(p / r) * ID + j] = rows[i];
    });
    sync_if_needed(stream, ev);
}

void q4_idx_pool_store_f16(const float* rows, const int32_t* pos, int64_t ID, int64_t r, int64_t T, uint16_t* pooled,
                           void* stream) {
    const int64_t n = T * ID;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], t = i / ID, j = i % ID;
        const int64_t p = (int64_t) pos[t];
        if (p % r == r - 1) pooled[(p / r) * ID + j] = sycl::bit_cast<uint16_t>(sycl::half(rows[i]));
    });
    sync_if_needed(stream, ev);
}

void q4_f32_to_f16(const float* src, uint16_t* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0];
        dst[i] = sycl::bit_cast<uint16_t>(sycl::half(src[i]));
    });
    sync_if_needed(stream, ev);
}

void q4_idx_pool_chunk(const float* ik, int64_t t_first, int64_t n_blk, int64_t ID, int64_t r, int64_t first_p0,
                       float* out, int32_t* pos_blk, void* stream) {
    const int64_t n = n_blk * ID;
    if (n <= 0) return;
    const float inv_r = 1.0f / (float) r;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], b = i / ID, j = i % ID;
        const int64_t t = t_first + b * r;
        float acc = 0.0f;
        for (int64_t m = 0; m < r; ++m) acc += ik[(t - m) * ID + j];
        out[i] = acc * inv_r;
        if (j == 0) pos_blk[b] = (int32_t) (first_p0 + b * r);
    });
    sync_if_needed(stream, ev);
}

void q4_mtp_concat(const float* e, const float* hn, float* out, int64_t N, int64_t hc, int64_t T, void* stream) {
    const int64_t n = T * hc * 2 * N;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], row = i / (2 * N), j = i % (2 * N), t = row / hc;
        out[i] = j < N ? e[t * N + j] : hn[row * N + (j - N)];
    });
    sync_if_needed(stream, ev);
}

void q4_qsa_attend_rows(const float* q, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                        const int32_t* ids, int64_t cap, const int32_t* steps, int64_t step_stride, int64_t rows,
                        const QsaShapes& s, float* attn, void* stream) {
    if (rows <= 0) return;
    constexpr int WARP = 32;
    auto& queue = queue_for(stream);
    const size_t smem = (size_t) (cap + 32) * sizeof(float);
    const size_t limit = queue.get_device().get_info<sycl::info::device::local_mem_size>();
    if (smem > limit || s.head_dim % WARP != 0 || s.n_head_kv < 1 || s.n_head % s.n_head_kv != 0 || s.page_size < 1)
        throw std::invalid_argument("q4_qsa_attend_rows: a selection of " + std::to_string(cap) +
                                    " cells or this attention shape is not taken");
    const int n_head = (int) s.n_head, n_head_kv = (int) s.n_head_kv, head_dim = (int) s.head_dim;
    const int page_size = (int) s.page_size;
    const auto ev = queue.submit([&](sycl::handler& hd) {
        sycl::local_accessor<float, 1> s_w(sycl::range<1>((size_t) cap + 32), hd);
        hd.parallel_for<Q4AttendRowsKernel>(
            sycl::nd_range<1>((size_t) rows * n_head * head_dim, head_dim),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP)]] {
            // qsa_attend_step's arithmetic, in its order (the decode's bits), for row `t` of the batch, with K and V
            // read from the pool through the page table instead of a gathered copy
            const auto g = it.get_group();
            const sycl::sub_group sg = it.get_sub_group();
            const int64_t t = (int64_t) it.get_group(0) / n_head;
            const int h = (int) (it.get_group(0) % n_head);
            const int d = (int) it.get_local_id(0);
            const int bdim = head_dim;
            const int32_t* row_ids = ids + t * cap;
            const long long n_ids = (long long) steps[t * step_stride + kStepWidth];
            const float* qr = q + (size_t) (t * n_head + h) * head_dim;
            float* out = attn + (size_t) (t * n_head + h) * head_dim;
            if (n_ids == 0) {
                out[d] = 0.0f;
                return;
            }
            const int kv = h / (n_head / n_head_kv);
            const float scale = 1.0f / sycl::sqrt((float) head_dim);
            const int lane = (int) sg.get_local_linear_id(), wid = (int) sg.get_group_linear_id();
            const int nwarp = (bdim + WARP - 1) / WARP;
            auto red = [&](int i) -> float& { return s_w[i]; };
            auto w = [&](long long j) -> float& { return s_w[32 + j]; };
            auto at = [&](long long j) {   // the cell's row of head kv in the pool, in halves
                const int cell = row_ids[j];
                const long long page = (long long) page_table[cell / page_size];
                return ((page * n_head_kv + kv) * page_size + (cell % page_size)) * (long long) head_dim;
            };
            for (long long j = d; j < n_ids; j += bdim) {
                const uint16_t* krow = k_pool + at(j);
                float acc = 0.0f;
                for (int i = 0; i < head_dim; ++i) acc += f32_from_f16(krow[i]) * qr[i];
                w(j) = acc * scale;
            }
            sycl::group_barrier(g);
            float mx = -FLT_MAX;
            for (long long j = d; j < n_ids; j += bdim) mx = sycl::fmax(mx, w(j));
            for (int o = 16; o > 0; o >>= 1) mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, o));
            if (lane == 0) red(wid) = mx;
            sycl::group_barrier(g);
            if (wid == 0) {
                mx = (lane < nwarp) ? red(lane) : -FLT_MAX;
                for (int o = 16; o > 0; o >>= 1) mx = sycl::fmax(mx, sycl::permute_group_by_xor(sg, mx, o));
                if (lane == 0) red(0) = mx;
            }
            sycl::group_barrier(g);
            mx = red(0);
            sycl::group_barrier(g);
            float sum = 0.0f;
            for (long long j = d; j < n_ids; j += bdim) {
                const float ex = sycl::exp(w(j) - mx);
                w(j) = ex;
                sum += ex;
            }
            for (int o = 16; o > 0; o >>= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
            if (lane == 0) red(wid) = sum;
            sycl::group_barrier(g);
            if (wid == 0) {
                sum = (lane < nwarp) ? red(lane) : 0.0f;
                for (int o = 16; o > 0; o >>= 1) sum += sycl::permute_group_by_xor(sg, sum, o);
                if (lane == 0) red(0) = 1.0f / sum;
            }
            sycl::group_barrier(g);
            const float inv = red(0);
            sycl::group_barrier(g);
            float acc = 0.0f;
            for (long long j = 0; j < n_ids; ++j) acc += (w(j) * inv) * f32_from_f16(v_pool[at(j) + d]);
            out[d] = acc;
        });
    });
    sync_if_needed(stream, ev);
}

}  // namespace strata::kernels
