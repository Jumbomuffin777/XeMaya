// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/kernels/xe/qwen4.cpp - Qwen 4's element-wise steps (include/strata/kernels/qwen4.hpp).
#include "strata/kernels/qwen4.hpp"
#include "strata/core/runtime.hpp"
#define STRATA_DEVICE_ARCH_TAG_TU xe_qwen4
#include "strata/kernels/device_arch_tag.hpp"

#include <cmath>

namespace strata::kernels {

class Q4PleGateKernel;

namespace {
sycl::queue& queue_for(void* stream) { return core::Runtime::get().stream(stream); }
void sync_if_needed(void* stream, const sycl::event& event) {
    if (!stream) core::Runtime::get().wait(event, "synchronous qwen4 kernel");
}
inline float sigmoidf(float v) { return 1.0f / (1.0f + sycl::exp(-v)); }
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

void q4_hc_combine(float* x, const float* out, const float* inject, int64_t N, int64_t hc, int64_t T, void* stream) {
    const int64_t n = T * hc * N;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], tc = i / N, t = tc / hc, j = i % N;
        x[i] += 2.0f * sigmoidf(inject[tc]) * out[t * N + j];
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

void q4_mtp_concat(const float* e, const float* hn, float* out, int64_t N, int64_t hc, int64_t T, void* stream) {
    const int64_t n = T * hc * 2 * N;
    if (n <= 0) return;
    const auto ev = queue_for(stream).parallel_for(sycl::range<1>((size_t) n), [=](sycl::id<1> id) {
        const int64_t i = (int64_t) id[0], row = i / (2 * N), j = i % (2 * N), t = row / hc;
        out[i] = j < N ? e[t * N + j] : hn[row * N + (j - N)];
    });
    sync_if_needed(stream, ev);
}

}  // namespace strata::kernels
