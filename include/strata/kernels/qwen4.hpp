// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// include/strata/kernels/qwen4.hpp - Qwen 4's (qwen4exp at runtime shapes) element-wise steps for the plain model.
//
// They follow llama.cpp's qwen4exp graph (src/models/qwen4exp.cpp at 74e7f4465, #33626; MIT License, Copyright (c)
// 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE):
//
//   hyper-connections:  the residual is hc streams [T][hc][N].  Before a sub-layer: xn = rms_norm per stream * w;
//                       li = down_inject(xn) / hc; lo = silu(li[:LR]), inject = li[LR:]; g = up(lo);
//                       the sub-layer reads mixed = mean over the streams of xn * sigmoid(g).
//                       After it: x[c] += 2 sigmoid(inject[c]) * out.
//   PLE (Engram):       key = ple_key(e), value = ple_value(e) of the token's gathered table rows e; per stream
//                       s = (rms_norm(key) * wk) . (rms_norm(x) * wq) / sqrt(N), gate = sigmoid(sgn(s) sqrt(|s|));
//                       gated = value * gate; n = rms_norm(gated) * wc; x += gated + silu(conv(n)), the conv
//                       depthwise and causal over the positions p, p - dil, .. p - (K-1) dil.
//
// Every pointer is device memory (or memory the device reads); every launch goes on `stream`, in order.
#pragma once

#include <cstdint>

namespace strata::kernels {

struct QsaShapes;

/// x [T][hc][N] = e [T][N] in every stream (the residual's start).
void q4_hc_init(const float* e, float* x, int64_t N, int64_t hc, int64_t T, void* stream);

/// From li [T][LR + hc] (the down_inject product, or [T][LR] for the head's down without an inject):
/// lo [T][LR] = silu(scale * li[:, :LR]); inject [T][hc] = scale * li[:, LR:] (when `inject` is not null).
void q4_hc_split(const float* li, int64_t LR, int64_t hc, float scale, float* lo, float* inject, int64_t T,
                 void* stream);

/// Fused q4_hc_split + q8_1 quantization of lo (LR must be a multiple of 32).
void q4_hc_split_q8_1(const float* li, int64_t LR, int64_t hc, float scale, float* lo, float* inject, void* x_q8_1,
                      int64_t T, void* stream);

/// mixed [T][N] = (1 / hc) * sum over c of xn [t][c][n] * sigmoid(g [t][c][n]).
void q4_hc_mix(const float* xn, const float* g, float* mixed, int64_t N, int64_t hc, int64_t T, void* stream);

/// Fused q4_hc_mix + q8_1 quantization of mixed (N must be a multiple of 32).
void q4_hc_mix_q8_1(const float* xn, const float* g, float* mixed, void* x_q8_1, int64_t N, int64_t hc, int64_t T,
                    void* stream);

/// x [t][c][n] += 2 sigmoid(inject [t][c]) * out [t][n].
void q4_hc_combine(float* x, const float* out, const float* inject, int64_t N, int64_t hc, int64_t T, void* stream);

/// a [T][A] and b [T][B] from the rows of src [T][A + B] (a fused product's two parts).
void q4_split_rows(const float* src, float* a, int64_t A, float* b, int64_t B, int64_t T, void* stream);

/// dst [t] = [src [t][A .. A + B) | src [t][0 .. A)]: a fused product's two parts in the other order (Qwen 4's
/// ssm_beta_alpha is beta | alpha; the prompt path's GDN gates read alpha | beta).  src and dst do not overlap.
void q4_swap_parts(const float* src, int64_t A, int64_t B, float* dst, int64_t T, void* stream);

/// gate [T][hc]: s = (kn [t][c] . qn [t][c]) / sqrt(N) over a stream's N values, gate = sigmoid(sgn(s) sqrt(max(|s|,
/// 1e-6))).  kn and qn are the normed key and query streams, [T][hc][N].
void q4_ple_gate(const float* kn, const float* qn, float* gate, int64_t N, int64_t hc, int64_t T, void* stream);

/// gated [t][c][n] = value [t][n] * gate [t][c].
void q4_ple_gated(const float* value, const float* gate, float* gated, int64_t N, int64_t hc, int64_t T,
                  void* stream);

/// ring [(pos [t] mod R)][W] = rows [t][W]: the conv's history by position (a position's row stays until R later
/// positions are written, so a window that goes back needs no copy).
void q4_ple_ring_store(const float* rows, float* ring, int64_t R, const int32_t* pos, int64_t W, int64_t T,
                       void* stream);

/// x [t][j] += gated [t][j] + silu(sum over k < K of w [j][k] * ring row (pos [t] - (K-1-k) dil) [j]), a row before
/// position 0 reading zeros.  w is [W][K] (the GGUF's ple_conv1d, K contiguous).
void q4_ple_conv(const float* ring, int64_t R, const int32_t* pos, const float* w, int64_t K, int64_t dil,
                 const float* gated, float* x, int64_t W, int64_t T, void* stream);

/// QSA's pooled keys: out [t] = the mean of the ring rows of positions pos [t] - r + 1 .. pos [t] (those >= 0), the
/// raw indexer keys of the block cell pos [t] closes when pos [t] mod r == r - 1 (other rows are not used).
void q4_idx_pool_mean(const float* ring, int64_t R, const int32_t* pos, int64_t ID, int64_t r, int64_t T, float* out,
                      void* stream);

/// pooled [pos [t] / r] = rows [t] for each row whose position closes a block (pos [t] mod r == r - 1).
void q4_idx_pool_store(const float* rows, const int32_t* pos, int64_t ID, int64_t r, int64_t T, float* pooled,
                       void* stream);
/// --qsa-idx f16: same store converted to FP16 bits.
void q4_idx_pool_store_f16(const float* rows, const int32_t* pos, int64_t ID, int64_t r, int64_t T, uint16_t* pooled,
                           void* stream);
/// Convert `n` FP32 values to FP16 bits (used to store chunk-pooled QSA indexer keys in FP16).
void q4_f32_to_f16(const float* src, uint16_t* dst, int64_t n, void* stream);

/// Chunked QSA block pooling (prompt path): computes the mean of each closed r-cell block inside ik [T][ID]
/// starting at closing token index t_first (stride r, n_blk blocks) into out [n_blk][ID], and writes each block's
/// first-cell position first_p0 + b * r into pos_blk [n_blk].
void q4_idx_pool_chunk(const float* ik, int64_t t_first, int64_t n_blk, int64_t ID, int64_t r, int64_t first_p0,
                       float* out, int32_t* pos_blk, void* stream);

/// The MTP layer's eh_proj input: out [t][c] = [e [t] (N) | hn [t][c] (N)], a row of 2N for each token and stream.
void q4_mtp_concat(const float* e, const float* hn, float* out, int64_t N, int64_t hc, int64_t T, void* stream);

/// QSA's attention for `rows` query rows in one launch (the prompt path): row t attends to the cells ids [t][0 ..
/// steps [t][kStepWidth]) (cap a row) of the paged FP16 pools, its queries q [t][n_head][head_dim] into
/// attn [t][n_head][head_dim].  The arithmetic and its order are qsa_attend_step's over kv_gather_step's copy, so a
/// row gives the decode window's bits; the cap must fit the work-group's local memory (cap + 32 floats).
void q4_qsa_attend_rows(const float* q, const uint16_t* k_pool, const uint16_t* v_pool, const int32_t* page_table,
                        const int32_t* ids, int64_t cap, const int32_t* steps, int64_t step_stride, int64_t rows,
                        const QsaShapes& s, float* attn, void* stream);

}  // namespace strata::kernels

