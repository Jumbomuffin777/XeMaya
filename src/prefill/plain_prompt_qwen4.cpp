// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/prefill/plain_prompt_qwen4.cpp - Qwen 4's prompt in chunks of batched products (PlainModel::prompt).
//
// The block of src/core/plain_qwen4.cpp and plain_model.cpp's record_block (after llama.cpp's qwen4exp graph at
// 74e7f4465, #33626; MIT License, Copyright (c) 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE), T tokens
// at a time: every projection a matrix product of the chunk's rows (int8 where the weight's type and shape are the int8
// products', else the weight dequantized to FP16; F32 weights by the F32 product), the GDN conv and recurrence the
// prompt path's (plain_prompt.cpp), the routed experts grouped by expert (prompt_routed).  The hyper-connection mixers,
// the PLE module and the indexer are the windows' kernels over the chunk's rows.  What keeps a history by position in
// a ring the windows size for max_t rows (the PLE conv's rows, the indexer's raw keys) goes through in slices of max_t
// rows, in the windows' order.  The QSA selection scores and chooses with the windows' kernels, kQ4SelRows rows a
// launch, and attends with q4_qsa_attend_rows (qsa_attend_step's arithmetic on the cells where they lie, many rows a
// launch), so a row's selection and attention are the windows'.
//
// The state is left as the windows leave it: the streams' last row for the MTP layer, the GDN states and conv
// histories, the K/V cells, the indexer's raw-key ring and pooled keys, the PLE ring and the sequence's tokens.
#include "strata/core/plain_model.hpp"

#include "strata/core/gpu.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/prompt_attn.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qwen4.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/prefill.hpp"
#include "plain_prompt.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <vector>

namespace strata::core {

namespace k = strata::kernels;

namespace {
constexpr int kF32 = 0, kBF16 = 30;
}  // namespace

bool PlainModel::prompt_chunks_qwen4(const int32_t* tokens, int64_t n, int64_t pos, int32_t* out, float* logits,
                                     std::string& err, int64_t c_begin, int64_t c_end, const float* hand_in) {
    PromptBufs& P = pb_;
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HD = s.key_length, NKV = nkv_, HV = s.ssm_dt_rank, HK = s.ssm_n_group;
    const int64_t E = s.n_expert, K = s.n_expert_used, ZV = s.ssm_d_inner, C = 2 * HK * s.ssm_d_state + ZV;
    const int64_t FS = ffn_width(), qw = (has_gate_ ? 2 : 1) * NH * HD;
    const int64_t HC = q4_hc_, D = HC * N, LR = q4_lr_;
    const int64_t IH = std::max<int64_t>(1, s.idx_n_head), ID = s.idx_key_length, r = s.idx_kpool;
    const int64_t PW = s.engram_n_heads * s.engram_head_dim;
    const int64_t MT = opt_.max_t;   // the rings' and the selection scratch's rows
    const float eps = (float) s.rms_eps;
    const k::QsaShapes qs = [&] {   // plain_model.cpp's attn_shapes, as the windows' steps and K/V
        k::QsaShapes q = k::qsa_real_shapes();
        q.n_head = NH; q.n_head_kv = NKV; q.head_dim = HD; q.n_rot = s.rope_dims;
        return q;
    }();
    const k::QsaShapes qsel = q4_shapes();   // with the indexer, for the selection's kernels
    const k::RopeScaling& rs = k::rope_scaling();
    strata::gpu::Stream cs = cs_;
    PromptGemm& pg = prompt_gemm();
    prefill::Gemm& gm = pg.gemm;
    // x [rows][n_in] through w into y [rows][n_out]: int8 for a chunk's rows where the weight takes it (and fewer rows
    // than the FP16 products win at), F32 weights by the F32 product, else from an FP16 copy of x; the sums in FP32
    int64_t chunk_T = 0;   // the chunk's rows (set below)
    auto prod = [&](const W& w, const float* x, int64_t rows, float* y) {
        if (w.type == kF32) {
            k::f32_gemm_rows(x, w.n_in, static_cast<const float*>(w.data), y, w.n_out, w.n_in, w.n_out, rows, cs);
            return;
        }
        // (the int8 product's bounds are the chunk's rows, {0, T}: not the MTP layer's hc rows a token)
        if (w.type != kBF16 && rows == chunk_T && rows < dense_native_rows_ && prompt_dense_int8(w, x, w.n_in, y, rows, 0))
            return;
        prefill::to_f16(x, P.x16, rows * w.n_in, cs);
        gm.native(P.x16, w.type, w.data, y, rows, w.n_out, w.n_in, 0, false);
    };
    static const bool cpu_env = [] {
        const char* v = std::getenv("STRATA_PLAIN_CPU_SHARE");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    const bool cpu_share = cpu_env && strata::prefill::cpu_share_setting() != 0.0 && split_.c > 0.0 && split_.p > 0.0 &&
                           P.cpu_cap > 0;
    static const bool prompt_attn_on = [] {   // STRATA_PLAIN_PROMPT_ATTN=0: the decode's attention kernel
        const char* v = std::getenv("STRATA_PLAIN_PROMPT_ATTN");
        return v == nullptr || std::strtol(v, nullptr, 10) != 0;
    }();
    // STRATA_PROMPT_PROFILE=1: 0 the mixers and combines, 1 the GDN layers, 2 the attention layers, 3 the router and
    // grouping, 4 the experts, 5 the shared expert and combine, 6 the PLE module, 7 the head and the MTP layer's input
    static const bool profile = std::getenv("STRATA_PROMPT_PROFILE") != nullptr;
    double stage_ms[8] = {};
    auto t_mark = std::chrono::steady_clock::now();
    auto mark = [&](int stage) {
        if (!profile) return;
        strata::gpu::stream_sync(cs);
        const auto now = std::chrono::steady_clock::now();
        stage_ms[stage] += std::chrono::duration<double, std::milli>(now - t_mark).count();
        t_mark = now;
    };
    if (!pg.identity) {
        prefill::mmq::iota(P.identity, P.T * std::max<int64_t>(K, 1), cs);
        pg.identity = true;
    }
    // the norm and RoPE take at most 65535 rows a launch: T rows of `heads` heads in token slices
    auto norm_rope = [&](const float* in, int64_t in_row, const float* gamma, float* outp, int64_t heads,
                         const int32_t* pos_, int64_t dim, int64_t T) {
        const int64_t per = 65535 / heads;
        for (int64_t t0 = 0; t0 < T; t0 += per)
            k::native_qsa_rms_norm_rope(in + t0 * heads * in_row, (int) in_row, gamma, outp + t0 * heads * dim,
                                        (int) (std::min(per, T - t0) * heads), (int) dim, (int) s.rope_dims, eps, rs,
                                        pos_ + t0 * heads, cs);
    };
    try {
        const int64_t L = n_moe_;
        std::vector<int32_t> routes(disp_.usage.empty() ? 0 : (size_t) (L * P.T * K));
        const int64_t c_last = std::min(n, c_end);
        float* hbase = hand_out_base_ != nullptr ? hand_out_base_ : hand_host_;
        if (!first())   // the streams handed on, into this stage's own pinned memory (and its streams out from there)
            std::memcpy(hbase, hand_in, (size_t) ((c_last - c_begin) * D) * 4);
        for (int64_t c0 = c_begin; c0 < c_last; c0 += P.T) {
            const int64_t T = std::min<int64_t>(P.T, c_last - c0), p0 = pos + c0;
            chunk_T = T;
            float* hand = hbase != nullptr ? hbase + (c0 - c_begin) * D : nullptr;
            // device positions in q4_pos: each row's own, the indexer heads' (T IH), each row's block's first cell
            int32_t* pos_own = P.q4_pos;
            int32_t* pos_iq = P.q4_pos + T;
            int32_t* pos_first = pos_iq + T * IH;
            // the rows' staging at positions a0 .. a0 + T - 1 (the trunk's, or the MTP layer's a cell ahead)
            auto stage_rows = [&](int64_t a0, const int32_t* toks, bool need_emb) {
                for (int64_t t = 0; t < T; ++t) {
                    const int32_t tok = toks[t];
                    if (tok < 0 || tok >= n_vocab_ || (need_emb && !embed(tok, a0 + t, P.emb + t * N))) {
                        err = "plain prompt: a token is out of the vocabulary";
                        return false;
                    }
                    k::qsa_step_fill(P.h_steps + t * k::kStepCount, a0 + t, qs);
                    for (int64_t hd = 0; hd < NH; ++hd) P.h_pos[t * NH + hd] = (int32_t) (a0 + t);
                    for (int64_t hd = 0; hd < NKV; ++hd) P.h_pos[T * NH + t * NKV + hd] = (int32_t) (a0 + t);
                    P.h_q4pos[t] = (int32_t) (a0 + t);
                    for (int64_t h = 0; h < IH; ++h) P.h_q4pos[T + t * IH + h] = (int32_t) (a0 + t);
                    P.h_q4pos[T + T * IH + t] = (int32_t) std::max<int64_t>(0, a0 + t - (r > 0 ? r - 1 : 0));
                }
                if ((need_emb && !strata::gpu::copy_async(P.x, P.emb, (size_t) (T * N) * 4, cs)) ||
                    !strata::gpu::copy_async(P.steps, P.h_steps, (size_t) (T * k::kStepCount) * 4, cs) ||
                    !strata::gpu::copy_async(P.pos_q, P.h_pos, (size_t) (T * NH) * 4, cs) ||
                    !strata::gpu::copy_async(P.pos_k, P.h_pos + T * NH, (size_t) (T * NKV) * 4, cs) ||
                    !strata::gpu::copy_async(P.q4_pos, P.h_q4pos, (size_t) (T * (IH + 2)) * 4, cs)) {
                    err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                    return false;
                }
                return true;
            };
            if (!stage_rows(p0, tokens + c0, first())) return false;
            // the tokens into the sequence's, and the PLE's table rows (the host's hash), for the chunk
            if (!q4_ple_rows(tokens + c0, T, p0, P.h_q4ple, err)) return false;
            if (q4_tab_ != nullptr &&
                !strata::gpu::copy_async(P.q4_ple_e, P.h_q4ple, (size_t) (T * PW) * 4, cs)) {
                err = std::string("plain prompt: the PLE rows: ") + strata::gpu::last_error();
                return false;
            }
            P.h_dense_bounds[0] = 0;
            P.h_dense_bounds[1] = (int32_t) T;
            if (!strata::gpu::copy_async(P.dense_bounds, P.h_dense_bounds, 2 * sizeof(int32_t), cs)) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            if (first()) {
                k::q4_hc_init(P.x, P.q4_xs, N, HC, T, cs);   // the streams start as copies of the embedding
            } else if (!strata::gpu::copy_async(P.q4_xs, hand, (size_t) (T * D) * 4, cs)) {
                err = std::string("plain prompt: staging: ") + strata::gpu::last_error();
                return false;
            }
            // a mixer: the streams normed, down_inject, SiLU, up, the gated mean into hn (and its FP16 copy)
            auto mix = [&](const Block::Hc& h, float* inject) {
                k::native_qsa_rms_norm_grouped(P.q4_xs, h.norm, P.q4_xn, (int) N, (int) HC, (int) (T * HC), eps, cs);
                prod(h.down_inject, P.q4_xn, T, P.q4_li);
                k::q4_hc_split(P.q4_li, LR, HC, 1.0f / (float) HC, P.q4_lo, inject, T, cs);
                prod(h.up, P.q4_lo, T, P.q4_g);
                k::q4_hc_mix(P.q4_xn, P.q4_g, P.hn, N, HC, T, cs);
            };
            // the last token's logits: the output mixer on the last row of the streams, the decode's head
            auto last_logits = [&] {
                if (c0 + T < n) return;
                q4_head_of(q4_out_, P.q4_xs + (T - 1) * D, 1, cs);   // into hn_ (the windows' buffers, one row)
                if (head_.type == kBF16) {
                    k::bf16_gemv_fp32_mmvf_multi(hn_, head_.n_in, static_cast<const uint16_t*>(head_.data), logits_,
                                                 head_.n_out, head_.n_in, head_.n_out, 1, cs);
                } else {
                    k::native_quantize_q8_1(hn_, xq_, head_.n_in, 1, cs);
                    k::native_mmvq(head_.type, head_.data, xq_, logits_, head_.n_in, head_.n_out, 1, cs);
                }
                k::SamplerParams sp = sampler_;
                sp.counter = (uint64_t) (p0 + T - 1);   // the last token's position, as forward counts
                k::sample_tokens(logits_, 1, (int) n_vocab_, nullptr, 0, sp, m_out_, cs);
            };
            const bool mtp_chunk = has_mtp_ && p0 + T < opt_.max_cells;
            for (int64_t l = lb_; l < le_ + (mtp_chunk ? 1 : 0); ++l) {
                const bool is_mtp = l == s.n_layer;
                if (is_mtp) {
                    // the trunk's logits; the MTP layer reads [enorm(e(token t + 1)) | hnorm(stream c of row t)] through
                    // eh_proj, hc rows a token, as its streams (q4_record_mtp); its K/V a cell ahead
                    last_logits();
                    mark(7);
                    if (c0 + T >= n &&   // the trunk's last row (before the output mixer), for spec_start
                        !strata::gpu::copy_async(mtp_h_, P.q4_xs + (T - 1) * D, (size_t) D * 4, cs)) {
                        err = std::string("plain prompt: the MTP layer's input: ") + strata::gpu::last_error();
                        return false;
                    }
                    k::native_qsa_rms_norm_grouped(P.q4_xs, mtp_hnorm_, P.q4_xn, (int) N, (int) HC, (int) (T * HC), eps,
                                                   cs);
                    if (!strata::gpu::stream_sync(cs)) {   // the host's staging is rewritten below
                        err = std::string("plain prompt: ") + strata::gpu::last_error();
                        return false;
                    }
                    std::vector<int32_t> next((size_t) T);
                    for (int64_t t = 0; t < T; ++t) next[(size_t) t] = c0 + t + 1 < n ? tokens[c0 + t + 1] : tokens[n - 1];
                    if (!stage_rows(p0 + 1, next.data(), true)) return false;
                    k::native_qsa_rms_norm_weighted(P.x, mtp_enorm_, P.hn, (int) N, (int) T, eps, cs);
                    k::q4_mtp_concat(P.hn, P.q4_xn, P.q4_mtpin, N, HC, T, cs);
                    prod(mtp_eh_, P.q4_mtpin, T * HC, P.q4_xs);
                    mark(7);
                }
                const Block& b = is_mtp ? mtp_ : blocks_[(size_t) l];
                const int64_t pa = is_mtp ? p0 + 1 : p0;   // the rows' first position
                if (b.ple) {   // the PLE module into the streams (q4_ple), its ring in slices of max_t rows
                    float* key = P.q4_g;    // (the mixer's buffers are free until the mixer below)
                    float* qn = P.q4_xn;
                    prod(b.ple_key, P.q4_ple_e, T, key);
                    prod(b.ple_value, P.q4_ple_e, T, P.q4_val);
                    k::native_qsa_rms_norm_grouped(key, b.ple_norm_key, key, (int) N, (int) HC, (int) (T * HC), eps, cs);
                    k::native_qsa_rms_norm_grouped(P.q4_xs, b.ple_norm_query, qn, (int) N, (int) HC, (int) (T * HC), eps,
                                                   cs);
                    k::q4_ple_gate(key, qn, P.q4_gate, N, HC, T, cs);
                    k::q4_ple_gated(P.q4_val, P.q4_gate, P.q4_gated, N, HC, T, cs);
                    k::native_qsa_rms_norm_grouped(P.q4_gated, b.ple_norm_conv, qn, (int) N, (int) HC, (int) (T * HC), eps,
                                                   cs);
                    for (int64_t t0 = 0; t0 < T; t0 += MT) {
                        const int64_t m = std::min(MT, T - t0);
                        k::q4_ple_ring_store(qn + t0 * D, q4_ring_, q4_ring_rows_, pos_own + t0, D, m, cs);
                        k::q4_ple_conv(q4_ring_, q4_ring_rows_, pos_own + t0, b.ple_conv, s.ple_conv_kernel,
                                       s.engram_ngram, P.q4_gated + t0 * D, P.q4_xs + t0 * D, D, m, cs);
                    }
                    mark(6);
                }
                mix(b.hc_attn, P.q4_inja);
                mark(0);
                if (b.recurrent) {
                    prod(b.qkvz, P.hn, T, P.q4_qz);
                    k::q4_split_rows(P.q4_qz, P.qkv, C, P.z, ZV, T, cs);
                    prod(b.ba, P.hn, T, P.q4_qz);
                    k::q4_swap_parts(P.q4_qz, HV, HV, P.ab, T, cs);   // beta | alpha -> alpha | beta
                    prefill::gdn_gates(P.ab, b.dt, b.a, P.gate, P.beta, T, cs, HK, HV);
                    prefill::gdn_conv(gdn_conv_[(size_t) b.gdn], P.qkv, b.conv, P.h, T, eps, cs, HK, HV);
                    prefill::gdn_recurrence(gdn_state_[(size_t) b.gdn], P.h, P.gate, P.beta, P.z, b.ssm_norm, eps, P.y,
                                            P.y16, T, cs, HK, HV, /*silu=*/false);   // Qwen 4's gate: a sigmoid
                    gm.native(P.y16, b.ssm_out.type, b.ssm_out.data, P.mix, T, b.ssm_out.n_out, b.ssm_out.n_in, 0, false);
                    mark(1);
                } else {
                    const int64_t a = b.attn;
                    prod(b.q, P.hn, T, P.qfull);
                    prod(b.k, P.hn, T, P.kraw);
                    prod(b.v, P.hn, T, P.vcur);
                    norm_rope(P.qfull, qw / NH, b.q_norm, P.qcur, NH, P.pos_q, HD, T);
                    norm_rope(P.kraw, HD, b.k_norm, P.kcur, NKV, P.pos_k, HD, T);
                    if (opt_.kv_int8)
                        k::kv_append_q8_steps(k_q_[(size_t) a], v_q_[(size_t) a], k_scale_[(size_t) a],
                                              v_scale_[(size_t) a], page_table_, P.steps, k::kStepCount, P.kcur, P.vcur,
                                              (int) (NKV * HD), (int) T, qs, cs);
                    else
                        k::kv_append_steps(k_pool_[(size_t) a], v_pool_[(size_t) a], page_table_, P.steps,
                                           k::kStepCount, P.kcur, P.vcur, (int) (NKV * HD), (int) T, qs, cs);
                    // the dense attention of rows [t_begin, t_begin + cnt) (every cell is the model's up to top_k + ratio
                    // - 1 cells): the prompt attention, else the decode's kernel over every cell up to each row's own
                    auto dense_rows = [&](int64_t t_begin, int64_t cnt) {
                        if (cnt <= 0) return;
                        const k::QsaAttnPools pools = kv_pools((size_t) a);
                        const int64_t cap = std::min<int64_t>(opt_.max_cells, pa + t_begin + cnt);
                        const int64_t per_q = (int64_t) k::qsa_decode_attn_scratch_floats(cap, qs);
                        const int64_t nq_max = std::max<int64_t>(
                            1, std::min<int64_t>((int64_t) opt_.max_t * attn_scratch_floats_ / per_q, 4096));
                        const bool batched = prompt_attn_on && !opt_.kv_int8 &&
                                             k::prompt_attn(P.qcur + t_begin * NH * HD, k_pool_[(size_t) a],
                                                            v_pool_[(size_t) a], page_table_, pa + t_begin, cnt, qs,
                                                            P.attn + t_begin * NH * HD, cs);
                        for (int64_t t = t_begin; !batched && t < t_begin + cnt; t += nq_max) {
                            const int nq = (int) std::min<int64_t>(nq_max, t_begin + cnt - t);
                            k::qsa_dense_attn_batch(P.qcur + t * NH * HD, pools, P.steps + t * k::kStepCount, cap, qs,
                                                    attn_scratch_, P.attn + t * NH * HD, nq, cs);
                        }
                    };
                    if (q4_sel_) {
                        // QSA (q4_attention): raw keys into their ring and each closed block pooled, normed, rotated
                        // and stored.  The first r - 1 tokens go through the ring (closing any block straddling the
                        // previous chunk); all remaining closed blocks lie wholly in P.q4_ik and pool in one launch
                        // directly into ipool, then the last min(T, r) raw keys update the ring for the next chunk.
                        prod(b.idx_k, P.hn, T, P.q4_ik);
                        float* iraw = q4_iraw_[(size_t) a];
                        float* ipool = q4_ipool_[(size_t) a];
                        uint16_t* ipool16 = q4_ipool_f16_[(size_t) a];
                        const int64_t t_head = std::min<int64_t>(T, std::max<int64_t>(0, r - 1));
                        for (int64_t t0 = 0; t0 < t_head; t0 += MT) {
                            const int64_t m = std::min(MT, t_head - t0);
                            k::q4_ple_ring_store(P.q4_ik + t0 * ID, iraw, q4_iring_rows_, pos_own + t0, ID, m, cs);
                            k::q4_idx_pool_mean(iraw, q4_iring_rows_, pos_own + t0, ID, r, m, q4_pmean_, cs);
                            k::native_qsa_rms_norm_rope(q4_pmean_, (int) ID, b.idx_k_norm, q4_prow_, (int) m, (int) ID,
                                                        (int) s.rope_dims, eps, rs, pos_first + t0, cs);
                            if (opt_.qsa_idx_f16)
                                k::q4_idx_pool_store_f16(q4_prow_, pos_own + t0, ID, r, m, ipool16, cs);
                            else
                                k::q4_idx_pool_store(q4_prow_, pos_own + t0, ID, r, m, ipool, cs);
                        }
                        if (T >= r) {
                            const int64_t rem = (pa + r - 1) % r;
                            const int64_t t_first = (r - 1) + (r - 1 - rem);
                            const int64_t n_blk = t_first < T ? (T - 1 - t_first) / r + 1 : 0;
                            if (n_blk > 0) {
                                const int64_t first_p0 = pa + t_first - (r - 1);
                                const int64_t blk0 = (pa + t_first) / r;
                                k::q4_idx_pool_chunk(P.q4_ik, t_first, n_blk, ID, r, first_p0, P.q4_iqr, P.q4_ids, cs);
                                if (opt_.qsa_idx_f16) {
                                    // P.q4_iq holds U * IH * ID floats (unused until norm_rope below; n_blk <= U / r)
                                    k::native_qsa_rms_norm_rope(P.q4_iqr, (int) ID, b.idx_k_norm, P.q4_iq,
                                                                (int) n_blk, (int) ID, (int) s.rope_dims, eps, rs,
                                                                P.q4_ids, cs);
                                    k::q4_f32_to_f16(P.q4_iq, ipool16 + blk0 * ID, n_blk * ID, cs);
                                } else {
                                    k::native_qsa_rms_norm_rope(P.q4_iqr, (int) ID, b.idx_k_norm, ipool + blk0 * ID,
                                                                (int) n_blk, (int) ID, (int) s.rope_dims, eps, rs,
                                                                P.q4_ids, cs);
                                }
                            }
                            const int64_t tail = std::min<int64_t>(T, r);
                            k::q4_ple_ring_store(P.q4_ik + (T - tail) * ID, iraw, q4_iring_rows_, pos_own + (T - tail),
                                                 ID, tail, cs);
                        }
                        // the queries normed and rotated; the blocks' scores (up to the slice's last block), each
                        // row's cells and the attention over them (q4_qsa_attend_rows: qsa_attend_step's arithmetic
                        // on the cells where they lie), kQ4SelRows rows a launch
                        prod(b.idx_q, P.hn, T, P.q4_iqr);
                        norm_rope(P.q4_iqr, ID, b.idx_q_norm, P.q4_iq, IH, pos_iq, ID, T);
                        // rows whose context is at most top_k + ratio - 1 cells keep every block: the model's attention
                        // there is the dense one, which they take (the selection over them did not give the windows'
                        // logits on short chat prompts: 4.2 apart at a 42-token prompt's first step on the B60)
                        const int64_t t_sel = std::clamp<int64_t>(s.idx_top_k + r - 1 - pa, 0, T);
                        dense_rows(0, t_sel);
                        const int64_t SR = std::min<int64_t>(P.T, PromptBufs::kQ4SelRows);
                        for (int64_t t0 = t_sel; t0 < T; t0 += SR) {
                            const int64_t m = std::min(SR, T - t0);
                            const int32_t* st0 = P.steps + t0 * k::kStepCount;
                            const int64_t active = std::min<int64_t>(q4_max_blocks_, (pa + t0 + m) / r + 1);
                            if (opt_.qsa_idx_f16)
                                k::qsa_block_scores_f16(ipool16, q4_dead_, P.q4_iq + t0 * IH * ID, st0, m,
                                                        q4_max_blocks_, qsel, P.q4_scores, cs, active);
                            else
                                k::qsa_block_scores(ipool, q4_dead_, P.q4_iq + t0 * IH * ID, st0, m, q4_max_blocks_,
                                                    qsel, P.q4_scores, cs, active);
                            k::qsa_block_topk(P.q4_scores, st0, m, q4_max_blocks_, q4_cap_, qsel, P.q4_ids, cs);
                            if (q4_attend_gather()) {
                                k::q4_qsa_attend_rows(P.qcur + t0 * NH * HD, k_pool_[(size_t) a], v_pool_[(size_t) a],
                                                      page_table_, P.q4_ids, q4_cap_, st0, k::kStepCount, m, qsel,
                                                      P.attn + t0 * NH * HD, cs);
                                continue;
                            }
                            // the decode's split-K kernel (q4_attention's), as many rows a launch as the scratch takes
                            const int64_t per_q = (int64_t) k::qsa_decode_attn_scratch_floats(q4_cap_, qsel);
                            const int64_t nq_max = std::max<int64_t>(
                                1, std::min<int64_t>((int64_t) opt_.max_t * attn_scratch_floats_ / per_q, 4096));
                            for (int64_t t = 0; t < m; t += nq_max) {
                                const int64_t nq = std::min<int64_t>(nq_max, m - t);
                                k::qsa_decode_attn_batch(P.qcur + (t0 + t) * NH * HD, kv_pools((size_t) a),
                                                         P.q4_ids + t * q4_cap_, st0 + t * k::kStepCount, q4_cap_, qsel,
                                                         attn_scratch_, P.attn + (t0 + t) * NH * HD, nq, cs);
                            }
                        }
                    } else {
                        dense_rows(0, T);
                    }
                    const float* ao = P.attn;
                    if (has_gate_) {
                        k::native_qsa_gate_apply(P.attn, P.qfull, P.attn32, (int) (T * NH), (int) HD, cs);
                        ao = P.attn32;
                    }
                    prod(b.o, ao, T, P.mix);
                    mark(2);
                }
                k::q4_hc_combine(P.q4_xs, P.mix, P.q4_inja, N, HC, T, cs);   // into every stream

                // the MoE: the FFN's mixer, route, the shared expert, the routed experts grouped by expert, combine
                mix(b.hc_ffn, P.q4_injf);
                mark(0);
                k::f32_gemm_rows(P.hn, N, b.router, P.rlog, E, N, E, T, cs);
                k::router_top10(P.rlog, (int) T, (int) E, (int) K, P.ids, P.w, cs);
                prod(b.sh_gate, P.hn, T, P.sh_gate);
                prod(b.sh_up, P.hn, T, P.sh_up);
                k::f32_gemm_rows(P.hn, N, b.sh_gate_inp, P.sh_g, 1, N, 1, T, cs);
                if (!P.int8) prefill::to_f16(P.hn, P.x16, T * N, cs);   // prompt_routed's FP16 rows (only when !int8)
                const int64_t ml = is_mtp ? n_moe_ - 1 : s.moe_index(l);
                PromptRouted rst;
                if (!prompt_routed(ml, T, cpu_share, routes.empty() ? nullptr : routes.data() + ml * P.T * K,
                                   [&](int stage) { mark(stage == 2 ? 4 : 3); }, rst, err))
                    return false;
                prefill::swiglu_pair(P.sh_gate, P.sh_up, P.x16, T, cs, FS);   // shared = down(silu(gate) * up)
                gm.native(P.x16, b.sh_down.type, b.sh_down.data, P.shared, T, b.sh_down.n_out, b.sh_down.n_in, 0, false);
                k::native_moe_combine_multi(P.parts, P.w, P.shared, P.moe_out, N, K, (int) T, cs, P.sh_g);
                k::q4_hc_combine(P.q4_xs, P.moe_out, P.q4_injf, N, HC, T, cs);
                mark(5);
            }
            if (!last()) {   // the streams to the next stage
                if (!strata::gpu::copy_async(hand, P.q4_xs, (size_t) (T * D) * 4, cs)) {
                    err = std::string("plain prompt: the rows to the next GPU: ") + strata::gpu::last_error();
                    return false;
                }
            } else if (!mtp_chunk) {
                last_logits();
            }
            if (!routes.empty()) {   // the counts start from the prompt's routing (seed_usage), as plain_prompt.cpp's
                for (int64_t ml : moe_local_)
                    for (int64_t i = 0; i < T * K; ++i)
                        ++prompt_routed_[(size_t) (ml * E + routes[(size_t) (ml * P.T * K + i)])];
            }
            if (!strata::gpu::stream_sync(cs)) {   // the host's staging is rewritten by the next chunk
                err = std::string("plain prompt: ") + strata::gpu::last_error();
                return false;
            }
        }
    } catch (const std::exception& e) {
        err = std::string("plain prompt: ") + e.what();
        return false;
    }
    if (!strata::gpu::stream_sync(cs)) {
        err = std::string("plain prompt: ") + strata::gpu::last_error();
        return false;
    }
    if (profile)
        std::fprintf(stderr, "strata plain: Qwen 4 prompt (blocks %lld..%lld, %lld tokens): mixers %.1f ms, GDN %.1f, "
                             "attention %.1f, router and grouping %.1f, experts %.1f, shared and combine %.1f, PLE %.1f, "
                             "head and MTP input %.1f\n", (long long) lb_, (long long) le_ - 1,
                     (long long) (std::min(n, c_end) - c_begin),
                     stage_ms[0], stage_ms[1], stage_ms[2], stage_ms[3], stage_ms[4], stage_ms[5], stage_ms[6],
                     stage_ms[7]);
    if (c_end < n) return true;
    windows_ += (n + opt_.max_t - 1) / opt_.max_t;
    mtp_h_set_ = has_mtp_ && pos + n < opt_.max_cells;   // the trunk's last row is in mtp_h_ for spec_start
    if (!last()) return true;
    *out = ((volatile int32_t*) h_out_)[0];
    if (logits != nullptr && !strata::gpu::copy(logits, logits_, (size_t) n_vocab_ * 4)) {
        err = "plain prompt: reading the logits failed";
        return false;
    }
    return true;
}

}  // namespace strata::core
