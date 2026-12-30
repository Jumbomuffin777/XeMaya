// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-FileCopyrightText: 2023-2026 The ggml authors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// src/core/plain_qwen4.cpp - Qwen 4 (qwen4exp at runtime shapes: Qwen4-35B-A3B) in PlainModel (plain_model.hpp).
//
// The block follows llama.cpp's qwen4exp graph (src/models/qwen4exp.cpp at 74e7f4465, #33626; MIT License,
// Copyright (c) 2023-2026 The ggml authors, see third_party/main/ggml/LICENSE): qwen35moe's GDN, gated attention and
// MoE with a gated shared expert (record_block), inside hyper-connections:
//
//   streams:     the residual is hc copies of the embedding, [T][hc][n_embd].  Before the mixer and before the FFN,
//                the sub-layer's row is the streams normed (one RMS norm a stream), through down_inject, SiLU and up
//                as a sigmoid gate, and averaged; after it, each stream adds the output times 2 sigmoid(inject[c])
//                (kernels/qwen4.hpp).  The head's mixer (output_hc_*) replaces the final norm.
//   GDN:         attn_qkv_gate is qkv | z in one product, ssm_beta_alpha beta | alpha; the output gate is a sigmoid.
//   PLE:         on the ple.layers, before the mixer: 16 hashed rows of per_layer_token_embd from the token and the
//                two before it (an end of text cuts the window), gated into the streams with a causal conv over the
//                positions p, p-3, p-6, p-9 (its history by position in q4_ring_).
//   attention:   QSA: the indexer keeps the top_k / compress_ratio best pooled blocks of compress_ratio cells and the
//                open tail.  Up to top_k + ratio - 1 cells every block is kept, so a context that short runs the dense
//                attention; a longer one runs the selection (q4_attention: the indexer's raw keys in a ring by position,
//                a closed block's key pooled, normed and rotated to its first cell; the queries normed and rotated; the
//                kernels/qsa_select.hpp scores and top-k; the attention over each row's cells).  One difference from
//                llama.cpp: when the open tail has fewer than ratio - 1 cells the selection's width (top_k + ratio - 1)
//                takes the rest from the next best block's cells, where llama.cpp keeps whole blocks only.
#include "strata/core/plain_model.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/runtime.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/qwen4.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace strata::core {
namespace {

namespace k = strata::kernels;

constexpr int kF32 = 0, kBF16 = 30;

bool mapped(size_t bytes, void** h, void** d) {
    if (!strata::gpu::alloc_host(h, bytes)) return false;
    std::memset(*h, 0, bytes);
    return strata::gpu::device_pointer(d, *h);
}

}  // namespace

k::QsaShapes PlainModel::q4_shapes() const {   // plain_model.cpp's attn_shapes, with the file's indexer
    const ModelSpec& s = spec_;
    k::QsaShapes q = k::qsa_real_shapes();
    q.n_head = s.n_head;
    q.n_head_kv = nkv_;
    q.head_dim = s.key_length;
    q.n_rot = s.rope_dims;
    if (s.idx_top_k > 0 && s.idx_kpool > 0) {
        q.idx_n_head = s.idx_n_head;
        q.idx_dim = s.idx_key_length;
        q.idx_block = s.idx_kpool;
        q.idx_top_k = s.idx_top_k;
    }
    return q;
}

bool PlainModel::q4_check(std::string& err) {
    const ModelSpec& s = spec_;
    q4_hc_ = s.hc;
    q4_lr_ = s.hc_low_rank;
    if (q4_hc_ < 1 || q4_lr_ < 1 || s.n_embd % 32 != 0) {
        err = "plain model: Qwen 4 needs hyper_connection.count and .low_rank";
        return false;
    }
    if (opt_.encoder || opt_.stream_blocks) {
        err = "plain model: Qwen 4 does not run as an encoder or with streamed blocks yet";
        return false;
    }
    // the prompt in chunks of batched products: plain_prompt_qwen4.cpp (one GPU; a layer split's prompts go through
    // the windows, load())
    if (!s.engram_layers.empty() && (s.engram_ngram < 2 || s.engram_ngram > 16 || s.engram_n_heads > 64 ||
                                     s.ple_conv_kernel < 1 || s.ple_eos < 0 ||
                                     s.engram_n_heads * s.engram_head_dim <= 0)) {
        err = "plain model: Qwen 4's PLE metadata";
        return false;
    }
    // QSA keeps every pooled block while there are at most top_k / ratio of them, so the dense attention is the
    // model's own up to top_k + ratio - 1 cells; a longer context runs the selection.  XEMAYA_QWEN4_DENSE=1 attends
    // every cell at any length (a comparison, not the model's attention past that length)
    int64_t ratio = 0;
    for (int64_t r : s.compress_ratios) ratio = std::max(ratio, r);
    const char* e = std::getenv("XEMAYA_QWEN4_DENSE");
    const bool dense_asked = e != nullptr && e[0] == '1';
    if (ratio > 0 && s.idx_top_k > 0 && opt_.max_cells > s.idx_top_k + ratio - 1) {
        if (dense_asked) {
            std::fprintf(stderr, "strata plain: Qwen 4: XEMAYA_QWEN4_DENSE=1: every cell attended past %lld cells, "
                                 "where the model selects\n", (long long) (s.idx_top_k + ratio - 1));
        } else if (ratio != s.idx_kpool || s.idx_n_head < 1 || s.idx_key_length < 1 ||
                   (s.idx_key_length != 128 && s.idx_key_length != 256) || s.idx_top_k % ratio != 0) {
            err = "plain model: Qwen 4's indexer has a shape the selection kernels are not built for";
            return false;
        } else {
            q4_sel_ = true;
            q4_pos_extra_ = s.idx_n_head + 1;   // stage: the indexer heads' positions, each row's block's first cell
        }
    }
    // XeMaya 0.2.1: the selection's split-K kernel (qsa_decode_attn_batch) and the dense rows' (qsa_dense_attn_batch)
    // read an int8 cache as well, which is what 1,048,576 cells need on a 32 GB card (FP16: about 24 GiB of K/V for
    // the 10 attention blocks and the MTP layer; int8 about half).  Only the gather comparison reads FP16 alone.
    if (opt_.kv_int8 && q4_sel_ && q4_attend_gather()) {
        std::fprintf(stderr, "strata plain: Qwen 4: XEMAYA_QWEN4_ATTEND=gather reads an FP16 cache: --kv int8 is off\n");
        opt_.kv_int8 = false;
    }
    return true;
}

bool PlainModel::load_q4_block(const GgufModel& m, int64_t l, Block& b, std::string& err) {
    const ModelSpec& s = spec_;
    const uint64_t N = (uint64_t) s.n_embd, E = (uint64_t) s.n_expert, HC = (uint64_t) q4_hc_, D = HC * N;
    const int64_t LR = q4_lr_;
    const std::string p = "blk." + std::to_string(l) + ".";
    const std::string at = "plain model: block " + std::to_string(l) + ": ";
    auto mixer = [&](const char* which, Block::Hc& h) {
        const std::string q = p + "hc_" + which;
        if (m.find(q + "_down_inject.weight") == nullptr) {
            err = at + q + "_down_inject.weight is missing (a file with hc_down and hc_inject apart is not read yet)";
            return false;
        }
        if (!upload_f32(m, q + "_norm.weight", D, h.norm, err) ||
            !upload(m, q + "_down_inject.weight", h.down_inject, err) || !upload(m, q + "_up.weight", h.up, err))
            return false;
        if ((uint64_t) h.down_inject.n_in != D || h.down_inject.n_out != LR + (int64_t) HC || h.up.n_in != LR ||
            (uint64_t) h.up.n_out != D) {
            err = at + "the hyper-connection " + which + " mixer has other shapes";
            return false;
        }
        return true;
    };
    if (!mixer("attn", b.hc_attn) || !mixer("ffn", b.hc_ffn)) return false;
    if (b.recurrent) {
        const int64_t HV = s.ssm_dt_rank, ZV = s.ssm_d_inner;
        const uint64_t C = (uint64_t) (2 * s.ssm_n_group * s.ssm_d_state + ZV);
        if (m.find(p + "attn_qkv_gate.weight") == nullptr || m.find(p + "ssm_beta_alpha.weight") == nullptr) {
            err = at + "attn_qkv_gate / ssm_beta_alpha missing (a file with them apart is not read yet)";
            return false;
        }
        if (!upload(m, p + "attn_qkv_gate.weight", b.qkvz, err) ||
            !upload(m, p + "ssm_beta_alpha.weight", b.ba, err, true) ||
            !upload(m, p + "ssm_out.weight", b.ssm_out, err) ||
            !upload_f32(m, p + "ssm_conv1d.weight", C * (uint64_t) s.ssm_d_conv, b.conv, err) ||
            !upload_f32(m, p + "ssm_dt.bias", (uint64_t) HV, b.dt, err) ||
            !upload_f32(m, p + "ssm_a", (uint64_t) HV, b.a, err) ||
            !upload_f32(m, p + "ssm_norm.weight", (uint64_t) s.ssm_d_state, b.ssm_norm, err))
            return false;
        if ((uint64_t) b.qkvz.n_out != C + (uint64_t) ZV || b.qkvz.n_in != s.n_embd || b.ba.n_out != 2 * HV ||
            b.ba.n_in != s.n_embd || b.ssm_out.n_in != ZV || b.ssm_out.n_out != s.n_embd) {
            err = at + "the GDN's fused products have other shapes";
            return false;
        }
    } else {
        const int64_t nkv = s.n_head_kv[(size_t) l], hd = s.key_length;
        if (!upload(m, p + "attn_q.weight", b.q, err) || !upload(m, p + "attn_k.weight", b.k, err) ||
            !upload(m, p + "attn_v.weight", b.v, err) || !upload(m, p + "attn_output.weight", b.o, err) ||
            !upload_f32(m, p + "attn_q_norm.weight", (uint64_t) hd, b.q_norm, err) ||
            !upload_f32(m, p + "attn_k_norm.weight", (uint64_t) hd, b.k_norm, err))
            return false;
        if (b.q.n_out != 2 * s.n_head * hd || b.k.n_out != nkv * hd || b.v.n_out != nkv * hd ||
            b.o.n_in != s.n_head * hd || nkv <= 0 || s.n_head % nkv != 0 || (nkv_ != 0 && nkv != nkv_)) {
            err = at + "the attention projections have other shapes";
            return false;
        }
        nkv_ = nkv;
        if (q4_sel_) {   // the QSA indexer
            const int64_t ID = s.idx_key_length;
            if (!upload(m, p + "indexer.q_proj.weight", b.idx_q, err) ||
                !upload(m, p + "indexer.k_proj.weight", b.idx_k, err) ||
                !upload_f32(m, p + "indexer.q_norm.weight", (uint64_t) ID, b.idx_q_norm, err) ||
                !upload_f32(m, p + "indexer.k_norm.weight", (uint64_t) ID, b.idx_k_norm, err))
                return false;
            if (b.idx_q.n_in != s.n_embd || b.idx_q.n_out != s.idx_n_head * ID || b.idx_k.n_in != s.n_embd ||
                b.idx_k.n_out != ID) {
                err = at + "the indexer has other shapes";
                return false;
            }
        }
    }
    b.ple = s.engram_index(l) >= 0;
    if (b.ple) {
        const uint64_t PW = (uint64_t) (s.engram_n_heads * s.engram_head_dim), K = (uint64_t) s.ple_conv_kernel;
        if (!upload(m, p + "ple_key.weight", b.ple_key, err) || !upload(m, p + "ple_value.weight", b.ple_value, err) ||
            !upload_f32(m, p + "ple_norm_key.weight", D, b.ple_norm_key, err) ||
            !upload_f32(m, p + "ple_norm_query.weight", D, b.ple_norm_query, err) ||
            !upload_f32(m, p + "ple_norm_conv.weight", D, b.ple_norm_conv, err) ||
            !upload_f32(m, p + "ple_conv1d.weight", K * D, b.ple_conv, err))
            return false;
        if ((uint64_t) b.ple_key.n_in != PW || (uint64_t) b.ple_key.n_out != D || (uint64_t) b.ple_value.n_in != PW ||
            (uint64_t) b.ple_value.n_out != N) {
            err = at + "the PLE module has other shapes";
            return false;
        }
    }
    if (!upload_f32(m, p + "ffn_gate_inp.weight", N * E, b.router, err) ||
        !upload_f32(m, p + "ffn_gate_inp_shexp.weight", N, b.sh_gate_inp, err) ||
        !upload(m, p + "ffn_gate_shexp.weight", b.sh_gate, err) || !upload(m, p + "ffn_up_shexp.weight", b.sh_up, err) ||
        !upload(m, p + "ffn_down_shexp.weight", b.sh_down, err))
        return false;
    if (b.sh_gate.type != b.sh_up.type || b.sh_gate.n_out != s.n_ff_shexp || b.sh_down.n_in != s.n_ff_shexp) {
        err = at + "the shared expert has other shapes";
        return false;
    }
    return true;
}

bool PlainModel::load_q4(std::string& err) {
    const ModelSpec& s = spec_;
    const GgufModel& m = *model_;
    const uint64_t N = (uint64_t) s.n_embd, HC = (uint64_t) q4_hc_, D = HC * N, LR = (uint64_t) q4_lr_;
    const uint64_t T = (uint64_t) opt_.max_t;
    if (last()) {   // the head's mixer: down (no inject), SiLU, up, the gated mean
        if (!upload_f32(m, "output_hc_norm.weight", D, q4_out_.norm, err) ||
            !upload(m, "output_hc_down.weight", q4_out_.down_inject, err) ||
            !upload(m, "output_hc_up.weight", q4_out_.up, err))
            return false;
        if ((uint64_t) q4_out_.down_inject.n_in != D || (uint64_t) q4_out_.down_inject.n_out != LR ||
            (uint64_t) q4_out_.up.n_in != LR || (uint64_t) q4_out_.up.n_out != D) {
            err = "plain model: the output mixer (output_hc_*) has other shapes";
            return false;
        }
    }
    auto dev = [&](float** p, uint64_t floats) {
        void* d = nullptr;
        if (!strata::gpu::alloc_device(&d, (size_t) std::max<uint64_t>(floats * 4, 256))) return false;
        allocs_.push_back(d);
        *p = static_cast<float*>(d);
        return true;
    };
    const uint64_t C = (uint64_t) (2 * s.ssm_n_group * s.ssm_d_state + s.ssm_d_inner);
    const uint64_t QZ = std::max<uint64_t>(C + (uint64_t) s.ssm_d_inner, 2 * (uint64_t) s.ssm_dt_rank);
    if (!dev(&xw_, T * D) || !dev(&q4_xn_, T * D) || !dev(&q4_li_, T * (LR + HC)) || !dev(&q4_lo_, T * LR) ||
        !dev(&q4_g_, T * D) || !dev(&q4_inj_a_, T * HC) || !dev(&q4_inj_f_, T * HC) || !dev(&q4_qz_, T * QZ)) {
        err = "plain model: no VRAM for Qwen 4's streams";
        return false;
    }
    if (!mapped((size_t) opt_.max_cells * 4, (void**) &h_q4tok_, (void**) &m_q4tok_)) {
        err = "plain model: mapped staging allocation failed (the tokens)";
        return false;
    }
    // XEMAYA_Q4_TRACE=FILE: each window's rows at six points of every block into FILE (a development aid: raw F32,
    // [layer][point][max_t][hc n_embd]; points: the mixer's row, its output, the streams after it, the FFN's row, its
    // output, the streams after it)
    if (const char* tr = std::getenv("XEMAYA_Q4_TRACE"); tr != nullptr && tr[0] != 0) {
        q4_trace_path_ = tr;
        if (!mapped((size_t) (s.n_layer * 6) * (size_t) T * (size_t) D * 4, (void**) &h_q4tr_, (void**) &m_q4tr_)) {
            err = "plain model: the trace's buffer";
            return false;
        }
    }
    if (q4_sel_) {   // per attention block of this stage: the raw keys' ring and the pooled keys; the window's rows
        const k::QsaShapes qs = q4_shapes();
        const uint64_t ID = (uint64_t) s.idx_key_length, IH = (uint64_t) s.idx_n_head;
        q4_iring_rows_ = opt_.max_t + s.idx_kpool;
        q4_max_blocks_ = opt_.max_cells / s.idx_kpool + 2;
        q4_cap_ = k::qsa_selection_width(opt_.max_cells, qs);
        int64_t n_attn = 0;
        for (const Block& b : blocks_)
            if (!b.recurrent) n_attn = std::max(n_attn, b.attn + 1);
        if (has_mtp_) n_attn = std::max(n_attn, mtp_.attn + 1);
        q4_iraw_.assign((size_t) n_attn, nullptr);
        q4_ipool_.assign((size_t) n_attn, nullptr);
        q4_ipool_f16_.assign((size_t) n_attn, nullptr);
        for (int64_t l = lb_; l < le_ + (has_mtp_ ? 1 : 0); ++l) {
            const Block& b = l < le_ ? blocks_[(size_t) l] : mtp_;
            if (b.recurrent) continue;
            bool pool_ok = false;
            if (opt_.qsa_idx_f16) {
                void* d = nullptr;
                const size_t bytes = (size_t) std::max<uint64_t>((uint64_t) q4_max_blocks_ * ID * 2, 256);
                pool_ok = strata::gpu::alloc_device(&d, bytes) && strata::gpu::memset(d, 0, bytes);
                if (pool_ok) {
                    allocs_.push_back(d);
                    q4_ipool_f16_[(size_t) b.attn] = static_cast<uint16_t*>(d);
                }
            } else {
                pool_ok = dev(&q4_ipool_[(size_t) b.attn], (uint64_t) q4_max_blocks_ * ID) &&
                          strata::gpu::memset(q4_ipool_[(size_t) b.attn], 0, (size_t) q4_max_blocks_ * ID * 4);
            }
            if (!dev(&q4_iraw_[(size_t) b.attn], (uint64_t) q4_iring_rows_ * ID) ||
                !strata::gpu::memset(q4_iraw_[(size_t) b.attn], 0, (size_t) q4_iring_rows_ * ID * 4) || !pool_ok) {
                err = "plain model: no VRAM for Qwen 4's indexer keys";
                return false;
            }
        }
        void* ids = nullptr;
        void *ks = nullptr, *vs = nullptr;
        const size_t kv_bytes = (size_t) q4_cap_ * (size_t) (nkv_ * s.key_length) * 2;
        if (!dev(&q4_dead_, ID) || !strata::gpu::memset(q4_dead_, 0, ID * 4) || !dev(&q4_ik_, T * ID) ||
            !dev(&q4_iqr_, T * IH * ID) || !dev(&q4_iq_, T * IH * ID) || !dev(&q4_pmean_, T * ID) ||
            !dev(&q4_prow_, T * ID) || !dev(&q4_scores_, T * (uint64_t) q4_max_blocks_) ||
            !strata::gpu::alloc_device(&ids, (size_t) (T * (uint64_t) q4_cap_) * 4) ||
            !strata::gpu::alloc_device(&ks, kv_bytes) || !strata::gpu::alloc_device(&vs, kv_bytes)) {
            err = "plain model: no VRAM for Qwen 4's selection";
            return false;
        }
        allocs_.push_back(ids);
        allocs_.push_back(ks);
        allocs_.push_back(vs);
        q4_ids_ = static_cast<int32_t*>(ids);
        q4_ks_ = static_cast<uint16_t*>(ks);
        q4_vs_ = static_cast<uint16_t*>(vs);
        std::fprintf(stderr, "strata plain: Qwen 4: QSA selection on (context %lld cells: top %lld of %lld-cell blocks "
                             "and the open block)\n", (long long) opt_.max_cells, (long long) (s.idx_top_k / s.idx_kpool),
                     (long long) s.idx_kpool);
    }
    if (has_mtp_ && !dev(&q4_mtpin_, T * HC * 2 * N)) {
        err = "plain model: no VRAM for the MTP layer's input";
        return false;
    }
    bool ple_here = false;
    for (int64_t l : s.engram_layers) ple_here = ple_here || (l >= lb_ && l < le_);
    if (!ple_here) return true;
    // the table stays in the mapping: each token's rows are dequantized on the host as the window is staged
    {
        size_t at = 0;
        const TensorInfo* t = m.find("per_layer_token_embd.weight", &at);
        const int64_t HD = s.engram_head_dim;
        if (t == nullptr || t->shape.size() != 2 || t->shape[0] != (uint64_t) HD || !m.in_bounds(*t, at)) {
            err = "plain model: per_layer_token_embd.weight (the PLE table) is missing or of another width: give its "
                  "file with --ple";
            return false;
        }
        q4_tab_type_ = (int) t->type;
        q4_tab_rows_ = t->shape[1];
        q4_tab_row_ = k::cpu::native_row_bytes(q4_tab_type_, HD);
        if (q4_tab_row_ == 0) {
            err = std::string("plain model: the PLE table's type ") + t->type_name() + " has no host dequantizer";
            return false;
        }
        q4_tab_ = static_cast<const uint8_t*>(m.shard(at).tensor_data(*t));
        for (size_t c = 0; c < s.engram_offsets.size(); ++c)
            if (s.engram_offsets[c] + s.engram_vocab[c] > q4_tab_rows_) {
                err = "plain model: the PLE table has fewer rows than its hash heads address";
                return false;
            }
        size_t at2 = 0;
        const TensorInfo* sc = m.find("per_layer_token_embd.scale", &at2);
        if (sc != nullptr) {
            if (sc->type != kF32 || sc->elements() != 1 || !m.in_bounds(*sc, at2)) {
                err = "plain model: per_layer_token_embd.scale must be one F32";
                return false;
            }
            std::memcpy(&q4_tab_scale_, m.shard(at2).tensor_data(*sc), 4);
        }
    }
    const uint64_t PW = (uint64_t) (s.engram_n_heads * s.engram_head_dim);
    q4_ring_rows_ = opt_.max_t + (s.ple_conv_kernel - 1) * s.engram_ngram + 1;
    if (!mapped((size_t) (T * PW) * 4, (void**) &h_q4ple_, (void**) &m_q4ple_) || !dev(&q4_ple_e_, T * PW) ||
        !dev(&q4_key_, T * D) || !dev(&q4_val_, T * N) || !dev(&q4_qn_, T * D) || !dev(&q4_gate_, T * HC) ||
        !dev(&q4_gated_, T * D) || !dev(&q4_ring_, (uint64_t) q4_ring_rows_ * D)) {
        err = "plain model: no VRAM for Qwen 4's PLE module";
        return false;
    }
    if (!strata::gpu::memset(q4_ring_, 0, (size_t) q4_ring_rows_ * D * 4)) {
        err = "plain model: clearing the PLE history failed";
        return false;
    }
    std::fprintf(stderr, "strata plain: Qwen 4: PLE table %llu rows of %lld (%s), read from the mapping a token at a time\n",
                 (unsigned long long) q4_tab_rows_, (long long) s.engram_head_dim,
                 m.find("per_layer_token_embd.weight")->type_name());
    return true;
}

void PlainModel::q4_trace(int64_t l, int point, const float* src, int64_t width, int T, strata::gpu::Stream cs) {
    if (m_q4tr_ == nullptr || l >= spec_.n_layer) return;   // the trunk's layers (not the MTP layer)
    const size_t D = (size_t) (q4_hc_ * spec_.n_embd), MT = (size_t) opt_.max_t;
    k::copy_from_mapped(m_q4tr_ + ((size_t) l * 6 + (size_t) point) * MT * D, src, (int64_t) T * width, cs);
}

void PlainModel::q4_trace_dump(int T, int64_t pos) const {
    if (h_q4tr_ == nullptr) return;
    const size_t D = (size_t) (q4_hc_ * spec_.n_embd), MT = (size_t) opt_.max_t;
    const std::string path = q4_trace_path_ + "." + std::to_string(pos) + "." + std::to_string(T);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (f == nullptr) return;
    std::fwrite(h_q4tr_, 4, (size_t) spec_.n_layer * 6 * MT * D, f);
    std::fclose(f);
}

void PlainModel::q4_proj(const W& w, const float* x, float* y, int T, bool quantize, strata::gpu::Stream cs) {
    // the products take up to 8 rows a launch (the MTP layer's eh_proj has hc rows a token)
    constexpr int kRows = 8;
    if (w.type == kBF16 || w.type == kF32) {
        for (int t0 = 0; t0 < T; t0 += kRows) {
            const int n = std::min(kRows, T - t0);
            const float* xs = x + (size_t) t0 * (size_t) w.n_in;
            float* ys = y + (size_t) t0 * (size_t) w.n_out;
            if (w.type == kBF16)
                k::bf16_gemv_fp32_mmvf_multi(xs, w.n_in, static_cast<const uint16_t*>(w.data), ys, w.n_out, w.n_in,
                                             w.n_out, n, cs);
            else
                k::f32_gemv_fp32_mmvf_multi(xs, w.n_in, static_cast<const float*>(w.data), ys, w.n_out, w.n_in,
                                            w.n_out, n, cs);
        }
        return;
    }
    // more rows than a launch takes (the MTP layer's hc rows a token): each slice quantized into xq_'s start, then
    // multiplied (xq_ holds max_t rows of the widest input; the quantization takes 8 rows a launch as well)
    if (quantize && T > kRows) {
        for (int t0 = 0; t0 < T; t0 += kRows) {
            const int n = std::min(kRows, T - t0);
            k::native_quantize_q8_1(x + (size_t) t0 * (size_t) w.n_in, xq_, w.n_in, n, cs);
            k::native_mmvq(w.type, w.data, xq_, y + (size_t) t0 * (size_t) w.n_out, w.n_in, w.n_out, n, cs);
        }
        return;
    }
    if (quantize) k::native_quantize_q8_1(x, xq_, w.n_in, T, cs);
    for (int t0 = 0; t0 < T; t0 += kRows) {
        const int n = std::min(kRows, T - t0);
        k::native_mmvq(w.type, w.data, static_cast<const uint8_t*>(xq_) + k::native_q8_1_rows_bytes(w.n_in, t0),
                       y + (size_t) t0 * (size_t) w.n_out, w.n_in, w.n_out, n, cs);
    }
}

void PlainModel::q4_mix(const Block::Hc& h, float* inject, int T, strata::gpu::Stream cs) {
    const int64_t N = spec_.n_embd, HC = q4_hc_;
    const float eps = (float) spec_.rms_eps;
    const bool q8_down = h.down_inject.type != kBF16 && h.down_inject.type != kF32 && T <= 8;
    if (q8_down)
        k::native_qsa_rms_norm_grouped_q8_1(xw_, h.norm, q4_xn_, xq_, (int) N, (int) HC, (int) (T * HC), eps, cs);
    else
        k::native_qsa_rms_norm_grouped(xw_, h.norm, q4_xn_, (int) N, (int) HC, (int) (T * HC), eps, cs);
    q4_fine(8, cs);
    q4_proj(h.down_inject, q4_xn_, q4_li_, T, !q8_down, cs);
    q4_fine(9, cs);
    const bool q8_up = h.up.type != kBF16 && h.up.type != kF32 && T <= 8 && q4_lr_ % 32 == 0 && HC <= 32;
    if (q8_up)
        k::q4_hc_split_q8_1(q4_li_, q4_lr_, HC, 1.0f / (float) HC, nullptr, inject, xq_, T, cs);
    else
        k::q4_hc_split(q4_li_, q4_lr_, HC, 1.0f / (float) HC, q4_lo_, inject, T, cs);
    q4_proj(h.up, q4_lo_, q4_g_, T, !q8_up, cs);
    q4_fine(10, cs);
    k::q4_hc_mix_q8_1(q4_xn_, q4_g_, hn_, xq_, N, HC, T, cs);   // hn_ and its q8_1 in one launch
    q4_fine(11, cs);
}

bool PlainModel::q4_attend_gather() {   // XEMAYA_QWEN4_ATTEND=gather: the selection's attention as before (above)
    static const bool gather = [] {
        const char* e = std::getenv("XEMAYA_QWEN4_ATTEND");
        return e != nullptr && std::strcmp(e, "gather") == 0;
    }();
    return gather;
}

void PlainModel::q4_fine(int k, strata::gpu::Stream cs) {   // XEMAYA_DECODE_PROFILE=2: the finer parts
    static const bool fine = [] {
        const char* e = std::getenv("XEMAYA_DECODE_PROFILE");
        return e != nullptr && e[0] == '2';
    }();
    if (fine) dprof(k, cs);
}

void PlainModel::q4_head(int T, strata::gpu::Stream cs) { q4_head_of(q4_out_, xw_, T, cs); }

void PlainModel::q4_head_of(const Block::Hc& h, const float* x, int T, strata::gpu::Stream cs) {
    const int64_t N = spec_.n_embd, HC = q4_hc_;
    const float eps = (float) spec_.rms_eps;
    k::native_qsa_rms_norm_grouped(x, h.norm, q4_xn_, (int) N, (int) HC, (int) (T * HC), eps, cs);
    q4_proj(h.down_inject, q4_xn_, q4_li_, T, true, cs);
    k::q4_hc_split(q4_li_, q4_lr_, HC, 1.0f / (float) HC, q4_lo_, nullptr, T, cs);
    q4_proj(h.up, q4_lo_, q4_g_, T, true, cs);
    k::q4_hc_mix(q4_xn_, q4_g_, hn_, N, HC, T, cs);
}

bool PlainModel::load_q4_mtp(const GgufModel& m, const std::string& p, std::string& err) {
    const uint64_t N = (uint64_t) spec_.n_embd, HC = (uint64_t) q4_hc_, D = HC * N, LR = (uint64_t) q4_lr_;
    if (!upload_f32(m, p + "hc_head_norm.weight", D, q4_mtp_head_.norm, err) ||
        !upload(m, p + "hc_head_down.weight", q4_mtp_head_.down_inject, err) ||
        !upload(m, p + "hc_head_up.weight", q4_mtp_head_.up, err))
        return false;
    if ((uint64_t) q4_mtp_head_.down_inject.n_in != D || (uint64_t) q4_mtp_head_.down_inject.n_out != LR ||
        (uint64_t) q4_mtp_head_.up.n_in != LR || (uint64_t) q4_mtp_head_.up.n_out != D) {
        err = "plain model: the MTP layer's head mixer (nextn.hc_head_*) has other shapes";
        return false;
    }
    return true;
}

// llama.cpp's graph_mtp for qwen4exp: the block's streams are eh_proj([rms_norm(e) enorm | rms_norm(h_c) hnorm_c]) for
// each stream c of the trunk's residual h (before its output mixer); the block as the trunk's (mixers, attention, MoE);
// its residual is the next draft step's h, and its head mixer (nextn.hc_head_*) the logits' row.
bool PlainModel::q4_record_mtp(int T, strata::gpu::Stream cs, std::string& err) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, NH = s.n_head, HC = q4_hc_;
    const float eps = (float) s.rms_eps;
    k::copy_from_mapped(x_, m_emb_, (int64_t) T * N, cs);
    k::copy_i32_from_mapped(step_, m_step_, (int64_t) T * k::kStepCount, cs);
    k::copy_i32_from_mapped(pos_, m_pos_, (int64_t) opt_.max_t * (NH + nkv_ + 1 + q4_pos_extra_), cs);
    k::native_qsa_rms_norm_weighted(x_, mtp_enorm_, hn_, (int) N, T, eps, cs);
    k::native_qsa_rms_norm_grouped(mtp_h_, mtp_hnorm_, q4_xn_, (int) N, (int) HC, (int) (T * HC), eps, cs);
    k::q4_mtp_concat(hn_, q4_xn_, q4_mtpin_, N, HC, T, cs);
    q4_proj(mtp_eh_, q4_mtpin_, xw_, (int) (T * HC), true, cs);
    uint32_t ring = 0;
    if (!record_block(mtp_, n_moe_ - 1, T, ring, msegs_[(size_t) T], cs, err)) return false;
    const float* last_row = xw_ + (size_t) (T - 1) * (size_t) (HC * N);
    k::copy_from_mapped(mtp_h_, last_row, HC * N, cs);   // the next step's h
    q4_head_of(q4_mtp_head_, last_row, 1, cs);
    draft_logits(pos_ + (size_t) (T - 1) * NH, cs);
    return true;
}

void PlainModel::q4_ple(const Block& b, int T, strata::gpu::Stream cs) {
    const ModelSpec& s = spec_;
    const int64_t N = s.n_embd, HC = q4_hc_, D = HC * N;
    const float eps = (float) s.rms_eps;
    const int32_t* pos = pos_ + (size_t) opt_.max_t * (size_t) (s.n_head + nkv_);   // a token's own (stage)
    k::copy_from_mapped(q4_ple_e_, m_q4ple_, (int64_t) T * s.engram_n_heads * s.engram_head_dim, cs);
    q4_proj(b.ple_key, q4_ple_e_, q4_key_, T, true, cs);
    q4_proj(b.ple_value, q4_ple_e_, q4_val_, T, true, cs);
    k::native_qsa_rms_norm_grouped(q4_key_, b.ple_norm_key, q4_key_, (int) N, (int) HC, (int) (T * HC), eps, cs);
    k::native_qsa_rms_norm_grouped(xw_, b.ple_norm_query, q4_qn_, (int) N, (int) HC, (int) (T * HC), eps, cs);
    k::q4_ple_gate(q4_key_, q4_qn_, q4_gate_, N, HC, T, cs);
    k::q4_ple_gated(q4_val_, q4_gate_, q4_gated_, N, HC, T, cs);
    k::native_qsa_rms_norm_grouped(q4_gated_, b.ple_norm_conv, q4_qn_, (int) N, (int) HC, (int) (T * HC), eps, cs);
    k::q4_ple_ring_store(q4_qn_, q4_ring_, q4_ring_rows_, pos, D, T, cs);
    k::q4_ple_conv(q4_ring_, q4_ring_rows_, pos, b.ple_conv, s.ple_conv_kernel, s.engram_ngram, q4_gated_, xw_, D, T,
                   cs);
}

void PlainModel::q4_attention(const Block& b, int64_t a, int T, strata::gpu::Stream cs) {
    const ModelSpec& s = spec_;
    const k::QsaShapes qs = q4_shapes();
    const int64_t NH = s.n_head, HD = s.key_length, ID = s.idx_key_length, IH = s.idx_n_head, r = s.idx_kpool;
    const float eps = (float) s.rms_eps;
    const k::RopeScaling& rs = k::rope_scaling();
    const size_t MT = (size_t) opt_.max_t;
    const int32_t* pos_tok = pos_ + MT * (size_t) (NH + nkv_);   // a row's own
    const int32_t* pos_iq = pos_tok + MT;                          // the indexer heads' rows
    const int32_t* pos_pool = pos_iq + MT * (size_t) IH;           // each row's block's first cell
    // the key: raw into its cell's ring row; a block this window closes pooled, normed, rotated to its first cell
    q4_proj(b.idx_k, hn_, q4_ik_, T, false, cs);
    k::q4_ple_ring_store(q4_ik_, q4_iraw_[(size_t) a], q4_iring_rows_, pos_tok, ID, T, cs);
    k::q4_idx_pool_mean(q4_iraw_[(size_t) a], q4_iring_rows_, pos_tok, ID, r, T, q4_pmean_, cs);
    k::native_qsa_rms_norm_rope(q4_pmean_, (int) ID, b.idx_k_norm, q4_prow_, T, (int) ID, (int) s.rope_dims, eps, rs,
                                pos_pool, cs);
    if (opt_.qsa_idx_f16)
        k::q4_idx_pool_store_f16(q4_prow_, pos_tok, ID, r, T, q4_ipool_f16_[(size_t) a], cs);
    else
        k::q4_idx_pool_store(q4_prow_, pos_tok, ID, r, T, q4_ipool_[(size_t) a], cs);
    // the queries: each head normed and rotated; the blocks' scores, each row's cells
    q4_proj(b.idx_q, hn_, q4_iqr_, T, false, cs);
    k::native_qsa_rms_norm_rope(q4_iqr_, (int) ID, b.idx_q_norm, q4_iq_, (int) (T * IH), (int) ID, (int) s.rope_dims,
                                eps, rs, pos_iq, cs);
    if (opt_.qsa_idx_f16)
        k::qsa_block_scores_f16(q4_ipool_f16_[(size_t) a], q4_dead_, q4_iq_, step_, T, q4_max_blocks_, qs, q4_scores_,
                                cs);
    else
        k::qsa_block_scores(q4_ipool_[(size_t) a], q4_dead_, q4_iq_, step_, T, q4_max_blocks_, qs, q4_scores_, cs);
    k::qsa_block_topk(q4_scores_, step_, T, q4_max_blocks_, q4_cap_, qs, q4_ids_, cs);
    // the attention over each row's cells (not yet gated): the split-K kernel reads them from the pools through the
    // selection, every row in one launch.  The B60 at a 32K prompt (2026-12-05, XEMAYA_DECODE_PROFILE): the gather
    // into a copy and the one-work-group-a-head kernel after it took 11.3 ms of a token over the 10 attention
    // blocks, this kernel 1.3 ms.  XEMAYA_QWEN4_ATTEND=gather runs that pair still (a comparison: the same
    // attention, the sums in another order)
    if (!q4_attend_gather()) {
        k::qsa_decode_attn_batch(qcur_, kv_pools((size_t) a), q4_ids_, step_, q4_cap_, qs, attn_scratch_, attn_, T, cs);
        return;
    }
    for (int t = 0; t < T; ++t) {
        const int32_t* st = step_ + (size_t) t * k::kStepCount;
        k::kv_gather_step(k_pool_[(size_t) a], v_pool_[(size_t) a], page_table_, q4_ids_ + (size_t) t * q4_cap_, st,
                          q4_cap_, qs, q4_ks_, q4_vs_, cs);
        k::qsa_attend_step(qcur_ + (size_t) t * NH * HD, q4_ks_, q4_vs_, st, q4_cap_, qs, attn_ + (size_t) t * NH * HD,
                           nullptr, cs);
    }
}

bool PlainModel::q4_rows(const int32_t* tokens, int T, int64_t pos, std::string& err) {
    const ModelSpec& s = spec_;
    if (pos < 0 || pos + T > opt_.max_cells) {
        err = "plain model: positions past the context";
        return false;
    }
    if (q4_sel_) {   // the indexer heads' positions (each row's), and each row's block's first cell
        const size_t MT = (size_t) opt_.max_t;
        int32_t* iq = h_pos_ + MT * (size_t) (s.n_head + nkv_ + 1);
        int32_t* first = iq + MT * (size_t) s.idx_n_head;
        for (int t = 0; t < T; ++t) {
            for (int64_t h = 0; h < s.idx_n_head; ++h) iq[(size_t) (t * s.idx_n_head + h)] = (int32_t) (pos + t);
            first[t] = (int32_t) std::max<int64_t>(0, pos + t - (s.idx_kpool - 1));
        }
    }
    if (q4_in_mtp_) return true;   // the MTP layer: no PLE, and the trunk's tokens by position stay
    return q4_ple_rows(tokens, T, pos, h_q4ple_, err);
}

bool PlainModel::q4_ple_rows(const int32_t* tokens, int64_t T, int64_t pos, float* dst_rows, std::string& err) {
    const ModelSpec& s = spec_;
    if (pos < 0 || pos + T > opt_.max_cells) {
        err = "plain model: positions past the context";
        return false;
    }
    // a picture's cells stand in the image token, as llama.cpp's PLE input does (or the end of text without one)
    const int32_t img = (int32_t) (s.ple_image > 0 ? s.ple_image : s.ple_eos);
    for (int64_t t = 0; t < T; ++t) {
        const int64_t p = pos + t;
        const bool picture =
            emb_rows_ != nullptr && p < (int64_t) emb_rows_->size() && (*emb_rows_)[(size_t) p] != nullptr;
        h_q4tok_[p] = picture ? img : tokens[t];
    }
    if (q4_tab_ == nullptr) return true;   // the PLE layer is another stage's
    const int64_t ng = s.engram_ngram, per = s.engram_heads_per_ngram, NHd = s.engram_n_heads, HD = s.engram_head_dim;
    const int64_t eos = s.ple_eos;
    const uint64_t* mul = s.engram_multipliers.data();   // one module (ple.layers has one entry in Qwen 4)
    const uint64_t* vocab = s.engram_vocab.data();
    const uint64_t* off = s.engram_offsets.data();
    auto run_range = [&](int64_t t_begin, int64_t t_end) -> bool {
        for (int64_t t = t_begin; t < t_end; ++t) {
            const int64_t p = pos + t;
            int64_t ctx[16];
            ctx[0] = h_q4tok_[p];
            bool cut = false;
            for (int64_t j = 1; j < ng; ++j) {   // a missing predecessor reads as the end of text, and cuts the rest
                const int64_t q = p - j;
                const int64_t tk = cut || q < 0 ? -1 : (int64_t) h_q4tok_[q];
                cut = cut || tk < 0 || tk == eos;
                ctx[j] = cut ? eos : tk;
            }
            float* dst = dst_rows + (size_t) t * (size_t) (NHd * HD);
            for (int64_t n = 2; n <= ng; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * mul[0];
                for (int64_t j = 1; j < n; ++j) mixed ^= (uint64_t) ctx[j] * mul[j];
                for (int64_t g = 0; g < per; ++g) {
                    const int64_t h = (n - 2) * per + g;
                    const uint64_t row = mixed % vocab[h] + off[h];
                    if (row >= q4_tab_rows_ ||
                        !k::cpu::native_row_to_float(q4_tab_type_, q4_tab_ + (size_t) row * q4_tab_row_, dst + h * HD,
                                                     HD))
                        return false;
                    if (q4_tab_scale_ != 1.0f)
                        for (int64_t d = 0; d < HD; ++d) dst[h * HD + d] *= q4_tab_scale_;
                }
            }
        }
        return true;
    };
    const unsigned hc = std::thread::hardware_concurrency();
    const int n_threads = T >= 64 ? (int) std::clamp<unsigned>(hc > 0 ? hc / 2 : 4, 1, 8) : 1;
    if (n_threads <= 1) {
        if (!run_range(0, T)) {
            err = "plain model: a PLE table row could not be read";
            return false;
        }
        return true;
    }
    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    workers.reserve((size_t) (n_threads - 1));
    for (int ti = 0; ti < n_threads; ++ti) {
        const int64_t a = T * ti / n_threads, b = T * (ti + 1) / n_threads;
        if (ti + 1 == n_threads) {
            if (!run_range(a, b)) failed.store(true, std::memory_order_relaxed);
        } else {
            workers.emplace_back([&, a, b] {
                if (!run_range(a, b)) failed.store(true, std::memory_order_relaxed);
            });
        }
    }
    for (auto& w : workers) w.join();
    if (failed.load(std::memory_order_relaxed)) {
        err = "plain model: a PLE table row could not be read";
        return false;
    }
    return true;
}

}  // namespace strata::core
