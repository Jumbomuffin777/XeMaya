// Fused MXFP4 grouped prefill on the Xe2 XMX matrix units (joint_matrix, BF16 SG16).
// A work-group owns one expert group and a token/row tile; 256 threads decode
// the MXFP4 weight tile into BF16 shared local memory (one uint32 = 8 E2M1
// nibbles per thread per K block) while SG16 subgroups run the BF16 product.
#include "nc_sycl_compat.hpp"
#include "nc_kernels_sycl.hpp"

#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

namespace {

namespace jm = sycl::ext::oneapi::experimental::matrix;
using bf16 = sycl::ext::oneapi::bfloat16;

__dpct_inline__ float xmx_bf16_round(float x) {
    return static_cast<float>(static_cast<bf16>(x));
}
__dpct_inline__ float xmx_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * sycl::tanh(x * inv_clamp);
    c = xmx_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

// XeMaya: KS is a template parameter (T3). KS32 remains the default so the
// C16/C32 instantiations are unchanged; only C64 below selects KS64.
template <int SGM_, int SGN_, int MT_, int NT_, int WG_, int KS_ = 32>
struct Cfg {
    static constexpr int SG = 16;
    static constexpr int SGM = SGM_;
    static constexpr int SGN = SGN_;
    static constexpr int MT = MT_;
    static constexpr int NT = NT_;
    static constexpr int KS = KS_;
    static constexpr int BM = SGM * MT * 8;
    static constexpr int BN = SGN * NT * SG;
    static constexpr int NSG = SGM * SGN;
    static constexpr int WG = WG_;
    static constexpr int LDA = KS + 8;
    static constexpr int LDB = KS + 8;
};

// XeMaya: BN comments corrected to the formula BN=SGN*NT*SG (256/128/128;
// the old 128/64/64 comments were stale). BM/token thresholds unchanged.
using C16 = Cfg<1, 16, 2, 1, 256>;   // 16x256, 16 tensor subgroups, KS32
using C32 = Cfg<2, 8, 2, 1, 256>;   // 32x128, 16 tensor subgroups, KS32
// XeMaya T3: the C64 tile is the one ship chunk2048 selects (tokens_hint=T,
// 2048*10 > 32*512). KS64 loads two 32-wide MXFP4 sub-blocks per slab, halving
// the 2 work-group barriers per K-block; the kk MMA step order (16-wide) and
// the per-32 scale semantics are unchanged, so accumulation order is preserved.
using C64 = Cfg<4, 8, 2, 1, 512, 64>;  // 64x128, 32 tensor subgroups, KS64

template <int MODE, int ID>
class nc_xmx_mxfp4_kname;

template <int MODE, class C>
void launch_xmx_mxfp4_grouped(
    dpct::queue_ptr stream,
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_out, float* latent_accum,
    int N_out, int K, float clamp_scale, float inv_clamp) {
    constexpr int ID = C::BM;
    const int nb = (N_out + C::BN - 1) / C::BN;
    sycl::queue* q = nc_q(stream);
    q->submit([&](sycl::handler& h) {
        sycl::local_accessor<bf16, 1> sa(C::BM * C::LDA, h);
        sycl::local_accessor<bf16, 1> sb(C::BN * C::LDB, h);
        sycl::local_accessor<int32_t, 1> stok(C::BM, h);
        sycl::local_accessor<float, 1> sep(C::NSG * 8 * C::SG, h);
        h.parallel_for<nc_xmx_mxfp4_kname<MODE, ID>>(
            sycl::nd_range<2>(sycl::range<2>((size_t)n_groups, (size_t)nb * C::WG),
                              sycl::range<2>(1, (size_t)C::WG)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                const int lid = (int)it.get_local_id(1);
                const GpuExpertGroup grp = d_groups[it.get_group(0)];
                const int n0 = (int)it.get_group(1) * C::BN;
                const int row_out_end = sycl::min(N_out, n0 + C::BN);
                const int cols = row_out_end - n0;
                const int sgid = lid / C::SG;
                const int ln = (int)it.get_sub_group().get_local_linear_id();
                const int sgm = sgid / C::SGN;
                const int sgn = sgid % C::SGN;
                auto sg = it.get_sub_group();

                bf16* pa = sa.template get_multi_ptr<sycl::access::decorated::no>().get();
                bf16* pb = sb.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t* ptok = stok.template get_multi_ptr<sycl::access::decorated::no>().get();

                const int cnt = grp.count;
                // XeMaya T3: Kb counts KS-wide slabs; Ksb counts the 32-wide
                // MXFP4 scale blocks actually stored per row (one scale byte per
                // 32 elements). KS32: Kb == Ksb; KS64: Kb == Ksb/2.
                const int Kb = K / C::KS;
                const int Ksb = K >> 5;
                const int packed_row = K >> 1;
                const uint8_t* wp_base = (MODE == 0) ? grp.w1_packed : grp.w2_packed;
                const uint8_t* sp_base = (MODE == 0) ? grp.w1_scale : grp.w2_scale;

                for (int t0 = 0; t0 < cnt; t0 += C::BM) {
                    const int tcnt = sycl::min(C::BM, cnt - t0);
                    for (int r = lid; r < C::BM; r += C::WG) {
                        // MODE 0 reads latent_in by token id; MODE 1 reads the inter_out rows laid out
                        // by flat group-entry index (grp.tok_offset + r), matching the scalar kernels.
                        ptok[r] = (r < tcnt)
                                      ? (MODE == 0 ? d_group_tok_ids[grp.tok_offset + t0 + r]
                                                   : (grp.tok_offset + t0 + r))
                                      : 0;
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, C::SG>
                        acc[C::MT][C::NT];
                    for (int i = 0; i < C::MT; ++i)
                        for (int j = 0; j < C::NT; ++j)
                            jm::joint_matrix_fill(sg, acc[i][j], 0.0f);

                    for (int kb = 0; kb < Kb; ++kb) {
                        const int k0 = kb * C::KS;  // XeMaya T3: was kb*32
                        constexpr int VA = C::BM * (C::KS / 8);
                        for (int v = lid; v < VA; v += C::WG) {
                            const int r = v / (C::KS / 8), c = (v % (C::KS / 8)) * 8;
                            sycl::vec<uint16_t, 8> x(0);
                            if (r < tcnt) {
                                const int tok = ptok[r];
                                x = *reinterpret_cast<const sycl::vec<uint16_t, 8>*>(
                                    latent_in + (int64_t)tok * K + k0 + c);
                            }
                            *reinterpret_cast<sycl::vec<uint16_t, 8>*>(pa + r * C::LDA + c) = x;
                        }
                        // One thread per (output row, 32-bit packed word).
                        // XeMaya T3: words per row per slab = KS/8 (4 for KS32,
                        // 8 for KS64). Each word covers 8 elements, so its
                        // 32-wide scale sub-block inside the slab is wi>>2 and
                        // its packed byte offset is (kb*(KS/32)+sub)*16+(wi&3)*4
                        // (16 packed bytes per 32-wide block). Reduces to the old
                        // code exactly at KS32.
                        constexpr int W8 = C::KS / 8;
                        constexpr int NW = C::BN * W8;
                        for (int v = lid; v < NW; v += C::WG) {
                            const int r = v / W8;
                            const int wi = v % W8;
                            const int grow = n0 + r;
                            sycl::uint4 out(0u, 0u, 0u, 0u);
                            if (grow < N_out) {
                                const int sub = wi >> 2;
                                const int sblk = kb * (C::KS / 32) + sub;
                                const int sbyte = (int)sp_base[(size_t)grow * Ksb + sblk];
                                if (sbyte != 0) {
                                    const uint32_t w = *reinterpret_cast<const uint32_t*>(
                                        wp_base + (size_t)grow * packed_row +
                                        (size_t)sblk * 16 + (wi & 3) * 4);
                                    auto sc16 = [&](uint32_t nib) -> uint32_t {
                                        const uint32_t mag = nib & 7u;
                                        const uint32_t half = mag >> 1;
                                        const uint32_t ge2 = (uint32_t)(0u - (uint32_t)(half != 0u));
                                        const uint32_t mant = ((mag & 1u) & ge2) << 6;
                                        const uint32_t exp = (uint32_t)(sbyte - 1) + half;
                                        const uint32_t inr = (uint32_t)(0u - (uint32_t)(exp > 0u && exp < 255u));
                                        const uint32_t sat = (uint32_t)(0u - (uint32_t)(exp >= 255u));
                                        uint32_t v = ((nib & 8u) << 12) | (exp << 7) | mant;
                                        v = (v & inr) | ((((nib & 8u) << 12) | 0x7F80u) & sat);
                                        return v & (uint32_t)(0u - (uint32_t)(mag != 0u));
                                    };
                                    const uint32_t b0 = sc16(w & 0xFu);
                                    const uint32_t b1 = sc16((w >> 4) & 0xFu);
                                    const uint32_t b2 = sc16((w >> 8) & 0xFu);
                                    const uint32_t b3 = sc16((w >> 12) & 0xFu);
                                    const uint32_t b4 = sc16((w >> 16) & 0xFu);
                                    const uint32_t b5 = sc16((w >> 20) & 0xFu);
                                    const uint32_t b6 = sc16((w >> 24) & 0xFu);
                                    const uint32_t b7 = sc16((w >> 28) & 0xFu);
                                    out = sycl::uint4(b0 | (b1 << 16), b2 | (b3 << 16),
                                                      b4 | (b5 << 16), b6 | (b7 << 16));
                                }
                            }
                            // XeMaya T3: word wi covers elements [wi*8, wi*8+8);
                            // identical offsets to the old wi==0..3 chain at KS32.
                            *reinterpret_cast<sycl::uint4*>(pb + r * C::LDB + wi * 8) = out;
                        }
                        it.barrier(sycl::access::fence_space::local_space);

                        if (sgid < C::NSG) {
                            for (int kk = 0; kk < C::KS; kk += 16) {
                                jm::joint_matrix<sycl::sub_group, bf16, jm::use::a, 8, 16,
                                                 jm::layout::row_major> a[C::MT];
                                jm::joint_matrix<sycl::sub_group, bf16, jm::use::b, 16, C::SG,
                                                 jm::layout::col_major> b[C::NT];
                                for (int i = 0; i < C::MT; ++i)
                                    jm::joint_matrix_load(
                                        sg, a[i],
                                        sa.template get_multi_ptr<sycl::access::decorated::no>() +
                                            (sgm * C::MT * 8 + i * 8) * C::LDA + kk,
                                        C::LDA);
                                for (int j = 0; j < C::NT; ++j)
                                    jm::joint_matrix_load(
                                        sg, b[j],
                                        sb.template get_multi_ptr<sycl::access::decorated::no>() +
                                            (sgn * C::NT * C::SG + j * C::SG) * C::LDB + kk,
                                        C::LDB);
                                for (int i = 0; i < C::MT; ++i)
                                    for (int j = 0; j < C::NT; ++j)
                                        jm::joint_matrix_mad(sg, acc[i][j], a[i], b[j], acc[i][j]);
                            }
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }

                    if (sgid < C::NSG) {
                        float* st = sep.template get_multi_ptr<sycl::access::decorated::no>().get() +
                                    sgid * 8 * C::SG;
                        for (int i = 0; i < C::MT; ++i) {
                            const int rloc = sgm * C::MT * 8 + i * 8;
                            if (rloc >= tcnt) continue;
                            for (int j = 0; j < C::NT; ++j) {
                                const int cloc = sgn * C::NT * C::SG + j * C::SG;
                                if (cloc >= cols) continue;
                                jm::joint_matrix_store(
                                    sg, acc[i][j],
                                    sycl::address_space_cast<sycl::access::address_space::local_space,
                                                             sycl::access::decorated::no>(st),
                                    C::SG, jm::layout::row_major);
                                sycl::group_barrier(sg);
                                const int rmax = sycl::min(8, tcnt - rloc);
                                const int col = n0 + cloc + ln;
                                if (cloc + ln < cols) {
                                    for (int rr = 0; rr < rmax; ++rr) {
                                        const int ti = grp.tok_offset + t0 + rloc + rr;
                                        const float v = st[rr * C::SG + ln];
                                        if constexpr (MODE == 0) {
                                            inter_out[(int64_t)ti * N_out + col] =
                                                bf16(xmx_clamped_relu2(v, clamp_scale, inv_clamp));
                                        } else {
                                            const int tok = d_group_tok_ids[ti];
                                            const float wt = d_group_weights[ti];
                                            dpct::atomic_fetch_add<
                                                sycl::access::address_space::generic_space>(
                                                &latent_accum[(int64_t)tok * N_out + col], v * wt);
                                        }
                                    }
                                }
                                sycl::group_barrier(sg);
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
            });
    });
}

}  // namespace

bool nc_mxfp4_grouped_xmx(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_out, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, dpct::queue_ptr stream,
    int tokens_hint) {
#if defined(STRATA_XMX_SG16)
    if (n_groups <= 0) return true;
    if ((latent_dim & 31) != 0 || (inter_dim & 31) != 0) return false;
    // Pick the smallest token tile that covers the expected tokens per expert.
    // 10 routed experts per token over ~512 experts: avg = T * 10 / 512.
    if (tokens_hint > 0 && (int64_t)tokens_hint * 10 <= 16 * 512) {
        launch_xmx_mxfp4_grouped<0, C16>(stream, latent_in, d_groups, n_groups,
                                         d_group_tok_ids, d_group_weights, inter_out,
                                         latent_accum, inter_dim, latent_dim,
                                         clamp_scale, 1.0f / clamp_scale);
        launch_xmx_mxfp4_grouped<1, C16>(stream, inter_out, d_groups, n_groups,
                                         d_group_tok_ids, d_group_weights, inter_out,
                                         latent_accum, latent_dim, inter_dim,
                                         clamp_scale, 1.0f / clamp_scale);
    } else if (tokens_hint > 0 && (int64_t)tokens_hint * 10 <= 32 * 512) {
        launch_xmx_mxfp4_grouped<0, C32>(stream, latent_in, d_groups, n_groups,
                                         d_group_tok_ids, d_group_weights, inter_out,
                                         latent_accum, inter_dim, latent_dim,
                                         clamp_scale, 1.0f / clamp_scale);
        launch_xmx_mxfp4_grouped<1, C32>(stream, inter_out, d_groups, n_groups,
                                         d_group_tok_ids, d_group_weights, inter_out,
                                         latent_accum, latent_dim, inter_dim,
                                         clamp_scale, 1.0f / clamp_scale);
    } else {
        // XeMaya T3: the KS64 C64 slab needs both K dims 64-aligned (MODE0
        // K=latent_dim, MODE1 K=inter_dim); otherwise fall back (return false)
        // to the scalar grouped kernel rather than launch a mis-shaped slab.
        if (((latent_dim | inter_dim) & 63) != 0) return false;
        launch_xmx_mxfp4_grouped<0, C64>(stream, latent_in, d_groups, n_groups,
                                         d_group_tok_ids, d_group_weights, inter_out,
                                         latent_accum, inter_dim, latent_dim,
                                         clamp_scale, 1.0f / clamp_scale);
        launch_xmx_mxfp4_grouped<1, C64>(stream, inter_out, d_groups, n_groups,
                                         d_group_tok_ids, d_group_weights, inter_out,
                                         latent_accum, latent_dim, inter_dim,
                                         clamp_scale, 1.0f / clamp_scale);
    }
    return true;
#else
    (void)latent_in; (void)d_groups; (void)n_groups; (void)d_group_tok_ids;
    (void)d_group_weights; (void)inter_out; (void)latent_accum;
    (void)latent_dim; (void)inter_dim; (void)clamp_scale; (void)stream;
    (void)tokens_hint;
    return false;
#endif
}

}  // namespace strata::nemochonk
