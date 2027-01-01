// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Host-only unit tests for NemoChonk's host-RAM multi-conversation prefix cache
// (third_party/main/strata-nemochonk/engine/src/nemochonk/nc_conv_cache.hpp).

#include "nc_conv_cache.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

using namespace strata::nemochonk;

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

NcPrefixStateSnap make_snap(const std::vector<int>& toks,
                            int mtp_pos = -1,
                            std::vector<NcEmbedSpan> spans = {},
                            size_t gdp_bytes = 64) {
    NcPrefixStateSnap s;
    s.pos = (int)toks.size();
    s.tokens = toks;
    s.mtp_pos = (mtp_pos < 0) ? s.pos : mtp_pos;
    s.mtp_tokens.assign((size_t)s.mtp_pos, 1);
    s.embed_spans = std::move(spans);
    NcGdpLayerSnap g;
    g.ssm.assign(gdp_bytes, 0x5A);
    s.gdp.push_back(std::move(g));
    s.saved_last_h.assign(8, 0x3C00);
    return s;
}

NcParkedConversation make_parked(const std::vector<int>& live_toks,
                                 std::vector<NcPrefixStateSnap> cps,
                                 size_t kv_bytes,
                                 int live_mtp_pos = -1,
                                 std::vector<NcEmbedSpan> live_spans = {}) {
    NcParkedConversation p;
    p.live = make_snap(live_toks, live_mtp_pos, std::move(live_spans));
    p.checkpoints = std::move(cps);
    NcDsaLayerSnap d;
    d.k.assign(kv_bytes, 0x11);
    p.dsa_kv.push_back(std::move(d));
    p.total_bytes = p.compute_bytes();
    return p;
}

void test_auto_budget() {
    constexpr size_t GiB = 1024ULL * 1024ULL * 1024ULL;
    check(nc_auto_conv_cache_bytes(0.0, 128 * GiB) == 0, "0.0 disables cache");
    check(nc_auto_conv_cache_bytes(std::numeric_limits<double>::quiet_NaN(), 128 * GiB) == 0,
          "NaN disables cache");
    check(nc_auto_conv_cache_bytes(6.5, 4 * GiB) == (size_t)(6.5 * (double)GiB),
          "explicit GiB honors requested size");
    check(nc_auto_conv_cache_bytes(-1.0, 6 * GiB) == 0,
          "auto disables when avail <= 8 GiB reserve");
    check(nc_auto_conv_cache_bytes(-1.0, 8 * GiB) == 0,
          "auto disables at exact 8 GiB reserve boundary");
    check(nc_auto_conv_cache_bytes(-1.0, 20 * GiB) == 3 * GiB,
          "auto takes 25% above 8 GiB reserve (20 GiB -> 3 GiB)");
    check(nc_auto_conv_cache_bytes(-1.0, 115 * GiB) == 16 * GiB,
          "auto caps at 16 GiB on large hosts");
    check(nc_auto_conv_cache_bytes(-1.0, std::numeric_limits<size_t>::max()) == 4 * GiB,
          "auto falls back to 4 GiB when MemAvailable is unknown");
}

void test_embed_safe_limit() {
    // Sequence: [10, 11, 12, -2, -2, -2, -2, 13, 20, 21]
    // Span: start=3, toks=4, key="imgA"
    std::vector<int> cand = {10, 11, 12, kNcEmbedTokenSentinel, kNcEmbedTokenSentinel,
                             kNcEmbedTokenSentinel, kNcEmbedTokenSentinel, 13, 20, 21};
    std::vector<NcEmbedSpan> spansA = {{3, 4, "imgA"}};
    std::vector<NcEmbedSpan> spansB = {{3, 4, "imgB"}};

    std::vector<int> req_same = cand;
    req_same.push_back(22);

    check(nc_embed_safe_limit(cand, spansA, req_same.data(), (int)req_same.size() - 1, &spansA) == 10,
          "identical image span allows full prefix match");
    check(nc_embed_safe_limit(cand, spansA, req_same.data(), (int)req_same.size() - 1, &spansB) == 3,
          "swapped image key with identical token count clamps to span start");
    check(nc_embed_safe_limit(cand, {}, req_same.data(), (int)req_same.size() - 1, &spansA) == 3,
          "invalidated candidate spans (F1-Q1) cannot match past sentinel");
    check(nc_embed_safe_limit(cand, spansA, req_same.data(), (int)req_same.size() - 1, nullptr) == 3,
          "text-only request (null req_spans) cannot match past sentinel");
    check(nc_embed_safe_limit(cand, spansA, req_same.data(), 5, &spansA) == 3,
          "max_match landing mid-span clamps to span start");

    // Diverge inside candidate with a -1 gap marker
    std::vector<int> gapped = {10, 11, -1, 12};
    std::vector<int> req_gap = {10, 11, -1, 12, 13};
    check(nc_embed_safe_limit(gapped, {}, req_gap.data(), 4, nullptr) == 2,
          "-1 gap marker stops match");

    // Incoming request has an image span starting at 2 while candidate is pure text matching through 3
    std::vector<int> text_cand = {10, 11, 12, 13, 14};
    std::vector<int> req_mid = {10, 11, 12, 13, 99};
    std::vector<NcEmbedSpan> req_span_mid = {{2, 4, "imgC"}};
    check(nc_embed_safe_limit(text_cand, {}, req_mid.data(), 4, &req_span_mid) == 2,
          "limit inside incoming request span clamps to request span start");

    auto filtered = nc_filter_embed_spans({{0, 4, "a"}, {4, 4, "b"}, {10, 2, "c"}}, 6);
    check(filtered.size() == 1 && filtered[0].key == "a",
          "nc_filter_embed_spans keeps only complete spans strictly within limit");
}

void test_alternating_sessions_and_checkpoints() {
    NcConvCache cache;
    cache.configure(1024 * 1024, 4);

    // Session A: prefill checkpoint at 5 tokens (before [THINK]), live at 8 tokens (with [THINK] output)
    std::vector<int> a_prefill = {1, 100, 101, 102, 103};
    std::vector<int> a_live    = {1, 100, 101, 102, 103, 900, 901, 902};
    auto cp_a = make_snap(a_prefill);
    auto conv_a = make_parked(a_live, {cp_a}, 4096);

    // Session B: live at 6 tokens
    std::vector<int> b_live = {1, 200, 201, 202, 203, 204};
    auto conv_b = make_parked(b_live, {}, 4096);

    check(cache.prepare_admit(conv_a.total_bytes, std::numeric_limits<size_t>::max()), "admit A");
    cache.commit_admit(std::move(conv_a));
    check(cache.prepare_admit(conv_b.total_bytes, std::numeric_limits<size_t>::max()), "admit B");
    cache.commit_admit(std::move(conv_b));
    check(cache.size() == 2, "both A and B parked");

    // Session A turn 2 omits [THINK] (900,901,902) and appends new user tokens (104,105)
    std::vector<int> a_turn2 = {1, 100, 101, 102, 103, 104, 105};
    auto m_a = cache.find_best_match(a_turn2.data(), (int)a_turn2.size() - 1, true, nullptr);
    check(m_a.entry_idx == 0 && m_a.cp_idx == 0 && m_a.pos == 5,
          "Session A matches parked prefill checkpoint when [THINK] is stripped");

    // Session B turn 2 extends live directly
    std::vector<int> b_turn2 = {1, 200, 201, 202, 203, 204, 205};
    auto m_b = cache.find_best_match(b_turn2.data(), (int)b_turn2.size() - 1, true, nullptr);
    check(m_b.entry_idx == 1 && m_b.cp_idx == -1 && m_b.pos == 6,
          "Session B matches parked live state directly");

    // Unrelated Session C misses cleanly
    std::vector<int> c_turn1 = {1, 300, 301, 302};
    auto m_c = cache.find_best_match(c_turn1.data(), (int)c_turn1.size() - 1, true, nullptr);
    check(m_c.entry_idx == -1 && m_c.pos == 0, "unrelated Session C misses");
}

void test_extract_before_park_and_lru_eviction() {
    // Budget fits ONLY 1 conversation (each ~5 KB, budget = 8 KB).
    NcConvCache cache;
    cache.configure(8192, 4);

    std::vector<int> a_toks = {1, 10, 11, 12, 13};
    std::vector<int> b_toks = {1, 20, 21, 22, 23};
    auto conv_a = make_parked(a_toks, {}, 5000);
    auto conv_b = make_parked(b_toks, {}, 5000);
    const size_t sz_a = conv_a.total_bytes;
    const size_t sz_b = conv_b.total_bytes;

    check(cache.prepare_admit(sz_a, std::numeric_limits<size_t>::max()), "admit A into 1-conv budget");
    cache.commit_admit(std::move(conv_a));
    check(cache.size() == 1 && cache.used_bytes() == sz_a, "A parked");

    // Swap flow: A matches -> extract A FIRST -> park B -> A was never evicted!
    std::vector<int> a_next = {1, 10, 11, 12, 13, 14};
    auto m = cache.find_best_match(a_next.data(), (int)a_next.size() - 1, true, nullptr);
    check(m.entry_idx == 0 && m.pos == 5, "found A before swap");

    auto extracted_a = cache.extract((size_t)m.entry_idx);
    check(cache.size() == 0 && cache.used_bytes() == 0, "extract frees A from cache immediately");
    check(cache.prepare_admit(sz_b, std::numeric_limits<size_t>::max()), "park B fits after extract");
    cache.commit_admit(std::move(conv_b));
    check(cache.size() == 1 && extracted_a.live.tokens == a_toks, "B parked while A intact for restore");

    // Oversized entry (> budget) must NOT evict B!
    check(!cache.prepare_admit(16384, std::numeric_limits<size_t>::max()),
          "oversized entry rejected");
    check(cache.size() == 1 && cache.used_bytes() == sz_b,
          "oversized rejection does not evict existing parked entry");

    // Slot cap + LRU order check
    NcConvCache lru;
    lru.configure(1024 * 1024, 2);
    auto c1 = make_parked({1, 1, 2, 3}, {}, 1000);
    auto c2 = make_parked({1, 4, 5, 6}, {}, 1000);
    auto c3 = make_parked({1, 7, 8, 9}, {}, 1000);
    check(lru.prepare_admit(c1.total_bytes, std::numeric_limits<size_t>::max()), "admit c1");
    lru.commit_admit(std::move(c1));
    check(lru.prepare_admit(c2.total_bytes, std::numeric_limits<size_t>::max()), "admit c2");
    lru.commit_admit(std::move(c2));
    check(lru.prepare_admit(c3.total_bytes, std::numeric_limits<size_t>::max()), "admit c3 evicts c1");
    lru.commit_admit(std::move(c3));
    check(lru.size() == 2, "slot cap holds at 2");

    std::vector<int> q1 = {1, 1, 2, 3, 99};
    std::vector<int> q2 = {1, 4, 5, 6, 99};
    std::vector<int> q3 = {1, 7, 8, 9, 99};
    check(lru.find_best_match(q1.data(), 4, true, nullptr).entry_idx == -1, "c1 (oldest) was evicted");
    check(lru.find_best_match(q2.data(), 4, true, nullptr).pos == 4, "c2 retained");
    check(lru.find_best_match(q3.data(), 4, true, nullptr).pos == 4, "c3 retained");
}

void test_live_ram_floor_and_image_parking() {
    // Live RAM floor prevents OOM and refuses without wiping cache when even full eviction cannot satisfy floor.
    constexpr size_t GiB = 1024ULL * 1024ULL * 1024ULL;
    NcConvCache cache;
    cache.configure(16 * GiB, 8);
    auto c1 = make_parked({1, 2, 3, 4}, {}, 1024);
    check(cache.prepare_admit(c1.total_bytes, 20 * GiB), "admit with plenty of RAM");
    cache.commit_admit(std::move(c1));

    // Only 3 GiB live RAM + ~1 KiB in cache cannot meet 4 GiB floor + 500 MiB entry -> reject without evicting c1.
    check(!cache.prepare_admit(500ULL << 20, 3 * GiB, 4 * GiB), "RAM floor rejects safely");
    check(cache.size() == 1, "unfulfillable RAM floor preserves existing parked entry");

    // Parked image conversation: same image resumes past span; swapped image clamps to span-start checkpoint!
    NcConvCache img_cache;
    img_cache.configure(1024 * 1024, 4);
    std::vector<int> span_start_toks = {1, 10, 11};
    std::vector<int> img_live_toks   = {1, 10, 11, kNcEmbedTokenSentinel, kNcEmbedTokenSentinel, 13, 20};
    std::vector<NcEmbedSpan> spanA   = {{3, 2, "hash_A"}};
    std::vector<NcEmbedSpan> spanB   = {{3, 2, "hash_B"}};

    auto cp_start = make_snap(span_start_toks, 3, {});
    auto parked_img = make_parked(img_live_toks, {cp_start}, 4096, 5, spanA);
    check(img_cache.prepare_admit(parked_img.total_bytes, std::numeric_limits<size_t>::max()), "admit image conv");
    img_cache.commit_admit(std::move(parked_img));

    std::vector<int> next_same = {1, 10, 11, kNcEmbedTokenSentinel, kNcEmbedTokenSentinel, 13, 20, 21};
    auto m_same = img_cache.find_best_match(next_same.data(), (int)next_same.size() - 1, true, &spanA);
    check(m_same.entry_idx == 0 && m_same.cp_idx == -1 && m_same.pos == 7,
          "parked image conversation resumes full span on matching key");

    auto m_swap = img_cache.find_best_match(next_same.data(), (int)next_same.size() - 1, true, &spanB);
    check(m_swap.entry_idx == 0 && m_swap.cp_idx == 0 && m_swap.pos == 3,
          "swapped image key falls back to span-start checkpoint, never matches wrong image");

    auto m_text = img_cache.find_best_match(next_same.data(), (int)next_same.size() - 1, true, nullptr);
    check(m_text.entry_idx == 0 && m_text.cp_idx == 0 && m_text.pos == 3,
          "null req_spans falls back to span-start checkpoint before sentinel");
}

}  // namespace

int main() {
    test_auto_budget();
    test_embed_safe_limit();
    test_alternating_sessions_and_checkpoints();
    test_extract_before_park_and_lru_eviction();
    test_live_ram_floor_and_image_parking();
    if (g_fails > 0) {
        std::fprintf(stderr, "nemochonk_conv_cache_test: %d/%d checks failed\n", g_fails, g_checks);
        return 1;
    }
    std::printf("nemochonk_conv_cache_test: all %d checks passed\n", g_checks);
    return 0;
}
