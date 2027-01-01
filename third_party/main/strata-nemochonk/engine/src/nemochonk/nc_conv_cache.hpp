// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// XeMaya: host-RAM multi-conversation prefix cache for strata-nemochonk.
//
// NemoChonk keeps one active DSA KV + GDP recurrent state on GPU. When multiple
// clients/sessions alternate turns, each switch previously called reset_state()
// and wiped the prior conversation's KV and checkpoints. This header provides
// the pure-C++ data structures, image-span provenance checks, auto RAM budget
// sizing, and LRU cache policy used by NcEngine to park inactive conversations
// in host RAM and restore them on demand.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

// XeMaya: F1: dedicated sentinel recorded in active/KV token arrays for positions
// forwarded from pre-projected embeddings, where no token id exists. -1 remains the
// "gap / never written" marker and is never a valid checkpoint token; -2 is valid
// iff active==physical at that position AND covered by a matching NcEmbedSpan.
inline constexpr int kNcEmbedTokenSentinel = -2;

// Provenance record for one forwarded image embedding span in expanded token coordinates.
struct NcEmbedSpan {
    int start = 0;
    int toks = 0;
    std::string key;

    bool operator==(const NcEmbedSpan& o) const {
        return start == o.start && toks == o.toks && key == o.key;
    }
    bool operator!=(const NcEmbedSpan& o) const { return !(*this == o); }
};

struct NcGdpLayerSnap {
    std::vector<uint8_t> q_conv;
    std::vector<uint8_t> k_conv;
    std::vector<uint8_t> v_conv;
    std::vector<uint8_t> ssm;

    size_t bytes() const {
        return q_conv.size() + k_conv.size() + v_conv.size() + ssm.size();
    }
};

struct NcDsaLayerSnap {
    std::vector<uint8_t> k;
    std::vector<uint8_t> v;
    std::vector<uint8_t> idx_k;

    size_t bytes() const {
        return k.size() + v.size() + idx_k.size();
    }
};

// Snapshot of recurrent GDP state, last hidden state, token/MTP metadata, and
// image-span provenance at one exact sequence position `pos`.
struct NcPrefixStateSnap {
    int pos = 0;
    int mtp_pos = 0;
    std::vector<int> tokens;
    std::vector<int> mtp_tokens;
    std::vector<NcGdpLayerSnap> gdp;
    std::vector<uint16_t> saved_last_h;
    std::vector<NcEmbedSpan> embed_spans;

    size_t bytes() const {
        size_t b = tokens.size() * sizeof(int) +
                   mtp_tokens.size() * sizeof(int) +
                   saved_last_h.size() * sizeof(uint16_t);
        for (const auto& g : gdp) b += g.bytes();
        for (const auto& s : embed_spans) b += sizeof(NcEmbedSpan) + s.key.size();
        return b;
    }
};

// One full conversation parked in host RAM: live state at `live.pos`, its DSA KV
// caches (rows 0..live.pos) and optional MTP DSA KV cache (rows 0..live.mtp_pos),
// plus intra-conversation checkpoints (`cp.pos < live.pos`) sharing the same KV.
struct NcParkedConversation {
    NcPrefixStateSnap live;
    std::vector<NcPrefixStateSnap> checkpoints;
    std::vector<NcDsaLayerSnap> dsa_kv;
    NcDsaLayerSnap mtp_kv;
    size_t total_bytes = 0;
    uint64_t last_use = 0;

    size_t compute_bytes() const {
        size_t b = live.bytes() + mtp_kv.bytes();
        for (const auto& cp : checkpoints) b += cp.bytes();
        for (const auto& d : dsa_kv) b += d.bytes();
        return b;
    }
};

// Keep only complete, well-formed embedding spans strictly within [0, limit_pos).
inline std::vector<NcEmbedSpan> nc_filter_embed_spans(const std::vector<NcEmbedSpan>& spans, int limit_pos) {
    std::vector<NcEmbedSpan> out;
    if (limit_pos <= 0) return out;
    for (const auto& s : spans) {
        if (s.toks > 0 && s.start >= 0 && s.start <= limit_pos - s.toks) {
            out.push_back(s);
        }
    }
    return out;
}

// Compute the safe prefix match length in [0, min(cand_tokens.size(), max_match)]
// between a candidate sequence and an incoming request:
//   - requires exact token equality and rejects -1 gap markers;
//   - requires every -2 embedding sentinel in [0, limit) to be covered by an
//     identical NcEmbedSpan (start, toks, key) in both cand_spans and *req_spans;
//   - clamps out of the middle of any embedding span in either sequence.
inline int nc_embed_safe_limit(const std::vector<int>& cand_tokens,
                               const std::vector<NcEmbedSpan>& cand_spans,
                               const int* req_tokens,
                               int max_match,
                               const std::vector<NcEmbedSpan>* req_spans) {
    if (!req_tokens || max_match <= 0 || cand_tokens.empty()) return 0;
    int limit = std::min<int>((int)cand_tokens.size(), max_match);
    int lcp = 0;
    while (lcp < limit) {
        const int ct = cand_tokens[(size_t)lcp];
        if (ct < 0 && ct != kNcEmbedTokenSentinel) break;
        if (ct != req_tokens[lcp]) break;
        ++lcp;
    }
    limit = lcp;

    for (int i = 0; i < limit; ++i) {
        if (cand_tokens[(size_t)i] != kNcEmbedTokenSentinel) continue;
        const NcEmbedSpan* cs = nullptr;
        for (const auto& s : cand_spans) {
            if (s.toks > 0 && i >= s.start && i < s.start + s.toks) {
                cs = &s;
                break;
            }
        }
        if (!cs) {
            limit = i;
            break;
        }
        if (!req_spans) {
            limit = cs->start;
            break;
        }
        bool found = false;
        for (const auto& rs : *req_spans) {
            if (rs == *cs) {
                found = true;
                break;
            }
        }
        if (!found || limit < cs->start + cs->toks) {
            limit = cs->start;
            break;
        }
        i = cs->start + cs->toks - 1;
    }

    if (req_spans) {
        for (const auto& rs : *req_spans) {
            if (rs.toks > 0 && limit > rs.start && limit < rs.start + rs.toks) {
                limit = rs.start;
            }
        }
    }
    return limit;
}

// Compute the host-RAM conversation cache budget in bytes.
//   requested_gib == 0 (or NaN): disabled (0 bytes).
//   requested_gib > 0: explicit budget in GiB.
//   requested_gib < 0 (auto): 25% of post-load MemAvailable above an 8 GiB reserve
//     floor, capped at 16 GiB (0 if <= 8 GiB free; 4 GiB fallback if MemAvailable
//     cannot be queried).
inline size_t nc_auto_conv_cache_bytes(double requested_gib, size_t avail_ram_bytes) {
    constexpr size_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    constexpr size_t kAutoReserveBytes = 8ULL * kGiB;
    constexpr size_t kAutoMaxBytes = 16ULL * kGiB;
    constexpr size_t kUnknownAvailFallbackBytes = 4ULL * kGiB;

    if (std::isnan(requested_gib) || requested_gib == 0.0) return 0;
    if (requested_gib > 0.0) {
        const double max_d = (double)(std::numeric_limits<size_t>::max() / 2);
        const double bytes_d = requested_gib * (double)kGiB;
        if (bytes_d >= max_d) return std::numeric_limits<size_t>::max() / 2;
        return (size_t)bytes_d;
    }
    if (avail_ram_bytes == std::numeric_limits<size_t>::max()) {
        return kUnknownAvailFallbackBytes;
    }
    if (avail_ram_bytes <= kAutoReserveBytes) return 0;
    return std::min<size_t>((avail_ram_bytes - kAutoReserveBytes) / 4u, kAutoMaxBytes);
}

class NcConvCache {
public:
    struct Match {
        int entry_idx = -1;  // index into entries_, or -1 if none
        int cp_idx = -1;     // -1 = entry.live, >= 0 = entry.checkpoints[cp_idx]
        int pos = 0;
    };

    void configure(size_t budget_bytes, size_t max_slots) {
        budget_bytes_ = budget_bytes;
        max_slots_ = max_slots;
        if (!enabled()) clear();
    }

    void clear() {
        entries_.clear();
        used_bytes_ = 0;
    }

    bool enabled() const { return budget_bytes_ > 0 && max_slots_ > 0; }
    size_t budget_bytes() const { return budget_bytes_; }
    size_t max_slots() const { return max_slots_; }
    size_t used_bytes() const { return used_bytes_; }
    size_t size() const { return entries_.size(); }
    const std::vector<NcParkedConversation>& entries() const { return entries_; }

    // Find the longest matching state (live or checkpoint) across all parked conversations.
    // On equal prefix length, prefers the most recently used conversation.
    Match find_best_match(const int* token_ids,
                          int max_match,
                          bool mtp_loaded,
                          const std::vector<NcEmbedSpan>* req_spans) const {
        Match best;
        uint64_t best_lru = 0;
        if (!token_ids || max_match <= 0) return best;

        auto consider = [&](int ei, int ci, const NcPrefixStateSnap& snap,
                            int max_kv_pos, int max_mtp_pos, uint64_t lru) {
            if (snap.pos <= 0 || snap.pos > max_match || snap.pos > max_kv_pos) return;
            if (snap.pos < best.pos || (snap.pos == best.pos && lru <= best_lru)) return;
            if ((int)snap.tokens.size() != snap.pos) return;
            if (mtp_loaded) {
                if (snap.mtp_pos < 0 || snap.mtp_pos > max_mtp_pos ||
                    (int)snap.mtp_tokens.size() != snap.mtp_pos) return;
            }
            if (nc_embed_safe_limit(snap.tokens, snap.embed_spans, token_ids, max_match, req_spans) >= snap.pos) {
                best.entry_idx = ei;
                best.cp_idx = ci;
                best.pos = snap.pos;
                best_lru = lru;
            }
        };

        for (size_t ei = 0; ei < entries_.size(); ++ei) {
            const auto& e = entries_[ei];
            const int kv_len = e.live.pos;
            const int mtp_len = mtp_loaded ? e.live.mtp_pos : 0;
            consider((int)ei, -1, e.live, kv_len, mtp_len, e.last_use);
            for (size_t ci = 0; ci < e.checkpoints.size(); ++ci) {
                consider((int)ei, (int)ci, e.checkpoints[ci], kv_len, mtp_len, e.last_use);
            }
        }
        return best;
    }

    // Pop and return entries_[idx] so callers can extract before parking the outgoing GPU state.
    NcParkedConversation extract(size_t idx) {
        NcParkedConversation out = std::move(entries_[idx]);
        used_bytes_ = (used_bytes_ >= out.total_bytes) ? (used_bytes_ - out.total_bytes) : 0;
        entries_.erase(entries_.begin() + (std::ptrdiff_t)idx);
        return out;
    }

    // Two-phase admission step 1: check budget and live RAM floor, evicting LRU entries
    // only when admitting `needed_bytes` can actually succeed.
    bool prepare_admit(size_t needed_bytes,
                       size_t live_avail_ram_bytes,
                       size_t ram_floor_bytes = (4ULL << 30)) {
        if (!enabled() || needed_bytes == 0 || needed_bytes > budget_bytes_) return false;

        const bool check_ram = (live_avail_ram_bytes != std::numeric_limits<size_t>::max());
        if (check_ram) {
            const size_t max_possible = (live_avail_ram_bytes <= std::numeric_limits<size_t>::max() - used_bytes_)
                ? (live_avail_ram_bytes + used_bytes_)
                : std::numeric_limits<size_t>::max();
            const size_t ram_need = (needed_bytes <= std::numeric_limits<size_t>::max() - ram_floor_bytes)
                ? (needed_bytes + ram_floor_bytes)
                : std::numeric_limits<size_t>::max();
            if (max_possible < ram_need) return false;
        }

        size_t freed = 0;
        auto ram_ok = [&]() -> bool {
            if (!check_ram) return true;
            const size_t cur_avail = (live_avail_ram_bytes <= std::numeric_limits<size_t>::max() - freed)
                ? (live_avail_ram_bytes + freed)
                : std::numeric_limits<size_t>::max();
            const size_t ram_need = (needed_bytes <= std::numeric_limits<size_t>::max() - ram_floor_bytes)
                ? (needed_bytes + ram_floor_bytes)
                : std::numeric_limits<size_t>::max();
            return cur_avail >= ram_need;
        };

        while (!entries_.empty() &&
               (entries_.size() >= max_slots_ || used_bytes_ + needed_bytes > budget_bytes_ || !ram_ok())) {
            size_t victim = 0;
            for (size_t i = 1; i < entries_.size(); ++i) {
                if (entries_[i].last_use < entries_[victim].last_use) victim = i;
            }
            const size_t vb = entries_[victim].total_bytes;
            used_bytes_ = (used_bytes_ >= vb) ? (used_bytes_ - vb) : 0;
            freed += vb;
            entries_.erase(entries_.begin() + (std::ptrdiff_t)victim);
        }
        return (entries_.size() < max_slots_) && (used_bytes_ + needed_bytes <= budget_bytes_) && ram_ok();
    }

    // Two-phase admission step 2: commit a fully populated parked conversation.
    void commit_admit(NcParkedConversation&& conv) {
        if (conv.total_bytes == 0) conv.total_bytes = conv.compute_bytes();
        conv.last_use = ++lru_clock_;
        used_bytes_ += conv.total_bytes;
        entries_.push_back(std::move(conv));
    }

private:
    size_t budget_bytes_ = 0;
    size_t max_slots_ = 0;
    size_t used_bytes_ = 0;
    uint64_t lru_clock_ = 0;
    std::vector<NcParkedConversation> entries_;
};

}  // namespace strata::nemochonk
