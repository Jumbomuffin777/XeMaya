// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// src/platform/engram_table.cpp - include/strata/platform/engram_table.hpp.

#include "strata/platform/engram_table.hpp"

#include <algorithm>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22   // Linux 5.14; older kernels refuse it (EINVAL) and each page is read instead
#endif

namespace strata::platform {

namespace {
uint64_t page_size() {
#if defined(_WIN32)
    return 4096;
#else
    const long s = sysconf(_SC_PAGESIZE);
    return s > 0 ? (uint64_t) s : 4096;
#endif
}
// [p, p + bytes) widened to whole pages
void page_range(const void* p, uint64_t bytes, uintptr_t& a, uintptr_t& b) {
    const uint64_t ps = page_size();
    a = (uintptr_t) p & ~(uintptr_t) (ps - 1);
    b = ((uintptr_t) p + bytes + ps - 1) & ~(uintptr_t) (ps - 1);
}
}  // namespace

bool parse_engram_placement(const std::string& s, EngramPlacement& out) {
    if (s == "auto") out = EngramPlacement::Auto;
    else if (s == "mmap" || s == "ssd") out = EngramPlacement::Mmap;
    else if (s == "ram" || s == "resident") out = EngramPlacement::Ram;
    else if (s == "lock") out = EngramPlacement::Lock;
    else return false;
    return true;
}

const char* engram_placement_name(EngramPlacement p) {
    switch (p) {
        case EngramPlacement::Auto: return "auto";
        case EngramPlacement::Mmap: return "mmap";
        case EngramPlacement::Ram: return "ram";
        case EngramPlacement::Lock: return "lock";
    }
    return "?";
}

EngramPlacement resolve_engram_placement(EngramPlacement asked, uint64_t bytes, uint64_t available, uint64_t reserve) {
    if (asked != EngramPlacement::Auto) return asked;
    if (available == UINT64_MAX) return EngramPlacement::Ram;
    return available >= bytes && available - bytes >= reserve ? EngramPlacement::Ram : EngramPlacement::Mmap;
}

uint64_t resident_bytes(const void* p, uint64_t bytes) {
#if defined(_WIN32)
    (void) p; (void) bytes;
    return UINT64_MAX;
#else
    if (p == nullptr || bytes == 0) return 0;
    uintptr_t a = 0, b = 0;
    page_range(p, bytes, a, b);
    const uint64_t ps = page_size();
    constexpr uint64_t kStep = 1ull << 30;   // a GiB of pages at a time: the vector stays 256 K entries
    std::vector<unsigned char> vec;
    uint64_t pages = 0;
    for (uintptr_t at = a; at < b; at += (uintptr_t) kStep) {
        const uint64_t n = std::min<uint64_t>(kStep, (uint64_t) (b - at));
        vec.resize((size_t) ((n + ps - 1) / ps));
        if (mincore((void*) at, (size_t) n, vec.data()) != 0) return UINT64_MAX;
        for (unsigned char c : vec) pages += c & 1;
    }
    return std::min<uint64_t>(pages * ps, bytes);
#endif
}

EngramTable::~EngramTable() {
    stop_ = true;
    if (reader_.joinable()) reader_.join();
#if !defined(_WIN32)
    if (locked_) {
        uintptr_t a = 0, b = 0;
        page_range(p_, bytes_, a, b);
        (void) munlock((void*) a, (size_t) (b - a));
    }
#endif
}

void EngramTable::wait() {
    if (reader_.joinable()) reader_.join();
}

EngramPlacement EngramTable::place(const void* p, uint64_t bytes, EngramPlacement asked, uint64_t available,
                                   std::string& note) {
    p_ = (const uint8_t*) p;
    bytes_ = bytes;
    placed_ = resolve_engram_placement(asked, bytes, available);
    note.clear();
    if (asked == EngramPlacement::Auto)
        note = std::string("auto: ") + (placed_ == EngramPlacement::Ram ? "the RAM holds it" : "the RAM cannot spare it");
#if defined(_WIN32)
    // Windows: the mapping as it is (the memory manager pages it); no read-ahead advice or background read here
    placed_ = EngramPlacement::Mmap;
    note += std::string(note.empty() ? "" : "; ") + "Windows: demand-paged";
    done_ = true;
    return placed_;
#else
    if (p == nullptr || bytes == 0) { done_ = true; return placed_; }
    uintptr_t a = 0, b = 0;
    page_range(p, bytes, a, b);
    // a row read faults its own page only, whatever the placement: the rows a token reads are spread over the table
    (void) madvise((void*) a, (size_t) (b - a), MADV_RANDOM);
    if (placed_ == EngramPlacement::Mmap) { done_ = true; return placed_; }
    const bool lock = placed_ == EngramPlacement::Lock;
    reader_ = std::thread([this, a, b, lock] {
        constexpr uintptr_t kChunk = 256u << 20;   // stop() is seen within one chunk
        const uint64_t ps = page_size();
        for (uintptr_t at = a; at < b && !stop_.load(); at += kChunk) {
            const size_t n = (size_t) std::min<uintptr_t>(kChunk, b - at);
            if (madvise((void*) at, n, MADV_POPULATE_READ) != 0) {   // an older kernel: each page read once
                volatile uint8_t sink = 0;
                for (uintptr_t q = at; q < at + n; q += (uintptr_t) ps) sink = sink + *(const volatile uint8_t*) q;
                (void) sink;
            }
        }
        if (lock && !stop_.load()) locked_ = mlock((void*) a, (size_t) (b - a)) == 0;
        done_ = true;
    });
    note += std::string(note.empty() ? "" : "; ") + "read into RAM in the background" +
            (lock ? ", then locked (mlock; if refused, kept as ram)" : "");
    return placed_;
#endif
}

}  // namespace strata::platform
