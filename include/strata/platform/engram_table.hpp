// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// include/strata/platform/engram_table.hpp - where an Engram (per-layer n-gram embedding) table lives in host memory.
//
// The table (`per_layer_token_embd.weight`: DeepSeek-V4.1's, about 110 GB at IQ4_NL; Qwen 4's, 11.5 to 41 GB) is
// read by the CPU a row at a time (a row is 64 to 512 bytes) through the GGUF's read-only file mapping, and never
// goes to VRAM.  A file mapping's pages are the page cache: every process that maps the same table file shares one
// copy, so two engines started with the same `--ple` table hold it once.  Placement says how those pages are kept:
//
//   mmap  demand paging from the drive, read-ahead off (MADV_RANDOM: a row read faults one page, not a window of
//         them, so a cold table does not fill the RAM with rows nobody asked for).  The kernel takes the pages back
//         under memory pressure.  For a table larger than the RAM can spare.
//   ram   the same mapping, read into the page cache in the background from the start (MADV_POPULATE_READ, else
//         a read of each page), so the first tokens do not wait on the drive.  Still reclaimable.
//   lock  `ram`, then mlock: the pages cannot be taken back (needs `ulimit -l` at least the table's size).
//   auto  `ram` when MemAvailable holds the table and a reserve beside it, else `mmap`.
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

namespace strata::platform {

enum class EngramPlacement { Auto, Mmap, Ram, Lock };

/// "auto", "mmap", "ram" (also "ssd" for mmap, "resident" for ram), "lock"; false for anything else.
bool parse_engram_placement(const std::string& s, EngramPlacement& out);
const char* engram_placement_name(EngramPlacement p);

/// auto's choice: Ram when `available` (MemAvailable) holds `bytes` and `reserve` beside them, else Mmap.  Any
/// other placement is returned as it is.
EngramPlacement resolve_engram_placement(EngramPlacement asked, uint64_t bytes, uint64_t available,
                                         uint64_t reserve = 16ull << 30);

/// The table's pages in RAM now (mincore over the page-aligned range); UINT64_MAX when it cannot be read.
uint64_t resident_bytes(const void* p, uint64_t bytes);

/// One table's placement: applied by place(), the background read stopped and the lock released by the destructor.
class EngramTable {
public:
    EngramTable() = default;
    ~EngramTable();
    EngramTable(const EngramTable&) = delete;
    EngramTable& operator=(const EngramTable&) = delete;

    /// Applies `asked` to the `bytes` at `p` (inside a read-only file mapping).  `available`: MemAvailable for
    /// auto (UINT64_MAX when unknown: ram).  Returns the placement applied; `note` says what was done and any
    /// fallback (lock refused: ram).
    EngramPlacement place(const void* p, uint64_t bytes, EngramPlacement asked, uint64_t available, std::string& note);
    /// Waits for the background read (tests, and a caller that wants the table warm before it serves).
    void wait();
    bool populated() const { return done_.load(); }
    uint64_t bytes() const { return bytes_; }
    uint64_t resident() const { return resident_bytes(p_, bytes_); }
    EngramPlacement placement() const { return placed_; }
    /// Lock: whether mlock took the pages (read once populated() is true; false: they stay as ram).
    bool locked() const { return done_.load() && locked_; }

private:
    const uint8_t* p_ = nullptr;
    uint64_t bytes_ = 0;
    EngramPlacement placed_ = EngramPlacement::Mmap;
    bool locked_ = false;
    std::atomic<bool> stop_{false}, done_{false};
    std::thread reader_;
};

}  // namespace strata::platform
