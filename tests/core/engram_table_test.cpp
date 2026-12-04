// SPDX-FileCopyrightText: 2026 Jumbomuffin777 and the XeMaya contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// engram_table_test: the Engram table's placement (strata/platform/engram_table.hpp) on a scratch file's mapping.
// Linux: the page counts come from mincore; elsewhere only the parsing and the auto rule are checked.

#include "strata/platform/engram_table.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

using namespace strata::platform;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-74s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("engram_table_test\n");
    EngramPlacement p{};
    check(parse_engram_placement("auto", p) && p == EngramPlacement::Auto, "auto parses");
    check(parse_engram_placement("ssd", p) && p == EngramPlacement::Mmap, "ssd is mmap");
    check(parse_engram_placement("ram", p) && p == EngramPlacement::Ram, "ram parses");
    check(parse_engram_placement("lock", p) && p == EngramPlacement::Lock, "lock parses");
    check(!parse_engram_placement("vram", p), "vram is refused (the table never goes to the GPU)");
    const uint64_t G = 1ull << 30;
    check(resolve_engram_placement(EngramPlacement::Auto, 22 * G, 100 * G) == EngramPlacement::Ram,
          "auto: a 22 GB table with 100 GB available is ram");
    check(resolve_engram_placement(EngramPlacement::Auto, 103 * G, 100 * G) == EngramPlacement::Mmap,
          "auto: a 103 GB table with 100 GB available is mmap");
    check(resolve_engram_placement(EngramPlacement::Auto, 90 * G, 100 * G) == EngramPlacement::Mmap,
          "auto: 90 GB of 100 leaves less than the 16 GB reserve: mmap");
    check(resolve_engram_placement(EngramPlacement::Ram, 103 * G, 100 * G) == EngramPlacement::Ram,
          "an explicit placement is kept");
#if !defined(_WIN32)
    char path[] = "strata-engram-table-XXXXXX";   // the working directory: /tmp is often tmpfs, which cannot drop pages
    const int fd = mkstemp(path);
    if (fd < 0) { std::printf("  no scratch file: skipped\n"); return 77; }
    const size_t bytes = 48u << 20;
    std::vector<char> chunk(1u << 20, 7);
    for (size_t at = 0; at < bytes; at += chunk.size()) (void) !write(fd, chunk.data(), chunk.size());
    (void) fsync(fd);
    void* map = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    check(map != MAP_FAILED, "the scratch table maps");
    // the table's rows start part-way into the file, as a GGUF tensor does
    const uint8_t* table = (const uint8_t*) map + 4096 + 96;
    const uint64_t n = bytes - 4096 - 96;
    {
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        EngramTable t;
        std::string note;
        check(t.place(table, n, EngramPlacement::Mmap, UINT64_MAX, note) == EngramPlacement::Mmap && t.populated(),
              "mmap: nothing read in advance");
        const uint64_t r = t.resident();
        if (r != UINT64_MAX && r >= n / 2)   // the file system kept the pages (tmpfs, or a cache that ignores the advice)
            std::printf("  mmap: the file system kept the scratch file's pages (%llu KiB): not checked\n",
                        (unsigned long long) (r >> 10));
        else
            check(r != UINT64_MAX, "mmap: the dropped table is mostly not resident (" + std::to_string(r >> 10) +
                  " KiB)");
        volatile uint8_t v = table[10u << 20];
        (void) v;
        check(t.resident() >= r, "a row read faults its page in");
    }
    {
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        EngramTable t;
        std::string note;
        check(t.place(table, n, EngramPlacement::Auto, 1ull << 40, note) == EngramPlacement::Ram,
              "auto with room: ram (" + note + ")");
        t.wait();
        check(t.populated() && t.resident() == n, "ram: the whole table resident once read (" +
              std::to_string(t.resident() >> 20) + " of " + std::to_string(n >> 20) + " MiB)");
    }
    {
        EngramTable t;
        std::string note;
        t.place(table, n, EngramPlacement::Lock, UINT64_MAX, note);
        t.wait();
        std::printf("  lock: %s\n", t.locked() ? "mlock took the pages" : "mlock refused (ulimit -l): kept as ram");
        check(t.resident() == n, "lock: the whole table resident");
    }
    munmap(map, bytes);
    close(fd);
    unlink(path);
#endif
    std::printf(g_fail ? "engram_table_test: %d failed\n" : "engram_table_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
