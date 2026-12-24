// engine/src/nemochonk/sycl/nc_elastic_sycl.hpp - Elastic VRAM (CUDA VMM) is not
// available on the SYCL / Level Zero backend.  This no-op replacement keeps the
// non-elastic code paths compiling and makes --elastic fail cleanly.
#pragma once

#include <cstdint>
#include <utility>

namespace strata::nemochonk {

inline uint64_t nc_vmm_granularity(int) { return 0; }
inline uint64_t nc_vmm_chunk_new(int, uint64_t) { return 0; }
inline void nc_vmm_chunk_free(uint64_t) {}

class NcVmmRange {
public:
    NcVmmRange() = default;
    ~NcVmmRange() { release(); }
    NcVmmRange(const NcVmmRange&) = delete;
    NcVmmRange& operator=(const NcVmmRange&) = delete;
    NcVmmRange(NcVmmRange&&) noexcept {}
    NcVmmRange& operator=(NcVmmRange&&) noexcept { return *this; }

    bool reserve(int, uint64_t) { return false; }
    void release() {}
    uint8_t* base() const { return nullptr; }
    uint64_t granularity() const { return 0; }
    int64_t chunks() const { return 0; }
    bool mapped(int64_t) const { return false; }
    int64_t mapped_prefix() const { return 0; }
    uint64_t mapped_bytes() const { return 0; }
    uint64_t unmap(int64_t) { return 0; }
    template <class TakeFn>
    bool map_range(int64_t, int64_t, TakeFn&&) { return false; }
};

}  // namespace strata::nemochonk
