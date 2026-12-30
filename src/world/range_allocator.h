// Sub-allocator for the persistent instance buffer. Offsets and sizes are in instances, rounded to the
// cull batch size so a cell's batches never share a workgroup with another cell.
#pragma once
#include <cstdint>
#include <iterator>
#include <map>

namespace aether {

class RangeAllocator {
public:
    static constexpr uint32_t kInvalid = 0xffffffffu;

    RangeAllocator(uint32_t capacity, uint32_t granularity) : capacity_(capacity), gran_(granularity) { free_[0] = capacity; }

    uint32_t allocate(uint32_t count) {
        uint32_t need = roundUp(count);
        if (need == 0) return kInvalid;
        auto best = free_.end();  // best fit keeps large holes for structure cells
        for (auto it = free_.begin(); it != free_.end(); ++it)
            if (it->second >= need && (best == free_.end() || it->second < best->second)) best = it;
        if (best == free_.end()) return kInvalid;
        uint32_t off = best->first, size = best->second;
        free_.erase(best);
        if (size > need) free_[off + need] = size - need;
        used_ += need;
        return off;
    }

    void release(uint32_t offset, uint32_t count) {
        uint32_t size = roundUp(count);
        used_ -= size;
        auto next = free_.lower_bound(offset);
        if (next != free_.begin()) {
            auto prev = std::prev(next);
            if (prev->first + prev->second == offset) {
                offset = prev->first;
                size += prev->second;
                free_.erase(prev);
            }
        }
        if (next != free_.end() && offset + size == next->first) {
            size += next->second;
            free_.erase(next);
        }
        free_[offset] = size;
    }

    uint32_t used() const { return used_; }
    uint32_t capacity() const { return capacity_; }
    size_t holes() const { return free_.size(); }
    uint32_t largestFree() const {
        uint32_t m = 0;
        for (const auto& f : free_) m = f.second > m ? f.second : m;
        return m;
    }

private:
    uint32_t roundUp(uint32_t n) const { return (n + gran_ - 1) / gran_ * gran_; }
    std::map<uint32_t, uint32_t> free_;
    uint32_t capacity_, gran_, used_ = 0;
};

}  // namespace aether
