// GPU-resident world. Receives cells from the StreamingManager, owns the persistent instance buffer and
// builds the per-frame cell table and per-view cull batches. CPU cost is per cell, never per instance.
#pragma once
#include <deque>
#include <memory>
#include <unordered_map>
#include <vector>

#include "rhi/device.h"
#include "world/range_allocator.h"
#include "world/streaming.h"

namespace aether {

struct DVec3 { double x = 0, y = 0, z = 0; };

// Vehicles, patrol craft and anything else the simulation moves freely.
struct DynamicObject {
    int arch = 0;
    DVec3 position;
    Vec3 moved;          // displacement since the previous frame, for motion vectors
    Quat rotation;
    Vec3 scale{1, 1, 1};
    Vec3 tint{1, 1, 1};
    float emissive = 1, wetness = 1, phase = 0;
};

struct ResidentCell {
    std::shared_ptr<CellPayload> payload;
    uint32_t base = 0;                  // first instance in the GPU buffer
    std::vector<uint32_t> cellIds;      // one GpuCell slot per instance group
    float fade = 0;                     // 0..1 since it streamed in
};

struct CullViewDesc {
    uint32_t view = 0;                  // AE_VIEW_*
    Vec4 frustum[6];
    Vec3 eye;
    float maxDistance = 1e9f;
    bool staticOnly = false;
};
struct BatchRange { uint32_t first = 0, count = 0; };

class GpuScene : public IStreamSink {
public:
    static constexpr uint32_t kMaxDynamic = 64;

    GpuScene(rhi::Device& dev, uint32_t instanceCapacity, uint32_t maxCells);
    ~GpuScene() override;

    bool commit(std::shared_ptr<CellPayload> payload) override;
    void release(CellKey key) override;

    // Call once per frame after beginFrame(): retires freed ranges and rebuilds the cell table. `dt` is world
    // time, `realDt` wall-clock time: cells must finish fading in while the world is paused.
    void update(DVec3 camera, double time, float dt, float realDt, const std::vector<DynamicObject>& dynamics, bool instantFade);
    void recordUploads(VkCommandBuffer cmd);
    void uploadNow();  // blocking, for loading screens and offline renders
    void buildBatches(const std::vector<CullViewDesc>& views, BatchRange out[AE_VIEW_COUNT]);

    // Runtime damage: patches the 32-byte instance in place, no cell rebuild.
    void setDamage(CellKey key, uint32_t localIndex, uint8_t damage);

    // Nearest distance along dir to a tower or podium. Sizes the probe's parallax box.
    float raycastOccluders(DVec3 origin, Vec3 dir, float maxDist) const;

    // Hitscan against destructible cover in every resident cell. index is -1 when nothing was hit.
    struct CoverHit { CellKey cell; int index = -1; float distance = 0; };
    CoverHit raycastCover(DVec3 origin, Vec3 dir, float maxDist) const;

    const std::unordered_map<CellKey, ResidentCell, CellKeyHash>& cells() const { return cells_; }
    uint32_t residentInstances() const { return resident_; }
    uint32_t allocatedInstances() const { return alloc_.used(); }
    uint32_t batchCount() const { return batchTotal_; }
    const rhi::Buffer& instances() const { return instances_; }
    const rhi::Buffer& cellBuffer() const { return cellBuf_[dev_.frameSlot()]; }
    const rhi::Buffer& batchBuffer() const { return batchBuf_[dev_.frameSlot()]; }

private:
    struct Copy { uint32_t dst; std::vector<gpu::GpuInstance> data; };
    struct Retired { uint32_t base, count; std::vector<uint32_t> ids; int framesLeft; };
    rhi::Device& dev_;
    RangeAllocator alloc_;
    uint32_t dynamicBase_, maxCells_, resident_ = 0, batchTotal_ = 0;
    std::vector<uint32_t> freeIds_;
    std::unordered_map<CellKey, ResidentCell, CellKeyHash> cells_;
    std::deque<Copy> pending_;
    std::deque<Retired> retired_;
    rhi::Buffer instances_, staging_[rhi::kFramesInFlight], cellBuf_[rhi::kFramesInFlight], batchBuf_[rhi::kFramesInFlight];
    DVec3 camera_;
    double time_ = 0;
    uint32_t dynamicCount_ = 0;
    std::vector<AABB> dynamicBounds_;
};

}  // namespace aether
