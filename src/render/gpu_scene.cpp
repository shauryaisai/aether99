#include "render/gpu_scene.h"

#include <algorithm>
#include <cmath>

#include "world/damage.h"

namespace aether {

using gpu::GpuCell;
using gpu::GpuCullBatch;
using gpu::GpuInstance;

namespace {
constexpr size_t kStagingBytes = 4u << 20;
constexpr uint32_t kMaxBatches = 65536;
constexpr float kFadeSeconds = 0.6f;
}  // namespace

GpuScene::GpuScene(rhi::Device& dev, uint32_t capacity, uint32_t maxCells)
    : dev_(dev), alloc_(capacity, AE_CULL_GROUP), dynamicBase_(capacity), maxCells_(maxCells) {
    instances_ = dev_.createBuffer("instances", (capacity + kMaxDynamic) * sizeof(GpuInstance), false);
    for (uint32_t i = 0; i < rhi::kFramesInFlight; ++i) {
        staging_[i] = dev_.createBuffer("instance staging", kStagingBytes, true);
        cellBuf_[i] = dev_.createBuffer("cell table", (maxCells + kMaxDynamic) * sizeof(GpuCell), true);
        batchBuf_[i] = dev_.createBuffer("cull batches", kMaxBatches * sizeof(GpuCullBatch), true);
    }
    freeIds_.reserve(maxCells);
    for (uint32_t i = maxCells; i-- > 0;) freeIds_.push_back(i);
}

GpuScene::~GpuScene() {
    dev_.destroy(instances_);
    for (uint32_t i = 0; i < rhi::kFramesInFlight; ++i) {
        dev_.destroy(staging_[i]);
        dev_.destroy(cellBuf_[i]);
        dev_.destroy(batchBuf_[i]);
    }
}

bool GpuScene::commit(std::shared_ptr<CellPayload> p) {
    ResidentCell c;
    c.payload = std::move(p);
    const uint32_t n = static_cast<uint32_t>(c.payload->instances.size());
    if (freeIds_.size() < c.payload->groups.size()) return false;
    if (n) {
        c.base = alloc_.allocate(n);
        if (c.base == RangeAllocator::kInvalid) return false;
        pending_.push_back({c.base, c.payload->instances});
    }
    for (size_t i = 0; i < c.payload->groups.size(); ++i) {
        c.cellIds.push_back(freeIds_.back());
        freeIds_.pop_back();
    }
    resident_ += n;
    cells_[c.payload->key] = std::move(c);
    return true;
}

void GpuScene::release(CellKey key) {
    auto it = cells_.find(key);
    if (it == cells_.end()) return;
    const uint32_t n = static_cast<uint32_t>(it->second.payload->instances.size());
    resident_ -= n;
    // Frames in flight may still read the range, so it returns to the pool a little later.
    retired_.push_back({it->second.base, n, std::move(it->second.cellIds), static_cast<int>(rhi::kFramesInFlight)});
    cells_.erase(it);
}

void GpuScene::update(DVec3 camera, double time, float dt, float realDt, const std::vector<DynamicObject>& dynamics, bool instantFade) {
    camera_ = camera;
    time_ = time;
    for (Retired& r : retired_) --r.framesLeft;
    while (!retired_.empty() && retired_.front().framesLeft < 0) {
        Retired& r = retired_.front();
        if (r.count) alloc_.release(r.base, r.count);
        freeIds_.insert(freeIds_.end(), r.ids.begin(), r.ids.end());
        retired_.pop_front();
    }
    GpuCell* out = cellBuf_[dev_.frameSlot()].as<GpuCell>();
    for (auto& [key, c] : cells_) {
        const double ox = static_cast<double>(key.x) * kCellSize, oy = static_cast<double>(key.y) * kCellSize;
        const Vec3 origin{static_cast<float>(ox - camera.x), static_cast<float>(oy - camera.y), static_cast<float>(-camera.z)};
        c.fade = instantFade ? 1.0f : std::min(1.0f, c.fade + realDt / kFadeSeconds);
        for (size_t g = 0; g < c.cellIds.size(); ++g) {
            const InstanceGroup& grp = c.payload->groups[g];
            GpuCell& gc = out[c.cellIds[g]];
            gc.originRel = origin;
            gc.fadeIn = c.fade;
            gc.animDir = grp.animDir;
            gc.animSpeed = grp.speed;
            gc.animLength = grp.length;
            gc.animAxisLo = grp.axisLo;
            // Double precision here is what keeps lanes smooth after hours of play.
            gc.animOffset = grp.length > 0 ? static_cast<float>(std::fmod(static_cast<double>(grp.speed) * time, static_cast<double>(grp.length))) : 0.0f;
            gc.animPrevOffset = gc.animOffset - grp.speed * dt;
        }
    }
    dynamicCount_ = std::min<uint32_t>(kMaxDynamic, static_cast<uint32_t>(dynamics.size()));
    dynamicBounds_.resize(dynamicCount_);
    Copy dyn{dynamicBase_, {}};
    for (uint32_t i = 0; i < dynamicCount_; ++i) {
        const DynamicObject& d = dynamics[i];
        GpuInstance inst{};
        inst.rotation = packQuat1010102(d.rotation);
        inst.scaleXY = floatToHalf(d.scale.x) | (static_cast<uint32_t>(floatToHalf(d.scale.y)) << 16);
        inst.scaleZArch = floatToHalf(d.scale.z) | (static_cast<uint32_t>(d.arch) << 16);
        auto enc = [](float v) { return static_cast<uint32_t>(std::sqrt(saturate(v)) * 255.0f + 0.5f); };
        uint32_t code = d.emissive > 0 ? static_cast<uint32_t>(std::clamp(128.5f + 16.0f * std::log2(d.emissive), 1.0f, 255.0f)) : 0u;
        inst.tintEmissive = enc(d.tint.x) | (enc(d.tint.y) << 8) | (enc(d.tint.z) << 16) | (code << 24);
        inst.state = packUnorm8x4(d.wetness, 0, d.phase, 0) | (static_cast<uint32_t>(AE_INST_TRAFFIC) << 24);
        dyn.data.push_back(inst);
        // Reuses the lane animation path: one private "lane" whose previous offset is last frame's displacement.
        GpuCell& gc = out[maxCells_ + i];
        const float len = length(d.moved);
        gc.originRel = {static_cast<float>(d.position.x - camera.x), static_cast<float>(d.position.y - camera.y), static_cast<float>(d.position.z - camera.z)};
        gc.fadeIn = 1;
        gc.animDir = len > 1e-6f ? d.moved / len : Vec3{0, 1, 0};
        gc.animSpeed = 0;
        gc.animLength = 64;
        gc.animAxisLo = -32;
        gc.animOffset = 0;
        gc.animPrevOffset = -len;
        const ArchInfo& info = archInfo(d.arch);
        const float r = length(info.half * d.scale) + length(info.center * d.scale);
        dynamicBounds_[i].lo = gc.originRel - Vec3{r, r, r};
        dynamicBounds_[i].hi = gc.originRel + Vec3{r, r, r};
    }
    if (dynamicCount_) pending_.push_front(std::move(dyn));
}

void GpuScene::recordUploads(VkCommandBuffer cmd) {
    rhi::Buffer& st = staging_[dev_.frameSlot()];
    std::vector<VkBufferCopy> copies;
    size_t used = 0;
    while (!pending_.empty()) {
        Copy& c = pending_.front();
        const size_t bytes = c.data.size() * sizeof(GpuInstance);
        if (used + bytes > kStagingBytes) break;
        std::memcpy(static_cast<uint8_t*>(st.mapped) + used, c.data.data(), bytes);
        copies.push_back({used, static_cast<VkDeviceSize>(c.dst) * sizeof(GpuInstance), bytes});
        used += bytes;
        pending_.pop_front();
    }
    if (!copies.empty()) vkCmdCopyBuffer(cmd, st.handle, instances_.handle, static_cast<uint32_t>(copies.size()), copies.data());
}

void GpuScene::uploadNow() {
    size_t total = 0;
    for (const Copy& c : pending_) total += c.data.size() * sizeof(GpuInstance);
    if (!total) return;
    rhi::Buffer st = dev_.createBuffer("bulk staging", total, true);
    std::vector<VkBufferCopy> copies;
    size_t used = 0;
    for (const Copy& c : pending_) {
        const size_t bytes = c.data.size() * sizeof(GpuInstance);
        std::memcpy(static_cast<uint8_t*>(st.mapped) + used, c.data.data(), bytes);
        copies.push_back({used, static_cast<VkDeviceSize>(c.dst) * sizeof(GpuInstance), bytes});
        used += bytes;
    }
    dev_.immediate([&](VkCommandBuffer cmd) { vkCmdCopyBuffer(cmd, st.handle, instances_.handle, static_cast<uint32_t>(copies.size()), copies.data()); });
    dev_.destroy(st);
    pending_.clear();
}

void GpuScene::buildBatches(const std::vector<CullViewDesc>& views, BatchRange out[AE_VIEW_COUNT]) {
    struct Item { uint32_t first, count, cell; Vec3 c, h; };
    std::vector<Item> items;
    items.reserve(cells_.size() * 2);
    for (const auto& [key, c] : cells_) {
        const Vec3 origin{static_cast<float>(static_cast<double>(key.x) * kCellSize - camera_.x), static_cast<float>(static_cast<double>(key.y) * kCellSize - camera_.y), static_cast<float>(-camera_.z)};
        for (size_t g = 0; g < c.cellIds.size(); ++g) {
            const InstanceGroup& grp = c.payload->groups[g];
            if (grp.count) items.push_back({c.base + grp.first, grp.count, c.cellIds[g], grp.bounds.center() + origin, grp.bounds.half()});
        }
    }
    for (uint32_t i = 0; i < dynamicCount_; ++i) items.push_back({dynamicBase_ + i, 1, maxCells_ + i, dynamicBounds_[i].center(), dynamicBounds_[i].half()});
    // unordered_map order depends on the library; sort so every run and platform submits the same stream.
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.first < b.first; });

    GpuCullBatch* b = batchBuf_[dev_.frameSlot()].as<GpuCullBatch>();
    uint32_t n = 0;
    for (uint32_t v = 0; v < AE_VIEW_COUNT; ++v) out[v] = {};
    for (const CullViewDesc& v : views) {
        out[v.view].first = n;
        for (const Item& it : items) {
            if (v.staticOnly && it.first >= dynamicBase_) continue;
            Vec3 d{std::max(std::fabs(it.c.x - v.eye.x) - it.h.x, 0.0f), std::max(std::fabs(it.c.y - v.eye.y) - it.h.y, 0.0f), std::max(std::fabs(it.c.z - v.eye.z) - it.h.z, 0.0f)};
            if (dot(d, d) > v.maxDistance * v.maxDistance) continue;
            if (!aabbInFrustum(v.frustum, it.c, it.h)) continue;
            for (uint32_t k = 0; k < it.count && n < kMaxBatches; k += AE_CULL_GROUP) b[n++] = {it.first + k, std::min<uint32_t>(AE_CULL_GROUP, it.count - k), it.cell, 0};
        }
        out[v.view].count = n - out[v.view].first;
    }
    batchTotal_ = n;
}

void GpuScene::setDamage(CellKey key, uint32_t i, uint8_t damage) {
    auto it = cells_.find(key);
    if (it == cells_.end() || i >= it->second.payload->instances.size()) return;
    GpuInstance& inst = it->second.payload->instances[i];
    inst.state = (inst.state & ~0xff00u) | (static_cast<uint32_t>(damage) << 8);
    pending_.push_back({it->second.base + i, {inst}});
}

float GpuScene::raycastOccluders(DVec3 o, Vec3 dir, float maxDist) const {
    float best = maxDist;
    for (const auto& [key, c] : cells_) {
        if (key.kind != CellKind::Shell && key.kind != CellKind::Structure) continue;
        const Vec3 origin{static_cast<float>(static_cast<double>(key.x) * kCellSize - o.x), static_cast<float>(static_cast<double>(key.y) * kCellSize - o.y), static_cast<float>(-o.z)};
        if (std::fabs(origin.x) > maxDist + 128 || std::fabs(origin.y) > maxDist + 128) continue;
        for (const GpuInstance& i : c.payload->instances) {
            const ArchInfo& a = archInfo(instanceArch(i));
            if (!(a.flags & AE_ARCH_OCCLUDER)) continue;  // occluders are unrotated boxes
            const Vec3 s{halfToFloat(static_cast<uint16_t>(i.scaleXY & 0xffff)), halfToFloat(static_cast<uint16_t>(i.scaleXY >> 16)), halfToFloat(static_cast<uint16_t>(i.scaleZArch & 0xffff))};
            const Vec3 ctr = i.position + origin + a.center * s, h = a.half * s;
            float t0 = 0, t1 = best;
            for (int k = 0; k < 3 && t0 <= t1; ++k) {
                if (std::fabs(dir[k]) < 1e-6f) { if (std::fabs(ctr[k]) > h[k]) t1 = -1; continue; }
                float a0 = (ctr[k] - h[k]) / dir[k], a1 = (ctr[k] + h[k]) / dir[k];
                t0 = std::max(t0, std::min(a0, a1));
                t1 = std::min(t1, std::max(a0, a1));
            }
            if (t0 <= t1 && t0 < best) best = t0;
        }
    }
    return best;
}

GpuScene::CoverHit GpuScene::raycastCover(DVec3 o, Vec3 dir, float maxDist) const {
    CoverHit best;
    best.distance = maxDist;
    for (const auto& [key, c] : cells_) {
        const Vec3 local{static_cast<float>(o.x - static_cast<double>(key.x) * kCellSize), static_cast<float>(o.y - static_cast<double>(key.y) * kCellSize), static_cast<float>(o.z)};
        if (std::fabs(local.x - 32) > maxDist + 48 || std::fabs(local.y - 32) > maxDist + 48) continue;
        float d = 0;
        const int i = aether::raycastCover(*c.payload, local, dir, best.distance, d);
        if (i >= 0) best = {key, i, d};
    }
    return best;
}

}  // namespace aether
