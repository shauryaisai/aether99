#include "world/damage.h"

#include <algorithm>

namespace aether {

DamageResult DamageJournal::hit(CellKey cell, uint32_t idx, float energy, float toughness) {
    uint8_t& d = cells_[cell][idx];
    DamageResult r;
    r.before = stageOf(d);
    float next = static_cast<float>(d) + 255.0f * std::max(0.0f, energy) / std::max(1.0f, toughness);
    d = static_cast<uint8_t>(std::min(next, 255.0f));
    r.damage = d;
    r.after = stageOf(d);
    return r;
}

void DamageJournal::apply(CellPayload& p) const {
    auto it = cells_.find(p.key);
    if (it == cells_.end()) return;
    for (const auto& [idx, dmg] : it->second)
        if (idx < p.instances.size()) p.instances[idx].state = (p.instances[idx].state & ~0xff00u) | (static_cast<uint32_t>(dmg) << 8);
}

uint8_t DamageJournal::damageAt(CellKey cell, uint32_t idx) const {
    auto it = cells_.find(cell);
    if (it == cells_.end()) return 0;
    auto j = it->second.find(idx);
    return j == it->second.end() ? 0 : j->second;
}

size_t DamageJournal::records() const {
    size_t n = 0;
    for (const auto& c : cells_) n += c.second.size();
    return n;
}

int raycastCover(const CellPayload& p, Vec3 o, Vec3 dir, float maxDist, float& hitDist) {
    int best = -1;
    hitDist = maxDist;
    for (size_t i = 0; i < p.instances.size(); ++i) {
        const auto& inst = p.instances[i];
        const ArchInfo& info = archInfo(instanceArch(inst));
        if (!(info.flags & AE_ARCH_DAMAGE)) continue;
        if (stageOf(static_cast<uint8_t>(inst.state >> 8)) == DamageStage::Destroyed) continue;  // rubble no longer blocks
        Quat q = unpackQuat1010102(inst.rotation);
        Quat inv{-q.x, -q.y, -q.z, q.w};
        Vec3 lo = rotate(inv, o - inst.position) - info.center, ld = rotate(inv, dir);
        float t0 = 0, t1 = hitDist;
        bool miss = false;
        for (int k = 0; k < 3 && !miss; ++k) {
            if (std::fabs(ld[k]) < 1e-7f) {
                miss = std::fabs(lo[k]) > info.half[k];
                continue;
            }
            float a = (-info.half[k] - lo[k]) / ld[k], b = (info.half[k] - lo[k]) / ld[k];
            t0 = std::max(t0, std::min(a, b));
            t1 = std::min(t1, std::max(a, b));
            miss = t0 > t1;
        }
        if (!miss && t0 < hitDist) {
            hitDist = t0;
            best = static_cast<int>(i);
        }
    }
    return best;
}

}  // namespace aether
