// Destructible cover. The generator always emits pristine props; every runtime change is one sparse
// record here, re-applied when a cell streams back in and saved with the game.
#pragma once
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "world/world.h"

namespace aether {

enum class DamageStage : uint8_t { Intact, Damaged, Destroyed };

// Thresholds shared with InstArchetype() in shaders/instance.hlsli, which swaps the archetype to the matching variant.
constexpr uint8_t kDamageStage1 = 85, kDamageStage2 = 200;
inline DamageStage stageOf(uint8_t d) { return d >= kDamageStage2 ? DamageStage::Destroyed : (d >= kDamageStage1 ? DamageStage::Damaged : DamageStage::Intact); }

struct DamageResult {
    uint8_t damage = 0;
    DamageStage before = DamageStage::Intact, after = DamageStage::Intact;
    bool changedStage() const { return before != after; }
};

class DamageJournal {
public:
    // `energy` is in joules; `toughness` is the energy that destroys a prop outright.
    DamageResult hit(CellKey cell, uint32_t localIndex, float energy, float toughness);
    // Writes journalled damage into a freshly generated payload.
    void apply(CellPayload& payload) const;
    uint8_t damageAt(CellKey cell, uint32_t localIndex) const;
    size_t records() const;

private:
    std::unordered_map<CellKey, std::unordered_map<uint32_t, uint8_t>, CellKeyHash> cells_;
};

// Hitscan against the destructible instances of a payload. Returns the local index or -1.
int raycastCover(const CellPayload& payload, Vec3 originCellSpace, Vec3 dir, float maxDist, float& hitDist);

}  // namespace aether
