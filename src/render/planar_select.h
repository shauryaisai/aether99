// Decides which mirror planes are rendered this frame and at what cost. No Vulkan here: the gating rules
// in docs/04 are exactly this code and are unit-tested on the CPU.
#pragma once
#include <cstdint>
#include <vector>

#include "core/cvars.h"
#include "core/math.h"

namespace aether {

struct PlaneRect {
    Vec3 center;  // camera relative
    Vec3 axisU{1, 0, 0}, axisV{0, 1, 0};
    float halfU = 1, halfV = 1;
    float worldD = 0;  // dot(normal, world point), used to merge coplanar rectangles across cells
    uint32_t kind = 0;
    Vec3 normal() const { return cross(axisU, axisV); }
};

enum class PlaneReject : uint8_t { None, Disabled, BelowPlane, TooFar, OutsideFrustum, TooSmall, NotTopRanked };
const char* planeRejectName(PlaneReject r);

struct PlaneGroup {
    Vec4 plane;               // camera relative: dot(n, p) + w = 0
    uint64_t id = 0;          // stable across frames
    uint32_t kind = 0;
    std::vector<PlaneRect> rects;
    float coverage = 0;       // fraction of the screen
    float distance = 0;       // nearest point, metres
    float ndc[4] = {-1, -1, 1, 1};  // x0 y0 x1 y1 bounds of the visible part, with distortion margin
    float strength = 0;       // 0..1 activation ramp
    PlaneReject reject = PlaneReject::None;
    bool active() const { return reject == PlaneReject::None; }
};

class PlanarSelector {
public:
    // Returns every candidate group with its verdict; active groups come first, best score first.
    std::vector<PlaneGroup> select(const std::vector<PlaneRect>& rects, const Mat4& viewProj, const Mat4& view, const CVars& cv, float dt);
    void reset() { memory_.clear(); }  // after a camera cut the next plane starts at full strength

private:
    struct Memory { uint64_t id; float strength; };
    std::vector<Memory> memory_;
};

// Keeps the reflection pass inside r.Planar.BudgetMs by trading resolution, then switching to the
// SSR/probe fallback. Feed it the measured GPU time of the pass and its blur once per frame.
class PlanarGovernor {
public:
    void feed(float gpuMs, const CVars& cv);
    float scale() const { return scale_; }
    bool suspended() const { return suspend_ > 0; }
    void reset(float s) { scale_ = s; ema_ = 0; over_ = 0; suspend_ = 0; }

private:
    float scale_ = 0.5f;
    float ema_ = 0;
    int over_ = 0;
    int suspend_ = 0;
};

// Mirrored view: world -> clip through the reflection about `plane`.
Mat4 reflectedViewProj(const Mat4& viewProj, Vec4 plane);
// Frustum of `viewProj` narrowed to an NDC rectangle, used to cull and scissor the mirrored view.
void croppedFrustum(const Mat4& viewProj, const float ndc[4], Vec4 out[6]);

}  // namespace aether
