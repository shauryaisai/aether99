#include "render/planar_select.h"

#include <algorithm>
#include <cmath>

#include "core/rng.h"

namespace aether {

const char* planeRejectName(PlaneReject r) {
    static const char* n[] = {"active", "disabled", "camera below plane", "too far", "outside frustum", "coverage too small", "not top ranked"};
    return n[static_cast<int>(r)];
}

Mat4 reflectedViewProj(const Mat4& viewProj, Vec4 p) { return viewProj * reflection({p.x, p.y, p.z}, p.w); }

void croppedFrustum(const Mat4& m, const float ndc[4], Vec4 out[6]) {
    extractFrustum(m, out);
    auto row = [&](int r) { return Vec4{m.at(r, 0), m.at(r, 1), m.at(r, 2), m.at(r, 3)}; };
    Vec4 rx = row(0), ry = row(1), rw = row(3);
    auto plane = [&](Vec4 axis, float bound, float sign) {
        Vec4 p{sign * (axis.x - bound * rw.x), sign * (axis.y - bound * rw.y), sign * (axis.z - bound * rw.z), sign * (axis.w - bound * rw.w)};
        float l = length(Vec3{p.x, p.y, p.z});
        return Vec4{p.x / l, p.y / l, p.z / l, p.w / l};
    };
    out[0] = plane(rx, ndc[0], 1);
    out[1] = plane(rx, ndc[2], -1);
    out[2] = plane(ry, ndc[1], 1);
    out[3] = plane(ry, ndc[3], -1);
}

// Sutherland-Hodgman against the four side planes, the near plane and a far view-depth limit.
static std::vector<Vec4> clipRect(const PlaneRect& r, const Mat4& vp, const Mat4& view, float maxDepth) {
    std::vector<Vec4> poly;  // clip-space positions
    std::vector<float> depth;
    const float su[4] = {-1, 1, 1, -1}, sv[4] = {-1, -1, 1, 1};
    for (int i = 0; i < 4; ++i) {
        Vec3 p = r.center + r.axisU * (r.halfU * su[i]) + r.axisV * (r.halfV * sv[i]);
        poly.push_back(vp * Vec4{p.x, p.y, p.z, 1});
        depth.push_back((view * Vec4{p.x, p.y, p.z, 1}).z);
    }
    for (int plane = 0; plane < 6 && !poly.empty(); ++plane) {
        auto dist = [&](const Vec4& c, float d) {
            switch (plane) {
                case 0: return c.w + c.x;
                case 1: return c.w - c.x;
                case 2: return c.w + c.y;
                case 3: return c.w - c.y;
                case 4: return d - 0.05f;
                default: return maxDepth - d;
            }
        };
        std::vector<Vec4> op;
        std::vector<float> od;
        for (size_t i = 0; i < poly.size(); ++i) {
            size_t j = (i + 1) % poly.size();
            float a = dist(poly[i], depth[i]), b = dist(poly[j], depth[j]);
            if (a >= 0) { op.push_back(poly[i]); od.push_back(depth[i]); }
            if ((a >= 0) != (b >= 0)) {
                float t = a / (a - b);
                op.push_back({lerp(poly[i].x, poly[j].x, t), lerp(poly[i].y, poly[j].y, t), lerp(poly[i].z, poly[j].z, t), lerp(poly[i].w, poly[j].w, t)});
                od.push_back(lerp(depth[i], depth[j], t));
            }
        }
        poly.swap(op);
        depth.swap(od);
    }
    return poly;
}

std::vector<PlaneGroup> PlanarSelector::select(const std::vector<PlaneRect>& rects, const Mat4& vp, const Mat4& view, const CVars& cv, float dt) {
    // 1. Merge coplanar rectangles (within 2 cm and ~0.5 degrees): one render serves a whole boulevard.
    std::vector<PlaneGroup> groups;
    for (const PlaneRect& r : rects) {
        Vec3 n = r.normal();
        PlaneGroup* g = nullptr;
        for (PlaneGroup& c : groups)
            if (dot(n, {c.plane.x, c.plane.y, c.plane.z}) > 0.99996f && std::fabs(c.rects[0].worldD - r.worldD) < 0.02f) g = &c;
        if (!g) {
            groups.push_back({});
            g = &groups.back();
            g->plane = {n.x, n.y, n.z, -dot(n, r.center)};
            g->kind = r.kind;
            auto q = [](float v) { return static_cast<uint64_t>(static_cast<int64_t>(std::lround(v * 100.0f))); };
            g->id = hashCombine(hashCombine(q(n.x), q(n.y)), hashCombine(q(n.z), q(r.worldD)));
        }
        g->rects.push_back(r);
    }
    const Vec3 eye{0, 0, 0};
    for (PlaneGroup& g : groups) {
        // 2. Global gate.
        if (cv.planarEnable < 0.5f || cv.planarMaxActive < 0.5f) { g.reject = PlaneReject::Disabled; continue; }
        // 3. The mirror only exists from above.
        float side = dot({g.plane.x, g.plane.y, g.plane.z}, eye) + g.plane.w;
        if (side < 0.03f) { g.reject = PlaneReject::BelowPlane; continue; }
        // 4. Distance to the nearest point of any rectangle.
        g.distance = 1e30f;
        for (const PlaneRect& r : g.rects) {
            Vec3 d = eye - r.center;
            float u = std::clamp(dot(d, r.axisU), -r.halfU, r.halfU), v = std::clamp(dot(d, r.axisV), -r.halfV, r.halfV);
            g.distance = std::min(g.distance, length(eye - (r.center + r.axisU * u + r.axisV * v)));
        }
        if (g.distance > cv.planarMaxDistance) { g.reject = PlaneReject::TooFar; continue; }
        // 5. Clip to the frustum and to the distance at which the weight reaches zero.
        float b[4] = {1e30f, 1e30f, -1e30f, -1e30f};
        for (const PlaneRect& r : g.rects) {
            std::vector<Vec4> poly = clipRect(r, vp, view, cv.planarMaxDistance);
            float area = 0;
            for (size_t i = 0; i < poly.size(); ++i) {
                const Vec4 &p = poly[i], &q = poly[(i + 1) % poly.size()];
                float px = p.x / p.w, py = p.y / p.w, qx = q.x / q.w, qy = q.y / q.w;
                area += px * qy - qx * py;
                b[0] = std::min(b[0], px); b[1] = std::min(b[1], py);
                b[2] = std::max(b[2], px); b[3] = std::max(b[3], py);
            }
            g.coverage += std::fabs(area) * 0.5f / 4.0f;  // NDC area is 4
        }
        if (b[2] < b[0]) { g.reject = PlaneReject::OutsideFrustum; continue; }
        // 6. Minimum useful size.
        if (g.coverage < cv.planarMinCoverage) { g.reject = PlaneReject::TooSmall; continue; }
        const float margin = 0.05f;  // room for ripple distortion
        g.ndc[0] = std::max(b[0] - margin, -1.0f); g.ndc[1] = std::max(b[1] - margin, -1.0f);
        g.ndc[2] = std::min(b[2] + margin, 1.0f); g.ndc[3] = std::min(b[3] + margin, 1.0f);
    }
    // 7. Rank by coverage; the plane already on screen gets a 15% bonus so two similar planes do not trade
    //    places every frame.
    auto remembered = [&](uint64_t id) -> Memory* {
        for (Memory& m : memory_) if (m.id == id) return &m;
        return nullptr;
    };
    auto score = [&](const PlaneGroup& g) { return g.active() ? g.coverage * (remembered(g.id) ? 1.15f : 1.0f) : -1.0f; };
    std::stable_sort(groups.begin(), groups.end(), [&](const PlaneGroup& a, const PlaneGroup& b) { return score(a) > score(b); });
    const int maxActive = static_cast<int>(cv.planarMaxActive + 0.5f);
    std::vector<Memory> next;
    int n = 0;
    for (PlaneGroup& g : groups) {
        if (!g.active()) continue;
        if (n++ >= maxActive) { g.reject = PlaneReject::NotTopRanked; continue; }
        // 8. Fade in over a quarter second when a plane is promoted mid-play; instantly on the first frame.
        Memory* m = remembered(g.id);
        g.strength = memory_.empty() ? 1.0f : std::min(1.0f, (m ? m->strength : 0.0f) + dt * 4.0f);
        next.push_back({g.id, g.strength});
    }
    memory_ = next;
    std::stable_sort(groups.begin(), groups.end(), [](const PlaneGroup& a, const PlaneGroup& b) { return a.active() && !b.active(); });
    return groups;
}

void PlanarGovernor::feed(float ms, const CVars& cv) {
    if (suspend_ > 0) {
        if (--suspend_ == 0) { scale_ = cv.planarMinScale; ema_ = 0; over_ = 0; }
        return;
    }
    if (ms <= 0) return;
    ema_ = ema_ == 0 ? ms : lerp(ema_, ms, 0.2f);
    const float budget = cv.planarBudgetMs;
    if (ema_ > budget) {
        // Cost scales with area, so step towards the predicted scale but never by more than 8% per frame.
        float want = scale_ * std::sqrt(budget / ema_);
        scale_ = std::max({want, scale_ * 0.92f, cv.planarMinScale});
    } else if (ema_ < budget * 0.75f) {
        scale_ = std::min(scale_ + 0.005f, cv.planarScale);
    }
    scale_ = std::clamp(scale_, cv.planarMinScale, std::max(cv.planarScale, cv.planarMinScale));
    over_ = (scale_ <= cv.planarMinScale + 1e-4f && ema_ > 2.0f * budget) ? over_ + 1 : 0;
    if (over_ >= 8) { suspend_ = 120; over_ = 0; }
}

}  // namespace aether
