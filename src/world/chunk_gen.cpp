#include <cmath>

#include "core/rng.h"
#include "world/photometry.h"
#include "world/world.h"

namespace aether {

namespace {

using gpu::GpuInstance;

enum class ChunkType { Boulevard, Intersection, CrossStreet, Trench, Plaza, Towers, Dock };

// Street-section dimensions, metres from the chunk's west edge.
constexpr float kRoadLo = 19, kRoadHi = 45, kWalkLo = 11, kWalkHi = 53;
constexpr float kCrossLo = 24, kCrossHi = 40, kCrossWalkLo = 18, kCrossWalkHi = 46;
constexpr float kTrenchLo = 20, kTrenchHi = 44, kTrenchDepth = 18;
constexpr float kPlazaDrop = 0.45f;
constexpr float kDockHeight = 212;

// Independent RNG streams: editing one category never reshuffles another.
enum Stream : uint64_t { SPlan = 1, STower, SFacade, SStreet, SCrowd, STraffic, SAerial, STrench, SBridge };

int imod(int a, int m) { int r = a % m; return r < 0 ? r + m : r; }

uint64_t cellSeed(const WorldDesc& w, int x, int y, uint64_t stream) {
    uint64_t h = hashCombine(w.seed, static_cast<uint64_t>(static_cast<uint32_t>(x)));
    h = hashCombine(h, static_cast<uint64_t>(static_cast<uint32_t>(y)));
    return hashCombine(h, stream);
}

ChunkType chunkType(int x, int y) {
    int mx = imod(x, 4), my = imod(y, 4);
    if (mx == 0) return my == 3 ? ChunkType::Intersection : ChunkType::Boulevard;
    if (mx == 2) return ChunkType::Trench;
    if (imod(x, 8) == 1 && imod(y, 8) == 2) return ChunkType::Plaza;
    if (imod(x, 8) == 3 && imod(y, 8) == 1) return ChunkType::Dock;
    if (my == 3) return ChunkType::CrossStreet;
    return ChunkType::Towers;
}

// sin/cos of a turn fraction from IEEE add/mul only, so packed rotations match on every libm.
void detSinCos(float turns, float& s, float& c) {
    float t = turns - std::floor(turns);
    int q = static_cast<int>(t * 4.0f) & 3;
    float a = (t - static_cast<float>(q) * 0.25f) * 2.0f * kPi;
    float a2 = a * a;
    float sn = a * (1.0f + a2 * (-1.0f / 6 + a2 * (1.0f / 120 + a2 * (-1.0f / 5040 + a2 / 362880))));
    float cs = 1.0f + a2 * (-0.5f + a2 * (1.0f / 24 + a2 * (-1.0f / 720 + a2 / 40320)));
    switch (q) {
        case 0: s = sn; c = cs; break;
        case 1: s = cs; c = -sn; break;
        case 2: s = -sn; c = -cs; break;
        default: s = -cs; c = sn; break;
    }
}
Quat yaw(float turns) { Quat q; detSinCos(turns * 0.5f, q.z, q.w); return q; }
Quat pitchX(float turns) { Quat q; detSinCos(turns * 0.5f, q.x, q.w); return q; }
Quat rollY(float turns) { Quat q; detSinCos(turns * 0.5f, q.y, q.w); return q; }

struct Look {
    Vec3 tint{1, 1, 1};
    float emissive = 1;
    float wet = 1;
    float phase = 0;
    uint32_t flags = 0;
};

// log2 from the exponent bits plus an atanh series, for the same reason as detSinCos.
float detLog2(float v) {
    uint32_t bits;
    std::memcpy(&bits, &v, 4);
    int exp = static_cast<int>((bits >> 23) & 0xff) - 127;
    bits = (bits & 0x7fffffu) | 0x3f800000u;
    float m;
    std::memcpy(&m, &bits, 4);  // 1 <= m < 2
    float z = (m - 1.0f) / (m + 1.0f), z2 = z * z;
    float ln = 2.0f * z * (1.0f + z2 * (1.0f / 3 + z2 * (1.0f / 5 + z2 * (1.0f / 7 + z2 / 9))));
    return static_cast<float>(exp) + ln * 1.44269504f;
}

uint32_t encodeEmissive(float scale) {  // log2 code; 128 is exactly 1.0
    if (scale <= 0) return 0;
    float code = 128.0f + 16.0f * detLog2(scale);
    return static_cast<uint32_t>(std::clamp(code + 0.5f, 1.0f, 255.0f));
}

class Emitter {
public:
    explicit Emitter(CellPayload& out) : out_(out) { out_.groups.push_back({}); }

    GpuInstance& add(Arch a, Vec3 p, Quat r, Vec3 s, const Look& l) {
        GpuInstance i;
        i.position = p;
        i.rotation = packQuat1010102(r);
        i.scaleXY = floatToHalf(s.x) | (static_cast<uint32_t>(floatToHalf(s.y)) << 16);
        i.scaleZArch = floatToHalf(s.z) | (static_cast<uint32_t>(a) << 16);
        auto enc = [](float v) { return static_cast<uint32_t>(std::sqrt(saturate(v)) * 255.0f + 0.5f); };
        i.tintEmissive = enc(l.tint.x) | (enc(l.tint.y) << 8) | (enc(l.tint.z) << 16) | (encodeEmissive(l.emissive) << 24);
        auto u8 = [](float v) { return static_cast<uint32_t>(saturate(v) * 255.0f + 0.5f); };
        i.state = u8(l.wet) | (u8(l.phase) << 16) | (l.flags << 24);
        InstanceGroup& g = out_.groups.back();
        if (g.count == 0) g.first = static_cast<uint32_t>(out_.instances.size());
        ++g.count;
        out_.instances.push_back(i);
        // Conservative bounds: rotate the scaled archetype box.
        const ArchInfo& info = archInfo(a);
        Vec3 c = p + rotate(r, info.center * s), h = info.half * s;
        Vec3 ax = rotate(r, {h.x, 0, 0}), ay = rotate(r, {0, h.y, 0}), az = rotate(r, {0, 0, h.z});
        Vec3 e{std::fabs(ax.x) + std::fabs(ay.x) + std::fabs(az.x), std::fabs(ax.y) + std::fabs(ay.y) + std::fabs(az.y),
               std::fabs(ax.z) + std::fabs(ay.z) + std::fabs(az.z)};
        g.bounds.grow(c - e);
        g.bounds.grow(c + e);
        return out_.instances.back();
    }

    void beginLane(Vec3 dir, float speed, float length, float axisLo) {
        InstanceGroup g;
        g.animDir = dir;
        g.speed = speed;
        g.length = length;
        g.axisLo = axisLo;
        if (out_.groups.back().count == 0) out_.groups.back() = g; else out_.groups.push_back(g);
    }
    void endLane() {  // widen the bounds to everything the lane sweeps
        InstanceGroup& g = out_.groups.back();
        if (g.count == 0) return;
        Vec3 d{std::fabs(g.animDir.x), std::fabs(g.animDir.y), std::fabs(g.animDir.z)};
        Vec3 lo = g.animDir * g.axisLo, hi = g.animDir * (g.axisLo + g.length);
        for (int k = 0; k < 3; ++k) {
            if (d[k] < 0.5f) continue;
            g.bounds.lo[k] = std::min(lo[k], hi[k]) - 12.0f;
            g.bounds.hi[k] = std::max(lo[k], hi[k]) + 12.0f;
        }
    }
    CellPayload& out() { return out_; }

private:
    CellPayload& out_;
};

// District palettes: two dominant hues plus an accent per 256 m run, so signage reads as designed.
struct Palette { Vec3 a, b, accent; };
Palette districtPalette(const WorldDesc& w, int x, int y) {
    static const Palette kPalettes[] = {
        {{0.05f, 0.62f, 1.00f}, {1.00f, 0.09f, 0.42f}, {1.00f, 0.46f, 0.06f}},   // cyan / magenta / amber
        {{1.00f, 0.30f, 0.04f}, {0.03f, 0.78f, 0.72f}, {0.92f, 0.90f, 1.00f}},   // orange / teal / white
        {{0.42f, 0.12f, 1.00f}, {0.02f, 0.86f, 0.56f}, {1.00f, 0.16f, 0.10f}},   // violet / jade / red
    };
    uint64_t h = cellSeed(w, x >> 2, y >> 2, 77);
    return kPalettes[h % 3];
}
Vec3 pickHue(Rng& r, const Palette& p) {
    float u = r.unit();
    return u < 0.45f ? p.a : (u < 0.82f ? p.b : p.accent);
}

enum FaceDir { FacePX, FaceNX, FacePY, FaceNY };

struct Building {
    float cx, cy, w, d;    // footprint centre and size
    float podiumH = 0, h1 = 0, h2 = 0;
    float inset = 0;       // setback of the second tier
    Arch style = ArchTowerConcrete;
    uint32_t streetFaces = 0;  // bit per FaceDir
    uint64_t seed = 0;
    Vec3 tint;
    bool deckRoof = false;     // carries the landing deck: no plant room, HVAC or masts on top
    bool lobby = false;        // walk-in atrium instead of a solid podium
};

struct Facade {
    Vec3 origin, n, u;
    float width;
    float yawTurns;  // turns local -Y to face n
};
Facade facadeOf(const Building& b, FaceDir f) {
    switch (f) {
        case FacePX: return {{b.cx + b.w * 0.5f, b.cy, 0}, {1, 0, 0}, {0, 1, 0}, b.d, 0.25f};
        case FaceNX: return {{b.cx - b.w * 0.5f, b.cy, 0}, {-1, 0, 0}, {0, -1, 0}, b.d, 0.75f};
        case FacePY: return {{b.cx, b.cy + b.d * 0.5f, 0}, {0, 1, 0}, {-1, 0, 0}, b.w, 0.5f};
        default: return {{b.cx, b.cy - b.d * 0.5f, 0}, {0, -1, 0}, {1, 0, 0}, b.w, 0.0f};
    }
}

struct ChunkPlan {
    ChunkType type;
    std::vector<Building> buildings;
};

Vec3 facadeTint(Rng& r) {
    float v = r.range(0.62f, 1.0f);
    return {v, v * r.range(0.94f, 1.0f), v * r.range(0.88f, 1.04f)};
}

ChunkPlan planChunk(const WorldDesc& w, int x, int y) {
    ChunkPlan plan;
    plan.type = chunkType(x, y);
    Rng r(cellSeed(w, x, y, SPlan));
    int lot = 0;
    auto push = [&](float cx, float cy, float bw, float bd, float hLo, float hHi, uint32_t faces) {
        Building b;
        b.cx = cx; b.cy = cy; b.w = bw; b.d = bd;
        b.streetFaces = faces;
        b.podiumH = r.range(7.5f, 11.0f);
        float h = r.range(hLo, hHi);
        b.h1 = h * r.range(0.62f, 0.85f);
        b.h2 = h;
        b.inset = r.range(0.10f, 0.24f);
        float s = r.unit();
        b.style = s < 0.45f ? ArchTowerConcrete : (s < 0.75f ? ArchTowerGlass : ArchTowerIndustrial);
        b.tint = facadeTint(r);
        b.seed = hashCombine(cellSeed(w, x, y, STower), static_cast<uint64_t>(lot++));
        plan.buildings.push_back(b);
    };
    // Frontage strips: lots of varying width along a street edge.
    auto strip = [&](float x0, float x1, float y0, float y1, bool alongY, float hLo, float hHi, uint32_t faces) {
        float a = alongY ? y0 : x0, end = alongY ? y1 : x1;
        while (end - a > 9.0f) {
            float wLot = r.range(13.0f, 24.0f);
            if (end - a - wLot < 11.0f) wLot = end - a;
            float gap = r.chance(0.35f) ? 2.6f : 0.0f;
            float c = a + wLot * 0.5f, len = wLot - gap;
            if (alongY) push((x0 + x1) * 0.5f, c, x1 - x0, len, hLo, hHi, faces);
            else push(c, (y0 + y1) * 0.5f, len, y1 - y0, hLo, hHi, faces);
            a += wLot;
        }
    };
    const uint32_t PX = 1u << FacePX, NX = 1u << FaceNX, PY = 1u << FacePY, NY = 1u << FaceNY;
    switch (plan.type) {
        case ChunkType::Boulevard:
            strip(0, kWalkLo, 0, 64, true, 30, 86, PX);
            strip(kWalkHi, 64, 0, 64, true, 30, 86, NX);
            break;
        case ChunkType::Intersection:
            strip(0, kWalkLo, 0, kCrossWalkLo, true, 34, 90, PX | PY);
            strip(0, kWalkLo, kCrossWalkHi, 64, true, 34, 90, PX | NY);
            strip(kWalkHi, 64, 0, kCrossWalkLo, true, 34, 90, NX | PY);
            strip(kWalkHi, 64, kCrossWalkHi, 64, true, 34, 90, NX | NY);
            break;
        case ChunkType::CrossStreet:
            strip(0, 64, 0, kCrossWalkLo, false, 32, 110, PY);
            strip(0, 64, kCrossWalkHi, 64, false, 32, 110, NY);
            break;
        case ChunkType::Trench:
            strip(0, 14, 0, 64, true, 26, 74, PX);
            strip(50, 64, 0, 64, true, 26, 74, NX);
            break;
        case ChunkType::Towers:
        case ChunkType::Dock:
            for (int j = 0; j < 2; ++j)
                for (int i = 0; i < 2; ++i) {
                    float cx = 16.0f + 32.0f * static_cast<float>(i), cy = 16.0f + 32.0f * static_cast<float>(j);
                    float s = r.range(22.0f, 27.0f);
                    const float d2 = r.range(22.0f, 27.0f), tier = r.unit();  // 7% megatowers, 23% tall, the rest mid-rise
                    push(cx, cy, s, d2, tier < 0.07f ? 330.0f : (tier < 0.30f ? 205.0f : 70.0f), tier < 0.07f ? 460.0f : (tier < 0.30f ? 320.0f : 200.0f), PX | NX | PY | NY);
                }
            if (plan.type == ChunkType::Dock) {  // the south-west tower carries the landing deck
                Building& b = plan.buildings[0];
                b.w = b.d = 26;
                b.h1 = b.h2 = kDockHeight - 1.2f;
                b.style = ArchTowerIndustrial;
                b.deckRoof = true;
            } else if (imod(x, 8) == 1 && imod(y, 8) == 1) {  // north-west tower: corporate atrium facing the plaza
                Building& b = plan.buildings[2];
                b.w = b.d = 26;
                b.podiumH = 9.0f;
                b.h1 = std::max(b.h1, 96.0f);
                b.h2 = std::max(b.h2, b.h1 + 30.0f);
                b.style = ArchTowerGlass;
                b.streetFaces = 0;
                b.lobby = true;
            }
            break;
        case ChunkType::Plaza:
            break;
    }
    return plan;
}

// --- Layers ----------------------------------------------------------------------------------------

void emitTower(Emitter& e, const Building& b, bool shell, bool structure) {
    Rng r(b.seed);
    Look l;
    l.tint = b.tint;
    l.phase = r.unit();
    l.wet = r.range(0.6f, 1.0f);
    const bool tall = b.h2 > 45.0f;
    if ((tall && shell) || (!tall && structure)) {
        e.add(b.style, {b.cx, b.cy, b.podiumH}, {}, {b.w - 1.2f, b.d - 1.2f, b.h1 - b.podiumH}, l);
        if (b.h2 - b.h1 > 4.0f)
            e.add(b.style, {b.cx, b.cy, b.h1}, {}, {b.w * (1 - b.inset), b.d * (1 - b.inset), b.h2 - b.h1}, l);
    }
    if (structure) {
        Look p = l;
        p.phase = r.unit();
        if (!b.lobby) e.add(ArchPodium, {b.cx, b.cy, 0}, {}, {b.w, b.d, b.podiumH}, p);
        // Cornices and setback slabs break the silhouette of the plain boxes.
        e.add(ArchLedge, {b.cx, b.cy, b.podiumH}, {}, {b.w + 0.5f, b.d + 0.5f, 0.45f}, l);
        e.add(ArchLedge, {b.cx, b.cy, b.h1 - 0.1f}, {}, {b.w - 0.5f, b.d - 0.5f, 0.7f}, l);
        for (float z = b.podiumH + r.range(11.0f, 18.0f); z < b.h1 - 6.0f; z += r.range(12.0f, 24.0f))
            if (r.chance(0.6f)) e.add(ArchLedge, {b.cx, b.cy, z}, {}, {b.w - 0.55f, b.d - 0.55f, r.range(0.35f, 0.9f)}, l);
        // Roof plant room.
        if (!b.deckRoof) {
            const Vec3 at{b.cx + r.range(-2.f, 2.f), b.cy + r.range(-2.f, 2.f), b.h2};
            e.add(ArchLedge, at, {}, {b.w * 0.38f, b.d * 0.34f, r.range(2.5f, 5.5f)}, l);
        }
    }
}

void emitSignLight(Emitter& e, Vec3 p, Vec3 n, Vec3 halfU, Vec3 halfV, Vec3 tint, float nits, const Look& l, bool twoSided) {
    LightDef d;
    d.type = AE_LIGHT_RECT;
    d.position = p + n * 0.25f;
    d.dir = n;
    d.axisU = halfU;
    d.axisV = halfV;
    // Mean radiance of the panel artwork is about 38% of its peak.
    d.color = tint * (nits * l.emissive * 0.38f);
    float area = 4.0f * length(halfU) * length(halfV);
    d.range = std::clamp(3.2f * std::sqrt(area * nits * l.emissive * 0.38f / 100.0f) + 8.0f, 12.0f, 46.0f);
    d.flickerClass = l.flags & AE_INST_FLICKER_MASK;
    d.phase = l.phase;
    d.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
    e.out().lights.push_back(d);
    if (twoSided) {
        d.position = p - n * 0.25f;
        d.dir = -n;
        e.out().lights.push_back(d);
    }
}

uint32_t randomFlicker(Rng& r) {
    float u = r.unit();
    return u < 0.70f ? AE_FLICKER_STEADY : (u < 0.90f ? AE_FLICKER_BUZZ : (u < 0.96f ? AE_FLICKER_BREATHE : AE_FLICKER_BROKEN));
}

// Signage belongs to the structure layer because it defines the skyline at distance.
// A walk-in atrium under the tower: open to the north, dry inside, its polished floor a hero mirror. All of it
// is ordinary instances and lights, so interiors stream, cull and light exactly like the street outside.
void emitLobby(Emitter& e, const Building& b, const Palette& pal) {
    const float hw = b.w * 0.5f, top = b.podiumH, z0 = 0.10f, clear = top - 0.4f - z0;
    const Vec3 brass{0.92f, 0.66f, 0.36f}, dark{0.20f, 0.21f, 0.24f}, warm{1.0f, 0.86f, 0.68f};
    Look dry;
    dry.wet = 0;
    auto panel = [&](Vec3 c, Vec3 size, Vec3 tint) {
        Look l = dry;
        l.tint = tint;
        e.add(ArchPanel, {b.cx + c.x, b.cy + c.y, c.z}, {}, size, l);
    };
    auto glow = [&](Vec3 c, Vec3 size, Vec3 tint, float level) {
        Look l = dry;
        l.tint = tint;
        l.emissive = level;
        e.add(ArchLightPanel, {b.cx + c.x, b.cy + c.y, c.z}, {}, size, l);
    };
    auto rect = [&](Vec3 c, Vec3 dir, Vec3 u, Vec3 v, Vec3 color, float range) {
        LightDef d;
        d.type = AE_LIGHT_RECT;
        d.position = {b.cx + c.x, b.cy + c.y, c.z};
        d.dir = dir; d.axisU = u; d.axisV = v; d.color = color; d.range = range;
        d.flags = AE_LF_VISIBLE_SOURCE;
        e.out().lights.push_back(d);
    };
    e.add(ArchLedge, {b.cx, b.cy, z0 - 0.305f}, {}, {b.w + 0.4f, b.d + 0.4f, 0.30f}, dry);
    e.add(ArchLobbyFloor, {b.cx, b.cy, z0}, {}, {b.w, b.d, 1}, dry);
    PlaneDef p;
    p.center = {b.cx, b.cy, z0}; p.halfU = p.halfV = hw - 0.4f; p.kind = PlaneLobby;
    e.out().planes.push_back(p);
    panel({0, 0, top - 0.4f}, {b.w, b.d, 0.4f}, dark);                                  // ceiling
    panel({0, -hw + 0.2f, z0}, {b.w, 0.4f, clear}, {0.62f, 0.62f, 0.66f});              // back wall
    for (float s : {-1.0f, 1.0f}) {
        panel({s * (hw - 0.2f), 0, z0}, {0.4f, b.d - 0.8f, clear}, {0.55f, 0.55f, 0.60f});
        for (float y = -10.0f; y < 11.0f; y += 4.0f) {  // brass ribs with light fins between them
            panel({s * (hw - 0.55f), y, z0}, {0.30f, 0.42f, clear}, brass);
            glow({s * (hw - 0.44f), y + 2.0f, z0 + 0.5f}, {0.05f, 0.07f, clear - 1.0f}, warm, 0.55f);
        }
        rect({s * (hw - 0.8f), 0, top * 0.5f}, {-s, 0, 0}, {0, 10, 0}, {0, 0, 3.6f}, warm * (photometry::kLightPanel * 0.55f * 0.020f), 9);
        for (float y : {-3.5f, 7.0f}) {
            panel({s * 7.5f, y, z0}, {1.1f, 1.1f, clear}, {0.80f, 0.80f, 0.84f});
            glow({s * 7.5f, y, z0 + 2.7f}, {1.16f, 1.16f, 0.05f}, pal.a, 0.7f);
        }
    }
    for (float x : {-8.0f, 0.0f, 8.0f})
        for (float y : {-8.0f, 0.0f, 8.0f}) {  // luminous ceiling strips
            glow({x, y, top - 0.46f}, {0.36f, 5.2f, 0.05f}, warm, 1.0f);
            rect({x, y, top - 0.47f}, {0, 0, -1}, {0.18f, 0, 0}, {0, 2.6f, 0}, warm * photometry::kLightPanel, 13);
        }
    // Entrance: lintel with the tenant's sign, slim fins, no doors (an air curtain keeps the weather out).
    panel({0, hw - 0.3f, top - 1.7f}, {b.w, 0.6f, 1.3f}, dark);
    for (float x = -11.4f; x < 12.0f; x += 3.8f)
        if (std::fabs(x) > 2.0f) panel({x, hw - 0.25f, z0}, {0.12f, 0.50f, top - 1.7f - z0}, dark);
    auto sign = [&](Vec3 c, float yawT, Vec3 n, float wd, float h, Vec3 tint, float level, float phase) {
        Look l = dry;
        l.tint = tint;
        l.emissive = level;
        l.phase = phase;
        e.add(ArchSignWall, {b.cx + c.x, b.cy + c.y, c.z}, yaw(yawT), {wd, 0.3f, h}, l);
        emitSignLight(e, {b.cx + c.x + n.x * 0.3f, b.cy + c.y + n.y * 0.3f, c.z + h * 0.5f}, n, {wd * 0.5f, 0, 0}, {0, 0, h * 0.5f}, tint, photometry::kSign, l, false);
    };
    sign({0, hw + 0.15f, top - 1.6f}, 0.5f, {0, 1, 0}, 9.0f, 1.1f, pal.a, 0.8f, 0.77f);
    sign({4.6f, -hw + 0.58f, z0 + 2.3f}, 0.5f, {0, 1, 0}, 10.0f, 4.2f, pal.b, 0.45f, 0.29f);  // media wall
    // Reception desk with a lit under-edge, lift portals and benches.
    panel({4.6f, -6.2f, z0}, {7.0f, 1.1f, 1.06f}, {0.42f, 0.43f, 0.48f});
    panel({4.6f, -6.2f, z0 + 1.06f}, {7.4f, 1.4f, 0.06f}, brass);
    glow({4.6f, -5.62f, z0 + 0.98f}, {6.8f, 0.03f, 0.05f}, pal.a, 0.8f);
    for (float x : {-10.0f, -7.0f, -4.0f}) {
        panel({x, -hw + 0.5f, z0}, {1.9f, 0.25f, 3.0f}, dark);
        glow({x, -hw + 0.62f, z0 + 3.04f}, {2.0f, 0.06f, 0.05f}, pal.a, 0.6f);
        for (float s : {-1.0f, 1.0f}) glow({x + s * 1.0f, -hw + 0.62f, z0}, {0.04f, 0.06f, 3.06f}, pal.a, 0.6f);
    }
    for (float y : {1.0f, 4.0f}) panel({-3.6f, y, z0}, {3.4f, 0.8f, 0.46f}, {0.30f, 0.26f, 0.24f});
    // Directory hologram, a bright thin source right above the mirror.
    Look h = dry;
    h.tint = pal.b;
    h.phase = 0.41f;
    h.emissive = 0.5f;
    e.add(ArchHoloPanel, {b.cx + 1.2f, b.cy + 3.2f, z0 + 0.7f}, yaw(0.44f), {2.2f, 1, 3.4f}, h);
    const Vec3 n = rotate(yaw(0.44f), {0, -1, 0}), u = rotate(yaw(0.44f), {1.1f, 0, 0});
    emitSignLight(e, {b.cx + 1.2f, b.cy + 3.2f, z0 + 2.4f}, n, u, {0, 0, 1.7f}, h.tint, photometry::kHolo * 0.7f, h, true);
}

void emitFacadeSigns(Emitter& e, const Building& b, const Palette& pal) {
    for (int f = 0; f < 4; ++f) {
        if (!(b.streetFaces & (1u << f))) continue;
        Rng r(hashCombine(b.seed, 100 + static_cast<uint64_t>(f)));
        Facade fc = facadeOf(b, static_cast<FaceDir>(f));
        const float half = fc.width * 0.5f;
        // Blade signs project over the pavement and face along the street.
        int blades = fc.width > 12 ? 1 + r.below(2) : r.below(2);
        for (int i = 0; i < blades; ++i) {
            float h = r.range(4.5f, 13.0f), wd = r.range(1.3f, 2.7f);
            float z = r.range(5.0f, 15.0f);
            float s = r.range(-half + 1.0f, half - 1.0f);
            Look l;
            l.tint = pickHue(r, pal);
            l.phase = r.unit();
            l.emissive = r.range(0.6f, 1.25f);
            l.flags = randomFlicker(r);
            Vec3 p = fc.origin + fc.u * s + fc.n * (wd * 0.5f + 0.35f) + Vec3{0, 0, z};
            // Local X spans outwards from the wall, so the emissive faces (local +-Y) look along the street.
            Quat q = yaw(fc.yawTurns - 0.25f);
            e.add(ArchSignBlade, p, q, {wd, 0.34f, h}, l);
            emitSignLight(e, p + Vec3{0, 0, h * 0.5f}, fc.u, fc.n * (wd * 0.5f), {0, 0, h * 0.5f}, l.tint, photometry::kSign, l, true);
        }
        // Wall panels above the podium.
        if (r.chance(0.65f) && fc.width > 9) {
            float wd = r.range(4.0f, std::min(11.0f, fc.width - 3.0f)), h = r.range(2.2f, 6.0f);
            float z = b.podiumH + r.range(1.0f, 12.0f), s = r.range(-half + wd * 0.5f + 1, half - wd * 0.5f - 1);
            Look l;
            l.tint = pickHue(r, pal);
            l.phase = r.unit();
            l.emissive = r.range(0.5f, 1.0f);
            l.flags = randomFlicker(r);
            Vec3 p = fc.origin + fc.u * s + fc.n * 0.15f + Vec3{0, 0, z};
            e.add(ArchSignWall, p, yaw(fc.yawTurns), {wd, 0.5f, h}, l);
            emitSignLight(e, p + fc.n * 0.4f + Vec3{0, 0, h * 0.5f}, fc.n, fc.u * (wd * 0.5f), {0, 0, h * 0.5f}, l.tint, photometry::kSign, l, false);
        }
        // Tower-scale hologram on some of the taller buildings.
        if (b.h1 > 48 && r.chance(0.40f)) {
            float wd = std::min(fc.width * 0.72f, r.range(8.0f, 15.0f)), h = r.range(15.0f, 26.0f);
            float z = r.range(18.0f, std::max(19.0f, b.h1 - h - 6.0f));
            Look l;
            l.tint = pickHue(r, pal);
            l.phase = r.unit();
            l.emissive = r.range(0.7f, 1.2f);
            l.flags = r.chance(0.25f) ? AE_FLICKER_BUZZ : AE_FLICKER_STEADY;
            Vec3 p = fc.origin + fc.n * 1.4f + Vec3{0, 0, z};
            e.add(ArchHoloPanel, p, yaw(fc.yawTurns), {wd, 1, h}, l);
            emitSignLight(e, p + Vec3{0, 0, h * 0.5f}, fc.n, fc.u * (wd * 0.5f), {0, 0, h * 0.5f}, l.tint, photometry::kHolo * 0.7f, l, false);
        }
    }
}

void emitFacadeProps(Emitter& e, const Building& b, const Palette& pal, float density) {
    for (int f = 0; f < 4; ++f) {
        if (!(b.streetFaces & (1u << f))) continue;
        Rng r(hashCombine(b.seed, 200 + static_cast<uint64_t>(f)));
        Facade fc = facadeOf(b, static_cast<FaceDir>(f));
        const float half = fc.width * 0.5f;
        const Quat face = yaw(fc.yawTurns);
        // HVAC units in vertical columns, as retrofits usually are.
        int columns = static_cast<int>((1 + r.below(3)) * density);
        for (int c = 0; c < columns; ++c) {
            float s = r.range(-half + 1.2f, half - 1.2f);
            float step = r.chance(0.5f) ? 3.6f : 7.2f;
            for (float z = b.podiumH + 2.2f; z < std::min(b.h1 - 3.0f, 52.0f); z += step) {
                if (!r.chance(0.72f)) continue;
                Look l;
                float v = r.range(0.5f, 1.0f);
                l.tint = {v, v, v * 0.97f};
                l.wet = r.range(0.4f, 1.0f);
                l.phase = r.unit();
                float k = r.range(0.85f, 1.25f);
                e.add(ArchHvac, fc.origin + fc.u * s + fc.n * 0.05f + Vec3{0, 0, z}, face, {k, k, k}, l);
            }
        }
        int pipes = static_cast<int>((1 + r.below(3)) * density);
        for (int i = 0; i < pipes; ++i) {
            Look l;
            float v = r.range(0.45f, 0.9f);
            l.tint = {v, v * r.range(0.82f, 1.0f), v * r.range(0.7f, 1.0f)};
            float rad = r.range(0.08f, 0.22f);
            float h = std::min(b.h1 - b.podiumH, r.range(12.0f, 44.0f));
            e.add(ArchPipe, fc.origin + fc.u * r.range(-half + 0.6f, half - 0.6f) + fc.n * (rad - 0.35f) + Vec3{0, 0, b.podiumH}, {}, {rad, rad, h}, l);
        }
        // Neon: a run along the podium cornice and some vertical edges.
        if (r.chance(0.7f)) {
            Look l;
            l.tint = pickHue(r, pal);
            l.phase = r.unit();
            l.flags = randomFlicker(r);
            float len = fc.width * r.range(0.6f, 0.96f);
            Vec3 p = fc.origin + fc.n * 0.42f + fc.u * (-len * 0.5f) + Vec3{0, 0, b.podiumH + r.range(-0.5f, 0.35f)};
            Quat along = (f == FacePX || f == FaceNX) ? pitchX(fc.u.y > 0 ? -0.25f : 0.25f) : rollY(fc.u.x > 0 ? 0.25f : -0.25f);
            e.add(ArchNeonTube, p, along, {0.035f, 0.035f, len}, l);
            LightDef d;
            d.position = p + fc.u * (len * 0.5f) + fc.n * 0.3f;
            d.color = l.tint * (photometry::kNeon * 2 * 0.035f * len);
            d.range = 13;
            d.sourceRadius = 0.2f;
            d.flickerClass = l.flags;
            d.phase = l.phase;
            d.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
            e.out().lights.push_back(d);
        }
        if (r.chance(0.55f)) {
            Look l;
            l.tint = pickHue(r, pal);
            l.phase = r.unit();
            l.flags = randomFlicker(r);
            float h = r.range(14.0f, std::max(15.0f, std::min(46.0f, b.h1 - b.podiumH - 2)));
            float side = r.chance(0.5f) ? 1.0f : -1.0f;
            e.add(ArchNeonTube, fc.origin + fc.u * (side * (half - 0.75f)) + fc.n * -0.45f + Vec3{0, 0, b.podiumH + 1}, {}, {0.04f, 0.04f, h}, l);
        }
        // Shop awnings.
        for (float s = -half + 2.6f; s < half - 2.4f; s += 4.6f) {
            if (!r.chance(0.45f)) continue;
            Look l;
            Vec3 hue = pickHue(r, pal);
            l.tint = lerp(Vec3{0.25f, 0.25f, 0.27f}, hue, 0.35f);
            l.phase = r.unit();
            e.add(ArchAwning, fc.origin + fc.u * s + Vec3{0, 0, r.range(3.1f, 3.7f)}, face, {1, 1, 1}, l);
        }
    }
}

void emitRoofProps(Emitter& e, const Building& b, float density) {
    if (b.deckRoof) return;
    Rng r(hashCombine(b.seed, 300));
    float w = b.w * (1 - b.inset), d = b.d * (1 - b.inset);
    int n = static_cast<int>((3 + r.below(6)) * density);
    for (int i = 0; i < n; ++i) {
        Look l;
        float v = r.range(0.5f, 1.0f);
        l.tint = {v, v, v};
        float k = r.range(1.2f, 2.4f);
        const Vec3 at{b.cx + r.range(-0.42f, 0.42f) * w, b.cy + r.range(-0.42f, 0.42f) * d, b.h2};
        e.add(ArchHvac, at, yaw(0.25f * static_cast<float>(r.below(4))), {k, k, k}, l);
    }
    int ant = r.below(3);
    for (int i = 0; i < ant; ++i) {
        Look l;
        l.tint = {1.0f, 0.10f, 0.06f};
        l.phase = r.unit();
        l.flags = AE_FLICKER_BREATHE;
        const Vec3 at{b.cx + r.range(-0.3f, 0.3f) * w, b.cy + r.range(-0.3f, 0.3f) * d, b.h2};
        e.add(ArchAntenna, at, {}, {1, 1, r.range(9.0f, 28.0f)}, l);
    }
}

void emitStructure(Emitter& e, const WorldDesc& w, int x, int y, const ChunkPlan& plan) {
    const Palette pal = districtPalette(w, x, y);
    Look ground;
    for (const Building& b : plan.buildings) {
        emitTower(e, b, false, true);
        if (b.lobby) emitLobby(e, b, pal);
        emitFacadeSigns(e, b, pal);
    }
    Rng br(cellSeed(w, x, y, SBridge));
    auto plane = [&](Vec3 c, float hu, float hv, PlaneKind k) {
        PlaneDef p;
        p.center = c; p.halfU = hu; p.halfV = hv; p.kind = k;
        e.out().planes.push_back(p);
    };
    switch (plan.type) {
        case ChunkType::Boulevard:
        case ChunkType::Intersection: {
            const bool cross = plan.type == ChunkType::Intersection;
            e.add(ArchAsphalt, {32, 32, 0}, {}, {cross ? 64.0f : kRoadHi - kRoadLo + 0.4f, 64, 1}, ground);
            const float segs[2][2] = {{0, cross ? kCrossLo : 64}, {kCrossHi, 64}};
            for (int s = 0; s < (cross ? 2 : 1); ++s) {
                float len = segs[s][1] - segs[s][0], cy = (segs[s][0] + segs[s][1]) * 0.5f;
                e.add(ArchSidewalk, {(kWalkLo + kRoadLo) * 0.5f, cy, -0.02f}, {}, {kRoadLo - kWalkLo, len, 0.17f}, ground);
                e.add(ArchSidewalk, {(kWalkHi + kRoadHi) * 0.5f, cy, -0.02f}, {}, {kWalkHi - kRoadHi, len, 0.17f}, ground);
            }
            plane({32, 32, 0}, (kRoadHi - kRoadLo) * 0.5f, 32, PlaneBoulevard);
            for (int i = 0; i < 2; ++i) {  // mag-lev viaduct over the median
                Look l;
                l.wet = 0.8f;
                float py = 16.0f + 32.0f * static_cast<float>(i);
                e.add(ArchPylon, {32, py, 0}, {}, {1, 1, 1}, l);
                for (float ox : {-3.4f, 3.4f}) e.add(ArchRailBeam, {32 + ox, py, 13.6f}, {}, {1, 1, 1}, l);
            }
            if (br.chance(0.55f)) {
                Look l;
                l.tint = {0.8f, 0.85f, 0.9f};
                l.phase = br.unit();
                e.add(ArchSkybridge, {32, br.range(12.0f, 52.0f), br.range(27.0f, 46.0f)}, {}, {1, 1, 1}, l);
            }
            break;
        }
        case ChunkType::CrossStreet:
            e.add(ArchAsphalt, {32, 32, 0}, {}, {64, kCrossHi - kCrossLo + 0.4f, 1}, ground);
            e.add(ArchSidewalk, {32, (kCrossWalkLo + kCrossLo) * 0.5f, -0.02f}, {}, {64, kCrossLo - kCrossWalkLo, 0.17f}, ground);
            e.add(ArchSidewalk, {32, (kCrossWalkHi + kCrossHi) * 0.5f, -0.02f}, {}, {64, kCrossWalkHi - kCrossHi, 0.17f}, ground);
            plane({32, 32, 0}, 32, (kCrossHi - kCrossLo) * 0.5f, PlaneBoulevard);
            break;
        case ChunkType::Trench:
            e.add(ArchAsphalt, {32, 32, -kTrenchDepth}, {}, {kTrenchHi - kTrenchLo, 64, 1}, ground);
            e.add(ArchSidewalk, {17, 32, -0.02f}, {}, {6, 64, 0.17f}, ground);
            e.add(ArchSidewalk, {47, 32, -0.02f}, {}, {6, 64, 0.17f}, ground);
            for (float wx : {kTrenchLo - 0.5f, kTrenchHi + 0.5f})
                e.add(ArchRetainingWall, {wx, 32, -kTrenchDepth}, {}, {1, 64, kTrenchDepth + 0.1f}, ground);
            for (float ox : {-4.6f, 4.6f})
                for (int i = 0; i < 2; ++i) e.add(ArchRailBeam, {32 + ox, 16.0f + 32.0f * static_cast<float>(i), -kTrenchDepth}, {}, {1, 1, 1}, ground);
            plane({32, 32, -kTrenchDepth}, (kTrenchHi - kTrenchLo) * 0.5f, 32, PlaneBoulevard);
            break;
        case ChunkType::Plaza: {
            e.add(ArchPlaza, {32, 32, -kPlazaDrop}, {}, {52, 52, 1}, ground);
            for (int s = 0; s < 4; ++s) {  // raised rim
                bool ew = s < 2;
                float o = (s & 1) ? 61.0f : 3.0f;
                e.add(ArchSidewalk, ew ? Vec3{o, 32, -kPlazaDrop} : Vec3{32, o, -kPlazaDrop}, {},
                      ew ? Vec3{6, 64, kPlazaDrop + 0.15f} : Vec3{52, 6, kPlazaDrop + 0.15f}, ground);
            }
            plane({32, 32, -kPlazaDrop}, 26, 26, PlanePlaza);
            // Monument: crossed holograms inside a ring of neon masts.
            Rng r(cellSeed(w, x, y, SStreet));
            for (int i = 0; i < 2; ++i) {
                Look l;
                l.tint = i ? pal.b : pal.a;
                l.phase = r.unit();
                l.emissive = 1.3f;
                Quat q = yaw(0.125f + 0.25f * static_cast<float>(i));
                e.add(ArchHoloPanel, {32, 36, 1.2f}, q, {9, 1, 17}, l);
                Vec3 n = rotate(q, {0, -1, 0}), u = rotate(q, {1, 0, 0});
                emitSignLight(e, {32, 36, 9.5f}, n, u * 4.5f, {0, 0, 8.5f}, l.tint, photometry::kHolo, l, true);
            }
            for (int i = 0; i < 14; ++i) {
                float sn, cs;
                detSinCos(static_cast<float>(i) / 14.0f, sn, cs);
                Look l;
                l.tint = (i & 1) ? pal.a : pal.b;
                l.phase = r.unit();
                l.flags = i % 5 == 0 ? AE_FLICKER_BUZZ : AE_FLICKER_STEADY;
                float h = r.range(3.2f, 7.5f);
                e.add(ArchNeonTube, {32 + cs * 15.0f, 36 + sn * 15.0f, -kPlazaDrop}, {}, {0.05f, 0.05f, h}, l);
                LightDef d;
                d.position = {32 + cs * 15.0f, 36 + sn * 15.0f, h * 0.5f - kPlazaDrop};
                d.color = l.tint * (photometry::kNeon * 2 * 0.05f * h);
                d.range = 12;
                d.sourceRadius = 0.25f;
                d.flickerClass = l.flags;
                d.phase = l.phase;
                d.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
                e.out().lights.push_back(d);
            }
            break;
        }
        case ChunkType::Towers:
        case ChunkType::Dock:
            e.add(ArchAsphalt, {32, 32, -0.01f}, {}, {64, 64, 1}, ground);
            break;
    }
}

void emitLamp(Emitter& e, Vec3 p, float yawTurns, float phase) {
    Look l;
    l.tint = {1.0f, 0.86f, 0.70f};
    l.phase = phase;
    l.flags = phase > 0.93f ? AE_FLICKER_BROKEN : AE_FLICKER_STEADY;
    Quat q = yaw(yawTurns);
    e.add(ArchStreetLamp, p, q, {1, 1, 1}, l);
    LightDef d;
    d.type = AE_LIGHT_SPOT;
    d.position = p + rotate(q, {1.75f, 0, 8.05f});
    d.dir = {0, 0, -1};
    d.color = l.tint * 2600.0f;
    d.cosInner = 0.80f;
    d.cosOuter = 0.34f;
    d.range = 24;
    d.sourceRadius = 0.25f;
    d.flickerClass = l.flags;
    d.phase = l.phase;
    d.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
    d.fogScale = 1.0f;
    e.out().lights.push_back(d);
}

void scatterDebris(Emitter& e, Rng& r, int n, float x0, float x1, float y0, float y1, float z) {
    for (int i = 0; i < n; ++i) {
        Look l;
        float v = r.range(0.35f, 1.0f);
        l.tint = {v, v * r.range(0.8f, 1.0f), v * r.range(0.65f, 1.0f)};
        l.phase = r.unit();
        int k = r.below(3);
        Arch a = k == 0 ? ArchDebrisCan : (k == 1 ? ArchDebrisPanel : ArchDebrisChunk);
        float s = r.range(0.7f, 1.7f);
        const Vec3 at{r.range(x0, x1), r.range(y0, y1), z};
        e.add(a, at, yaw(r.unit()), {s, s, s}, l);
    }
}

void emitStreetProps(Emitter& e, const WorldDesc& w, int x, int y, const ChunkPlan& plan) {
    Rng r(cellSeed(w, x, y, SStreet));
    const Palette pal = districtPalette(w, x, y);
    const float dens = w.density;
    auto person = [&](Vec3 p, float yawT) {
        Look l;
        float v = r.range(0.25f, 1.0f);
        l.tint = {v * r.range(0.7f, 1.0f), v * r.range(0.7f, 1.0f), v};
        l.phase = r.unit();
        l.flags = AE_INST_CROWD;
        l.emissive = r.chance(0.5f) ? 1.0f : 0.0f;
        float s = r.range(0.92f, 1.08f);
        e.add(r.chance(0.4f) ? ArchCrowdUmbrella : ArchCrowdA, p, yaw(yawT), {s, s, s}, l);
    };
    auto kiosk = [&](Vec3 p, float yawT) {
        Look l;
        l.tint = pickHue(r, pal);
        l.phase = r.unit();
        l.flags = randomFlicker(r);
        Quat q = yaw(yawT);
        e.add(ArchKiosk, p, q, {1, 1, 1}, l);
        LightDef d;
        d.type = AE_LIGHT_RECT;
        d.dir = rotate(q, {0, -1, 0});
        d.position = p + d.dir * 1.25f + Vec3{0, 0, 1.6f};
        d.axisU = rotate(q, {1.1f, 0, 0});
        d.axisV = {0, 0, 0.8f};
        d.color = l.tint * (photometry::kKiosk * 0.55f);
        d.range = 12;
        d.flickerClass = l.flags;
        d.phase = l.phase;
        d.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
        e.out().lights.push_back(d);
        for (int i = 0, n = 2 + r.below(4); i < n; ++i) {
            const Vec3 at{r.range(-1.6f, 1.6f), r.range(-3.2f, -1.8f), 0};
            person(p + rotate(q, at), yawT + 0.5f + r.range(-0.12f, 0.12f));
        }
    };
    switch (plan.type) {
        case ChunkType::Boulevard:
        case ChunkType::Intersection: {
            const bool cross = plan.type == ChunkType::Intersection;
            auto blocked = [&](float yy) { return cross && yy > kCrossWalkLo - 2 && yy < kCrossWalkHi + 2; };
            for (int side = 0; side < 2; ++side) {
                const float curb = side ? kRoadHi + 0.7f : kRoadLo - 0.7f;
                const float wall = side ? kWalkHi : kWalkLo;
                const float towardsWall = side ? 1.0f : -1.0f;
                for (float yy = side ? 12.0f : 4.0f; yy < 64; yy += 16)
                    if (!blocked(yy)) emitLamp(e, {curb, yy, 0.15f}, side ? 0.5f : 0.0f, r.unit());
                for (float yy = 2.0f; yy < 63; yy += 4.0f) {
                    if (blocked(yy) || !r.chance(0.55f)) continue;
                    Look l;
                    float v = r.range(0.55f, 1.0f);
                    l.tint = {v, v, v};
                    e.add(ArchGuardrail, {curb - towardsWall * 0.25f, yy, 0.15f}, {}, {1, 1, 1}, l);
                }
                for (int i = 0, n = static_cast<int>((2 + r.below(3)) * dens); i < n; ++i) {
                    float yy = r.range(4, 60);
                    if (blocked(yy)) continue;
                    kiosk({wall - towardsWall * 1.3f, yy, 0.15f}, side ? 0.75f : 0.25f);
                }
                for (int i = 0, n = static_cast<int>((3 + r.below(4)) * dens); i < n; ++i) {
                    float yy = r.range(2, 62);
                    if (blocked(yy)) continue;
                    Look l;
                    float v = r.range(0.6f, 1.0f);
                    l.tint = {v, v * 0.96f, v * 0.9f};
                    const Vec3 at{curb + towardsWall * r.range(1.2f, 4.0f), yy, 0.15f};
                    e.add(ArchBarrier, at, yaw(r.chance(0.6f) ? 0.0f : r.unit()), {1, 1, 1}, l);
                }
                for (int i = 0, n = static_cast<int>(16 * dens); i < n; ++i) {
                    float yy = r.range(0, 64);
                    if (blocked(yy)) continue;
                    const Vec3 at{curb + towardsWall * r.range(1.0f, 6.8f), yy, 0.15f};
                    person(at, r.unit());
                }
                scatterDebris(e, r, static_cast<int>(26 * dens), curb - 1.6f, curb - 0.4f + 2.0f, 0, 64, side ? 0.0f : 0.0f);
                scatterDebris(e, r, static_cast<int>(16 * dens), std::min(wall, curb), std::max(wall, curb), 0, 64, 0.15f);
            }
            for (int i = 0, n = 1 + r.below(2); i < n; ++i) {
                Vec3 p{r.chance(0.5f) ? kRoadLo + 1.2f : kRoadHi - 1.2f, r.range(4, 60), 0.0f};
                Look l;
                l.phase = r.unit();
                e.add(ArchVent, p, yaw(r.unit()), {1, 1, 0.35f}, l);
                e.out().fogVolumes.push_back({p, r.range(1.6f, 2.8f), r.range(6.0f, 11.0f), r.range(0.10f, 0.22f)});
            }
            break;
        }
        case ChunkType::CrossStreet:
            for (int side = 0; side < 2; ++side) {
                float curb = side ? kCrossHi + 0.7f : kCrossLo - 0.7f;
                for (float xx = side ? 14.0f : 6.0f; xx < 64; xx += 16) emitLamp(e, {xx, curb, 0.15f}, side ? 0.75f : 0.25f, r.unit());
                for (int i = 0, n = static_cast<int>(9 * dens); i < n; ++i) {
                    const Vec3 at{r.range(0, 64), curb + (side ? 1 : -1) * r.range(0.8f, 4.5f), 0.15f};
                    person(at, r.unit());
                }
                scatterDebris(e, r, static_cast<int>(24 * dens), 0, 64, curb - 1.4f, curb + 1.4f, 0.0f);
            }
            break;
        case ChunkType::Trench:
            for (float yy = 8; yy < 64; yy += 16) {
                emitLamp(e, {17.0f, yy, 0.15f}, 0.0f, r.unit());
                emitLamp(e, {47.0f, yy + 6, 0.15f}, 0.5f, r.unit());
            }
            for (float yy = 2; yy < 63; yy += 4) {
                Look l;
                e.add(ArchGuardrail, {kTrenchLo - 0.3f, yy, 0.15f}, {}, {1, 1, 1}, l);
                e.add(ArchGuardrail, {kTrenchHi + 0.3f, yy, 0.15f}, {}, {1, 1, 1}, l);
            }
            for (int i = 0, n = static_cast<int>(12 * dens); i < n; ++i) {
                const Vec3 at{r.chance(0.5f) ? r.range(14.5f, 19.0f) : r.range(45.0f, 49.5f), r.range(0, 64), 0.15f};
                person(at, r.unit());
            }
            break;
        case ChunkType::Plaza:
            for (int i = 0; i < 4; ++i) {
                float cx = (i & 1) ? 59.5f : 4.5f, cy = (i & 2) ? 59.5f : 4.5f;
                emitLamp(e, {cx, cy, 0.15f}, (i & 1) ? 0.5f : 0.0f, r.unit());
            }
            for (int i = 0; i < 4; ++i) kiosk({(i & 1) ? 61.5f : 2.5f, 16.0f + 14.0f * static_cast<float>(i), 0.15f}, (i & 1) ? 0.75f : 0.25f);
            for (int i = 0, n = static_cast<int>(26 * dens); i < n; ++i) {
                float t = r.unit() * 4.0f, o = r.range(0.8f, 5.0f), s = r.range(4, 60);
                Vec3 p = t < 1 ? Vec3{o, s, 0.15f} : t < 2 ? Vec3{64 - o, s, 0.15f} : t < 3 ? Vec3{s, o, 0.15f} : Vec3{s, 64 - o, 0.15f};
                person(p, r.unit());
            }
            for (int i = 0, n = static_cast<int>(9 * dens); i < n; ++i) {
                const Vec3 at{r.range(10, 54), r.range(8, 56), -kPlazaDrop};
                person(at, r.unit());
            }
            break;
        case ChunkType::Towers:
        case ChunkType::Dock:
            scatterDebris(e, r, static_cast<int>(46 * dens), 29.5f, 34.5f, 0, 64, 0.0f);
            scatterDebris(e, r, static_cast<int>(30 * dens), 0, 64, 29.5f, 34.5f, 0.0f);
            for (const Building& b : plan.buildings) {  // visitors and staff in the atrium, dry and without umbrellas
                if (!b.lobby) continue;
                const Vec2 spots[] = {{3.0f, -7.6f}, {6.4f, -7.6f}, {4.2f, -4.6f}, {-8.6f, -9.6f}, {-7.8f, -9.2f}, {-3.0f, 2.1f}, {2.6f, 4.6f}, {-9.6f, 6.0f}, {9.8f, 2.6f}, {10.4f, 3.4f}, {-1.0f, 9.5f}};
                const float facing[] = {0, 0, 0.5f, 0.5f, 0.46f, 0, 0.35f, 0.7f, 0.2f, 0.6f, 0.05f};
                for (int i = 0; i < 11; ++i) {
                    Look l;
                    float v = r.range(0.3f, 1.0f);
                    l.tint = {v, v * r.range(0.8f, 1.0f), v * r.range(0.8f, 1.0f)};
                    l.wet = 0;
                    l.phase = r.unit();
                    l.flags = AE_INST_CROWD;
                    l.emissive = r.chance(0.4f) ? 1.0f : 0.0f;
                    float s = r.range(0.94f, 1.06f);
                    e.add(ArchCrowdA, {b.cx + spots[i].x, b.cy + spots[i].y, 0.10f}, yaw(facing[i]), {s, s, s}, l);
                }
            }
            for (int i = 0; i < 3; ++i) {
                Look l;
                l.phase = r.unit();
                Vec3 p{32, r.range(4, 60), 0};
                e.add(ArchVent, p, {}, {1, 1, 1}, l);
                e.out().fogVolumes.push_back({p, 2.2f, 9, 0.12f});
            }
            break;
    }
}

void emitTrenchProps(Emitter& e, const WorldDesc& w, int x, int y, const ChunkPlan& plan) {
    if (plan.type != ChunkType::Trench) return;
    Rng r(cellSeed(w, x, y, STrench));
    const Palette pal = districtPalette(w, x, y);
    for (int side = 0; side < 2; ++side) {
        float wx = side ? kTrenchHi - 0.15f : kTrenchLo + 0.15f;
        for (float yy = 0; yy < 64; yy += 16) {
            Look l;
            l.tint = side ? pal.a : pal.accent;
            l.phase = r.unit();
            l.flags = randomFlicker(r);
            e.add(ArchNeonTube, {wx, yy + 1, -kTrenchDepth + 5.2f}, pitchX(-0.25f), {0.05f, 0.05f, 14}, l);
            LightDef d;
            d.position = {wx + (side ? -0.6f : 0.6f), yy + 8, -kTrenchDepth + 5.2f};
            d.color = l.tint * (photometry::kNeon * 2 * 0.05f * 14);
            d.range = 20;
            d.sourceRadius = 0.3f;
            d.flickerClass = l.flags;
            d.phase = l.phase;
            d.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
            e.out().lights.push_back(d);
        }
        for (int i = 0, n = static_cast<int>(6 * w.density); i < n; ++i) {
            Look l;
            float v = r.range(0.4f, 0.9f);
            l.tint = {v, v * 0.85f, v * 0.7f};
            float rad = r.range(0.12f, 0.3f);
            e.add(ArchPipe, {wx, r.range(1, 63), -kTrenchDepth}, {}, {rad, rad, kTrenchDepth - 1}, l);
        }
    }
    scatterDebris(e, r, static_cast<int>(60 * w.density), kTrenchLo + 0.5f, kTrenchHi - 0.5f, 0, 64, -kTrenchDepth);
}

void emitAerialProps(Emitter& e, const WorldDesc& w, int x, int y, const ChunkPlan& plan) {
    Rng r(cellSeed(w, x, y, SAerial));
    for (const Building& b : plan.buildings) emitRoofProps(e, b, w.density);
    for (int i = 0, n = r.below(3); i < n; ++i) {
        Look l;
        l.tint = {1.0f, 1.0f, 1.0f};
        l.phase = r.unit();
        l.flags = AE_FLICKER_STROBE | AE_INST_BOB;
        Vec3 p{r.range(8, 56), r.range(8, 56), r.range(18, 60)};
        e.add(ArchDrone, p, yaw(r.unit()), {1, 1, 1}, l);
        LightDef d;
        d.position = p + Vec3{0, 0, -0.35f};
        d.color = Vec3{0.85f, 0.92f, 1.0f} * 900.0f;
        d.range = 16;
        d.flickerClass = AE_FLICKER_STROBE;
        d.phase = l.phase;
        d.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
        e.out().lights.push_back(d);
    }
    if (plan.type != ChunkType::Dock) return;
    // Orbital dock: a wet landing deck on top of the south-west tower.
    const float hs = 24, z = kDockHeight;
    const Vec3 c{16, 16, z};
    Look deck;
    e.add(ArchDockDeck, c, {}, {hs * 2, hs * 2, 1}, deck);
    e.add(ArchLedge, {c.x, c.y, z - 1.25f}, {}, {hs * 2 + 0.6f, hs * 2 + 0.6f, 1.2f}, deck);
    PlaneDef p;
    p.center = c; p.halfU = hs; p.halfV = hs; p.kind = PlaneDock;
    e.out().planes.push_back(p);
    for (int s = 0; s < 4; ++s)
        for (float t = -hs + 2; t < hs - 1; t += 4) {
            Look l;
            bool ew = s < 2;
            float o = (s & 1) ? hs - 0.4f : -hs + 0.4f;
            if (!ew && (s & 1) && std::fabs(t) < 9) continue;  // open approach gate
            e.add(ArchGuardrail, ew ? Vec3{c.x + o, c.y + t, z} : Vec3{c.x + t, c.y + o, z}, yaw(ew ? 0.0f : 0.25f), {1, 1, 1}, l);
        }
    for (int i = 0; i < 24; ++i) {  // approach lights
        float sn, cs;
        detSinCos(static_cast<float>(i) / 24.0f, sn, cs);
        Look l;
        l.tint = (i % 6 == 0) ? Vec3{1.0f, 0.35f, 0.05f} : Vec3{0.1f, 0.75f, 1.0f};
        l.phase = static_cast<float>(i) / 24.0f;
        l.flags = AE_FLICKER_BREATHE;
        Vec3 lp{c.x + cs * 13.0f, c.y + sn * 13.0f, z};
        e.add(ArchNeonTube, lp, {}, {0.09f, 0.09f, 0.28f}, l);
        if (i % 3 == 0) {
            LightDef d;
            d.position = lp + Vec3{0, 0, 0.5f};
            d.color = l.tint * 120.0f;
            d.range = 8;
            d.flickerClass = AE_FLICKER_BREATHE;
            d.phase = l.phase;
            d.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
            e.out().lights.push_back(d);
        }
    }
    const Vec3 parked[3] = {{c.x - 6, c.y + 5, z}, {c.x + 7.5f, c.y - 2, z}, {c.x - 13, c.y - 14, z}};
    for (int i = 0; i < 3; ++i) {
        Look l;
        l.tint = i == 0 ? Vec3{0.75f, 0.06f, 0.05f} : (i == 1 ? Vec3{0.10f, 0.14f, 0.18f} : Vec3{0.75f, 0.75f, 0.72f});
        l.phase = r.unit();
        e.add(i == 2 ? ArchTruckHover : ArchCarHover, parked[i], yaw(0.08f + 0.27f * static_cast<float>(i)), {1, 1, 1}, l);
    }
    for (int i = 0; i < 5; ++i) emitLamp(e, {c.x - hs + 1.0f, c.y - 20.0f + 10.0f * static_cast<float>(i), z}, 0.0f, r.unit() * 0.9f);
}

void emitVehicleLane(Emitter& e, const WorldDesc& w, uint64_t laneId, Vec3 start, Vec3 dir, float speed, float spacing, int mode) {
    // mode 0 ground, 1 hover, 2 mag-lev
    Rng r(hashCombine(w.seed, hashCombine(STraffic, laneId)));
    const float len = kCellSize * kLaneRunCells;
    const float axisLo = dot(start, dir);
    e.beginLane(dir, speed, len, axisLo);
    const float yawT = dir.y > 0.5f ? 0.0f : dir.y < -0.5f ? 0.5f : dir.x > 0.5f ? 0.75f : 0.25f;
    static const Vec3 kPaint[] = {{0.55f, 0.03f, 0.03f}, {0.02f, 0.05f, 0.10f}, {0.62f, 0.62f, 0.60f}, {0.02f, 0.02f, 0.02f}, {0.03f, 0.20f, 0.22f}, {0.70f, 0.32f, 0.02f}};
    for (float s = r.range(0, spacing); s < len - 4;) {
        Look l;
        l.tint = kPaint[r.below(6)];
        l.phase = r.unit();
        l.flags = AE_INST_TRAFFIC | (mode == 1 ? AE_INST_BOB : 0);
        Arch a = mode == 0 ? ArchCarGround : (mode == 2 ? ArchMaglev : (r.chance(0.22f) ? ArchTruckHover : ArchCarHover));
        Vec3 p = start + dir * s;
        if (mode == 1) p.z += r.range(-1.2f, 1.2f);
        e.add(a, p, yaw(yawT), {1, 1, 1}, l);
        if (mode == 2) {
            for (int k = 1; k < 4 && s + 23.0f * static_cast<float>(k) < len; ++k) e.add(a, start + dir * (s + 23.0f * static_cast<float>(k)), yaw(yawT), {1, 1, 1}, l);
            s += 23.0f * 4;
        }
        s += r.range(spacing * 0.55f, spacing * 1.6f) + (a == ArchTruckHover ? 9.0f : 0.0f);
    }
    e.endLane();
}

void emitCrowdLane(Emitter& e, const WorldDesc& w, uint64_t laneId, Vec3 start, Vec3 dir, float speed, float spacing) {
    Rng r(hashCombine(w.seed, hashCombine(SCrowd, laneId)));
    const float len = kCellSize * kLaneRunCells;
    e.beginLane(dir, speed, len, dot(start, dir));
    const Vec3 side = cross(dir, {0, 0, 1});
    const float yawT = dir.y > 0 ? 0.0f : 0.5f;
    for (float s = 0; s < len; s += r.range(spacing * 0.3f, spacing * 1.7f)) {
        Look l;
        float v = r.range(0.22f, 1.0f);
        l.tint = {v * r.range(0.7f, 1.0f), v * r.range(0.7f, 1.0f), v};
        l.phase = r.unit();
        l.flags = AE_INST_TRAFFIC | AE_INST_CROWD;
        l.emissive = r.chance(0.5f) ? 1.0f : 0.0f;
        float k = r.range(0.92f, 1.08f);
        const Arch who = r.chance(0.45f) ? ArchCrowdUmbrella : ArchCrowdA;
        e.add(who, start + dir * s + side * r.range(-0.8f, 0.8f), yaw(yawT), {k, k, k}, l);
    }
    e.endLane();
}

void emitTraffic(Emitter& e, const WorldDesc& w, int x) {
    // Cells exist at run origins only (x, y multiples of 4). Lane patterns depend on the lane id, not the
    // run, so a vehicle wrapping out of one run is replaced by its twin from the next without a pop.
    const float d = std::max(0.25f, w.density);
    const uint64_t column = static_cast<uint64_t>(static_cast<uint32_t>(x));
    auto id = [&](uint64_t n) { return hashCombine(column, n); };
    const Vec3 N{0, 1, 0}, S{0, -1, 0};
    const float run = kCellSize * kLaneRunCells;
    const float north[3] = {36.2f, 39.7f, 43.2f}, south[3] = {27.8f, 24.3f, 20.8f};
    for (int i = 0; i < 3; ++i) {
        emitVehicleLane(e, w, id(10 + static_cast<uint64_t>(i)), {north[i], 0, 0}, N, 13.0f + 2.5f * static_cast<float>(2 - i), 30.0f / d, 0);
        emitVehicleLane(e, w, id(20 + static_cast<uint64_t>(i)), {south[i], run, 0}, S, 13.5f + 2.5f * static_cast<float>(2 - i), 30.0f / d, 0);
    }
    const float hx[6] = {39.0f, 25.0f, 42.0f, 21.5f, 36.0f, 28.0f}, hz[6] = {20, 23, 30, 34, 58, 63};
    for (int i = 0; i < 6; ++i) {
        bool n = (i & 1) == 0;
        emitVehicleLane(e, w, id(30 + static_cast<uint64_t>(i)), {hx[i], n ? 0 : run, hz[i]}, n ? N : S, 24.0f + 4.0f * static_cast<float>(i), 34.0f / d, 1);
    }
    emitVehicleLane(e, w, id(40), {35.4f, 0, 14.35f}, N, 46, 200, 2);
    emitVehicleLane(e, w, id(41), {28.6f, run, 14.35f}, S, 46, 220, 2);
    const float trench = 2 * kCellSize + 32;  // the transit trench two columns east runs its own mag-levs
    emitVehicleLane(e, w, id(42), {trench + 4.6f, 0, -kTrenchDepth + 0.75f}, N, 34, 150, 2);
    emitVehicleLane(e, w, id(43), {trench - 4.6f, run, -kTrenchDepth + 0.75f}, S, 34, 170, 2);
    const float walk[4] = {13.2f, 16.2f, 48.0f, 51.0f};
    for (int i = 0; i < 4; ++i) {
        bool n = (i & 1) == 0;
        emitCrowdLane(e, w, id(50 + static_cast<uint64_t>(i)), {walk[i], n ? 0 : run, 0.15f}, n ? N : S, 1.15f + 0.12f * static_cast<float>(i), 5.0f / d);
    }
}

}  // namespace

const char* cellKindName(CellKind k) {
    static const char* n[] = {"shell", "structure", "props_trench", "props_street", "props_mid", "props_aerial", "traffic"};
    return n[static_cast<int>(k)];
}

size_t CellKeyHash::operator()(const CellKey& k) const {
    uint64_t h = hashCombine(static_cast<uint32_t>(k.x), static_cast<uint32_t>(k.y));
    return static_cast<size_t>(hashCombine(h, static_cast<uint64_t>(k.kind)));
}

Vec3 cellOrigin(CellKey k) { return {static_cast<float>(k.x) * kCellSize, static_cast<float>(k.y) * kCellSize, 0}; }

CellPayload generateCell(const WorldDesc& w, CellKey key) {
    CellPayload out;
    out.key = key;
    Emitter e(out);
    if (key.kind == CellKind::Traffic) {
        if (imod(key.x, kLaneRunCells) == 0 && imod(key.y, kLaneRunCells) == 0) emitTraffic(e, w, key.x);
    } else {
        ChunkPlan plan = planChunk(w, key.x, key.y);
        switch (key.kind) {
            case CellKind::Shell:
                for (const Building& b : plan.buildings) emitTower(e, b, true, false);
                break;
            case CellKind::Structure: emitStructure(e, w, key.x, key.y, plan); break;
            case CellKind::PropsTrench: emitTrenchProps(e, w, key.x, key.y, plan); break;
            case CellKind::PropsStreet: emitStreetProps(e, w, key.x, key.y, plan); break;
            case CellKind::PropsMid: {
                const Palette pal = districtPalette(w, key.x, key.y);
                for (const Building& b : plan.buildings) emitFacadeProps(e, b, pal, w.density);
                break;
            }
            case CellKind::PropsAerial: emitAerialProps(e, w, key.x, key.y, plan); break;
            default: break;
        }
    }
    if (out.groups.size() == 1 && out.groups[0].count == 0) out.groups.clear();
    out.contentHash = fnv1a(out.instances.data(), out.instances.size() * sizeof(GpuInstance));
    return out;
}

}  // namespace aether
