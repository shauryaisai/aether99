// CPU tests: packing, world determinism, streaming guarantees, reflection gating, simulation.
#include <algorithm>
#include <chrono>
#include <map>
#include <set>
#include <thread>

#include "check.h"
#include "core/cvars.h"
#include "core/rng.h"
#include "render/meshes.h"
#include "render/planar_select.h"
#include "shared/flicker.h"
#include "sim/heat.h"
#include "sim/weather.h"
#include "world/damage.h"
#include "world/range_allocator.h"
#include "world/streaming.h"

using namespace aether;

// --- Packing ---------------------------------------------------------------------------------------

TEST("packing round trips") {
    Rng r(1);
    float quatErr = 0, octErr = 0, halfErr = 0;
    for (int i = 0; i < 20000; ++i) {
        Quat q{r.range(-1, 1), r.range(-1, 1), r.range(-1, 1), r.range(-1, 1)};
        float l = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
        if (l < 0.1f) continue;
        q = {q.x / l, q.y / l, q.z / l, q.w / l};
        Vec3 v = normalize(Vec3{r.range(-1, 1), r.range(-1, 1), r.range(-1, 1) + 0.01f});
        quatErr = std::max(quatErr, length(rotate(q, v) - rotate(unpackQuat1010102(packQuat1010102(q)), v)));
        octErr = std::max(octErr, length(v - unpackOctSnorm16(packOctSnorm16(v))));
        float f = r.range(-900, 900);
        halfErr = std::max(halfErr, std::fabs(halfToFloat(floatToHalf(f)) - f) / std::fabs(f));
    }
    CHECK_LT("quaternion 10:10:10:2 worst rotation error", quatErr, 0.0045);
    CHECK_LT("octahedral normal worst error", octErr, 1.5e-4);
    CHECK_LT("half float worst relative error", halfErr, 5.0e-4);
    CHECK(halfToFloat(floatToHalf(0.0f)) == 0.0f && halfToFloat(floatToHalf(1.0f)) == 1.0f && halfToFloat(floatToHalf(0.5f)) == 0.5f);
}

TEST("mirrored projection keeps plane points on the same pixel") {
    Mat4 vp = perspectiveReverseZ(0.9f, 0.5f, 0.1f) * viewRotation(normalize(Vec3{0.2f, 1, -0.12f}));
    Vec3 n = normalize(Vec3{0.05f, -0.03f, 1});
    Vec4 plane{n.x, n.y, n.z, 1.7f};
    Mat4 rvp = reflectedViewProj(vp, plane);
    Rng r(2);
    float worst = 0;
    for (int i = 0; i < 500; ++i) {
        Vec3 p{r.range(-8, 8), r.range(4, 60), 0};
        p.z = -(plane.w + n.x * p.x + n.y * p.y) / n.z;
        Vec4 a = vp * Vec4{p.x, p.y, p.z, 1}, b = rvp * Vec4{p.x, p.y, p.z, 1};
        worst = std::max({worst, std::fabs(a.x / a.w - b.x / b.w), std::fabs(a.y / a.w - b.y / b.w)});
    }
    CHECK_LT("NDC error of points on the mirror plane", worst, 2e-5);
    Mat4 id = vp * inverse(vp);
    float e = 0;
    for (int i = 0; i < 16; ++i) e = std::max(e, std::fabs(id.m[i] - (i % 5 == 0 ? 1.0f : 0.0f)));
    CHECK_LT("inverse residual", e, 1e-4);
}

// --- Meshes against declared bounds ----------------------------------------------------------------

TEST("meshes fit their declared bounds and LODs get cheaper") {
    float worst = -1e9f;
    int worstArch = 0;
    for (int a = 0; a < ArchCount; ++a) {
        const ArchInfo& info = archInfo(a);
        size_t last = ~size_t{0};
        for (int l = 0; l < meshLodCount(a); ++l) {
            RawMesh m = buildMesh(a, l);
            CHECK(!m.i.empty());
            for (const RawVertex& v : m.v) {
                for (int k = 0; k < 3; ++k) {
                    float over = std::fabs(v.p[k] - info.center[k]) - info.half[k];
                    if (over > worst) { worst = over; worstArch = a; }
                }
                CHECK_NEAR(length(v.n), 1.0f, 1e-3f);
                if (std::fabs(length(v.n) - 1.0f) > 1e-3f) { std::printf("      bad normal in %s lod %d\n", info.name, l); break; }
            }
            if (m.triangles() >= last) std::printf("      %s lod %d is not cheaper\n", info.name, l);
            CHECK(m.triangles() < last);
            last = m.triangles();
        }
    }
    std::printf("    worst archetype: %s\n", archInfo(worstArch).name);
    CHECK_LT("vertex outside declared bounds (m)", worst, 1e-4);
}

TEST("closed meshes wind outwards") {
    // Signed volume must be positive for solids; a flipped face shows up as a hole on screen.
    for (int a : {int(ArchSidewalk), int(ArchLedge), int(ArchPylon), int(ArchCarHover), int(ArchCarGround), int(ArchTruckHover), int(ArchCrowdA),
                  int(ArchCrowdUmbrella), int(ArchHvac), int(ArchBarrier), int(ArchDebrisChunk), int(ArchPatrolCraft), int(ArchMaglev), int(ArchVent)}) {
        RawMesh m = buildMesh(a, 0);
        double vol = 0;
        int agree = 0, total = 0;
        for (size_t i = 0; i < m.i.size(); i += 3) {
            const RawVertex &p = m.v[m.i[i]], &q = m.v[m.i[i + 1]], &s = m.v[m.i[i + 2]];
            vol += dot(p.p, cross(q.p, s.p)) / 6.0;
            Vec3 g = cross(q.p - p.p, s.p - p.p);
            if (length(g) < 1e-9f) continue;
            ++total;
            if (dot(g, p.n + q.n + s.n) > 0) ++agree;
        }
        if (!(vol > 0 && agree == total)) std::printf("      %s volume %.4f, %d of %d faces agree with normals\n", archInfo(a).name, vol, agree, total);
        CHECK(vol > 0);
        CHECK(agree == total);
    }
}

// --- World generation ------------------------------------------------------------------------------

TEST("cells are pure functions of their key") {
    WorldDesc w;
    std::vector<CellKey> keys;
    for (int y = -3; y < 5; ++y)
        for (int x = -3; x < 5; ++x)
            for (int k = 0; k < static_cast<int>(CellKind::Count); ++k) keys.push_back({x, y, static_cast<CellKind>(k)});
    std::map<size_t, uint64_t> serial;
    for (size_t i = 0; i < keys.size(); ++i) serial[i] = generateCell(w, keys[i]).contentHash;
    std::vector<uint64_t> threaded(keys.size());
    std::vector<std::thread> pool;
    for (int t = 0; t < 4; ++t)
        pool.emplace_back([&, t] { for (size_t i = keys.size(); i-- > 0;) if (static_cast<int>(i % 4) == t) threaded[i] = generateCell(w, keys[i]).contentHash; });
    for (std::thread& t : pool) t.join();
    int diff = 0;
    for (size_t i = 0; i < keys.size(); ++i) diff += threaded[i] != serial[i];
    CHECK(diff == 0);
    // Golden hash over the whole block. A change here means saved games and network peers would disagree
    // about the world: bump the world version instead of editing it casually.
    uint64_t all = 0;
    for (const auto& s : serial) all = hashCombine(all, s.second);
    std::printf("    block hash 0x%016llx over %zu cells\n", static_cast<unsigned long long>(all), keys.size());
    CHECK(all == AE_GOLDEN_WORLD_HASH);
    WorldDesc other;
    other.seed = 1234;
    CHECK(generateCell(other, {1, 0, CellKind::Shell}).contentHash != generateCell(w, {1, 0, CellKind::Shell}).contentHash);
}

TEST("instance bounds are conservative, including moving lanes") {
    WorldDesc w;
    int outside = 0;
    size_t total = 0;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            for (int k = 0; k < static_cast<int>(CellKind::Count); ++k) {
                CellPayload p = generateCell(w, {x, y, static_cast<CellKind>(k)});
                for (const InstanceGroup& g : p.groups)
                    for (uint32_t i = 0; i < g.count; ++i) {
                        const gpu::GpuInstance& inst = p.instances[g.first + i];
                        // Box centre in cell space; the pivot itself may lie outside the box (hover cars).
                        const ArchInfo& info = archInfo(instanceArch(inst));
                        Vec3 scale{halfToFloat(inst.scaleXY & 0xffff), halfToFloat(static_cast<uint16_t>(inst.scaleXY >> 16)), halfToFloat(inst.scaleZArch & 0xffff)};
                        Vec3 pos = inst.position + rotate(unpackQuat1010102(inst.rotation), info.center * scale);
                        for (float t : {0.0f, 1.7f, 33.3f, 1000.0f}) {
                            Vec3 q = pos;
                            if ((instanceFlags(inst) & AE_INST_TRAFFIC) && g.length > 0) {
                                float along = dot(inst.position, g.animDir);
                                q = pos + g.animDir * (laneWrap(along, g.axisLo, g.length, std::fmod(g.speed * t, g.length)) - along);
                            }
                            for (int a = 0; a < 3; ++a) outside += q[a] < g.bounds.lo[a] - 1e-2f || q[a] > g.bounds.hi[a] + 1e-2f;
                        }
                        ++total;
                    }
            }
    std::printf("    %zu instances in an 8x8 block\n", total);
    CHECK(outside == 0);
}

TEST("traffic lanes repeat per run so wrapping vehicles do not pop") {
    WorldDesc w;
    CellPayload a = generateCell(w, {0, 0, CellKind::Traffic}), b = generateCell(w, {0, 4, CellKind::Traffic}), c = generateCell(w, {0, -8, CellKind::Traffic});
    CHECK(!a.instances.empty());
    CHECK(a.contentHash == b.contentHash && a.contentHash == c.contentHash);
    CHECK(generateCell(w, {0, 1, CellKind::Traffic}).instances.empty());
}

// --- GPU range allocator ---------------------------------------------------------------------------

TEST("range allocator never overlaps and coalesces fully") {
    RangeAllocator alloc(1 << 17, AE_CULL_GROUP);
    Rng r(9);
    std::map<uint32_t, uint32_t> live;
    int overlaps = 0, failed = 0;
    for (int i = 0; i < 40000; ++i) {
        if (live.size() < 40 || r.chance(0.52f)) {
            uint32_t n = 1 + static_cast<uint32_t>(r.below(1800));
            uint32_t o = alloc.allocate(n);
            if (o == RangeAllocator::kInvalid) { ++failed; } else {
                auto next = live.lower_bound(o);
                if (next != live.end() && next->first < o + n) ++overlaps;
                if (next != live.begin()) { auto prev = std::prev(next); if (prev->first + prev->second > o) ++overlaps; }
                CHECK(o % AE_CULL_GROUP == 0);
                live[o] = n;
            }
        }
        if (!live.empty() && (live.size() > 220 || r.chance(0.48f))) {
            auto it = live.begin();
            std::advance(it, r.below(static_cast<int>(live.size())));
            alloc.release(it->first, it->second);
            live.erase(it);
        }
    }
    CHECK(overlaps == 0);
    CHECK(failed > 0);  // the full-pool path was exercised
    std::printf("    %d allocations refused at capacity\n", failed);
    for (const auto& l : live) alloc.release(l.first, l.second);
    CHECK(alloc.used() == 0 && alloc.holes() == 1 && alloc.largestFree() == alloc.capacity());
}

// --- Streaming -------------------------------------------------------------------------------------

struct MockSink : IStreamSink {
    std::map<std::tuple<int, int, int>, uint64_t> live;
    int commits = 0, releases = 0;
    bool commit(std::shared_ptr<CellPayload> p) override {
        auto k = std::make_tuple(p->key.x, p->key.y, static_cast<int>(p->key.kind));
        CHECK(live.count(k) == 0);
        live[k] = fnv1a(p->instances.data(), p->instances.size() * sizeof(gpu::GpuInstance));
        ++commits;
        return true;
    }
    void release(CellKey k) override {
        CHECK(live.erase(std::make_tuple(k.x, k.y, static_cast<int>(k.kind))) == 1);
        ++releases;
    }
};

static StreamView viewAt(double x, double y, double z, Traversal m, Vec3 v = {}) {
    StreamView s;
    s.x = x; s.y = y; s.z = z; s.mode = m; s.velocity = v;
    return s;
}

TEST("resident set does not depend on how the player got there") {
    WorldDesc w;
    DamageJournal j;
    MockSink direct, wandered;
    StreamingManager a(w, direct, j, 0), b(w, wandered, j, 3);
    StreamView goal = viewAt(290, 420, 2, Traversal::OnFoot);
    a.flush(goal);
    b.flush(viewAt(-600, 100, 160, Traversal::Hover));
    b.flush(viewAt(900, 900, 2, Traversal::Driving));
    b.flush(goal);
    // The wandering manager may keep extra cells inside the hysteresis band; every wanted cell must match.
    int missing = 0, different = 0;
    for (const auto& [k, h] : direct.live) {
        auto it = wandered.live.find(k);
        if (it == wandered.live.end()) ++missing; else different += it->second != h;
    }
    std::printf("    %zu cells wanted, %zu resident after wandering\n", direct.live.size(), wandered.live.size());
    CHECK(missing == 0 && different == 0);
}

TEST("standing on a cell boundary does not thrash") {
    WorldDesc w;
    DamageJournal j;
    MockSink sink;
    StreamingManager m(w, sink, j, 0);
    StreamBudget b;
    m.flush(viewAt(64, 64, 2, Traversal::OnFoot));
    for (int i = 0; i < 40; ++i) m.update(viewAt(64 + (i & 1 ? 3 : -3), 64 + (i & 2 ? 3 : -3), 2, Traversal::OnFoot), b);
    int c0 = sink.commits, r0 = sink.releases;
    for (int i = 0; i < 400; ++i) m.update(viewAt(64 + (i & 1 ? 3 : -3), 64 + (i & 2 ? 3 : -3), 2, Traversal::OnFoot), b);
    CHECK(sink.commits == c0 && sink.releases == r0);
}

TEST("upload budget is respected") {
    WorldDesc w;
    DamageJournal j;
    MockSink sink;
    StreamingManager m(w, sink, j, 0);
    StreamBudget b;
    b.uploadBytes = 48 * 1024;
    size_t worst = 0;
    int stalls = 0;
    for (int i = 0; i < 200; ++i) {
        m.update(viewAt(0, i * 1.5, 30, Traversal::Hover, {0, 90, 0}), b);
        if (m.stats().committed > 1) worst = std::max(worst, m.stats().bytesCommitted);
        stalls += m.stats().budgetStalls;
    }
    CHECK_LT("largest multi-cell commit (bytes)", static_cast<double>(worst), static_cast<double>(b.uploadBytes + 1));
    CHECK(stalls > 0);  // the budget was actually exercised
}

TEST("no holes near the player at pursuit speed") {
    // Hover pursuit: 140 m/s through the canyon, weaving in altitude between street and skybridge height,
    // at 60 updates per second with the default budgets and three workers running in real time.
    WorldDesc w;
    DamageJournal j;
    MockSink sink;
    StreamingManager m(w, sink, j, 3);
    StreamBudget b;
    m.flush(viewAt(38, 0, 12, Traversal::Hover, {0, 140, 0}));
    int holes = 0, checked = 0;
    for (int f = 0; f < 480; ++f) {
        double t = f / 60.0, y = 140.0 * t, x = 38 + 14 * std::sin(t * 1.3), z = 24 + 20 * std::sin(t * 0.9);
        StreamView v = viewAt(x, y, z, Traversal::Hover, {static_cast<float>(18 * std::cos(t * 1.3)), 140, 0});
        m.update(v, b);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));  // far less than a 16 ms frame gives the workers
        for (int dy = -1; dy <= 2; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = static_cast<int>(std::floor(x / 64)) + dx, cy = static_cast<int>(std::floor(y / 64)) + dy;
                for (CellKind k : {CellKind::Shell, CellKind::Structure, CellKind::PropsStreet, CellKind::PropsMid}) {
                    ++checked;
                    holes += !m.isResident({cx, cy, k});
                }
            }
    }
    std::printf("    %d cell checks over %.0f m of flight, %d commits, %d releases\n", checked, 140.0 * 8, sink.commits, sink.releases);
    CHECK(holes == 0);
}

TEST("changing traversal state never drops the ground under the player") {
    WorldDesc w;
    DamageJournal j;
    MockSink sink;
    StreamingManager m(w, sink, j, 0);
    StreamBudget b;
    m.flush(viewAt(38, 100, 2, Traversal::OnFoot));
    const Traversal seq[] = {Traversal::Interior, Traversal::OnFoot, Traversal::Driving, Traversal::Hover, Traversal::OnFoot};
    int missing = 0;
    for (Traversal t : seq)
        for (int i = 0; i < 30; ++i) {
            m.update(viewAt(38, 100, 2, t), b);
            for (CellKind k : {CellKind::Structure, CellKind::PropsStreet}) missing += !m.isResident({0, 1, k});
        }
    CHECK(missing == 0);
}

TEST("street props drop out with altitude and return on descent") {
    WorldDesc w;
    DamageJournal j;
    MockSink sink;
    StreamingManager m(w, sink, j, 0);
    m.flush(viewAt(38, 100, 30, Traversal::Hover));
    CHECK(m.isResident({0, 1, CellKind::PropsStreet}));
    m.flush(viewAt(38, 100, 220, Traversal::Hover));
    CHECK(!m.isResident({0, 1, CellKind::PropsStreet}));
    CHECK(m.isResident({0, 1, CellKind::Structure}));
    m.flush(viewAt(38, 100, 30, Traversal::Hover));
    CHECK(m.isResident({0, 1, CellKind::PropsStreet}));
}

// --- Destruction -----------------------------------------------------------------------------------

TEST("cover damage survives streaming out and back in") {
    WorldDesc w;
    DamageJournal j;
    CellKey key{0, 1, CellKind::PropsStreet};
    CellPayload p = generateCell(w, key);
    int idx = -1;
    for (size_t i = 0; i < p.instances.size(); ++i) if (instanceArch(p.instances[i]) == ArchBarrier) { idx = static_cast<int>(i); break; }
    CHECK(idx >= 0);
    if (idx < 0) return;
    const gpu::GpuInstance inst = p.instances[static_cast<size_t>(idx)];
    Quat q = unpackQuat1010102(inst.rotation);
    Vec3 side = rotate(q, {1, 0, 0});
    float d = 0;
    int hit = raycastCover(p, inst.position + side * 5.0f + Vec3{0, 0, 0.5f}, -side, 20, d);
    CHECK(hit == idx);
    CHECK_NEAR(d, 5.0f - archInfo(ArchBarrier).half.x, 0.02f);
    uint32_t i = static_cast<uint32_t>(idx);
    CHECK(!j.hit(key, i, 1000, 9000).changedStage());
    CHECK(j.hit(key, i, 2600, 9000).after == DamageStage::Damaged);
    MockSink sink;
    StreamingManager m(w, sink, j, 0);
    m.flush(viewAt(38, 100, 2, Traversal::OnFoot));
    m.flush(viewAt(5000, 100, 2, Traversal::OnFoot));
    CHECK(!m.isResident(key));
    m.flush(viewAt(38, 100, 2, Traversal::OnFoot));
    CellPayload pristine = generateCell(w, key), damaged = pristine;
    j.apply(damaged);
    CHECK(((damaged.instances[i].state >> 8) & 255u) == j.damageAt(key, i));
    CHECK(sink.live[std::make_tuple(0, 1, static_cast<int>(CellKind::PropsStreet))] == fnv1a(damaged.instances.data(), damaged.instances.size() * 32));
    CHECK(sink.live[std::make_tuple(0, 1, static_cast<int>(CellKind::PropsStreet))] != pristine.contentHash);
    CHECK(j.hit(key, i, 99999, 9000).after == DamageStage::Destroyed);
    j.apply(p);
    float d2 = 0;
    CHECK(raycastCover(p, inst.position + side * 2.0f + Vec3{0, 0, 0.5f}, -side, 3, d2) != idx);  // rubble stops blocking
}

// --- Planar reflection gating ----------------------------------------------------------------------

static PlaneRect rectAt(Vec3 c, float hu, float hv, float worldZ) {
    PlaneRect r;
    r.center = c; r.halfU = hu; r.halfV = hv; r.worldD = worldZ;
    return r;
}

TEST("planar gating rejects for the documented reasons") {
    CVars cv;
    Mat4 view = viewRotation({0, 1, -0.05f});
    Mat4 vp = perspectiveReverseZ(1.0f, 0.5625f, 0.1f) * view;
    auto verdict = [&](std::vector<PlaneRect> r) { PlanarSelector s; return s.select(r, vp, view, cv, 1 / 60.0f)[0].reject; };
    CHECK(verdict({rectAt({0, 30, -1.7f}, 13, 32, 0)}) == PlaneReject::None);
    CHECK(verdict({rectAt({0, 30, 1.0f}, 13, 32, 0)}) == PlaneReject::BelowPlane);
    CHECK(verdict({rectAt({0, 200, -1.7f}, 13, 32, 0)}) == PlaneReject::TooFar);
    CHECK(verdict({rectAt({0, -40, -1.7f}, 13, 20, 0)}) == PlaneReject::OutsideFrustum);
    CHECK(verdict({rectAt({0, 40, -1.7f}, 0.8f, 0.8f, 0)}) == PlaneReject::TooSmall);
    PlanarSelector s;
    auto g = s.select({rectAt({0, 30, -1.7f}, 13, 32, 0), rectAt({0, 94, -1.7f}, 13, 32, 0), rectAt({16, 20, -1.25f}, 8, 10, 0.45f)}, vp, view, cv, 1 / 60.0f);
    CHECK(g.size() == 2);                    // the two boulevard cells merged into one render
    CHECK(g[0].rects.size() == 2 && g[0].active());
    CHECK(g[1].reject == PlaneReject::NotTopRanked);
    cv.planarEnable = 0;
    CHECK(verdict({rectAt({0, 30, -1.7f}, 13, 32, 0)}) == PlaneReject::Disabled);
}

TEST("plane choice is stable when two planes are nearly equal") {
    CVars cv;
    PlanarSelector s;
    Mat4 view = viewRotation({0, 1, -0.05f});
    Mat4 vp = perspectiveReverseZ(1.0f, 0.5625f, 0.1f) * view;
    uint64_t first = 0;
    int switches = 0;
    for (int f = 0; f < 200; ++f) {
        float w = 0.04f * std::sin(static_cast<float>(f) * 1.7f);  // a few percent of coverage noise
        auto g = s.select({rectAt({-9, 25, -1.7f}, 8 + w, 15, 0), rectAt({9, 25, -1.7001f}, 8 - w, 15, 0.5f)}, vp, view, cv, 1 / 60.0f);
        if (f == 0) first = g[0].id;
        switches += g[0].id != first;
    }
    CHECK(switches == 0);
}

TEST("cropped reflection frustum keeps everything visible in the mirror") {
    CVars cv;
    Mat4 view = viewRotation(normalize(Vec3{0.1f, 1, -0.10f}));
    Mat4 vp = perspectiveReverseZ(1.0f, 0.5625f, 0.1f) * view;
    PlanarSelector s;
    auto groups = s.select({rectAt({3, 25, -1.7f}, 9, 14, 0)}, vp, view, cv, 1 / 60.0f);
    const PlaneGroup& g = groups[0];
    Mat4 rvp = reflectedViewProj(vp, g.plane);
    Vec4 full[6], crop[6];
    extractFrustum(rvp, full);
    croppedFrustum(rvp, g.ndc, crop);
    Rng r(4);
    int wrong = 0, culledExtra = 0, inFull = 0;
    for (int i = 0; i < 40000; ++i) {
        Vec3 p{r.range(-60, 60), r.range(1, 160), r.range(-1.7f, 60)};
        Vec4 c = rvp * Vec4{p.x, p.y, p.z, 1};
        if (c.w <= 0.1f) continue;
        float x = c.x / c.w, y = c.y / c.w;
        bool visible = x > g.ndc[0] && x < g.ndc[2] && y > g.ndc[1] && y < g.ndc[3];
        bool kept = aabbInFrustum(crop, p, {0, 0, 0});
        wrong += visible && !kept;
        if (aabbInFrustum(full, p, {0, 0, 0})) { ++inFull; culledExtra += !kept; }
    }
    CHECK(wrong == 0);
    CHECK_GT("share of the full mirror frustum culled by cropping", static_cast<double>(culledExtra) / inFull, 0.15);
}

TEST("planar governor converges, suspends and recovers") {
    CVars cv;
    PlanarGovernor g;
    g.reset(cv.planarScale);
    auto run = [&](float msAtFull, int frames) { float ms = 0; for (int i = 0; i < frames; ++i) { ms = msAtFull * g.scale() * g.scale(); g.feed(g.suspended() ? 0 : ms, cv); } return ms; };
    CHECK_LT("cost after convergence (ms), budget 1.6", run(9.0f, 240), 1.65);
    CHECK(!g.suspended());
    float before = g.scale();
    run(3.0f, 400);
    CHECK(g.scale() > before);
    CHECK_LT("scale never exceeds the authored value", g.scale(), cv.planarScale + 1e-4);
    bool suspended = false;
    for (int i = 0; i < 60; ++i) { run(60.0f, 1); suspended |= g.suspended(); }
    CHECK(suspended);
    run(3.0f, 500);
    CHECK(!g.suspended());
}

// --- Simulation ------------------------------------------------------------------------------------

TEST("weather transitions are smooth and bounded") {
    Weather w(WeatherState::Clear);
    float last = 0, worst = 0;
    const WeatherState seq[] = {WeatherState::AcidStorm, WeatherState::Clearing, WeatherState::Clear, WeatherState::Drizzle, WeatherState::AcidStorm};
    bool inRange = true;
    for (WeatherState s : seq) {
        w.request(s);
        for (int i = 0; i < 60 * 120; ++i) {
            w.step(1 / 60.0f);
            worst = std::max(worst, std::fabs(w.out().puddleLevel - last));
            last = w.out().puddleLevel;
            inRange &= w.out().wetness >= 0 && w.out().wetness <= 1 && w.out().puddleLevel >= 0 && w.out().puddleLevel <= 1;
        }
        std::printf("    after 120 s of %-10s rain %5.1f mm/h  wet %.2f  puddle %.2f  haze %.4f /m\n", weatherName(s), w.out().rainRate, w.out().wetness, w.out().puddleLevel, w.out().fogDensity);
    }
    CHECK(inRange);
    CHECK_LT("largest per-frame puddle change", worst, 1e-3);
    Weather soaked(WeatherState::AcidStorm);
    soaked.request(WeatherState::Clear);
    for (int i = 0; i < 60 * 30; ++i) soaked.step(1 / 60.0f);
    CHECK_GT("puddles remain 30 s after the rain stops", soaked.out().puddleLevel, 0.5);
    CHECK(tyreGrip(1, 1, 45) < tyreGrip(1, 0, 45) && tyreGrip(1, 0, 45) < tyreGrip(0, 0, 45));
}

TEST("heat escalates fast, decays slowly, and does not flicker") {
    Heat h;
    h.crime(0.9f, false);
    CHECK(h.level() == 0);
    h.crime(1.2f, true);
    CHECK(h.level() == 1 && h.phase() == HeatPhase::Pursuit);
    h.crime(2.0f, true);
    CHECK(h.level() == 3);
    int changes = 0, last = h.level();
    for (int i = 0; i < 600; ++i) {  // line of sight flickering every few frames
        h.step(1 / 60.0f, (i / 5) % 2 == 0);
        changes += h.level() != last;
        last = h.level();
    }
    CHECK(changes == 0);
    float t = 0;
    while (h.level() > 0 && t < 1000) { h.step(1 / 60.0f, false); t += 1 / 60.0f; }
    CHECK_GT("seconds to shake level 3", t, 25);
    CHECK_LT("seconds to shake level 3", t, 200);
    CHECK(h.phase() == HeatPhase::Calm);
    for (int l = 1; l <= 5; ++l) CHECK(heatResponse(l).searchlights <= AE_MAX_SPOT_SHADOWS && heatResponse(l).groundUnits >= heatResponse(l - 1).groundUnits);
}

TEST("flicker stays in range and strobes have the right duty cycle") {
    for (uint32_t c = 0; c < 5; ++c) {
        double sum = 0;
        for (int i = 0; i < 20000; ++i) {
            float v = gpu::aeFlicker(c, 0.37f, static_cast<float>(i) * 0.004f);
            CHECK(v >= 0 && v <= 1.01f);
            sum += v;
        }
        if (c == AE_FLICKER_STROBE) CHECK_NEAR(sum / 20000, 0.1 + 0.9 * 0.02, 0.02);
    }
}

// --- Configuration ---------------------------------------------------------------------------------

TEST("shipped configuration parses for every tier") {
    std::string text;
    CHECK(loadTextFile(std::string(AETHER_SOURCE_DIR) + "/config/aether.ini", text));
    for (const char* tier : {"tier.ultra", "tier.high", "tier.medium", "tier.low"}) {
        CVars cv;
        std::vector<std::string> errors;
        CHECK(applyIniSection(cv, text, tier, errors));
        for (const std::string& e : errors) std::printf("      %s: %s\n", tier, e.c_str());
    }
    CVars low;
    std::vector<std::string> errors;
    applyIniSection(low, text, "tier.low", errors);
    CHECK(low.planarEnable == 0);
    CVars bad;
    CHECK(!applyIniSection(bad, "r.Planar.Typo = 1\n", "", errors));
    CHECK(!applyIniSection(bad, "r.Planar.Enable = yes\n", "", errors));
}

int main(int argc, char** argv) { return aetest::runAll(argc > 1 ? argv[1] : nullptr); }
