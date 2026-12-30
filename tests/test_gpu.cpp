// Rendered regression checks. Every check that guards a feature also runs with that feature switched off and
// requires the same metric to fail: a check whose negative control passes is not measuring anything.
//
//   test_gpu              all groups
//   test_gpu "bloom:"     one group (substring match on the case name)
//   AETHER_VALIDATION=1   run under the Vulkan validation layer
//
// Nothing here depends on speed, so the suite is meaningful on a software Vulkan device.
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>

#include "app/director.h"
#include "check.h"
#include "core/rng.h"
#include "render/materials.h"
#include "render/renderer.h"

using namespace aether;

namespace {

rhi::Device& device() {
    static rhi::Device dev([] {
        rhi::Device::Options o;
        o.validation = std::getenv("AETHER_VALIDATION") != nullptr;
        return o;
    }());
    return dev;
}

// Shipping defaults with smaller maps; the sizes do not take part in anything measured below.
CVars testCVars() {
    CVars cv;
    cv.shadowRes = 512;
    cv.shadowSpotRes = 256;
    cv.fogGridX = 80;
    cv.fogGridY = 45;
    cv.fogGridZ = 32;
    cv.hudEnable = 0;
    cv.exposureAuto = 0;
    cv.exposureEV = 5.5f;
    return cv;
}

// For checks that isolate one system: everything that neither feeds it nor reads from it is off.
CVars onlyCVars(bool fog, bool taa) {
    CVars cv = testCVars();
    cv.planarEnable = cv.ssrEnable = cv.bloomEnable = cv.aoEnable = 0;
    cv.fogEnable = fog;
    cv.taaEnable = taa;
    return cv;
}

struct Img {
    int w = 0, h = 0, c = 0;
    std::vector<float> v;
    float at(int x, int y, int k = 0) const { return v[static_cast<size_t>((y * w + x) * c + k)]; }
    float luma(int x, int y) const { return 0.2126f * at(x, y, 0) + 0.7152f * at(x, y, 1) + 0.0722f * at(x, y, 2); }
};

struct Rig {
    Renderer renderer;
    DamageJournal journal;
    StreamingManager stream;
    std::string loaded;

    Rig(uint32_t w, uint32_t h, const CVars& cv, bool hdr10 = false) : renderer(device(), desc(w, h, hdr10), cv), stream({}, renderer.scene(), journal, 0) {}
    ~Rig() { device().waitIdle(); }
    static Renderer::Desc desc(uint32_t w, uint32_t h, bool hdr10) {
        Renderer::Desc d;
        d.renderW = d.outputW = w;
        d.renderH = d.outputH = h;
        d.textureSize = 64;
        d.hdr10 = hdr10;
        return d;
    }
    // Scripted shot at time t. `edit` may change anything before the frame is recorded.
    void shot(const std::string& name, double t, float dt, bool cut, const CVars& cv, const std::function<void(FrameInput&)>& edit = {}) {
        const ShotInfo& s = *findShot(name);
        const CameraState cam = shotCamera(s, t);
        StreamView v;
        v.x = cam.position.x; v.y = cam.position.y; v.z = cam.position.z;
        v.velocity = cam.velocity;
        v.forward = cam.forward;
        v.mode = cam.mode;
        VkCommandBuffer cmd = device().beginFrame();
        if (loaded != name) { stream.flush(v); renderer.scene().uploadNow(); loaded = name; }
        FrameInput in;
        const Weather weather(s.weather);
        directFrame(s, cam, t, dt, weather.out(), in);
        in.cameraCut = cut;
        in.instantFade = true;
        if (edit) edit(in);
        renderer.render(cmd, in, cv);
        device().endFrame();
    }
    // Empty space far above the city: only the objects a test adds, and the sky.
    void vacuum(DVec3 cam, Vec3 forward, double t, bool cut, const CVars& cv, const std::vector<DynamicObject>& objects) {
        FrameInput in;
        in.camera = cam;
        in.forward = forward;
        in.fovY = 0.9f;
        in.time = t;
        in.cameraCut = cut;
        in.instantFade = true;
        in.weather = Weather(WeatherState::Clear).out();
        in.sunLux = 0;
        in.objects = objects;
        VkCommandBuffer cmd = device().beginFrame();
        renderer.render(cmd, in, cv);
        device().endFrame();
    }
    Img grab(const char* name, uint32_t mip = 0, uint32_t layer = 0) {
        rhi::Image* i = renderer.image(name);
        Img r;
        if (!CHECK(i != nullptr)) return r;
        r.v = renderer.readFloat(*i, mip, layer);
        r.w = static_cast<int>(i->extent(mip).width);
        r.h = static_cast<int>(i->extent(mip).height);
        r.c = static_cast<int>(r.v.size() / static_cast<size_t>(r.w * r.h));
        return r;
    }
    Img ldr() {
        const std::vector<uint8_t> b = renderer.readLdr();
        Img r;
        r.w = static_cast<int>(renderer.desc().outputW);
        r.h = static_cast<int>(renderer.desc().outputH);
        r.c = static_cast<int>(b.size() / static_cast<size_t>(r.w * r.h));
        r.v.assign(b.begin(), b.end());
        for (float& x : r.v) x /= 255.0f;
        return r;
    }
    const rhi::PassTiming* pass(const char* name) {
        device().waitIdle();
        renderer.graph().resolve();
        return renderer.graph().find(name);
    }
};

// One renderer per resolution, reused: every sequence starts with a camera cut, which drops all history.
Rig& rig(uint32_t w = 320, uint32_t h = 180) {
    device();  // constructed first, so it is destroyed after the renderer
    static std::unique_ptr<Rig> r;
    if (!r || r->renderer.desc().renderW != w || r->renderer.desc().renderH != h) {
        r.reset();
        r = std::make_unique<Rig>(w, h, testCVars());
    }
    return *r;
}

int differing(const Img& a, const Img& b, float eps) {
    int n = 0;
    for (int y = 0; y < a.h; ++y)
        for (int x = 0; x < a.w; ++x) {
            float d = 0;
            for (int k = 0; k < a.c; ++k) d = std::max(d, std::fabs(a.at(x, y, k) - b.at(x, y, k)));
            n += d > eps;
        }
    return n;
}

DynamicObject object(int arch, DVec3 p, Vec3 scale, Vec3 tint) {
    DynamicObject o;
    o.arch = arch;
    o.position = p;
    o.scale = scale;
    o.tint = tint;
    return o;
}

// --- Shader kernels --------------------------------------------------------------------------------

std::vector<Vec4> kernel(const char* name, uint32_t count, uint32_t outputs, const rhi::Buffer* src = nullptr, const gpu::FrameConstants* fc = nullptr) {
    rhi::Device& dev = device();
    rhi::Buffer out = dev.createBuffer("test output", outputs * 16, true);
    std::memset(out.mapped, 0, outputs * 16);
    const VkPipeline p = dev.createCompute(name);
    const uint32_t push[4] = {out.index, count, src ? src->index : ~0u, 0};
    const gpu::FrameConstants zero{};
    VkCommandBuffer cmd = dev.beginFrame();
    dev.setFrameConstants(fc ? fc : &zero, sizeof(gpu::FrameConstants));
    dev.bindGlobals(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    dev.push(cmd, push, sizeof(push));
    vkCmdDispatch(cmd, count, 1, 1);
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
    mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
    dev.endFrame();
    dev.waitIdle();
    std::vector<Vec4> r(outputs);
    std::memcpy(r.data(), out.mapped, outputs * 16);
    dev.destroy(p);
    dev.destroy(out);
    return r;
}

}  // namespace

TEST("shader: white furnace, multiple scattering restores lost energy") {
    const auto r = kernel("test_furnace", 50, 50);
    float lo = 9, hi = 0, single = 9, fit = 0;
    for (const Vec4& v : r) {
        lo = std::min(lo, v.y); hi = std::max(hi, v.y);
        single = std::min(single, v.x);
        fit = std::max(fit, std::fabs(v.z - v.x));
    }
    CHECK_GT("lowest directional albedo, compensated", lo, 0.93);
    CHECK_LT("highest directional albedo, compensated", hi, 1.07);
    CHECK_LT("analytic split-sum fit, largest error", fit, 0.035);
    CHECK_LT("control: lowest without compensation", single, 0.93);
}

TEST("shader: phase function integrates to one") {
    for (const Vec4& v : kernel("test_phase", 10, 10)) CHECK_NEAR(v.x, 1.0f, 0.004f);
}

TEST("shader: wet surfaces darken like wet surfaces, not like a multiply") {
    const auto r = kernel("test_wet", 25, 25);
    float err = 0, roughest = 0, f0 = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        const float a = 0.02f + 0.96f * static_cast<float>(i) / 24.0f, ref = a * (1 - 0.472f) / (1 - 0.472f * a);
        err = std::max(err, std::fabs(r[i].x - ref));
        roughest = std::max(roughest, r[i].y);
        f0 = std::max(f0, std::fabs(r[i].z - 0.0204f));
    }
    CHECK_LT("albedo error against Lekner & Dorf", err, 1e-3);
    CHECK_LT("roughness of standing water", roughest, 0.05);
    CHECK_LT("F0 error of standing water", f0, 1e-3);
    CHECK_LT("dark asphalt keeps (fraction of dry)", r.front().x / 0.02f, 0.55);
    CHECK_GT("white paint keeps (fraction of dry)", r.back().x / 0.98f, 0.95);
}

TEST("shader: a mirror shows an area light at its own radiance") {
    float lo = 9, hi = 0;
    for (const Vec4& v : kernel("test_mirror", 8, 8)) { lo = std::min(lo, v.x); hi = std::max(hi, v.x); }
    CHECK_GT("weakest highlight, share of F0 * source radiance", lo, 0.88);
    CHECK_LT("strongest highlight", hi, 1.05);
}

TEST("shader: analytic rectangle irradiance against brute force") {
    double worst = 0, sum = 0;
    const auto r = kernel("test_rect", 64, 64);
    for (const Vec4& v : r) {
        const double e = std::fabs(static_cast<double>(v.x - v.y));
        worst = std::max(worst, e);
        sum += e / std::max(static_cast<double>(v.y), 0.02);
    }
    CHECK_LT("largest absolute error (nits per nit)", worst, 0.03);
    CHECK_LT("mean relative error", sum / static_cast<double>(r.size()), 0.05);
}

TEST("shader: froxel depth mapping round-trips and fog obeys Beer-Lambert") {
    gpu::FrameConstants fc{};
    fc.fogNear = 0.5f; fc.fogFar = 220; fc.fogDepthExp = 3.6f; fc.fogDensity = 0.011f; fc.smogThickness = 1;
    fc.smogHeight = 1e4f;
    fc.fogX = 160; fc.fogY = 90; fc.fogZ = 64;
    for (const Vec4& v : kernel("test_fog", 64, 64, nullptr, &fc)) {
        CHECK_NEAR(v.x, v.y, 2e-4f);
        CHECK_NEAR(v.w, std::exp(-0.011f * v.z), 2e-3f);
    }
}

TEST("shader: instance decoding matches the CPU packer") {
    const uint32_t n = 64;
    rhi::Buffer src = device().createBuffer("test instances", n * sizeof(gpu::GpuInstance), true);
    std::vector<Quat> q(n);
    std::vector<Vec3> s(n);
    Rng r(11);
    for (uint32_t i = 0; i < n; ++i) {
        q[i] = quatAxisAngle(normalize(Vec3{r.range(-1, 1), r.range(-1, 1), r.range(-1, 1) + 0.01f}), r.range(-3, 3));
        s[i] = {r.range(0.1f, 60), r.range(0.1f, 60), r.range(0.1f, 400)};
        gpu::GpuInstance inst{};
        inst.rotation = packQuat1010102(q[i]);
        inst.scaleXY = floatToHalf(s[i].x) | (static_cast<uint32_t>(floatToHalf(s[i].y)) << 16);
        inst.scaleZArch = floatToHalf(s[i].z) | (i << 16);
        inst.tintEmissive = 128u << 24;
        src.as<gpu::GpuInstance>()[i] = inst;
    }
    const auto out = kernel("test_decode", n, n * 2, &src);
    float rot = 0, scale = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const Vec3 v = rotate(q[i], {0.3f, -0.5f, 0.8f});
        rot = std::max({rot, std::fabs(v.x - out[i * 2].x), std::fabs(v.y - out[i * 2].y), std::fabs(v.z - out[i * 2].z)});
        scale = std::max({scale, std::fabs(out[i * 2 + 1].x / s[i].x - 1), std::fabs(out[i * 2 + 1].z / s[i].z - 1)});
        CHECK(static_cast<uint32_t>(out[i * 2 + 1].w) == i);
        CHECK_NEAR(out[i * 2].w, 1.0f, 1e-4f);
    }
    CHECK_LT("largest rotated-vector error", rot, 0.006);
    CHECK_LT("largest relative scale error", scale, 1e-3);
    device().destroy(src);
}

TEST("shader: interior mapping stays bounded for rays in a wall plane") {
    float hi = 0, lo = 0;
    for (const Vec4& v : kernel("test_interior", 64, 64)) {
        CHECK(std::isfinite(v.x) && std::isfinite(v.y));
        hi = std::max({hi, v.x, v.y});
        lo = std::min({lo, v.z, v.w});
    }
    CHECK_LT("brightest interior sample, relative to the lamp", hi, 8.0);
    CHECK_GT("darkest interior sample", lo, -1e-6);
}

TEST("shader: material library is physically plausible") {
    MaterialTable t = buildMaterials();
    for (const std::string& e : validateMaterials(t)) { std::printf("    %s\n", e.c_str()); CHECK(false); }
    CHECK(t.defs.size() > 50);
    for (MaterialDef& d : t.defs)
        if (!std::strcmp(d.name, "asphalt_oil_slicked")) d.m.baseColor = {0.004f, 0.004f, 0.004f};  // control: "video black" asphalt
    CHECK(!validateMaterials(t).empty());
}

// --- Culling and overdraw --------------------------------------------------------------------------

TEST("culling: occlusion never removes a visible pixel, even in fast motion") {
    Rig& r = rig(480, 270);
    // Low flight along the boulevard with a hard yaw: large disocclusions every frame.
    auto run = [&](bool hiz, bool twoPhase) {
        CVars cv = testCVars();
        cv.instHiZ = hiz;
        cv.instTwoPhase = twoPhase;
        cv.planarEnable = 0;
        cv.fogEnable = 0;
        for (int i = 0; i < 7; ++i)
            r.shot("boulevard", 0.2, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) {
                const float a = 0.10f * static_cast<float>(i);
                in.camera = {14.0 + 3.4 * i, 20.0 + 1.5 * i, 2.2};
                in.forward = normalize(Vec3{std::sin(a - 0.3f), std::cos(a - 0.3f), 0.05f});
                in.objects.clear();
            });
        return r.grab("depth");
    };
    const Img reference = run(false, false);
    const FrameStats off = r.renderer.stats();
    const Img culled = run(true, true);
    const FrameStats on = r.renderer.stats();
    const Img onePhase = run(true, false);
    CHECK_LT("pixels that differ from the unculled image", differing(reference, culled, 0), 0.5);
    CHECK_GT("control: pixels lost without the second phase", differing(reference, onePhase, 0), 20);
    const double a = off.view[AE_VIEW_MAIN_EARLY].visible, b = on.view[AE_VIEW_MAIN_EARLY].visible + on.view[AE_VIEW_MAIN_LATE].visible;
    CHECK_LT("instances drawn with occlusion, share of without", b / a, 0.6);
}

TEST("culling: expensive pixel shading runs once per pixel") {
    Rig& r = rig(480, 270);
    auto run = [&](bool prepass) {
        CVars cv = testCVars();
        cv.instDepthPrepass = prepass;
        for (int i = 0; i < 4; ++i) r.shot("boulevard", 0.2 + i / 60.0, 1.0f / 60.0f, i == 0, cv);
        double fs = 0;
        for (const char* p : {"gbuffer", "gbuffer.late"})
            if (const rhi::PassTiming* t = r.pass(p)) fs += static_cast<double>(t->fsInvocations);
        return fs / (480.0 * 270.0);
    };
    if (!device().caps().pipelineStats) { std::puts("    skipped: no pipeline statistics on this device"); return; }
    CHECK_LT("G-buffer invocations per pixel", run(true), 1.10);
    CHECK_GT("control: without the depth prepass", run(false), 1.10);
    uint32_t overflow = 0;
    for (const gpu::GpuCullStats& s : r.renderer.stats().view) overflow += s.overflow;
    CHECK(overflow == 0);
}

TEST("culling: a camera cut shows the whole scene, streamed cells fade in") {
    CVars cv = onlyCVars(false, false);
    cv.taaJitter = 0;  // the same picture every frame
    Rig& r = rig();
    const float dt = 1.0f / 60.0f;
    auto noCut = [](FrameInput& f) { f.instantFade = false; };
    r.shot("boulevard", 3.0, dt, true, cv);
    r.shot("dock", 2.0, dt, true, cv);  // respawn elsewhere, and earlier on the world clock
    r.shot("dock", 2.1, dt, false, cv, noCut);
    const Img after = r.grab("depth");
    r.shot("dock", 2.1, dt, false, cv);
    CHECK_NEAR(differing(after, r.grab("depth"), 0.0f), 0, 0);

    // Control: the same cells arriving without a cut are still dithering in. Most of the picture is towers that
    // both places share, so the street furniture that has to load is a few percent of it.
    r.shot("boulevard", 3.0, dt, true, cv, noCut);
    const Img fading = r.grab("depth");
    r.shot("boulevard", 3.0, dt, false, cv);
    CHECK_GT("share of the picture still fading in", differing(fading, r.grab("depth"), 0.0f) / static_cast<double>(fading.w * fading.h), 0.04);

    // A paused world (photo mode) still finishes loading.
    r.shot("dock", 2.0, dt, true, cv, noCut);
    for (int i = 0; i < 7; ++i) r.shot("dock", 2.0, 0, false, cv, [](FrameInput& f) { f.instantFade = false; f.realDt = 0.1f; });
    const Img paused = r.grab("depth");
    r.shot("dock", 2.0, 0, false, cv);
    CHECK_NEAR(differing(paused, r.grab("depth"), 0.0f), 0, 0);
}

TEST("culling: damage patches one instance in place") {
    Rig& r = rig(480, 270);
    const CVars cv = testCVars();
    // First barrier found near the origin column; look at it from three metres away.
    r.shot("boulevard", 0.2, 1.0f / 60.0f, true, cv);
    CellKey key{};
    uint32_t index = ~0u;
    Vec3 at;
    for (const auto& [k, c] : r.renderer.scene().cells()) {
        if (k.kind != CellKind::PropsStreet || k.x != 0) continue;
        for (uint32_t i = 0; i < c.payload->instances.size(); ++i)
            if (instanceArch(c.payload->instances[i]) == ArchBarrier && (index == ~0u || k.y < key.y)) {
                key = k; index = i;
                at = c.payload->instances[i].position + cellOrigin(k);
                break;
            }
    }
    if (!CHECK(index != ~0u)) return;
    auto view = [&](uint8_t damage) {
        r.renderer.scene().setDamage(key, index, damage);
        for (int i = 0; i < 3; ++i)
            r.shot("boulevard", 0.2, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) {
                in.camera = {static_cast<double>(at.x) - 0.5, static_cast<double>(at.y) - 4.0, static_cast<double>(at.z) + 1.3};
                in.forward = normalize(Vec3{0.12f, 1, -0.2f});
                in.objects.clear();
            });
        return r.grab("depth");
    };
    const Img intact = view(0), same = view(0), broken = view(160), rubble = view(255);
    CHECK(differing(intact, same, 0) == 0);
    CHECK_GT("pixels changed by the damaged mesh", differing(intact, broken, 0), 100);
    CHECK_GT("pixels changed again by the rubble mesh", differing(broken, rubble, 0), 100);
    view(0);
}

// --- Temporal stability ----------------------------------------------------------------------------

namespace {
// How much of a removed object is still visible: the least-squares weight of its own image in what is left.
// A plain sum of differences would also count edges behind it that are rebuilding their anti-aliasing.
double stillVisible(const Img (&seen)[2], const Img (&after)[2]) {
    double dot = 0, norm = 0;
    for (int y = 0; y < seen[0].h; ++y)
        for (int x = 0; x < seen[0].w; ++x) {
            const double d = static_cast<double>(seen[0].luma(x, y) - seen[1].luma(x, y));
            dot += d * static_cast<double>(after[0].luma(x, y) - after[1].luma(x, y));
            norm += d * d;
        }
    CHECK(norm > 1e-6);
    return dot / std::max(norm, 1e-12);
}

// A vehicle crosses the view and is removed. Compared, three frames later, with a run that never had it.
double ghostShare(Rig& r, const CVars& cv) {
    const int last = 9;
    Img seen[2], after[2];
    for (int pass = 0; pass < 2; ++pass)
        for (int i = 0; i <= last + 3; ++i) {
            r.shot("plaza", 0.0, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) {
                in.time = i / 60.0;
                in.weather = Weather(WeatherState::Clear).out();
                if (pass == 0 && i <= last) {
                    DynamicObject o = object(ArchCarHover, {74.5 + 0.45 * i, 148.0, 0.4}, {1, 1, 1}, {0.75f, 0.75f, 0.72f});
                    o.rotation = quatAxisAngle({0, 0, 1}, -kPi * 0.5f);
                    o.moved = {0.45f, 0, 0};
                    o.emissive = 1;
                    in.objects.push_back(o);
                }
            });
            if (i == last) seen[pass] = r.ldr();
            if (i == last + 3) after[pass] = r.ldr();
        }
    return stillVisible(seen, after);
}
}  // namespace

TEST("temporal: TAA leaves no ghost behind a fast vehicle") {
    Rig& r = rig();
    CVars cv = onlyCVars(false, true);
    CHECK_LT("share of the vehicle visible after three frames", ghostShare(r, cv), 0.05);
    cv.taaClamp = 0;
    CHECK_GT("control: without variance clipping", ghostShare(r, cv), 0.05);
}

TEST("temporal: headlights leave no trail in the fog") {
    Rig& r = rig();
    // A headlight sweeps through haze and switches off. Compared with a run in which it was never on.
    auto trail = [&](bool clamp) {
        CVars cv = onlyCVars(true, false);
        cv.fogClamp = clamp;
        const int last = 8;
        Img seen[2], after[2];
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i <= last + 3; ++i) {
                r.shot("plaza", 0.0, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) {
                    in.time = i / 60.0;
                    in.weather = Weather(WeatherState::AcidStorm).out();
                    if (pass || i > last) return;
                    DynamicLight l;
                    l.position = {78.0 + 0.3 * i, 146.0, 1.0};
                    l.def.type = AE_LIGHT_SPOT;
                    l.def.dir = normalize(Vec3{0.8f, 0.6f, 0});
                    l.def.color = Vec3{0.92f, 0.96f, 1.0f} * 20000.0f;
                    l.def.range = 40;
                    l.def.cosInner = 0.98f;
                    l.def.cosOuter = 0.92f;
                    l.def.flags = AE_LF_FOG;
                    l.priority = 10;
                    in.lights.push_back(l);
                });
                if (i == last) seen[pass] = r.grab("fog.integrated", 0, 31);
                if (i == last + 3) after[pass] = r.grab("fog.integrated", 0, 31);
            }
        return stillVisible(seen, after);
    };
    CHECK_LT("share of the light left after three frames", trail(true), 0.05);
    CHECK_GT("control: without the history clamp", trail(false), 0.05);
}

TEST("temporal: identical inputs give identical frames") {
    Rig& r = rig();
    const CVars cv = testCVars();
    Img a[2];
    for (Img& img : a) {
        for (int i = 0; i < 5; ++i) r.shot("pursuit", 0.5 + i / 60.0, 1.0f / 60.0f, i == 0, cv);
        img = r.grab("scene.lit");
    }
    CHECK_LT("pixels that differ between two runs", differing(a[0], a[1], 0), 0.5);
}

// --- Reflections -----------------------------------------------------------------------------------

namespace {
bool isGround(const Img& normal, const Img& depth, int x, int y) {
    return depth.at(x, y) > 0 && std::fabs(normal.at(x, y, 0) - 0.5f) < 0.10f && std::fabs(normal.at(x, y, 1) - 0.5f) < 0.10f;
}
}  // namespace

TEST("reflection: no seam where the mirror image runs out of screen") {
    Rig& r = rig();
    // Ripples bend rays past the edge of the mirror target. The guard band has to absorb that; without it
    // the planar weight snaps to zero from one pixel to the next.
    auto seams = [&](float edgeFade) {
        CVars cv = testCVars();
        cv.planarEdgeFade = edgeFade;
        for (int i = 0; i < 3; ++i)
            r.shot("plaza", 0.5 + i / 60.0, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) {
                in.weather = Weather(WeatherState::AcidStorm).out();
                in.weather.puddleLevel = 1;
                in.debugView = 4;
            });
        const Img w = r.grab("scene.lit"), n = r.grab("gbuffer.normal"), d = r.grab("depth");
        int steps = 0;
        for (int y = 1; y < w.h; ++y)
            for (int x = 1; x < w.w; ++x) {
                if (!isGround(n, d, x, y)) continue;
                if (isGround(n, d, x - 1, y)) steps += std::fabs(w.at(x, y, 0) - w.at(x - 1, y, 0)) > 0.5f;
                if (isGround(n, d, x, y - 1)) steps += std::fabs(w.at(x, y, 0) - w.at(x, y - 1, 0)) > 0.5f;
            }
        return steps;
    };
    CHECK_LT("neighbouring pixels with a weight step > 0.5", seams(r.renderer.desc().renderW ? testCVars().planarEdgeFade : 0), 0.5);
    CHECK_GT("control: without the guard band", seams(0.0f), 0.5);
}

TEST("reflection: planar mirror and screen-space fallback show the same picture") {
    Rig& r = rig(480, 270);
    // The hand-over is only seamless if both methods put the same thing on the same pixel at the same brightness.
    // Debug views go into the last frame only: screen-space tracing reads the frame before.
    auto view = [&](bool planar, bool ssr, uint32_t debug) {
        CVars cv = testCVars();
        cv.planarEnable = planar;
        cv.ssrEnable = ssr;
        const int n = debug ? 4 : 7;
        for (int i = 0; i < n; ++i)
            r.shot("plaza", 0.5, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) {
                in.weather = Weather(WeatherState::Clear).out();
                in.weather.wetness = in.weather.puddleLevel = 1;  // glassy standing water
                in.debugView = i == n - 1 ? debug : 0;
            });
        return debug ? r.grab("scene.lit") : r.ldr();
    };
    // Position and light: a horizontal bar at three distances, located and weighed in the finished image. One control
    // raises it by 0.35 m, the other lets rays give up early, which is what stepping over thin objects looks like.
    struct Bar { double row, light; };
    auto reflected = [&](bool planar, double y, float z, float steps = CVars{}.ssrSteps) {
        CVars cv = testCVars();
        cv.planarEnable = planar;
        cv.ssrSteps = steps;
        FrameInput last;
        for (int i = 0; i < 8; ++i)
            r.shot("plaza", 0.5, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) {
                in.weather = Weather(WeatherState::Clear).out();
                in.weather.wetness = in.weather.puddleLevel = 1;
                DynamicObject o = object(ArchNeonTube, {70 + (y - 137) * 0.55, y, z}, {0.5f, 0.5f, 12}, {1, 1, 1});
                o.rotation = quatAxisAngle({0, 1, 0}, kPi * 0.5f);
                in.objects.push_back(o);
                last = in;
            });
        const float th = std::tan(last.fovY * 0.5f);
        const Vec4 c = perspectiveReverseZ(th * 16 / 9, th, 0.1f) * viewRotation(last.forward) *
                       Vec4{static_cast<float>(76 + (y - 137) * 0.55 - last.camera.x), static_cast<float>(y - last.camera.y), static_cast<float>(-0.9 - static_cast<double>(z) - last.camera.z), 1};
        const int cx = static_cast<int>((c.x / c.w * 0.5f + 0.5f) * 480), cy = static_cast<int>((c.y / c.w * 0.5f + 0.5f) * 270);
        const Img o = r.grab("taa.output");
        double sum = 0, weight = 0, light = 0;
        float peak = 0, floor = 1e9f;
        for (int y1 = cy - 14; y1 <= cy + 14; ++y1) for (int x = cx - 6; x <= cx + 6; ++x) { peak = std::max(peak, o.luma(x, y1)); floor = std::min(floor, o.luma(x, y1)); }
        for (int y1 = cy - 14; y1 <= cy + 14; ++y1)
            for (int x = cx - 6; x <= cx + 6; ++x) {
                const double l = static_cast<double>(o.luma(x, y1));
                light += l - static_cast<double>(floor);
                if (o.luma(x, y1) > 0.25f * peak) { sum += l * y1; weight += l; }
            }
        return Bar{sum / std::max(weight, 1e-9), light};
    };
    double apart = 0, control = 99, lightChange = 0;
    for (const auto& [y, z] : {std::pair{158.0, 1.6f}, {165.0, 2.5f}, {175.0, 4.0f}}) {
        const Bar mirror = reflected(true, y, z), trace = reflected(false, y, z);
        apart = std::max(apart, std::fabs(mirror.row - trace.row));
        lightChange = std::max(lightChange, std::fabs(trace.light / mirror.light - 1));
        control = std::min(control, std::fabs(mirror.row - reflected(false, y, z + 0.35f).row));
    }
    CHECK_LT("largest distance between the two images of a bar (px)", apart, 1.0);
    CHECK_GT("control: the bar 0.35 m higher in one of them", control, 1.0);
    CHECK_LT("largest change in a bar's light, planar to traced", lightChange, 0.25);
    CHECK_GT("control: rays that give up after 16 cells", std::fabs(reflected(false, 175.0, 4.0f, 16).light / reflected(true, 175.0, 4.0f).light - 1), 0.25);

    const Img weightA = view(true, true, 4), weightB = view(false, true, 4);
    auto both = [&](int x, int y) { return weightA.at(x, y, 0) > 0.98f && weightB.at(x, y, 1) > 0.98f; };
    // Brightness: block means of the finished image, in sRGB units.
    const Img mirror = view(true, true, 0), traced = view(false, true, 0), probeOnly = view(false, false, 0);
    auto change = [&](const Img& a, const Img& b) {
        const int size = 16;
        std::vector<double> d;
        for (int by = 0; by < a.h / size; ++by)
            for (int bx = 0; bx < a.w / size; ++bx) {
                double sum = 0;
                int n = 0;
                for (int y = by * size; y < (by + 1) * size; ++y)
                    for (int x = bx * size; x < (bx + 1) * size; ++x)
                        if (both(x, y)) { sum += static_cast<double>(a.luma(x, y) - b.luma(x, y)); ++n; }
                if (n >= size * size * 3 / 4) d.push_back(std::fabs(sum) / n);
            }
        if (!CHECK(d.size() > 40)) return 1.0;
        std::nth_element(d.begin(), d.begin() + static_cast<long>(d.size() / 2), d.end());
        return d[d.size() / 2];
    };
    CHECK_LT("median brightness change, planar to traced", change(mirror, traced), 0.045);
    CHECK_GT("control: planar to probe only", change(mirror, probeOnly), 0.045);
}

TEST("reflection: nothing below the mirror plane leaks into it") {
    Rig& r = rig(480, 270);
    const CVars cv = testCVars();
    auto planar = [&](float base, float top) {
        for (int i = 0; i < 2; ++i)
            r.shot("plaza", 0.5, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) {
                in.weather = Weather(WeatherState::Clear).out();
                in.weather.puddleLevel = 1;
                in.objects.push_back(object(ArchNeonTube, {77.0, 146.0, base}, {0.12f, 0.12f, top - base}, {1, 1, 1}));
            });
        return r.grab("planar.color");
    };
    auto hot = [](const Img& a, const Img& b) {
        int n = 0;
        for (int y = 0; y < a.h; ++y)
            for (int x = 0; x < a.w; ++x) n += std::fabs(a.luma(x, y) - b.luma(x, y)) > 0.25f * (a.luma(x, y) + b.luma(x, y)) + 0.05f;
        return n;
    };
    const Img flush = planar(-0.45f, 1.5f);
    CHECK_LT("pixels changed by the submerged part of a tube", hot(flush, planar(-5.0f, 1.5f)), 4);
    CHECK_GT("control: pixels changed by a visible difference", hot(flush, planar(0.4f, 1.5f)), 4);
}

TEST("reflection: a lamp beside the camera does not tint the room") {
    Rig& r = rig();
    // Blue over red of everything that is not a light source, from the middle of the lobby and from 2.5 m further
    // left, where the lift portals' cyan strips are within arm's reach.
    auto tint = [&](double x, float nearField) {
        CVars cv = onlyCVars(false, false);
        cv.probeNearField = nearField;
        for (int i = 0; i < 3; ++i)
            r.shot("lobby", 2.0, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) { in.camera = {x, 101.0, 1.6}; in.forward = normalize(Vec3{0.2f, 1, 0.02f}); });
        const Img o = r.grab("scene.lit");
        double red = 0, blue = 0;
        for (int y = 0; y < o.h; ++y)
            for (int px = 0; px < o.w; ++px)
                if (o.luma(px, y) < 1.0f) { red += static_cast<double>(o.at(px, y, 0)); blue += static_cast<double>(o.at(px, y, 2)); }
        return blue / red;
    };
    CHECK_LT("change of the room's tint", tint(75.5, CVars{}.probeNearField) / tint(78.0, CVars{}.probeNearField), 1.15);
    CHECK_GT("control: without the near-field weight", tint(75.5, 0) / tint(78.0, 0), 1.15);
}

TEST("reflection: open ground is not occluded, corners are") {
    Rig& r = rig(480, 270);
    const CVars cv = testCVars();
    for (int i = 0; i < 3; ++i) r.shot("plaza", 0.5, 1.0f / 60.0f, i == 0, cv, [](FrameInput& in) { in.debugView = 5; });
    const Img ao = r.grab("scene.lit"), n = r.grab("gbuffer.normal"), d = r.grab("depth");
    std::vector<float> open;
    for (int y = ao.h * 3 / 4; y < ao.h; ++y)
        for (int x = 0; x < ao.w; ++x)
            if (isGround(n, d, x, y)) open.push_back(ao.at(x, y));
    if (!CHECK(open.size() > 5000)) return;
    std::nth_element(open.begin(), open.begin() + static_cast<long>(open.size() / 2), open.end());
    CHECK_GT("median visibility of flat open ground", open[open.size() / 2], 0.95);
    CHECK_LT("control: darkest pixel of the frame", *std::min_element(ao.v.begin(), ao.v.end()), 0.6);
}

// --- Bloom -----------------------------------------------------------------------------------------

namespace {
// A distant grid of neon tubes, a seventh of a pixel wide, under a slow sub-pixel camera drift.
// Sum of a target's luminance over the frame.
double flux(Rig& r, const char* name) {
    const Img g = r.grab(name);
    double sum = 0;
    for (int y = 0; y < g.h; ++y) for (int x = 0; x < g.w; ++x) sum += static_cast<double>(g.luma(x, y));
    return sum;
}
// Largest change between neighbouring frames, relative to the mean.
double largestStep(const std::vector<double>& v) {
    double mean = 0, step = 0;
    for (double x : v) mean += x / static_cast<double>(v.size());
    for (size_t i = 1; i < v.size(); ++i) step = std::max(step, std::fabs(v[i] - v[i - 1]));
    CHECK(mean > 0);
    return step / std::max(mean, 1e-12);
}

struct Flicker { double light, bloom, pixel; };
// A grid of 10 cm tubes 160 m away, a sixth of a pixel wide, drifting by a fraction of a pixel per frame.
Flicker neonFlicker(Rig& r, const CVars& cv) {
    std::vector<DynamicObject> grid;
    for (int i = 0; i < 9; ++i) {
        const float o = static_cast<float>(i - 4) * 7.3f;
        grid.push_back(object(ArchNeonTube, {static_cast<double>(o), 160, 4970}, {0.05f, 0.05f, 60}, {0.1f, 0.7f, 1.0f}));
        DynamicObject h = object(ArchNeonTube, {-30, 160.2, 5000.0 + static_cast<double>(o)}, {0.05f, 0.05f, 60}, {1.0f, 0.15f, 0.5f});
        h.rotation = quatAxisAngle({0, 1, 0}, kPi * 0.5f);
        grid.push_back(h);
    }
    const int warm = 12, frames = 24;
    std::vector<double> light, bloom;
    std::vector<Img> seen;
    for (int i = 0; i < warm + frames; ++i) {
        r.vacuum({0.021 * i, 0, 5000.0 + 0.013 * i}, {0, 1, 0}, i / 60.0, i == 0, cv, grid);
        if (i < warm) continue;
        light.push_back(flux(r, "gbuffer.emissive"));
        bloom.push_back(flux(r, "bloom.up"));
        seen.push_back(r.ldr());
    }
    // A line crossing a pixel is a smooth rise and fall; flicker is what remains after comparing each frame with
    // the mean of its two neighbours.
    std::vector<double> rough;
    for (int y = 0; y < seen[0].h; ++y)
        for (int x = 0; x < seen[0].w; ++x) {
            double sum = 0;
            for (size_t k = 1; k + 1 < seen.size(); ++k) {
                const double d = static_cast<double>(seen[k].luma(x, y)) - 0.5 * static_cast<double>(seen[k - 1].luma(x, y) + seen[k + 1].luma(x, y));
                sum += d * d;
            }
            rough.push_back(std::sqrt(sum / static_cast<double>(seen.size() - 2)));
        }
    std::nth_element(rough.begin(), rough.begin() + static_cast<long>(rough.size() * 99 / 100), rough.end());
    return {largestStep(light), bloom[0] > 0 ? largestStep(bloom) : 0, rough[rough.size() * 99 / 100]};
}
}  // namespace

TEST("bloom: thin neon grids do not shimmer") {
    Rig& r = rig();
    CVars cv = testCVars();
    const Flicker good = neonFlicker(r, cv);
    CHECK_LT("largest frame-to-frame change of emitted light", good.light, 0.02);
    CHECK_LT("largest frame-to-frame change of total bloom", good.bloom, 0.04);
    CHECK_LT("99th percentile of per-pixel flicker (display units)", good.pixel, 0.02);
    cv.neonMinPixels = 0;
    CHECK_GT("control: tubes at their true sub-pixel width", neonFlicker(r, cv).light, 0.5);
}

TEST("bloom: distant tail lights and strobes hold steady") {
    Rig& r = rig(480, 270);
    // At this size 90 m corresponds to 480 m in a 1440p frame.
    auto step = [&](int arch, float minPixels) {
        CVars cv = testCVars();
        cv.neonMinPixels = minPixels;
        std::vector<double> light;
        for (int i = 0; i < 30; ++i) {
            r.vacuum({0, 0, 5000.0}, {0, 1, 0}, 0, i == 0, cv, {object(arch, {0.3, 90, 4999}, {1, 1, 1}, {1, 1, 1})});
            if (i >= 6) light.push_back(flux(r, "gbuffer.emissive"));
        }
        return largestStep(light);
    };
    const float on = testCVars().neonMinPixels;
    CHECK_LT("car, change of emitted light under jitter", step(ArchCarGround, on), 0.25);
    CHECK_LT("mag-lev", step(ArchMaglev, on), 0.25);
    CHECK_LT("drone strobe", step(ArchDrone, on), 0.25);
    CHECK_GT("control: drone without lens quads", step(ArchDrone, 0), 1.0);
}

TEST("bloom: a street at rest does not pulse") {
    Rig& r = rig(480, 270);
    // Time stands still, only the TAA jitter moves. Everything that emits light is in this shot.
    const int warm = 24, frames = 24;
    std::vector<double> total, sum, sum2;
    const CVars cv = testCVars();
    for (int i = 0; i < warm + frames; ++i) {
        r.shot("boulevard", 4.0, 0.0f, i == 0, cv, [](FrameInput& in) { in.weather = Weather(WeatherState::Clear).out(); });
        if (i < warm) continue;
        const Img b = r.grab("bloom.up");
        sum.resize(static_cast<size_t>(b.w * b.h));
        sum2.resize(sum.size());
        double all = 0;
        for (int y = 0; y < b.h; ++y)
            for (int x = 0; x < b.w; ++x) {
                const double v = static_cast<double>(b.luma(x, y));
                const size_t k = static_cast<size_t>(y * b.w + x);
                sum[k] += v / frames;
                sum2[k] += v * v / frames;
                all += v;
            }
        total.push_back(all);
    }
    std::vector<double> rel;  // where bloom adds at least 1% of display white
    for (size_t k = 0; k < sum.size(); ++k)
        if (sum[k] * static_cast<double>(cv.bloomIntensity) > 0.01) rel.push_back(std::sqrt(std::max(sum2[k] - sum[k] * sum[k], 0.0)) / sum[k]);
    CHECK(rel.size() > sum.size() / 50);
    std::nth_element(rel.begin(), rel.begin() + static_cast<long>(rel.size() * 9 / 10), rel.end());
    CHECK_LT("largest frame-to-frame change of total bloom", largestStep(total), 0.02);
    CHECK_LT("90th percentile of relative deviation where bloom shows", rel[rel.size() * 9 / 10], 0.05);
}

TEST("bloom: a firefly cannot flash the pyramid") {
    Rig& r = rig(480, 270);
    // Lens quads off: the strobe is a true sub-pixel emitter that hits a pixel centre in some frames only, like a
    // specular firefly would. The Karis weight has to keep it from lighting up the whole pyramid.
    auto worst = [&](bool karis) {
        CVars cv = testCVars();
        cv.bloomKaris = karis;
        cv.neonMinPixels = 0;
        cv.taaEnable = 0;
        cv.taaJitter = 0;
        double peak = 0;
        for (int i = 0; i < 24; ++i) {
            r.vacuum({0.031 * i, 0, 5000.0 + 0.017 * i}, {0, 1, 0}, 0.0, i == 0, cv, {object(ArchDrone, {0, 30, 4999}, {1, 1, 1}, {1, 1, 1})});
            const Img b = r.grab("bloom.down");
            for (int y = 0; y < b.h; ++y) for (int x = 0; x < b.w; ++x) peak = std::max(peak, static_cast<double>(b.luma(x, y)));
        }
        return peak;
    };
    const double on = worst(true), off = worst(false);
    CHECK_GT("control: peak of the first mip without the Karis weight", off, 20.0);
    CHECK_LT("ratio of the peak with it", on / std::max(off, 1e-9), 0.25);
}

// --- Volumetrics -----------------------------------------------------------------------------------

TEST("fog: converged volume is steady under jitter") {
    Rig& r = rig();
    auto noise = [&](float history) {
        CVars cv = onlyCVars(true, false);
        cv.fogHistory = history;
        const int warm = 16, frames = 12;
        std::vector<double> sum, sum2;
        for (int i = 0; i < warm + frames; ++i) {
            r.shot("plaza", 0.0, 1.0f / 60.0f, i == 0, cv, [&](FrameInput& in) {
                in.time = 1.0;  // freeze the density noise and the flicker: only the sampling jitter moves
                in.weather = Weather(WeatherState::AcidStorm).out();
            });
            if (i < warm) continue;
            const Img f = r.grab("fog.integrated", 0, 24);
            sum.resize(static_cast<size_t>(f.w * f.h));
            sum2.resize(sum.size());
            for (int y = 0; y < f.h; ++y)
                for (int x = 0; x < f.w; ++x) {
                    const double v = static_cast<double>(f.luma(x, y));
                    sum[static_cast<size_t>(y * f.w + x)] += v;
                    sum2[static_cast<size_t>(y * f.w + x)] += v * v;
                }
        }
        double rel = 0;
        for (size_t i = 0; i < sum.size(); ++i) {
            const double m = sum[i] / frames;
            rel += std::sqrt(std::max(sum2[i] / frames - m * m, 0.0)) / std::max(m, 1e-6);
        }
        return rel / static_cast<double>(sum.size());
    };
    CHECK_LT("mean relative deviation over time", noise(testCVars().fogHistory), 0.008);
    CHECK_GT("control: without temporal reprojection", noise(0.0f), 0.008);
}

TEST("fog: dark haze does not band in 8-bit output") {
    Rig& r = rig(480, 270);
    // One lamp in haze below the city: nothing but a wide, dark gradient. Eight dithered frames average to the
    // true value; a single frame must track it block by block. Rounding alone is off by up to half a code value.
    auto frame = [&](int i, bool dither) {
        CVars cv = onlyCVars(true, true);
        cv.outputDither = dither;
        FrameInput in;
        in.camera = {0, 0, -500};
        in.fovY = 0.9f;
        in.time = 1;
        in.cameraCut = i == 0;
        in.instantFade = true;
        in.weather = Weather(WeatherState::Clear).out();
        in.weather.fogDensity = 0.03f;
        in.sunLux = 0;
        DynamicLight l;
        l.position = {4, 30, -498};
        l.def.color = Vec3{1, 1, 1} * 4000.0f;
        l.def.range = 60;
        l.def.flags = AE_LF_FOG;
        in.lights.push_back(l);
        VkCommandBuffer cmd = device().beginFrame();
        r.renderer.render(cmd, in, cv);
        device().endFrame();
    };
    const int block = 12, bw = 480 / block, bh = 264 / block;
    auto means = [&] {
        const Img o = r.ldr();
        std::vector<double> m(static_cast<size_t>(bw * bh));
        for (int y = 0; y < bh * block; ++y)
            for (int x = 0; x < bw * block; ++x) m[static_cast<size_t>(y / block * bw + x / block)] += static_cast<double>(o.at(x, y, 1)) * 255.0 / (block * block);
        return m;
    };
    int i = 0;
    for (; i < 14; ++i) frame(i, true);
    std::vector<double> truth(static_cast<size_t>(bw * bh)), one;
    for (int k = 0; k < 8; ++k) {
        frame(i++, true);
        one = means();
        for (size_t b = 0; b < truth.size(); ++b) truth[b] += one[b] / 8;
    }
    auto error = [&](const std::vector<double>& m) {
        double e = 0;
        int n = 0;
        for (size_t b = 0; b < m.size(); ++b)
            if (truth[b] > 1.5 && truth[b] < 60) { e += (m[b] - truth[b]) * (m[b] - truth[b]); ++n; }
        CHECK(n > 200);
        return std::sqrt(e / std::max(n, 1));
    };
    const double dithered = error(one);
    frame(i, false);
    CHECK_LT("block error with dither (8-bit code values, rms)", dithered, 0.06);
    CHECK_GT("control: without dither", error(means()), 0.06);
}

// --- Whole-frame scan ------------------------------------------------------------------------------

TEST("scan: every shot renders without NaN, infinity or overflow") {
    for (const ShotInfo& s : shots()) {
        Rig& r = rig();
        const CVars cv = testCVars();
        double hottest = 0;
        int bad = 0;
        for (double t : {0.0, 1.9, 3.3}) {
            for (int i = 0; i < 3; ++i) r.shot(s.name, t + i / 60.0, 1.0f / 60.0f, i == 0, cv);
            for (const char* n : {"gbuffer.emissive", "scene.lit", "planar.color", "probe.prefiltered", "fog.integrated", "taa.history0", "taa.history1", "bloom.up"}) {
                for (float v : r.grab(n).v) {
                    bad += !std::isfinite(v) || std::fabs(v) >= 60000.0f;
                    hottest = std::max(hottest, static_cast<double>(std::fabs(v)));
                }
            }
        }
        std::printf("    %-10s hottest stored value %8.1f\n", s.name, hottest);
        CHECK(bad == 0);
        uint32_t overflow = 0;
        for (const gpu::GpuCullStats& c : r.renderer.stats().view) overflow += c.overflow;
        CHECK(overflow == 0);
    }
}

TEST("scan: HDR10 output stays inside the display's range") {
    const CVars cv = [] { CVars c = testCVars(); c.hdrOutput = 1; return c; }();
    Rig r(320, 180, cv, true);
    for (int i = 0; i < 4; ++i) r.shot("pursuit", 0.5 + i / 60.0, 1.0f / 60.0f, i == 0, cv);
    const Img o = r.grab("output");
    float hi = 0;
    double mean = 0;
    for (int y = 0; y < o.h; ++y)
        for (int x = 0; x < o.w; ++x)
            for (int k = 0; k < 3; ++k) { hi = std::max(hi, o.at(x, y, k)); mean += static_cast<double>(o.at(x, y, k)); }
    mean /= o.w * o.h * 3.0;
    CHECK_LT("brightest PQ code (1000 nits = 0.7518)", hi, 0.758);
    CHECK_GT("highlights exceed paper white (200 nits = 0.579)", hi, 0.579);
    CHECK_LT("mean PQ code", mean, 0.45);
}

// --- Validation layer ------------------------------------------------------------------------------

TEST("validation: a frame of every shot is clean and the layer does report errors") {
    uint32_t layers = 0;
    vkEnumerateInstanceLayerProperties(&layers, nullptr);
    std::vector<VkLayerProperties> props(layers);
    vkEnumerateInstanceLayerProperties(&layers, props.data());
    if (std::none_of(props.begin(), props.end(), [](const VkLayerProperties& p) { return !std::strcmp(p.layerName, "VK_LAYER_KHRONOS_validation"); })) {
        std::puts("    skipped: VK_LAYER_KHRONOS_validation is not installed");
        return;
    }
    rhi::Device::Options o;
    o.validation = true;
    rhi::Device dev(o);
    {
        const CVars cv = testCVars();
        Renderer::Desc d = Rig::desc(192, 108, false);
        Renderer renderer(dev, d, cv);
        for (const ShotInfo& s : shots()) {
            DamageJournal journal;
            StreamingManager stream({}, renderer.scene(), journal, 0);
            for (int i = 0; i < 3; ++i) {
                const double t = 0.5 + i / 60.0;
                const CameraState cam = shotCamera(s, t);
                StreamView v;
                v.x = cam.position.x; v.y = cam.position.y; v.z = cam.position.z;
                v.velocity = cam.velocity; v.forward = cam.forward; v.mode = cam.mode;
                VkCommandBuffer cmd = dev.beginFrame();
                if (i == 0) { stream.flush(v); renderer.scene().uploadNow(); }
                FrameInput in;
                directFrame(s, cam, t, 1.0f / 60.0f, Weather(s.weather).out(), in);
                in.cameraCut = i == 0;
                in.instantFade = true;
                renderer.render(cmd, in, cv);
                dev.endFrame();
            }
            dev.waitIdle();
            for (const auto& c : std::vector<CellKey>([&] { std::vector<CellKey> k; for (const auto& e : renderer.scene().cells()) k.push_back(e.first); return k; }())) renderer.scene().release(c);
        }
        CHECK(dev.validationErrors() == 0);
        dev.waitIdle();
    }
    // Control 1: core validation. Copying out of bounds must be reported.
    std::puts("    two deliberate errors follow");
    rhi::Buffer a = dev.createBuffer("control a", 256, false), b = dev.createBuffer("control b", 256, false);
    uint32_t before = dev.validationErrors();
    dev.immediate([&](VkCommandBuffer cmd) {
        const VkBufferCopy c{0, 128, 256};
        vkCmdCopyBuffer(cmd, a.handle, b.handle, 1, &c);
    });
    CHECK(dev.validationErrors() > before);
    // Control 2: synchronisation validation. Two unsynchronised writes to one buffer must be reported.
    before = dev.validationErrors();
    dev.immediate([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, b.handle, 0, 256, 1);
        vkCmdFillBuffer(cmd, b.handle, 0, 256, 2);
    });
    CHECK(dev.validationErrors() > before);
    dev.destroy(a);
    dev.destroy(b);
}

int main(int argc, char** argv) { return aetest::runAll(argc > 1 ? argv[1] : nullptr); }
