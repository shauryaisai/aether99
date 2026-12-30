#include "render/renderer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>

#include "core/rng.h"
#include "render/meshes.h"
#include "world/damage.h"

namespace aether {

using namespace rhi;
using namespace gpu;

namespace {

constexpr VkFormat kLit = VK_FORMAT_R16G16B16A16_SFLOAT;
constexpr VkFormat kR11 = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
constexpr uint32_t kPlanarMips = 6, kProbeRes = 128, kProbeMips = 6, kPyramidMips = 5;
constexpr uint32_t kOccludedCapacity = 65536;

// Visible-list slots per view. Overflow is counted in GpuCullStats, never undefined.
constexpr uint32_t kCapacity[AE_VIEW_COUNT] = {65536, 32768, 16384, 16384, 32768, 32768, 32768, 8192, 8192, 8192, 8192, 12288, 12288, 12288, 12288, 12288, 12288};

uint32_t groups(uint32_t n, uint32_t g) { return (n + g - 1) / g; }
uint32_t prevPow2(uint32_t v) { uint32_t r = 1; while (r * 2 <= v) r *= 2; return r; }
uint32_t mipCount(uint32_t w, uint32_t h) { uint32_t n = 1; while ((std::max(w, h) >> n) > 0) ++n; return n; }
float halton(uint32_t i, uint32_t b) { float f = 1, r = 0; while (i) { f /= static_cast<float>(b); r += f * static_cast<float>(i % b); i /= b; } return r; }

struct CullPush { uint32_t view, batches, firstBatch, counters, candidates, occluded, occludedCapacity, visible, args, drawCounts, candidateBase; };
struct HizPush { uint32_t src, dst, sw, sh, dw, dh; };
struct ScenePush { uint32_t view, flags, indirect, pad; };
struct SkyPush { Mat4 inv; Vec4 plane; Vec3 eye; uint32_t planar; };
struct FilterPush { uint32_t src, dst, slice, flags, sw, sh, dw, dh; float tx, ty, roughness, scale, nearField = 0; };

}  // namespace

Renderer::Renderer(Device& dev, const Desc& d, const CVars& cv) : dev_(dev), d_(d), materials_(buildMaterials()) {
    graph_ = std::make_unique<FrameGraph>(dev_);
    scene_ = std::make_unique<GpuScene>(dev_, d_.instanceCapacity, d_.maxCells);
    governor_.reset(cv.planarScale);

    // Fixed at creation; everything else in CVars can change per frame.
    fc_.fogX = static_cast<uint32_t>(cv.fogGridX);
    fc_.fogY = static_cast<uint32_t>(cv.fogGridY);
    fc_.fogZ = static_cast<uint32_t>(cv.fogGridZ);
    fc_.planarMips = static_cast<float>(kPlanarMips);
    fc_.cascadeTexel.x = cv.shadowRes;    // stash the resolutions for createImages()
    fc_.cascadeTexel.y = cv.shadowSpotRes;
    fc_.cascadeTexel.z = cv.planarScale;
    createImages();
    createGeometry();
    createPipelines();
    ev100_ = cv.exposureEV;
    exposure_ = prevExposure_ = std::exp2(cv.exposureBias) / (1.2f * std::exp2(ev100_));
    const float init[4] = {ev100_, exposure_, ev100_, 0};
    dev_.uploadBuffer(exposureState_, init, sizeof(init));
}

Renderer::~Renderer() {
    dev_.waitIdle();
    for (VkPipeline p : ownedPipelines_) dev_.destroy(p);
    for (Buffer* b : {&vertices_, &indices_, &archetypes_, &meshLods_, &materialBuf_, &counters_, &candidates_, &visible_, &args_, &drawCounts_, &occluded_, &clusters_, &sh_, &histogram_, &exposureState_}) dev_.destroy(*b);
    for (PerFrame& f : pf_)
        for (Buffer* b : {&f.views, &f.lights, &f.lite, &f.planes, &f.fogVolumes, &f.sparks, &f.statsReadback, &f.exposureReadback}) dev_.destroy(*b);
    for (const Image* i : images()) dev_.destroy(*const_cast<Image*>(i));
}

std::vector<const Image*> Renderer::images() const {
    std::vector<const Image*> v{&gBase_, &gNormal_, &gMaterial_, &gEmissive_, &gMotion_, &depth_, &hiz_, &near_, &shadow_, &spotShadow_, &planar_, &planarDepth_, &probeColor_, &probeDepth_, &probe_,
                                &fogScatter_[0], &fogScatter_[1], &fogTemp_, &fogIntegrated_, &ao_[0], &ao_[1], &ssr_, &lit_, &history_[0], &history_[1], &pyramid_, &hud_, &bloomDown_, &bloomUp_, &ldr_,
                                &noise_, &matAlbedo_, &matNormal_};
    for (int i = 0; i < 8; ++i) { v.push_back(&streakDown_[i]); v.push_back(&streakUp_[i]); }
    std::erase_if(v, [](const Image* i) { return !i->handle; });
    return v;
}

Image* Renderer::image(const std::string& name) {
    if (name == "taa.output") return &history_[(frame_ + 1) & 1];  // the target written by the last frame
    for (const Image* i : images()) if (name == i->desc.name) return const_cast<Image*>(i);
    return nullptr;
}

void Renderer::createImages() {
    const uint32_t w = d_.renderW, h = d_.renderH, ow = d_.outputW, oh = d_.outputH, hw = (w + 1) / 2, hh = (h + 1) / 2;
    auto rt = [&](const char* n, VkFormat f, uint32_t x, uint32_t y) { ImageDesc i; i.name = n; i.format = f; i.width = x; i.height = y; i.color = true; return i; };
    auto uav = [&](const char* n, VkFormat f, uint32_t x, uint32_t y, uint32_t mips = 1) { ImageDesc i; i.name = n; i.format = f; i.width = x; i.height = y; i.mips = mips; i.storage = true; return i; };
    auto dep = [&](const char* n, uint32_t x, uint32_t y, uint32_t layers) { ImageDesc i; i.name = n; i.format = VK_FORMAT_D32_SFLOAT; i.width = x; i.height = y; i.layers = layers; i.arrayView = layers > 1; i.depthTarget = true; return i; };
    gBase_ = dev_.createImage(rt("gbuffer.base", VK_FORMAT_R8G8B8A8_SRGB, w, h));
    gNormal_ = dev_.createImage(rt("gbuffer.normal", VK_FORMAT_A2B10G10R10_UNORM_PACK32, w, h));
    gMaterial_ = dev_.createImage(rt("gbuffer.material", VK_FORMAT_R8G8B8A8_UNORM, w, h));
    gEmissive_ = dev_.createImage(rt("gbuffer.emissive", kR11, w, h));
    gMotion_ = dev_.createImage(rt("gbuffer.motion", VK_FORMAT_R16G16_SFLOAT, w, h));
    depth_ = dev_.createImage(dep("depth", w, h, 1));
    const uint32_t zw = prevPow2(w), zh = prevPow2(h);
    ImageDesc hz = uav("hi-z", VK_FORMAT_R32_SFLOAT, zw, zh, mipCount(zw, zh));
    hz.persistent = true;
    hiz_ = dev_.createImage(hz);
    near_ = dev_.createImage(uav("hi-z.near", VK_FORMAT_R32_SFLOAT, std::max(zw / 2, 1u), std::max(zh / 2, 1u), std::max(mipCount(zw, zh) - 1, 1u)));
    ImageDesc sm = dep("shadow.cascades", static_cast<uint32_t>(fc_.cascadeTexel.x), static_cast<uint32_t>(fc_.cascadeTexel.x), AE_CASCADES);
    shadow_ = dev_.createImage(sm);
    spotShadow_ = dev_.createImage(dep("shadow.spots", static_cast<uint32_t>(fc_.cascadeTexel.y), static_cast<uint32_t>(fc_.cascadeTexel.y), AE_MAX_SPOT_SHADOWS));
    const float ps = fc_.cascadeTexel.z;
    ImageDesc pl = uav("planar.color", kLit, groups(static_cast<uint32_t>(static_cast<float>(w) * ps), 32) * 32, groups(static_cast<uint32_t>(static_cast<float>(h) * ps), 32) * 32, kPlanarMips);
    pl.layers = 2; pl.arrayView = true; pl.color = true;
    planar_ = dev_.createImage(pl);
    planarDepth_ = dev_.createImage(dep("planar.depth", pl.width, pl.height, 1));
    ImageDesc pc = uav("probe.capture", kLit, kProbeRes, kProbeRes, mipCount(kProbeRes, kProbeRes));
    pc.layers = 6; pc.cube = true; pc.color = true; pc.persistent = true;
    probeColor_ = dev_.createImage(pc);
    probeDepth_ = dev_.createImage(dep("probe.depth", kProbeRes, kProbeRes, 1));
    ImageDesc pp = uav("probe.prefiltered", kLit, kProbeRes, kProbeRes, kProbeMips);
    pp.layers = 6; pp.cube = true; pp.persistent = true;
    probe_ = dev_.createImage(pp);
    auto vol = [&](const char* n, bool keep) { ImageDesc i = uav(n, kLit, fc_.fogX, fc_.fogY); i.depth = fc_.fogZ; i.persistent = keep; return i; };
    fogScatter_[0] = dev_.createImage(vol("fog.scatter0", true));
    fogScatter_[1] = dev_.createImage(vol("fog.scatter1", true));
    fogTemp_ = dev_.createImage(vol("fog.injected", false));
    fogIntegrated_ = dev_.createImage(vol("fog.integrated", false));
    ao_[0] = dev_.createImage(uav("ao.raw", VK_FORMAT_R16G16_SFLOAT, hw, hh));
    ao_[1] = dev_.createImage(uav("ao", VK_FORMAT_R16G16_SFLOAT, hw, hh));
    ssr_ = dev_.createImage(uav("ssr", kLit, hw, hh));
    ImageDesc lit = uav("scene.lit", kLit, w, h);
    lit.color = true;
    lit_ = dev_.createImage(lit);
    ImageDesc hi = uav("taa.history0", kLit, ow, oh);
    hi.persistent = true;
    history_[0] = dev_.createImage(hi);
    hi.name = "taa.history1";
    history_[1] = dev_.createImage(hi);
    ImageDesc py = uav("scene.pyramid", kLit, std::max(ow / 2, 16u), std::max(oh / 2, 16u), kPyramidMips);
    py.persistent = true;
    pyramid_ = dev_.createImage(py);
    hud_ = dev_.createImage(uav("post.hud", kLit, ow, oh));
    const uint32_t bw = std::max(ow / 2, 128u), bh = std::max(oh / 2, 128u);
    bloomDown_ = dev_.createImage(uav("bloom.down", kR11, bw, bh, 8));
    bloomUp_ = dev_.createImage(uav("bloom.up", kR11, bw, bh, 8));
    static const char* names[16] = {"streak.down0", "streak.down1", "streak.down2", "streak.down3", "streak.down4", "streak.down5", "streak.down6", "streak.down7",
                                    "streak.up0", "streak.up1", "streak.up2", "streak.up3", "streak.up4", "streak.up5", "streak.up6", "streak.up7"};
    for (uint32_t i = 0; i < 8; ++i) {  // width halves, height stays
        const uint32_t sw = std::max(ow >> (i + 2), 2u), sh = std::max(oh / 4, 2u);
        streakDown_[i] = dev_.createImage(uav(names[i], kR11, sw, sh));
        streakUp_[i] = dev_.createImage(uav(names[8 + i], kR11, sw, sh));
    }
    ImageDesc out = uav("output", d_.hdr10 ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM, ow, oh);
    out.persistent = true;
    ldr_ = dev_.createImage(out);

    ImageDesc n = {};
    n.name = "blue noise"; n.format = VK_FORMAT_R8_UNORM; n.width = n.height = 64; n.persistent = true;
    noise_ = dev_.createImage(n);
    const std::vector<uint8_t> bn[1] = {blueNoise64()};
    dev_.uploadImage(noise_, bn);
    const BakedTextures tex = bakeMaterialTextures(d_.textureSize, static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 8u)));
    ImageDesc m = {};
    m.name = "materials.albedo_height"; m.format = VK_FORMAT_R8G8B8A8_UNORM; m.width = m.height = tex.size; m.mips = tex.mips; m.layers = AE_TEX_LAYERS;
    m.srgbView = true; m.persistent = true;
    matAlbedo_ = dev_.createImage(m);
    m.name = "materials.normal_rough_cavity"; m.srgbView = false;
    matNormal_ = dev_.createImage(m);
    dev_.uploadImage(matAlbedo_, tex.albedo);
    dev_.uploadImage(matNormal_, tex.normal);
}

void Renderer::createGeometry() {
    std::vector<GpuVertex> verts;
    std::vector<uint32_t> idx;
    std::vector<GpuArchetype> arch(ArchCount);
    static_assert(static_cast<int>(ArchCount) <= AE_MAX_ARCHETYPES && AE_BUCKETS == AE_MAX_ARCHETYPES * AE_MAX_LODS * 2, "the cull bucket index has to hold every archetype");
    std::vector<GpuMeshLod> lods(ArchCount * AE_MAX_LODS);
    // Projected diameter at which a LOD hands over to the next: roughly constant triangle density per pixel.
    const float kHandover[3] = {260.0f, 85.0f, 26.0f};
    for (int a = 0; a < ArchCount; ++a) {
        const ArchInfo& info = archInfo(a);
        GpuArchetype& g = arch[static_cast<size_t>(a)];
        g = {};
        g.boundsCenter = info.center;
        g.boundsHalf = info.half;
        g.maxDistance = info.maxDistance;
        g.lodCount = static_cast<uint32_t>(meshLodCount(a));
        g.flags = info.flags;
        g.category = info.category;
        g.materialBase = materials_.base[a];
        // People keep their silhouette detail down to smaller sizes than props do.
        const float k = (info.category & AE_CAT_CROWD) ? 0.55f : 1.0f;
        g.lodPixels = {kHandover[0] * k, kHandover[1] * k, kHandover[2] * k, 0};
        const uint32_t emissive = materials_.emissiveParts(a);
        if (emissive) g.flags |= AE_ARCH_LENS;
        for (int l = 0; l < AE_MAX_LODS; ++l) {
            GpuMeshLod& m = lods[static_cast<size_t>(a * AE_MAX_LODS + l)];
            if (l >= meshLodCount(a)) { m = lods[static_cast<size_t>(a * AE_MAX_LODS + l - 1)]; continue; }
            const RawMesh mesh = buildMesh(a, l, emissive);
            m.firstIndex = static_cast<uint32_t>(idx.size());
            m.indexCount = static_cast<uint32_t>(mesh.i.size());
            m.triangleCount = m.indexCount / 3;
            m.vertexOffset = 0;  // indices are absolute, so SV_VertexID means the same on Vulkan and D3D12
            const uint32_t base = static_cast<uint32_t>(verts.size());
            for (const RawVertex& v : mesh.v) verts.push_back(packVertex(v, info));
            for (uint32_t i : mesh.i) idx.push_back(base + i);
            meshTriangles_ += m.triangleCount;
        }
    }
    auto fixed = [&](const char* n, const void* p, size_t bytes, VkBufferUsageFlags extra = 0) { Buffer b = dev_.createBuffer(n, bytes, false, extra); dev_.uploadBuffer(b, p, bytes); return b; };
    vertices_ = fixed("vertices", verts.data(), verts.size() * sizeof(GpuVertex));
    indices_ = fixed("indices", idx.data(), idx.size() * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    archetypes_ = fixed("archetypes", arch.data(), arch.size() * sizeof(GpuArchetype));
    meshLods_ = fixed("mesh lods", lods.data(), lods.size() * sizeof(GpuMeshLod));
    materialBuf_ = fixed("materials", materials_.gpu.data(), materials_.gpu.size() * sizeof(GpuMaterial));

    uint32_t visible = 0;
    for (uint32_t c : kCapacity) visible += c;
    counters_ = dev_.createBuffer("cull counters", AE_VIEW_COUNT * AE_CTR_STRIDE, false, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    candidates_ = dev_.createBuffer("cull candidates", static_cast<VkDeviceSize>(visible) * AE_CANDIDATE_STRIDE, false);
    visible_ = dev_.createBuffer("visible lists", static_cast<VkDeviceSize>(visible) * sizeof(GpuVisible), false);
    args_ = dev_.createBuffer("indirect args", AE_VIEW_COUNT * AE_ARG_GROUPS * AE_ARGS_PER_GROUP * sizeof(DrawArgs), false, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    drawCounts_ = dev_.createBuffer("draw counts", AE_VIEW_COUNT * AE_ARG_GROUPS * 4, false, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    occluded_ = dev_.createBuffer("occluded list", kOccludedCapacity * 8, false);
    clusters_ = dev_.createBuffer("light clusters", AE_CLUSTER_X * AE_CLUSTER_Y * AE_CLUSTER_Z * AE_LIGHT_WORDS * 4, false);
    sh_ = dev_.createBuffer("ambient sh", 9 * 16, false);
    histogram_ = dev_.createBuffer("exposure histogram", 128 * 4, false);
    exposureState_ = dev_.createBuffer("exposure state", 16, false);
    dev_.immediate([&](VkCommandBuffer cmd) {
        for (const Buffer* b : {&counters_, &sh_, &histogram_, &clusters_, &drawCounts_}) vkCmdFillBuffer(cmd, b->handle, 0, VK_WHOLE_SIZE, 0);
    });
    for (PerFrame& f : pf_) {
        f.views = dev_.createBuffer("views", AE_VIEW_COUNT * sizeof(ViewConstants), true);
        f.lights = dev_.createBuffer("lights", AE_MAX_LIGHTS * sizeof(GpuLight), true);
        f.lite = dev_.createBuffer("lite lights", (1 + AE_LITE_LIGHTS) * 4, true);
        f.planes = dev_.createBuffer("planes", AE_MAX_PLANES * sizeof(GpuPlane), true);
        f.fogVolumes = dev_.createBuffer("fog volumes", AE_MAX_FOG_VOLUMES * sizeof(GpuFogVolume), true);
        f.sparks = dev_.createBuffer("spark emitters", 8 * 16, true);
        f.statsReadback = dev_.createBuffer("cull stats readback", AE_VIEW_COUNT * sizeof(GpuCullStats), true);
        f.exposureReadback = dev_.createBuffer("exposure readback", 16, true);
    }
}

void Renderer::createPipelines() {
    auto cs = [&](const char* n) { VkPipeline p = dev_.createCompute(n); ownedPipelines_.push_back(p); return p; };
    auto gfx = [&](const GraphicsDesc& g) { VkPipeline p = dev_.createGraphics(g); ownedPipelines_.push_back(p); return p; };
    p_.cull = cs("cull"); p_.prefix = cs("cull_prefix"); p_.compact = cs("cull_compact");
    p_.hizInit = cs("hiz_init"); p_.hizDown = cs("hiz_down"); p_.nearInit = cs("near_init"); p_.nearDown = cs("near_down");
    p_.cluster = cs("light_cluster"); p_.aoTrace = cs("ao_trace"); p_.aoBlur = cs("ao_blur"); p_.ssr = cs("ssr"); p_.deferred = cs("deferred");
    p_.fogInject = cs("fog_inject"); p_.fogTemporal = cs("fog_temporal"); p_.fogIntegrate = cs("fog_integrate");
    p_.planarDown = cs("planar_down"); p_.colorDown = cs("color_down"); p_.cubeDown = cs("cube_down"); p_.prefilter = cs("cube_prefilter"); p_.sh = cs("sh_project");
    p_.taa = cs("taa"); p_.histogram = cs("exposure_histogram"); p_.adapt = cs("exposure_adapt");
    p_.bloomDown = cs("bloom_down"); p_.bloomUp = cs("bloom_up"); p_.streakDown = cs("streak_down"); p_.streakUp = cs("streak_up");
    p_.hud = cs("hud"); p_.tonemap = cs("tonemap");

    const VkFormat z = VK_FORMAT_D32_SFLOAT;
    const std::vector<VkFormat> gb{VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R8G8B8A8_UNORM, kR11, VK_FORMAT_R16G16_SFLOAT};
    GraphicsDesc g;
    g.vs = "depth_vs"; g.depth = z;
    p_.depthSolid = gfx(g);
    g.ps = "depth_fade_ps";
    p_.depthFade = gfx(g);
    GraphicsDesc b;
    b.vs = "scene_vs"; b.ps = "gbuffer_ps"; b.color = gb; b.depth = z;
    p_.gbufSolid = gfx(b);
    b.compare = VK_COMPARE_OP_EQUAL; b.depthWrite = false;
    p_.gbufSolidEq = p_.gbufFadeEq = gfx(b);  // after a prepass the depth test alone resolves the dither
    b.ps = "gbuffer_fade_ps"; b.compare = VK_COMPARE_OP_GREATER_OR_EQUAL; b.depthWrite = true;
    p_.gbufFade = gfx(b);
    GraphicsDesc s;  // shadow maps: caster bias in light space plus normal offset in the receiver
    s.vs = "depth_vs"; s.depth = z; s.slopeBias = -1.6f; s.constantBias = -2.0f; s.depthClamp = true;
    p_.shadowSolid = p_.shadowFade = gfx(s);
    GraphicsDesc l;
    l.vs = "scene_clip_vs"; l.ps = "lite_clip_ps"; l.color = {kLit}; l.depth = z;
    p_.planarSolid = p_.planarFade = gfx(l);
    l.vs = "scene_vs"; l.ps = "lite_ps";
    p_.probeSolid = p_.probeFade = gfx(l);
    GraphicsDesc h;
    h.vs = "scene_vs"; h.ps = "holo_ps"; h.color = {kLit}; h.depth = z; h.depthWrite = false; h.cull = VK_CULL_MODE_NONE; h.blend = Blend::Premultiplied;
    p_.probeHolo = gfx(h);
    h.ps = "holo_main_ps"; h.color = {kLit, VK_FORMAT_R16G16_SFLOAT};
    p_.holo = gfx(h);
    h.color = {kLit};
    h.vs = "scene_clip_vs"; h.ps = "holo_clip_ps";
    p_.planarHolo = gfx(h);
    GraphicsDesc k;
    k.vs = "sky_vs"; k.ps = "sky_ps"; k.color = {kLit}; k.depth = z; k.depthWrite = false; k.cull = VK_CULL_MODE_NONE;
    p_.planarSky = p_.probeSky = gfx(k);
    GraphicsDesc r;
    r.vs = "particle_vs"; r.ps = "particle_ps"; r.color = {kLit}; r.depth = z; r.depthWrite = false; r.cull = VK_CULL_MODE_NONE; r.blend = Blend::Additive;
    p_.particles = gfx(r);
}

// --- View setup --------------------------------------------------------------------------------------

void Renderer::fillView(uint32_t v, const Mat4& vp, Vec3 eye, float lodFactor, float minPixels, float maxDistance, float lodBias, float fadeBand, uint32_t flags, uint32_t categories) {
    ViewSetup& s = views_[v];
    s.active = true;
    s.viewProj = vp;
    s.eye = eye;
    s.maxDistance = maxDistance;
    extractFrustum(vp, s.frustum);
    s.c = {};
    s.c.viewProj = vp;
    s.c.occViewProj = vp;
    s.c.eye = eye;
    s.c.lodFactor = lodFactor;
    s.c.minPixels = minPixels;
    s.c.maxDistance = maxDistance;
    s.c.lodBias = lodBias;
    s.c.fadeBand = fadeBand;
    s.c.flags = flags;
    s.c.categoryMask = categories;
}

void Renderer::setupMainViews(const FrameInput& in, const CVars& cv) {
    const float th = std::tan(in.fovY * 0.5f), aspect = static_cast<float>(d_.renderW) / static_cast<float>(d_.renderH);
    tanHalf_ = {th * aspect, th};
    view_ = viewRotation(in.forward);
    proj_ = perspectiveReverseZ(tanHalf_.x, tanHalf_.y, 0.1f);
    viewProj_ = proj_ * view_;
    jitter_ = {0, 0};
    if (cv.taaEnable > 0.5f && cv.taaJitter > 0.5f) {
        const uint32_t phases = d_.outputW > d_.renderW ? 24u : 12u, i = static_cast<uint32_t>(sequence_ % phases) + 1;
        jitter_ = {(halton(i, 2) - 0.5f) * 2.0f / static_cast<float>(d_.renderW), (halton(i, 3) - 0.5f) * 2.0f / static_cast<float>(d_.renderH)};
    }
    Mat4 pj = proj_;
    pj.at(0, 2) += jitter_.x;
    pj.at(1, 2) += jitter_.y;
    viewProjJit_ = pj * view_;

    const float lod = 0.5f * static_cast<float>(d_.renderH) / th;
    const uint32_t hiz = cv.instHiZ > 0.5f ? static_cast<uint32_t>(AE_VF_HIZ) : 0u;
    const bool usable = hiz && historyValid_;
    fillView(AE_VIEW_MAIN_EARLY, viewProjJit_, {}, lod, cv.instMinPixels, 1e9f, cv.instLodBias, cv.instFadeBand,
             (usable ? hiz | (cv.instTwoPhase > 0.5f ? static_cast<uint32_t>(AE_VF_WRITE_OCCLUDED) : 0u) : 0u), 0xffu);
    fillView(AE_VIEW_MAIN_LATE, viewProjJit_, {}, lod, cv.instMinPixels, 1e9f, cv.instLodBias, cv.instFadeBand, hiz | AE_VF_LATE, 0xffu);
    views_[AE_VIEW_MAIN_LATE].active = usable && cv.instTwoPhase > 0.5f;
}

void Renderer::setupShadows(const FrameInput& in, const CVars& cv) {
    // Practical split scheme; each cascade is fitted to the bounding sphere of its slice, so its size never
    // changes with camera rotation, and snapped to whole texels in world space, so edges do not crawl.
    const float n = 0.5f, f = cv.shadowDistance;
    float prev = 0.1f;
    const Vec3 sun = normalize(in.sunDir);
    const Mat4 lv = viewRotation(-sun, std::fabs(sun.z) > 0.95f ? Vec3{0, 1, 0} : Vec3{0, 0, 1});
    const float res = static_cast<float>(shadow_.desc.width);
    for (uint32_t c = 0; c < AE_CASCADES; ++c) {
        const float t = static_cast<float>(c + 1) / AE_CASCADES;
        const float split = lerp(n + (f - n) * t, n * std::pow(f / n, t), 0.72f);
        const float k = tanHalf_.x * tanHalf_.x + tanHalf_.y * tanHalf_.y;
        // Smallest sphere around a frustum slice whose centre lies on the view axis.
        float cz = 0.5f * (prev + split) * (1 + k), rad;
        if (cz > split) { cz = split; rad = split * std::sqrt(k); }
        else rad = std::sqrt((split - cz) * (split - cz) + split * split * k);
        rad = std::ceil(rad * 8.0f) / 8.0f;
        const float texel = 2 * rad / (res - 4);
        const Vec3 centre = normalize(in.forward) * cz;
        const Vec4 ls = lv * Vec4{centre.x, centre.y, centre.z, 0};
        auto snap = [&](int row, float rel) {
            const double cam = lv.at(row, 0) * in.camera.x + lv.at(row, 1) * in.camera.y + lv.at(row, 2) * in.camera.z;
            const double q = static_cast<double>(texel);
            return static_cast<float>(std::floor((cam + static_cast<double>(rel)) / q + 0.5) * q - cam);
        };
        const float cx = snap(0, ls.x), cy = snap(1, ls.y), half = texel * res * 0.5f;
        const float zn = ls.z - rad - 520.0f, zf = ls.z + rad + 40.0f;
        cascadeVP_[c] = orthoReverseZ(cx - half, cx + half, cy - half, cy + half, zn, zf) * lv;
        cascadeSplit_[c] = split;
        cascadeTexel_[c] = texel;
        fillView(AE_VIEW_CSM0 + c, cascadeVP_[c], {}, res / (2 * half), cv.shadowMinTexels, 1e9f, 1.0f, 0, AE_VF_SHADOW | AE_VF_ORTHO, 0xffu & ~(AE_CAT_DEBRIS | AE_CAT_GROUND));
        views_[AE_VIEW_CSM0 + c].active = in.sunLux > 0;
        prev = split;
    }
    for (uint32_t i = 0; i < AE_MAX_SPOT_SHADOWS; ++i) {
        views_[AE_VIEW_SPOT0 + i].active = false;
        if (i >= gathered_.shadows.size()) continue;
        const SpotShadowView& s = gathered_.shadows[i];
        fillView(AE_VIEW_SPOT0 + i, s.viewProj, s.position, 0.5f * static_cast<float>(spotShadow_.desc.width) / s.tanHalf, cv.shadowMinTexels, s.range, 0.5f, 0, AE_VF_SHADOW, 0xffu & ~(AE_CAT_DEBRIS | AE_CAT_GROUND));
    }
}

void Renderer::setupPlanes(const FrameInput& in, const CVars& cv) {
    if (d_.allowGovernor && !dev_.caps().software) governor_.feed(static_cast<float>(graph_->ms("planar") + graph_->ms("planar.blur")), cv);
    else governor_.reset(cv.planarScale);
    CVars gate = cv;
    if (governor_.suspended()) gate.planarEnable = 0;
    planeGroups_ = planarSelector_.select(gathered_.planes, viewProj_, view_, gate, in.realDt < 0 ? in.dt : in.realDt);
    planeCount_ = 0;
    views_[AE_VIEW_PLANAR0].active = views_[AE_VIEW_PLANAR0 + 1].active = false;
    const float g = std::clamp(cv.planarEdgeFade, 0.0f, 0.2f);  // guard band per side, in UV
    for (const PlaneGroup& pg : planeGroups_) {
        if (!pg.active() || planeCount_ >= 2) break;
        const uint32_t slot = planeCount_++;
        GpuPlane& p = gpuPlanes_[slot];
        p = {};
        const float scale = std::min(governor_.scale(), cv.planarScale);
        auto snap = [](float v, uint32_t cap) { return std::clamp(static_cast<uint32_t>(v / 32.0f + 0.5f) * 32u, 64u, cap); };
        const VkExtent2D used{snap(static_cast<float>(d_.renderW) * scale, planar_.desc.width), snap(static_cast<float>(d_.renderH) * scale, planar_.desc.height)};
        Mat4 guard;
        guard.at(0, 0) = guard.at(1, 1) = 1 - 2 * g;
        const Mat4 vp = guard * viewProj_;
        const Vec3 nrm{pg.plane.x, pg.plane.y, pg.plane.z};
        p.reflViewProj = reflectedViewProj(vp, pg.plane);
        p.plane = pg.plane;
        // Bounding rectangle of the merged cells. The mirror image is valid anywhere on the plane, so the
        // union only has to contain them.
        const PlaneRect& r0 = pg.rects[0];
        float lu = 1e9f, hu = -1e9f, lv = 1e9f, hv = -1e9f;
        for (const PlaneRect& r : pg.rects) {
            const Vec3 d = r.center - r0.center;
            const float u = dot(d, r0.axisU), v = dot(d, r0.axisV);
            const float eu = std::fabs(dot(r.axisU, r0.axisU)) * r.halfU + std::fabs(dot(r.axisV, r0.axisU)) * r.halfV;
            const float ev = std::fabs(dot(r.axisU, r0.axisV)) * r.halfU + std::fabs(dot(r.axisV, r0.axisV)) * r.halfV;
            lu = std::min(lu, u - eu); hu = std::max(hu, u + eu); lv = std::min(lv, v - ev); hv = std::max(hv, v + ev);
        }
        p.center = r0.center + r0.axisU * ((lu + hu) * 0.5f) + r0.axisV * ((lv + hv) * 0.5f);
        p.axisU = r0.axisU; p.axisV = r0.axisV;
        p.halfU = (hu - lu) * 0.5f; p.halfV = (hv - lv) * 0.5f;
        p.boundsFade = cv.planarBoundsFade;
        p.roughnessCutoff = cv.planarRoughCutoff;
        p.strength = pg.strength;
        p.slice = slot;
        p.kind = pg.kind;
        p.uvScale = {static_cast<float>(used.width) / static_cast<float>(planar_.desc.width), static_cast<float>(used.height) / static_cast<float>(planar_.desc.height)};
        p.guard = g;
        p.resScale = static_cast<float>(used.height) / static_cast<float>(d_.renderH) * (1 - 2 * g);

        // Cull and scissor to the part of the target the plane can be seen in, guard band included.
        float ndc[4];
        for (int i = 0; i < 4; ++i) ndc[i] = std::fabs(pg.ndc[i]) >= 0.999f ? (i < 2 ? -1.0f : 1.0f) : pg.ndc[i] * (1 - 2 * g);
        const Vec3 eye = nrm * (-2.0f * pg.plane.w);
        fillView(AE_VIEW_PLANAR0 + slot, p.reflViewProj, eye, 0.5f * static_cast<float>(used.height) / tanHalf_.y, cv.planarMinPixels, cv.planarDrawDistance, cv.planarLodBias, 0, AE_VF_CLIP,
                 0xffu & ~static_cast<uint32_t>(AE_CAT_DEBRIS));
        ViewSetup& vs = views_[AE_VIEW_PLANAR0 + slot];
        croppedFrustum(p.reflViewProj, ndc, vs.frustum);
        // Geometry entirely below the mirror can never appear in it.
        vs.frustum[4] = pg.plane;
        vs.c.clipPlane = pg.plane;
        auto px = [](float v, uint32_t size) { return std::clamp((v * 0.5f + 0.5f) * static_cast<float>(size), 0.0f, static_cast<float>(size)); };
        const int x0 = static_cast<int>(px(ndc[0], used.width)), y0 = static_cast<int>(px(ndc[1], used.height));
        const int x1 = static_cast<int>(std::ceil(px(ndc[2], used.width))), y1 = static_cast<int>(std::ceil(px(ndc[3], used.height)));
        planarPass_[slot] = {{{x0, y0}, {static_cast<uint32_t>(std::max(x1 - x0, 1)), static_cast<uint32_t>(std::max(y1 - y0, 1))}}, used};
    }
}

void Renderer::setupProbe(const FrameInput& in, const CVars& cv) {
    // Vulkan cube faces are left-handed seen from inside, hence explicit bases and flipped winding.
    static const Vec3 kR[6] = {{0, 0, -1}, {0, 0, 1}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0}, {-1, 0, 0}};
    static const Vec3 kD[6] = {{0, -1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}, {0, -1, 0}, {0, -1, 0}};
    static const Vec3 kF[6] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
    for (uint32_t i = 0; i < 6; ++i) views_[AE_VIEW_PROBE0 + i].active = false;
    probeFaces_ = 0;
    if (in.cameraCut || frame_ == 0) { probeFace_ = 0; probeWarmup_ = 2; }
    if (probeFace_ == 0) {
        probeCaptureAt_ = {in.camera.x, in.camera.y, std::max(in.camera.z, static_cast<double>(in.groundZ) + 2.5)};
        probeCaptureHalf_ = {scene_->raycastOccluders(probeCaptureAt_, {1, 0, 0}, 160), 160, 90};
        probeCaptureHalf_.x = 0.5f * (probeCaptureHalf_.x + scene_->raycastOccluders(probeCaptureAt_, {-1, 0, 0}, 160));
        probeCaptureHalf_.y = 0.5f * (scene_->raycastOccluders(probeCaptureAt_, {0, 1, 0}, 160) + scene_->raycastOccluders(probeCaptureAt_, {0, -1, 0}, 160));
    }
    probeNearField_ = cv.probeNearField;
    const int n = probeWarmup_ > 0 ? 6 : 1;
    if (probeFace_ + n >= 6) {
        // This frame completes the capture and filters it before lighting, so the parallax origin has to switch
        // in this frame's constants too. One frame late shifts every reflection by six frames of travel.
        probeActiveAt_ = probeCaptureAt_;
        probeActiveHalf_ = {std::max(probeCaptureHalf_.x, 6.0f), std::max(probeCaptureHalf_.y, 6.0f), 90.0f};
    }
    const Vec3 at{static_cast<float>(probeCaptureAt_.x - in.camera.x), static_cast<float>(probeCaptureAt_.y - in.camera.y), static_cast<float>(probeCaptureAt_.z - in.camera.z)};
    const Mat4 proj = perspectiveReverseZ(1, 1, 0.25f);
    // Static scene only: the capture takes six frames and its parallax is a box, so a car or drone in it would
    // show up as a second, stale copy wherever a traced ray falls back to the probe.
    for (int k = 0; k < n; ++k) {
        const int f = probeFace_ + k;
        Mat4 v;
        for (int c = 0; c < 3; ++c) { v.at(0, c) = kR[f][c]; v.at(1, c) = kD[f][c]; v.at(2, c) = kF[f][c]; }
        fillView(AE_VIEW_PROBE0 + static_cast<uint32_t>(f), proj * v * translation(-at), at, 0.5f * kProbeRes, 1.2f, 700, 1.0f, 0, AE_VF_STATIC_ONLY, 0xffu & ~static_cast<uint32_t>(AE_CAT_DEBRIS | AE_CAT_CROWD));
        probeFaces_ |= 1u << f;
    }
}

void Renderer::writeFrameConstants(const FrameInput& in, const CVars& cv) {
    FrameConstants& c = fc_;
    c.viewProj = viewProj_;
    c.viewProjJit = viewProjJit_;
    c.invViewProj = inverse(viewProjJit_);
    const Vec3 delta{static_cast<float>(in.camera.x - prevCamera_.x), static_cast<float>(in.camera.y - prevCamera_.y), static_cast<float>(in.camera.z - prevCamera_.z)};
    c.prevViewProj = prevViewProjAbs_ * translation(delta);
    c.view = view_;
    c.cameraPos = {static_cast<float>(in.camera.x), static_cast<float>(in.camera.y), static_cast<float>(in.camera.z)};
    c.time = static_cast<float>(in.time);
    c.cameraDelta = delta;
    c.deltaTime = in.realDt < 0 ? in.dt : in.realDt;
    c.cameraFwd = normalize(in.forward);
    c.prevTime = static_cast<float>(prevTime_);
    c.renderSize = {static_cast<float>(d_.renderW), static_cast<float>(d_.renderH)};
    c.invRenderSize = {1.0f / c.renderSize.x, 1.0f / c.renderSize.y};
    c.outputSize = {static_cast<float>(d_.outputW), static_cast<float>(d_.outputH)};
    c.invOutputSize = {1.0f / c.outputSize.x, 1.0f / c.outputSize.y};
    c.jitter = jitter_;
    c.tanHalfFov = tanHalf_;
    c.nearZ = 0.1f;
    c.preExposure = exposure_;
    c.prevPreExposure = prevExposure_;
    c.frameIndex = sequence_;
    c.debugView = in.debugView;

    const WeatherOutput& w = in.weather;
    c.rainRate = w.rainRate;
    c.wetness = w.wetness;
    c.puddleLevel = w.puddleLevel;
    c.rippleStrength = cv.wetRipple;
    c.windDir = normalize({0.8f, 0.6f, 0});
    c.windSpeed = w.wind;
    c.fogAlbedo = {0.86f, 0.85f, 0.85f};  // droplets carrying soot
    c.fogDensity = w.fogDensity;
    c.fogHeightFalloff = 0.017f;
    c.fogBaseHeight = 0;
    c.smogDensity = w.smogDensity;
    c.smogHeight = 135;
    c.smogThickness = 42;
    c.phaseG1 = std::min(cv.fogPhaseG1 + (w.phaseG - 0.72f), 0.95f);
    c.phaseG2 = cv.fogPhaseG2;
    c.phaseBlend = cv.fogPhaseBlend;
    c.fogNear = cv.fogNear;
    c.fogFar = cv.fogFar;
    c.fogDepthExp = cv.fogDepthExp;
    c.fogHistory = cv.fogHistory;
    c.fogFlags = (historyValid_ ? 1u : 0u) | (cv.fogClamp > 0.5f ? 2u : 0u) | (cv.fogEnable > 0.5f ? 4u : 0u);
    const uint32_t fi = sequence_ % 16 + 1;
    c.fogJitter = cv.fogJitter > 0.5f ? Vec3{0.5f * (halton(fi, 2) - 0.5f), 0.5f * (halton(fi, 3) - 0.5f), halton(fi, 5) - 0.5f} : Vec3{0, 0, 0};
    c.fogDither = cv.fogDither;

    c.sunDir = normalize(in.sunDir);
    c.sunLux = in.sunLux;
    c.sunColor = {0.86f, 0.93f, 1.0f};
    c.skyNits = w.skyGlow;
    c.sunAmbient = 0.012f;
    c.cloudCover = saturate(0.25f + w.rainRate * 0.12f + w.smogDensity * 30.0f);
    // Orbital searchlights: discs swept along the avenues, anchored to a world grid so they are stable
    // under streaming and identical for everyone.
    struct Disc { float d; Vec4 b; };
    std::vector<Disc> discs;
    const double gx = 256, gy = 192;
    const int cx = static_cast<int>(std::floor(in.camera.x / gx)), cy = static_cast<int>(std::floor(in.camera.y / gy));
    for (int j = -1; j <= 2; ++j)
        for (int i = -1; i <= 1; ++i) {
            const uint64_t h = hashCombine(static_cast<uint64_t>(static_cast<uint32_t>(cx + i)), static_cast<uint64_t>(static_cast<uint32_t>(cy + j)) + 977);
            const float a = static_cast<float>(h & 1023) / 1023.0f, b = static_cast<float>((h >> 10) & 1023) / 1023.0f;
            if (a < 0.25f) continue;
            const double t = in.time * (0.05 + 0.05 * static_cast<double>(b)) + static_cast<double>(a) * 40.0;
            const double wx = (cx + i) * gx + 32 + 26 * std::sin(t), wy = (cy + j) * gy + gy * 0.5 + 60 * std::cos(t * 0.7);
            const Vec4 v{static_cast<float>(wx - in.camera.x), static_cast<float>(wy - in.camera.y), 15.0f + 11.0f * b, 1.0f};
            discs.push_back({v.x * v.x + v.y * v.y, v});
        }
    if (in.trackPlayer) discs.push_back({-1, {4.0f * std::sin(c.time * 0.9f), 14 + 3.0f * std::cos(c.time * 0.7f), 13, 1}});
    std::sort(discs.begin(), discs.end(), [](const Disc& a, const Disc& b) { return a.d < b.d; });
    c.beamCount = std::min<uint32_t>(AE_MAX_BEAMS, static_cast<uint32_t>(discs.size()));
    for (uint32_t i = 0; i < c.beamCount; ++i) c.beams[i] = discs[i].b;

    for (int i = 0; i < AE_CASCADES; ++i) c.cascadeViewProj[i] = cascadeVP_[i];
    c.cascadeSplits = {cascadeSplit_[0], cascadeSplit_[1], cascadeSplit_[2], 0};
    c.cascadeTexel = {cascadeTexel_[0], cascadeTexel_[1], cascadeTexel_[2], 0};
    for (size_t i = 0; i < gathered_.shadows.size(); ++i) c.spotViewProj[i] = gathered_.shadows[i].viewProj;

    c.lightCount = static_cast<uint32_t>(gathered_.lights.size());
    c.planeCount = planeCount_;
    c.fogVolumeCount = static_cast<uint32_t>(gathered_.fog.size());
    c.materialFlags = (cv.pomSteps > 0 ? 1u : 0u) | (cv.wetEnable > 0.5f ? 2u : 0u);
    c.reflectionFlags = (cv.ssrEnable > 0.5f ? 1u : 0u) | 2u;
    c.pomSteps = cv.pomSteps;
    c.pomDistance = cv.pomDistance;
    c.rippleFadePixels = cv.wetRippleFadePx;
    c.neonMinPixels = cv.neonMinPixels;
    c.ssrSteps = cv.ssrSteps;
    c.ssrMaxRoughness = cv.ssrMaxRoughness;
    c.ssrThickness = cv.ssrThickness;
    c.ssrMaxDistance = cv.ssrMaxDistance;
    c.planarMaxDistance = cv.planarMaxDistance;
    c.planarDistanceFade = cv.planarDistanceFade;
    c.planarEdgeFade = cv.planarEdgeFade;
    c.planarDistort = cv.planarNormalDistort;
    c.planarBlur = cv.planarBlur;
    c.probeMips = static_cast<float>(kProbeMips);
    c.aoRadius = cv.aoRadius;
    c.probePos = {static_cast<float>(probeActiveAt_.x - in.camera.x), static_cast<float>(probeActiveAt_.y - in.camera.y), static_cast<float>(probeActiveAt_.z - in.camera.z)};
    c.probeHalf = probeActiveHalf_;
    c.heat = in.heat;
    c.speedKmh = in.speedKmh;

    PerFrame& f = pf_[dev_.frameSlot()];
    c.bufInstances = scene_->instances().index;
    c.bufCells = scene_->cellBuffer().index;
    c.bufArchetypes = archetypes_.index;
    c.bufMeshLods = meshLods_.index;
    c.bufVertices = vertices_.index;
    c.bufMaterials = materialBuf_.index;
    c.bufVisible = visible_.index;
    c.bufViews = f.views.index;
    c.bufLights = f.lights.index;
    c.bufClusters = clusters_.index;
    c.bufPlanes = f.planes.index;
    c.bufSH = sh_.index;
    c.bufLiteLights = f.lite.index;
    c.texMatAlbedo = matAlbedo_.srv;
    c.texMatNormal = matNormal_.srv;
    c.texNoise = noise_.srv;
    c.texShadow = shadow_.srv;
    c.texSpotShadow = spotShadow_.srv;
    c.texProbe = probe_.srv;
    c.texPlanar = planar_.srv;
    c.texFogIntegrated = fogIntegrated_.srv;
    c.texFogScatter = fogScatter_[frame_ & 1].srv;
    c.bufFogVolumes = f.fogVolumes.index;
    dev_.setFrameConstants(&c, sizeof(c));

    // View table: visible-list slices, Hi-Z source and matrices.
    ViewConstants* vc = f.views.as<ViewConstants>();
    uint32_t offset = 0;
    for (uint32_t v = 0; v < AE_VIEW_COUNT; ++v) {
        ViewConstants& q = views_[v].c;
        q.visibleOffset = offset;
        q.visibleCapacity = kCapacity[v];
        offset += kCapacity[v];
        for (int i = 0; i < 6; ++i) q.frustum[i] = views_[v].frustum[i];
        q.hzbSize = {static_cast<float>(hiz_.desc.width), static_cast<float>(hiz_.desc.height)};
        q.hzbSrv = hiz_.srv;
        q.hzbMips = hiz_.desc.mips;
        if (v == AE_VIEW_MAIN_EARLY) q.occViewProj = c.prevViewProj;
        vc[v] = q;
    }
    std::memcpy(f.lights.mapped, gathered_.lights.data(), gathered_.lights.size() * sizeof(GpuLight));
    uint32_t* lite = f.lite.as<uint32_t>();
    lite[0] = static_cast<uint32_t>(gathered_.lite.size());
    std::copy(gathered_.lite.begin(), gathered_.lite.end(), lite + 1);
    std::memcpy(f.planes.mapped, gpuPlanes_, sizeof(gpuPlanes_));
    std::memcpy(f.fogVolumes.mapped, gathered_.fog.data(), gathered_.fog.size() * sizeof(GpuFogVolume));
    std::memcpy(f.sparks.mapped, gathered_.sparks.data(), gathered_.sparks.size() * sizeof(Vec4));
}

// --- Pass helpers ------------------------------------------------------------------------------------

void Renderer::dispatch(VkCommandBuffer cmd, VkPipeline p, const void* push, uint32_t size, uint32_t x, uint32_t y, uint32_t z) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    if (size) dev_.push(cmd, push, size);
    vkCmdDispatch(cmd, x, y, z);
}

void Renderer::cull(const char* name, const std::vector<uint32_t>& views, bool late) {
    std::vector<ImgUse> uses;
    if (hiz_.use != Use::None) uses.push_back({&hiz_, Use::Sampled});
    graph_->pass(name, PassBuffers, uses, [&](VkCommandBuffer cmd) {
        CullPush pc{};
        pc.batches = scene_->batchBuffer().index;
        pc.counters = counters_.index;
        pc.candidates = candidates_.index;
        pc.occluded = occluded_.index;
        pc.occludedCapacity = kOccludedCapacity;
        pc.visible = visible_.index;
        pc.args = args_.index;
        pc.drawCounts = drawCounts_.index;
        auto base = [&](uint32_t v) { return views_[v].c.visibleOffset; };
        if (!late) {
            vkCmdFillBuffer(cmd, counters_.handle, 0, VK_WHOLE_SIZE, 0);
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.memoryBarrierCount = 1;
            di.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &di);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_.cull);
        for (uint32_t v : views) {
            pc.view = v;
            pc.firstBatch = batches_[v].first;
            pc.candidateBase = base(v);
            dev_.push(cmd, &pc, sizeof(pc));
            if (late) vkCmdDispatchIndirect(cmd, counters_.handle, AE_VIEW_MAIN_EARLY * AE_CTR_STRIDE + AE_CTR_LATE_ARGS);
            else if (batches_[v].count) vkCmdDispatch(cmd, batches_[v].count, 1, 1);
        }
        FrameGraph::computeBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_.prefix);
        pc.view = late ? AE_VIEW_MAIN_LATE : 0;
        dev_.push(cmd, &pc, sizeof(pc));
        vkCmdDispatch(cmd, late ? 1 : AE_VIEW_COUNT, 1, 1);
        FrameGraph::computeBarrier(cmd);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_.compact);
        for (uint32_t v : views) {
            pc.view = v;
            pc.candidateBase = base(v);
            dev_.push(cmd, &pc, sizeof(pc));
            vkCmdDispatchIndirect(cmd, counters_.handle, v * AE_CTR_STRIDE + AE_CTR_COMPACT_ARGS);
        }
    });
}

void Renderer::drawBucket(VkCommandBuffer cmd, uint32_t view, uint32_t group, VkPipeline pipe, uint32_t flags) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    ScenePush pc{view, flags, 0, 0};
    dev_.push(cmd, &pc, sizeof(pc));
    vkCmdBindIndexBuffer(cmd, indices_.handle, 0, VK_INDEX_TYPE_UINT32);
    const VkDeviceSize g = view * AE_ARG_GROUPS + group;
    vkCmdDrawIndexedIndirectCount(cmd, args_.handle, g * AE_ARGS_PER_GROUP * sizeof(DrawArgs), drawCounts_.handle, g * 4, AE_ARGS_PER_GROUP, sizeof(DrawArgs));
}

void Renderer::buildPyramid(const char* name, Image& dst, VkPipeline init, VkPipeline down) {
    graph_->pass(name, PassNone, {{&depth_, Use::Sampled}, {&dst, Use::Storage}}, [&](VkCommandBuffer cmd) {
        HizPush pc{depth_.srv, dst.uav[0], d_.renderW, d_.renderH, dst.desc.width, dst.desc.height};
        dispatch(cmd, init, &pc, sizeof(pc), groups(pc.dw, 8), groups(pc.dh, 8));
        for (uint32_t m = 1; m < dst.desc.mips; ++m) {
            FrameGraph::computeBarrier(cmd);
            const VkExtent2D s = dst.extent(m - 1), t = dst.extent(m);
            pc = {dst.srvMip[m - 1], dst.uav[m], s.width, s.height, t.width, t.height};
            dispatch(cmd, down, &pc, sizeof(pc), groups(t.width, 8), groups(t.height, 8));
        }
    });
}

void Renderer::rasterMain(const char* name, uint32_t view, bool clear, bool prepass, bool gbuffer, bool prepassed) {
    const VkExtent2D ext{d_.renderW, d_.renderH};
    const VkAttachmentLoadOp load = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    if (prepass) {
        graph_->pass(name, PassBuffers | PassGraphics, {{&depth_, Use::Depth}}, [&](VkCommandBuffer cmd) {
            Attachment d{&depth_, load, {}, 0, 0};  // reverse-Z clears to 0
            beginRendering(cmd, {}, &d, ext);
            drawBucket(cmd, view, 0, p_.depthSolid, 0);
            drawBucket(cmd, view, 1, p_.depthFade, 0);
            endRendering(cmd);
        });
    }
    if (gbuffer) {
        graph_->pass(name, PassBuffers | PassGraphics,
                     {{&gBase_, Use::Color}, {&gNormal_, Use::Color}, {&gMaterial_, Use::Color}, {&gEmissive_, Use::Color}, {&gMotion_, Use::Color}, {&depth_, Use::Depth}}, [&](VkCommandBuffer cmd) {
            std::vector<Attachment> c;
            for (Image* i : {&gBase_, &gNormal_, &gMaterial_, &gEmissive_, &gMotion_}) c.push_back({i, load, {}, 0, 0});
            Attachment d{&depth_, prepassed ? VK_ATTACHMENT_LOAD_OP_LOAD : load, {}, 0, 0};
            beginRendering(cmd, c, &d, ext);
            const uint32_t last = prepassed ? static_cast<uint32_t>(AE_VIEW_MAIN_LATE) : view;
            for (uint32_t v = view; v <= last; ++v) {
                if (!views_[v].active) continue;
                drawBucket(cmd, v, 0, prepassed ? p_.gbufSolidEq : p_.gbufSolid, 0);
                drawBucket(cmd, v, 1, prepassed ? p_.gbufFadeEq : p_.gbufFade, 0);
            }
            endRendering(cmd);
        });
    }
}

void Renderer::passShadows() {
    graph_->pass("shadow.cascades", PassBuffers | PassGraphics, {{&shadow_, Use::Depth}}, [&](VkCommandBuffer cmd) {
        for (uint32_t c = 0; c < AE_CASCADES; ++c) {
            Attachment d{&shadow_, VK_ATTACHMENT_LOAD_OP_CLEAR, {}, 0, c};
            beginRendering(cmd, {}, &d, shadow_.extent());
            if (views_[AE_VIEW_CSM0 + c].active) drawBucket(cmd, AE_VIEW_CSM0 + c, 0, p_.shadowSolid, 0);
            endRendering(cmd);
        }
    });
    graph_->pass("shadow.spots", PassBuffers | PassGraphics, {{&spotShadow_, Use::Depth}}, [&](VkCommandBuffer cmd) {
        for (uint32_t i = 0; i < AE_MAX_SPOT_SHADOWS; ++i) {
            Attachment d{&spotShadow_, VK_ATTACHMENT_LOAD_OP_CLEAR, {}, 0, i};
            beginRendering(cmd, {}, &d, spotShadow_.extent());
            if (views_[AE_VIEW_SPOT0 + i].active) drawBucket(cmd, AE_VIEW_SPOT0 + i, 0, p_.shadowSolid, 0);
            endRendering(cmd);
        }
    });
}

void Renderer::passPlanar(const CVars&) {
    if (!planeCount_) {
        // Keep the image in a defined state so the descriptor stays valid.
        if (planar_.use == Use::None) graph_->pass("planar.init", PassNone, {{&planar_, Use::Sampled}}, [](VkCommandBuffer) {});
        return;
    }
    graph_->pass("planar", PassBuffers | PassGraphics,
                 {{&planar_, Use::Color}, {&planarDepth_, Use::Depth}, {&shadow_, Use::Sampled}, {&spotShadow_, Use::Sampled}}, [&](VkCommandBuffer cmd) {
        for (uint32_t s = 0; s < planeCount_; ++s) {
            const uint32_t v = AE_VIEW_PLANAR0 + s;
            const PlanarPass& pp = planarPass_[s];
            Attachment c{&planar_, VK_ATTACHMENT_LOAD_OP_CLEAR, {}, 0, s}, d{&planarDepth_, VK_ATTACHMENT_LOAD_OP_CLEAR, {}, 0, 0};
            if (s > 0) {  // the depth target is shared between slices
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                b.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                b.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
                b.oldLayout = b.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                b.image = planarDepth_.handle;
                b.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.imageMemoryBarrierCount = 1;
                di.pImageMemoryBarriers = &b;
                vkCmdPipelineBarrier2(cmd, &di);
            }
            beginRendering(cmd, {c}, &d, pp.used);
            vkCmdSetScissor(cmd, 0, 1, &pp.scissor);
            vkCmdSetFrontFace(cmd, VK_FRONT_FACE_CLOCKWISE);  // the mirror flips winding
            drawBucket(cmd, v, 0, p_.planarSolid, 1);
            vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
            SkyPush sky{inverse(views_[v].viewProj), views_[v].c.clipPlane, views_[v].eye, 1};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_.planarSky);
            dev_.push(cmd, &sky, sizeof(sky));
            vkCmdDraw(cmd, 3, 1, 0, 0);
            drawBucket(cmd, v, 2, p_.planarHolo, 1);
            endRendering(cmd);
        }
    });
    graph_->pass("planar.blur", PassNone, {{&planar_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        for (uint32_t m = 1; m < kPlanarMips; ++m) {
            for (uint32_t s = 0; s < planeCount_; ++s) {
                const VkExtent2D full = planar_.extent(m - 1);
                const VkExtent2D u = planarPass_[s].used;
                FilterPush f{planar_.srvMip[m - 1], planar_.uav[m], s, 0, std::max(u.width >> (m - 1), 1u), std::max(u.height >> (m - 1), 1u), std::max(u.width >> m, 1u), std::max(u.height >> m, 1u),
                             1.0f / static_cast<float>(full.width), 1.0f / static_cast<float>(full.height), 0, 1};
                dispatch(cmd, p_.planarDown, &f, sizeof(f), groups(f.dw, 8), groups(f.dh, 8));
            }
            FrameGraph::computeBarrier(cmd);
        }
    });
}

void Renderer::passProbe() {
    graph_->pass("probe.capture", PassBuffers | PassGraphics, {{&probeColor_, Use::Color}, {&probeDepth_, Use::Depth}, {&shadow_, Use::Sampled}, {&spotShadow_, Use::Sampled}}, [&](VkCommandBuffer cmd) {
        bool first = true;
        for (uint32_t f = 0; f < 6; ++f) {
            if (!(probeFaces_ & (1u << f))) continue;
            const uint32_t v = AE_VIEW_PROBE0 + f;
            if (!first) {
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
                mb.srcAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
                VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                di.memoryBarrierCount = 1;
                di.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(cmd, &di);
            }
            first = false;
            Attachment c{&probeColor_, VK_ATTACHMENT_LOAD_OP_CLEAR, {}, 0, f}, d{&probeDepth_, VK_ATTACHMENT_LOAD_OP_CLEAR, {}, 0, 0};
            beginRendering(cmd, {c}, &d, {kProbeRes, kProbeRes});
            vkCmdSetFrontFace(cmd, VK_FRONT_FACE_CLOCKWISE);
            drawBucket(cmd, v, 0, p_.probeSolid, 2);
            SkyPush sky{inverse(views_[v].viewProj), {0, 0, 1, 0}, views_[v].eye, 0};
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_.probeSky);
            dev_.push(cmd, &sky, sizeof(sky));
            vkCmdDraw(cmd, 3, 1, 0, 0);
            drawBucket(cmd, v, 2, p_.probeHolo, 2);
            endRendering(cmd);
        }
    });
    const bool warm = probeWarmup_ > 0;
    probeFace_ = warm ? 0 : (probeFace_ + 1) % 6;
    if (!warm && probeFace_ != 0) return;
    graph_->pass("probe.filter", PassBuffers, {{&probeColor_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        for (uint32_t m = 1; m < probeColor_.desc.mips; ++m) {
            FilterPush f{probeColor_.srvMip[m - 1], probeColor_.uav[m], 0, m == 1 ? 1u : 0u, kProbeRes >> (m - 1), kProbeRes >> (m - 1), kProbeRes >> m, kProbeRes >> m, 0, 0, 0, 1, probeNearField_};
            dispatch(cmd, p_.cubeDown, &f, sizeof(f), groups(f.dw, 8), groups(f.dh, 8));
            FrameGraph::computeBarrier(cmd);
        }
        // The capture is pre-exposed; the active probe and SH hold absolute nits so exposure can move freely.
        FilterPush sh{probeColor_.srvMip[3], sh_.index, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1.0f / exposure_};
        dispatch(cmd, p_.sh, &sh, sizeof(sh), 1, 1);
    });
    graph_->pass("probe.prefilter", PassNone, {{&probeColor_, Use::Sampled}, {&probe_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        for (uint32_t m = 0; m < kProbeMips; ++m) {
            FilterPush f{probeColor_.srv, probe_.uav[m], 0, 0, 0, 0, kProbeRes >> m, kProbeRes >> m, 0, 0, static_cast<float>(m) / (kProbeMips - 1), 1.0f / exposure_};
            dispatch(cmd, p_.prefilter, &f, sizeof(f), groups(f.dw, 8), groups(f.dh, 8));
        }
    });
    if (warm) --probeWarmup_;
}

void Renderer::passLightClusters() {
    graph_->pass("lights.cluster", PassBuffers | PassAsync, {}, [&](VkCommandBuffer cmd) {
        const uint32_t dst = clusters_.index;
        dispatch(cmd, p_.cluster, &dst, 4, groups(AE_CLUSTER_X, 4), groups(AE_CLUSTER_Y, 3), groups(AE_CLUSTER_Z, 4));
    });
}

void Renderer::passFog(const CVars& cv) {
    Image &cur = fogScatter_[frame_ & 1], &prev = fogScatter_[(frame_ + 1) & 1];
    const uint32_t x = fc_.fogX, y = fc_.fogY, z = fc_.fogZ;
    if (cv.fogEnable < 0.5f) {
        if (cur.use != Use::Sampled || fogIntegrated_.use != Use::Sampled)
            graph_->pass("fog.off", PassNone, {{&cur, Use::Sampled}, {&fogIntegrated_, Use::Sampled}}, [](VkCommandBuffer) {});
        return;
    }
    struct Push { uint32_t src, history, dst, pad; };
    graph_->pass("fog.inject", PassBuffers | PassAsync, {{&fogTemp_, Use::Storage}, {&shadow_, Use::Sampled}, {&spotShadow_, Use::Sampled}}, [&](VkCommandBuffer cmd) {
        Push p{0, 0, fogTemp_.uav[0], 0};
        dispatch(cmd, p_.fogInject, &p, sizeof(p), groups(x, 4), groups(y, 4), groups(z, 4));
    });
    graph_->pass("fog.temporal", PassAsync, {{&fogTemp_, Use::Sampled}, {&prev, Use::Sampled}, {&cur, Use::Storage}}, [&](VkCommandBuffer cmd) {
        Push p{fogTemp_.srv, prev.srv, cur.uav[0], 0};
        dispatch(cmd, p_.fogTemporal, &p, sizeof(p), groups(x, 4), groups(y, 4), groups(z, 4));
    });
    graph_->pass("fog.integrate", PassAsync, {{&cur, Use::Sampled}, {&fogIntegrated_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        Push p{cur.srv, 0, fogIntegrated_.uav[0], 0};
        dispatch(cmd, p_.fogIntegrate, &p, sizeof(p), groups(x, 8), groups(y, 8));
    });
}

void Renderer::passLighting(const CVars& cv) {
    const uint32_t hw = ao_[0].desc.width, hh = ao_[0].desc.height;
    struct AoPush { uint32_t depth, normal, src, dst, w, h; };
    if (cv.aoEnable > 0.5f) {
        graph_->pass("ao", PassAsync, {{&depth_, Use::Sampled}, {&gNormal_, Use::Sampled}, {&ao_[0], Use::Storage}, {&ao_[1], Use::Storage}}, [&](VkCommandBuffer cmd) {
            AoPush p{depth_.srv, gNormal_.srv, 0, ao_[0].uav[0], hw, hh};
            dispatch(cmd, p_.aoTrace, &p, sizeof(p), groups(hw, 8), groups(hh, 8));
            FrameGraph::computeBarrier(cmd);
            p.src = ao_[0].srvMip[0];
            p.dst = ao_[1].uav[0];
            dispatch(cmd, p_.aoBlur, &p, sizeof(p), groups(hw, 8), groups(hh, 8));
        });
    } else {
        // The bilateral upsample still needs half-resolution depth, so trace with a zero radius.
        graph_->pass("ao.depth_only", PassNone, {{&depth_, Use::Sampled}, {&gNormal_, Use::Sampled}, {&ao_[1], Use::Storage}}, [&](VkCommandBuffer cmd) {
            AoPush p{depth_.srv, gNormal_.srv, 0, ao_[1].uav[0], hw, hh};
            dispatch(cmd, p_.aoTrace, &p, sizeof(p), groups(hw, 8), groups(hh, 8));
        });
    }
    Image& previous = history_[(frame_ + 1) & 1];  // last frame's resolved image
    if (cv.ssrEnable > 0.5f) buildPyramid("hiz.near", near_, p_.nearInit, p_.nearDown);
    graph_->pass("ssr", PassNone, {{&depth_, Use::Sampled}, {&hiz_, Use::Sampled}, {&near_, Use::Sampled}, {&gNormal_, Use::Sampled}, {&gEmissive_, Use::Sampled}, {&gMotion_, Use::Sampled}, {&pyramid_, Use::Sampled}, {&previous, Use::Sampled}, {&fogIntegrated_, Use::Sampled}, {&ssr_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        struct { uint32_t depth, normal, motion, prevColor, prevFull, dst, w, h; float mips; uint32_t valid, nearest, farthest, nw, nh, nearMips, emissive; } p{
            depth_.srv, gNormal_.srv, gMotion_.srv, pyramid_.srv, previous.srv, ssr_.uav[0], hw, hh, kPyramidMips, historyValid_, near_.srv, hiz_.srv, near_.desc.width, near_.desc.height, near_.desc.mips, gEmissive_.srv};
        dispatch(cmd, p_.ssr, &p, sizeof(p), groups(hw, 8), groups(hh, 8));
    });
    graph_->pass("lighting", PassBuffers,
                 {{&gBase_, Use::Sampled}, {&gNormal_, Use::Sampled}, {&gMaterial_, Use::Sampled}, {&gEmissive_, Use::Sampled}, {&depth_, Use::Sampled}, {&ao_[1], Use::Sampled}, {&ssr_, Use::Sampled},
                  {&planar_, Use::Sampled}, {&probe_, Use::Sampled}, {&shadow_, Use::Sampled}, {&spotShadow_, Use::Sampled}, {&fogIntegrated_, Use::Sampled}, {&lit_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        const uint32_t p[8] = {gBase_.srv, gNormal_.srv, gMaterial_.srv, gEmissive_.srv, depth_.srv, ao_[1].srv, ssr_.srv, lit_.uav[0]};
        dispatch(cmd, p_.deferred, p, sizeof(p), groups(d_.renderW, 8), groups(d_.renderH, 8));
    });
}

void Renderer::passTransparent(const FrameInput& in, const CVars&) {
    if (in.debugView) return;
    graph_->pass("transparent", PassBuffers | PassGraphics,
                 {{&lit_, Use::Color}, {&gMotion_, Use::Color}, {&depth_, Use::Depth}, {&fogIntegrated_, Use::Sampled}, {&fogScatter_[frame_ & 1], Use::Sampled}, {&shadow_, Use::Sampled}}, [&](VkCommandBuffer cmd) {
        Attachment c{&lit_, VK_ATTACHMENT_LOAD_OP_LOAD, {}, 0, 0}, m{&gMotion_, VK_ATTACHMENT_LOAD_OP_LOAD, {}, 0, 0}, d{&depth_, VK_ATTACHMENT_LOAD_OP_LOAD, {}, 0, 0};
        // Holograms also write motion: they float metres in front of the wall TAA would otherwise track.
        beginRendering(cmd, {c, m}, &d, {d_.renderW, d_.renderH});
        drawBucket(cmd, AE_VIEW_MAIN_EARLY, 2, p_.holo, 0);
        if (views_[AE_VIEW_MAIN_LATE].active) drawBucket(cmd, AE_VIEW_MAIN_LATE, 2, p_.holo, 0);
        endRendering(cmd);
        FrameGraph::colorBarrier(cmd);
        beginRendering(cmd, {c}, &d, {d_.renderW, d_.renderH});
        struct { uint32_t kind, count; float groundZ, intensity; uint32_t emitters; } p{0, 0, in.groundZ, 1, pf_[dev_.frameSlot()].sparks.index};
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p_.particles);
        const float rain = saturate(in.weather.rainRate / 28.0f);
        if (rain > 0.01f) {
            p.kind = 0; p.count = static_cast<uint32_t>(3000 + 15000 * rain); p.intensity = 1.0f;
            dev_.push(cmd, &p, sizeof(p));
            vkCmdDraw(cmd, p.count * 6, 1, 0, 0);
            p.kind = 1; p.count = static_cast<uint32_t>(4000 * rain);
            dev_.push(cmd, &p, sizeof(p));
            vkCmdDraw(cmd, p.count * 6, 1, 0, 0);
        }
        if (!gathered_.sparks.empty()) {
            p.kind = 2; p.count = static_cast<uint32_t>(gathered_.sparks.size()) * 40; p.intensity = 90000.0f;
            dev_.push(cmd, &p, sizeof(p));
            vkCmdDraw(cmd, p.count * 6, 1, 0, 0);
        }
        endRendering(cmd);
    });
}

void Renderer::passPost(const FrameInput& in, const CVars& cv) {
    Image &hist = history_[frame_ & 1], &prev = history_[(frame_ + 1) & 1];
    const uint32_t ow = d_.outputW, oh = d_.outputH;
    graph_->pass("taa", PassNone, {{&lit_, Use::Sampled}, {&depth_, Use::Sampled}, {&gMotion_, Use::Sampled}, {&prev, Use::Sampled}, {&hist, Use::Storage}}, [&](VkCommandBuffer cmd) {
        struct { uint32_t color, depth, motion, history, dst, valid; float weight, gamma; uint32_t clamp, enabled; } p{
            lit_.srv, depth_.srv, gMotion_.srv, prev.srv, hist.uav[0], historyValid_, cv.taaHistory, cv.taaGamma, cv.taaClamp > 0.5f, cv.taaEnable > 0.5f && !in.debugView};
        dispatch(cmd, p_.taa, &p, sizeof(p), groups(ow, 8), groups(oh, 8));
    });
    graph_->pass("scene.pyramid", PassNone, {{&hist, Use::Sampled}, {&pyramid_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        for (uint32_t m = 0; m < kPyramidMips; ++m) {
            const VkExtent2D s = m ? pyramid_.extent(m - 1) : hist.extent(), t = pyramid_.extent(m);
            FilterPush f{m ? pyramid_.srvMip[m - 1] : hist.srv, pyramid_.uav[m], 0, m == 0 ? 1u : 0u, s.width, s.height, t.width, t.height, 1.0f / static_cast<float>(s.width), 1.0f / static_cast<float>(s.height), 0, 1};
            dispatch(cmd, p_.colorDown, &f, sizeof(f), groups(t.width, 8), groups(t.height, 8));
            FrameGraph::computeBarrier(cmd);
        }
    });
    graph_->pass("exposure", PassBuffers, {{&pyramid_, Use::Sampled}}, [&](VkCommandBuffer cmd) {
        const VkExtent2D s = pyramid_.extent(1);
        struct { uint32_t src, histogram, state, pad, w, h; float lo, hi, bias, manual; uint32_t autoOn, reset; } p{
            pyramid_.srv, histogram_.index, exposureState_.index, 0, s.width, s.height, cv.exposureMinEV, cv.exposureMaxEV, cv.exposureBias, cv.exposureEV, cv.exposureAuto > 0.5f, frame_ < 2 || in.cameraCut};
        dispatch(cmd, p_.histogram, &p, sizeof(p), groups(s.width, 8), groups(s.height, 8));
        FrameGraph::computeBarrier(cmd);
        dispatch(cmd, p_.adapt, &p, sizeof(p), 1, 1);
    });
    const float level = std::exp2(cv.hudNits);
    graph_->pass("hud", PassNone, {{&hist, Use::Sampled}, {&hud_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        struct { uint32_t src, dst; float exposure, level, speed, grip, heat, heading; uint32_t enabled; float shake; } p{
            hist.srv, hud_.uav[0], 1, level, in.speedKmh, in.grip, in.heat, std::atan2(in.forward.x, in.forward.y), cv.hudEnable > 0.5f && !in.debugView, 0};
        dispatch(cmd, p_.hud, &p, sizeof(p), groups(ow, 8), groups(oh, 8));
    });

    struct BloomPush { uint32_t src, dst, wide, flags, w, h; float tx, ty, exposure, threshold, knee, scatter, chromatic; Vec3 tint; };
    const uint32_t mips = std::clamp(static_cast<uint32_t>(cv.bloomMips), 2u, bloomDown_.desc.mips);
    const uint32_t karis = cv.bloomKaris > 0.5f ? 2u : 0u;
    const float threshold = std::exp2(cv.bloomThresholdEV);
    graph_->pass("bloom.down", PassAsync, {{&hud_, Use::Sampled}, {&bloomDown_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        for (uint32_t m = 0; m < mips; ++m) {
            const VkExtent2D s = m ? bloomDown_.extent(m - 1) : hud_.extent(), t = bloomDown_.extent(m);
            BloomPush p{m ? bloomDown_.srvMip[m - 1] : hud_.srv, bloomDown_.uav[m], 0, (m ? 0u : 1u) | karis, t.width, t.height, 1.0f / static_cast<float>(s.width), 1.0f / static_cast<float>(s.height), 1, threshold, cv.bloomKnee, 0, 0, {1, 1, 1}};
            dispatch(cmd, p_.bloomDown, &p, sizeof(p), groups(t.width, 8), groups(t.height, 8));
            FrameGraph::computeBarrier(cmd);
        }
    });
    graph_->pass("bloom.up", PassAsync, {{&bloomDown_, Use::Storage}, {&bloomUp_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        for (uint32_t m = mips - 1; m-- > 0;) {
            const bool top = m == mips - 2;
            const VkExtent2D s = bloomDown_.extent(m + 1), t = bloomDown_.extent(m);
            // Only the last two steps disperse, by a fixed distance on screen; more steps would smear the colours apart.
            BloomPush p{top ? bloomDown_.srvMip[m + 1] : bloomUp_.srvMip[m + 1], bloomUp_.uav[m], bloomDown_.srvMip[m], 0, t.width, t.height, 1.0f / static_cast<float>(s.width), 1.0f / static_cast<float>(s.height), 1, 0, 0, cv.bloomScatter, m <= 1 ? cv.bloomChromatic : 0.0f, {1, 1, 1}};
            dispatch(cmd, p_.bloomUp, &p, sizeof(p), groups(t.width, 8), groups(t.height, 8));
            FrameGraph::computeBarrier(cmd);
        }
    });
    const uint32_t sn = std::clamp(static_cast<uint32_t>(cv.streakMips), 2u, 8u);
    std::vector<ImgUse> su{{&hud_, Use::Sampled}};
    for (uint32_t i = 0; i < sn; ++i) { su.push_back({&streakDown_[i], Use::Storage}); su.push_back({&streakUp_[i], Use::Storage}); }
    graph_->pass("bloom.streak", PassAsync, su, [&](VkCommandBuffer cmd) {
        const float st = std::exp2(cv.streakThresholdEV);
        for (uint32_t i = 0; i < sn; ++i) {
            const VkExtent2D s = i ? streakDown_[i - 1].extent() : hud_.extent(), t = streakDown_[i].extent();
            BloomPush p{i ? streakDown_[i - 1].srvMip[0] : hud_.srv, streakDown_[i].uav[0], 0, (i ? 0u : 1u) | karis, t.width, t.height, 1.0f / static_cast<float>(s.width), 1.0f / static_cast<float>(s.height), 1, st, cv.bloomKnee, 0, 0, {1, 1, 1}};
            dispatch(cmd, p_.streakDown, &p, sizeof(p), groups(t.width, 8), groups(t.height, 8));
            FrameGraph::computeBarrier(cmd);
        }
        for (uint32_t i = sn - 1; i-- > 0;) {
            const VkExtent2D s = streakDown_[i + 1].extent(), t = streakDown_[i].extent();
            // Slightly blue tail, as uncoated cylindrical glass gives.
            BloomPush p{i == sn - 2 ? streakDown_[i + 1].srvMip[0] : streakUp_[i + 1].srvMip[0], streakUp_[i].uav[0], streakDown_[i].srvMip[0], 0, t.width, t.height, 1.0f / static_cast<float>(s.width), 1.0f / static_cast<float>(s.height), 1, 0, 0, 0.72f, 0, {0.955f, 0.985f, 1.03f}};
            dispatch(cmd, p_.streakUp, &p, sizeof(p), groups(t.width, 8), groups(t.height, 8));
            FrameGraph::computeBarrier(cmd);
        }
    });
    graph_->pass("tonemap", PassNone, {{&hud_, Use::Sampled}, {&bloomUp_, Use::Sampled}, {&streakUp_[0], Use::Sampled}, {&ldr_, Use::Storage}}, [&](VkCommandBuffer cmd) {
        const bool b = cv.bloomEnable > 0.5f;
        struct { uint32_t src, bloom, streak, dst; float exposure, bi, si; uint32_t hdr; float white, peak; uint32_t dither; float vignette; uint32_t raw; } p{
            hud_.srv, bloomUp_.srv, streakUp_[0].srv, ldr_.uav[0], 1, b ? cv.bloomIntensity : 0, b ? cv.streakIntensity : 0, d_.hdr10, cv.hdrPaperWhite, cv.hdrPeak, cv.outputDither > 0.5f, 0.22f, in.debugView != 0};
        dispatch(cmd, p_.tonemap, &p, sizeof(p), groups(ow, 8), groups(oh, 8));
    });
}

// --- Frame -------------------------------------------------------------------------------------------

void Renderer::render(VkCommandBuffer cmd, const FrameInput& in, const CVars& cv) {
    PerFrame& f = pf_[dev_.frameSlot()];
    // Results of the frame that last used this slot. Two frames of latency, no stall.
    if (f.pending) {
        std::memcpy(stats_.view, f.statsReadback.mapped, sizeof(stats_.view));
        stats_.activeViews = f.activeViews;
        stats_.planes = f.planes_;
        stats_.lights = f.lightCount;
        stats_.lightCandidates = f.candidates;
        stats_.spotShadows = f.spots;
        stats_.batches = f.batches;
        stats_.instances = f.instances;
        const float* e = f.exposureReadback.as<float>();
        prevExposure_ = exposure_;
        ev100_ = e[0];
        exposure_ = e[1];
        stats_.ev100 = e[0];
        stats_.exposure = e[1];
    } else prevExposure_ = exposure_;
    // A cut restarts every sequence, not just the histories: what follows it is then reproducible no matter
    // what was on screen before, which the regression suite and the shot recorder rely on.
    if (in.cameraCut) { historyValid_ = false; sequence_ = 0; planarSelector_.reset(); }

    for (ViewSetup& v : views_) v.active = false;
    scene_->update(in.camera, in.time, in.dt, in.realDt < 0 ? in.dt : in.realDt, in.objects, in.instantFade);
    setupMainViews(in, cv);
    if (frame_ == 0 || in.cameraCut) { prevViewProjAbs_ = viewProj_; prevCamera_ = in.camera; prevTime_ = in.time; }

    GatherInput gi;
    gi.camera = in.camera;
    gi.forward = in.forward;
    extractFrustum(viewProj_, gi.frustum);
    gi.time = in.time;
    gi.dynamics = &in.lights;
    gatherLights(*scene_, gi, cv, gathered_);
    setupShadows(in, cv);
    setupPlanes(in, cv);
    setupProbe(in, cv);

    std::vector<CullViewDesc> cullViews;
    std::vector<uint32_t> early;
    f.activeViews = 0;
    for (uint32_t v = 0; v < AE_VIEW_COUNT; ++v) {
        if (!views_[v].active) continue;
        f.activeViews |= 1u << v;
        if (v == AE_VIEW_MAIN_LATE) continue;
        CullViewDesc c;
        c.view = v;
        c.staticOnly = (views_[v].c.flags & AE_VF_STATIC_ONLY) != 0;
        std::copy(std::begin(views_[v].frustum), std::end(views_[v].frustum), c.frustum);
        c.eye = views_[v].eye;
        c.maxDistance = views_[v].maxDistance;
        cullViews.push_back(c);
        early.push_back(v);
    }
    scene_->buildBatches(cullViews, batches_);
    writeFrameConstants(in, cv);

    graph_->begin(cmd);
    graph_->pass("upload", in.cameraCut ? PassBuffers : PassNone, {}, [&](VkCommandBuffer c) {
        scene_->recordUploads(c);
        if (in.cameraCut) vkCmdFillBuffer(c, sh_.handle, 0, VK_WHOLE_SIZE, 0);  // no bounce light from the previous location
    });
    cull("cull.early", early, false);
    const bool pre = cv.instDepthPrepass > 0.5f, two = views_[AE_VIEW_MAIN_LATE].active;
    if (pre) {
        rasterMain("prepass.early", AE_VIEW_MAIN_EARLY, true, true, false, false);
        buildHiz("hiz.early");
        if (two) {
            cull("cull.late", {AE_VIEW_MAIN_LATE}, true);
            rasterMain("prepass.late", AE_VIEW_MAIN_LATE, false, true, false, false);
            buildHiz("hiz.final");
        }
        rasterMain("gbuffer", AE_VIEW_MAIN_EARLY, true, false, true, true);
    } else {
        rasterMain("gbuffer", AE_VIEW_MAIN_EARLY, true, false, true, false);
        buildHiz("hiz.early");
        if (two) {
            cull("cull.late", {AE_VIEW_MAIN_LATE}, true);
            rasterMain("gbuffer.late", AE_VIEW_MAIN_LATE, false, false, true, false);
            buildHiz("hiz.final");
        }
    }
    passShadows();
    passPlanar(cv);
    passProbe();
    passLightClusters();
    passFog(cv);
    passLighting(cv);
    passTransparent(in, cv);
    passPost(in, cv);
    graph_->pass("readback", PassBuffers, {}, [&](VkCommandBuffer c) {
        std::vector<VkBufferCopy> r;
        for (uint32_t v = 0; v < AE_VIEW_COUNT; ++v) r.push_back({v * AE_CTR_STRIDE + AE_CTR_STATS, v * sizeof(GpuCullStats), sizeof(GpuCullStats)});
        vkCmdCopyBuffer(c, counters_.handle, f.statsReadback.handle, static_cast<uint32_t>(r.size()), r.data());
        VkBufferCopy e{0, 0, 16};
        vkCmdCopyBuffer(c, exposureState_.handle, f.exposureReadback.handle, 1, &e);
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        mb.dstAccessMask = VK_ACCESS_2_HOST_READ_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(c, &di);
    });
    f.pending = true;
    f.planes_ = planeGroups_;
    f.lightCount = static_cast<uint32_t>(gathered_.lights.size());
    f.candidates = gathered_.candidates;
    f.spots = static_cast<uint32_t>(gathered_.shadows.size());
    f.batches = scene_->batchCount();
    f.instances = scene_->residentInstances();

    prevViewProjAbs_ = viewProj_;
    prevCamera_ = in.camera;
    prevTime_ = in.time;
    historyValid_ = true;
    ++frame_;
    ++sequence_;
}

std::vector<uint8_t> Renderer::readLdr() {
    const size_t bytes = static_cast<size_t>(d_.outputW) * d_.outputH * 4;
    dev_.waitIdle();
    Buffer b = dev_.createBuffer("readback", bytes, true);
    dev_.immediate([&](VkCommandBuffer cmd) {
        graph_->transition(cmd, ldr_, Use::CopySrc);
        VkBufferImageCopy c{};
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        c.imageExtent = {d_.outputW, d_.outputH, 1};
        vkCmdCopyImageToBuffer(cmd, ldr_.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.handle, 1, &c);
    });
    std::vector<uint8_t> out(bytes);
    std::memcpy(out.data(), b.mapped, bytes);
    dev_.destroy(b);
    return out;
}

std::vector<float> Renderer::readFloat(Image& img, uint32_t mip, uint32_t layer) {
    const VkExtent2D e = img.extent(mip);
    const size_t n = static_cast<size_t>(e.width) * e.height, bpp = bytesPerPixel(img.desc.format);
    dev_.waitIdle();
    Buffer b = dev_.createBuffer("readback", n * bpp, true);
    dev_.immediate([&](VkCommandBuffer cmd) {
        const Use before = img.use;
        graph_->transition(cmd, img, Use::CopySrc);
        VkBufferImageCopy c{};
        c.imageSubresource = {static_cast<VkImageAspectFlags>(img.desc.depthTarget ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT), mip, layer, 1};
        c.imageExtent = {e.width, e.height, 1};
        if (img.desc.depth > 1) { c.imageSubresource.baseArrayLayer = 0; c.imageOffset.z = static_cast<int32_t>(layer); }  // volumes: `layer` is the slice
        vkCmdCopyImageToBuffer(cmd, img.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.handle, 1, &c);
        graph_->transition(cmd, img, before);
    });
    std::vector<float> out;
    const uint8_t* p = static_cast<const uint8_t*>(b.mapped);
    if (img.desc.format == kLit) {
        out.resize(n * 4);
        for (size_t i = 0; i < n * 4; ++i) { uint16_t h; std::memcpy(&h, p + i * 2, 2); out[i] = halfToFloat(h); }
    } else if (img.desc.format == VK_FORMAT_R16G16_SFLOAT) {
        out.resize(n * 2);
        for (size_t i = 0; i < n * 2; ++i) { uint16_t h; std::memcpy(&h, p + i * 2, 2); out[i] = halfToFloat(h); }
    } else if (img.desc.format == VK_FORMAT_D32_SFLOAT || img.desc.format == VK_FORMAT_R32_SFLOAT) {
        out.resize(n);
        std::memcpy(out.data(), p, n * 4);
    } else if (img.desc.format == kR11) {
        out.resize(n * 3);
        for (size_t i = 0; i < n; ++i) {
            uint32_t v;
            std::memcpy(&v, p + i * 4, 4);
            auto f = [](uint32_t bits, uint32_t mant) { return std::ldexp(static_cast<float>(bits & ((1u << mant) - 1)) / static_cast<float>(1u << mant) + ((bits >> mant) ? 1.0f : 0.0f), static_cast<int>(std::max(bits >> mant, 1u)) - 15); };
            out[i * 3] = f(v & 0x7ff, 6);
            out[i * 3 + 1] = f((v >> 11) & 0x7ff, 6);
            out[i * 3 + 2] = f(v >> 22, 5);
        }
    } else if (img.desc.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32) {
        out.resize(n * 4);
        for (size_t i = 0; i < n; ++i) {
            uint32_t v;
            std::memcpy(&v, p + i * 4, 4);
            for (uint32_t k = 0; k < 3; ++k) out[i * 4 + k] = static_cast<float>((v >> (10 * k)) & 1023) / 1023.0f;
            out[i * 4 + 3] = static_cast<float>(v >> 30) / 3.0f;
        }
    } else if (bpp == 4) {
        out.resize(n * 4);
        for (size_t i = 0; i < n * 4; ++i) out[i] = static_cast<float>(p[i]) / 255.0f;
    }
    dev_.destroy(b);
    return out;
}

}  // namespace aether
