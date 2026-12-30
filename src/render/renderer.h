// The frame. Owns every GPU resource and records the passes in the order documented in docs/01.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "core/cvars.h"
#include "render/gpu_scene.h"
#include "render/lights.h"
#include "render/materials.h"
#include "render/planar_select.h"
#include "rhi/device.h"
#include "rhi/frame_graph.h"
#include "sim/weather.h"

namespace aether {

struct FrameInput {
    DVec3 camera;
    Vec3 forward{0, 1, 0};
    float fovY = 1.0f;              // radians
    double time = 0;
    float dt = 1.0f / 60.0f;        // world time since the last frame, 0 while paused
    float realDt = -1;              // wall-clock time, for eye adaptation and streaming fades; negative = dt
    bool cameraCut = false;         // drops every temporal history
    WeatherOutput weather;
    float heat = 0;                 // 0..5.99
    float speedKmh = 0;
    float grip = 1;
    float groundZ = 0;              // plane for rain splashes
    Vec3 sunDir{0.22f, 0.34f, 0.92f};
    float sunLux = 140;             // inside an orbital searchlight disc
    bool trackPlayer = false;       // one disc follows the camera
    std::vector<DynamicObject> objects;
    std::vector<DynamicLight> lights;
    uint32_t debugView = 0;
    bool instantFade = false;       // cells already resident appear at once: loading screens, respawns
};

struct FrameStats {
    gpu::GpuCullStats view[AE_VIEW_COUNT]{};
    uint32_t activeViews = 0;       // bit per view
    uint32_t lights = 0, lightCandidates = 0, spotShadows = 0, batches = 0, instances = 0;
    std::vector<PlaneGroup> planes;
    float ev100 = 0, exposure = 0;
};

class Renderer {
public:
    struct Desc {
        uint32_t renderW = 1280, renderH = 720, outputW = 1280, outputH = 720;
        uint32_t textureSize = 512;
        uint32_t instanceCapacity = 1u << 18, maxCells = 8192;
        bool hdr10 = false;
        bool allowGovernor = true;  // off for software devices, whose timings mean nothing
    };
    Renderer(rhi::Device& dev, const Desc& d, const CVars& cv);
    ~Renderer();
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;

    GpuScene& scene() { return *scene_; }
    void render(VkCommandBuffer cmd, const FrameInput& in, const CVars& cv);

    rhi::Image& output() { return ldr_; }
    rhi::Image& hdr() { return hud_; }              // resolved scene radiance after the HUD, pre-exposed
    rhi::FrameGraph& graph() { return *graph_; }
    const FrameStats& stats() const { return stats_; }  // two frames old
    const Desc& desc() const { return d_; }
    const MaterialTable& materials() const { return materials_; }
    std::vector<const rhi::Image*> images() const;
    rhi::Image* image(const std::string& name);     // by debug name, null if unknown
    uint32_t totalTriangles() const { return meshTriangles_; }

    // Blocking copies for screenshots and tests. Row-major, tightly packed.
    std::vector<uint8_t> readLdr();
    std::vector<float> readFloat(rhi::Image& img, uint32_t mip = 0, uint32_t layer = 0);

private:
    struct ViewSetup {
        bool active = false;
        Mat4 viewProj;
        Vec4 frustum[6];
        Vec3 eye;
        gpu::ViewConstants c{};
        float maxDistance = 1e9f;
    };
    void createImages();
    void createPipelines();
    void createGeometry();
    void setupMainViews(const FrameInput& in, const CVars& cv);
    void setupShadows(const FrameInput& in, const CVars& cv);
    void setupPlanes(const FrameInput& in, const CVars& cv);
    void setupProbe(const FrameInput& in, const CVars& cv);
    void fillView(uint32_t v, const Mat4& vp, Vec3 eye, float lodFactor, float minPixels, float maxDistance, float lodBias, float fadeBand, uint32_t flags, uint32_t categories);
    void writeFrameConstants(const FrameInput& in, const CVars& cv);
    void dispatch(VkCommandBuffer cmd, VkPipeline p, const void* push, uint32_t size, uint32_t x, uint32_t y, uint32_t z = 1);
    void cull(const char* name, const std::vector<uint32_t>& views, bool late);
    void drawBucket(VkCommandBuffer cmd, uint32_t view, uint32_t group, VkPipeline pipe, uint32_t flags);
    void buildHiz(const char* name) { buildPyramid(name, hiz_, p_.hizInit, p_.hizDown); }
    void buildPyramid(const char* name, rhi::Image& dst, VkPipeline init, VkPipeline down);
    void rasterMain(const char* name, uint32_t view, bool clear, bool prepass, bool gbuffer, bool prepassed);
    void passShadows();
    void passPlanar(const CVars& cv);
    void passProbe();
    void passLightClusters();
    void passFog(const CVars& cv);
    void passLighting(const CVars& cv);
    void passTransparent(const FrameInput& in, const CVars& cv);
    void passPost(const FrameInput& in, const CVars& cv);

    rhi::Device& dev_;
    Desc d_;
    MaterialTable materials_;
    std::unique_ptr<GpuScene> scene_;
    std::unique_ptr<rhi::FrameGraph> graph_;
    PlanarSelector planarSelector_;
    PlanarGovernor governor_;

    // Geometry and tables
    rhi::Buffer vertices_, indices_, archetypes_, meshLods_, materialBuf_;
    uint32_t meshTriangles_ = 0;
    // Per-frame, host visible
    struct PerFrame {
        rhi::Buffer views, lights, lite, planes, fogVolumes, sparks, statsReadback, exposureReadback;
        uint32_t activeViews = 0;
        std::vector<PlaneGroup> planes_;
        uint32_t lightCount = 0, candidates = 0, spots = 0, batches = 0, instances = 0;
        bool pending = false;
    } pf_[rhi::kFramesInFlight];
    // GPU only
    rhi::Buffer counters_, candidates_, visible_, args_, drawCounts_, occluded_, clusters_, sh_, histogram_, exposureState_;

    rhi::Image gBase_, gNormal_, gMaterial_, gEmissive_, gMotion_, depth_, hiz_, near_, shadow_, spotShadow_;
    rhi::Image planar_, planarDepth_, probeColor_, probeDepth_, probe_, fogScatter_[2], fogTemp_, fogIntegrated_;
    rhi::Image ao_[2], ssr_, lit_, history_[2], pyramid_, hud_, bloomDown_, bloomUp_, streakDown_[8], streakUp_[8], ldr_;
    rhi::Image noise_, matAlbedo_, matNormal_;

    struct Pipelines {
        VkPipeline cull, prefix, compact, hizInit, hizDown, nearInit, nearDown;
        VkPipeline depthSolid, depthFade, gbufSolidEq, gbufFadeEq, gbufSolid, gbufFade;
        VkPipeline shadowSolid, shadowFade, planarSolid, planarFade, planarHolo, planarSky, probeSolid, probeFade, probeHolo, probeSky;
        VkPipeline holo, particles;
        VkPipeline cluster, aoTrace, aoBlur, ssr, deferred, fogInject, fogTemporal, fogIntegrate;
        VkPipeline planarDown, colorDown, cubeDown, prefilter, sh, taa, histogram, adapt;
        VkPipeline bloomDown, bloomUp, streakDown, streakUp, hud, tonemap;
    } p_{};
    std::vector<VkPipeline> ownedPipelines_;

    // Frame state
    ViewSetup views_[AE_VIEW_COUNT];
    BatchRange batches_[AE_VIEW_COUNT];
    GatheredLights gathered_;
    std::vector<PlaneGroup> planeGroups_;
    gpu::GpuPlane gpuPlanes_[AE_MAX_PLANES]{};
    uint32_t planeCount_ = 0;
    struct PlanarPass { VkRect2D scissor; VkExtent2D used; } planarPass_[2]{};
    Mat4 view_, proj_, viewProj_, viewProjJit_, prevViewProjAbs_;   // prevViewProjAbs_: previous camera-relative
    DVec3 prevCamera_;
    Vec2 jitter_, tanHalf_;
    double prevTime_ = 0;
    float exposure_ = 0, prevExposure_ = 0, ev100_ = 0;
    uint64_t frame_ = 0;      // frames submitted: picks ping-pong targets
    uint32_t sequence_ = 0;   // frames since the last cut: drives jitter and noise
    bool historyValid_ = false;
    gpu::FrameConstants fc_{};
    Mat4 cascadeVP_[AE_CASCADES];
    float cascadeSplit_[4]{}, cascadeTexel_[4]{};
    // Probe capture runs one face per frame around a fixed point, then replaces the active probe.
    DVec3 probeCaptureAt_, probeActiveAt_;
    Vec3 probeCaptureHalf_{200, 200, 200}, probeActiveHalf_{200, 200, 200};
    int probeFace_ = 0;
    int probeWarmup_ = 2;      // full captures before the first real frame (direct light, then one bounce)
    float probeNearField_ = 0;
    uint32_t probeFaces_ = 0;  // faces rendered this frame
    FrameStats stats_;
};

}  // namespace aether
