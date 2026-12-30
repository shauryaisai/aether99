// aether_viewer: the vertical slice in a window. Scripted shots on the number keys, a free camera that streams the
// city as it flies, live weather and heat, destructible cover, and switches for every major pass.
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>

#include "app/director.h"
#include "app/png.h"
#include "world/damage.h"

using namespace aether;

namespace {

constexpr const char* kHelp =
    "1..7      scripted shots              F         free camera from here\n"
    "WASD Q E  move, down, up              Shift     ten times faster\n"
    "right mouse button  look around       left mouse button  shoot (damages barriers and kiosks)\n"
    "N         next weather                C         commit a crime (raises heat)\n"
    "L         headlights                  Space     freeze time\n"
    "F1        next debug view             F2        print pass timings\n"
    "F5        reload the config file      F12       write aether_NNN.png\n"
    "P planar  R screen-space reflections  B bloom  V fog  T TAA  O occlusion culling  H HUD\n";

struct Args {
    std::string shot = "boulevard", tier = "high", config, adapter, shaders;
    int w = 1600, h = 900, frames = 0;
    float scale = 1.0f;
    bool validation = false, vsync = true, hdr10 = false, freeCamera = false;
    std::vector<std::pair<std::string, float>> set;
};

[[noreturn]] void usage(int code) {
    std::printf("aether_viewer [--shot NAME] [--size WxH] [--scale S] [--tier NAME] [--config FILE] [--set CVAR=VALUE]\n"
                "              [--no-vsync] [--hdr10] [--free] [--adapter TEXT] [--validation] [--shaders DIR] [--frames N]\n\n%s", kHelp);
    std::exit(code);
}

Args parse(int argc, char** argv) {
    Args a;
    auto next = [&](int& i) -> std::string {
        if (i + 1 >= argc) usage(2);
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--shot") a.shot = next(i);
        else if (k == "--size") { if (std::sscanf(next(i).c_str(), "%dx%d", &a.w, &a.h) != 2 || a.w < 64 || a.h < 64) usage(2); }
        else if (k == "--scale") a.scale = std::clamp(std::strtof(next(i).c_str(), nullptr), 0.25f, 1.0f);
        else if (k == "--tier") a.tier = next(i);
        else if (k == "--config") a.config = next(i);
        else if (k == "--set") {
            const std::string v = next(i);
            const size_t eq = v.find('=');
            if (eq == std::string::npos) usage(2);
            a.set.emplace_back(v.substr(0, eq), std::strtof(v.c_str() + eq + 1, nullptr));
        } else if (k == "--no-vsync") a.vsync = false;
        else if (k == "--hdr10") a.hdr10 = true;
        else if (k == "--free") a.freeCamera = true;
        else if (k == "--adapter") a.adapter = next(i);
        else if (k == "--shaders") a.shaders = next(i);
        else if (k == "--validation") a.validation = true;
        else if (k == "--frames") a.frames = std::atoi(next(i).c_str());
        else usage(k == "--help" || k == "-h" ? 0 : 2);
    }
    return a;
}

bool loadConfig(const Args& a, CVars& cv) {
    std::string ini;
    std::vector<std::string> errors;
    if (!loadTextFile(a.config, ini)) { std::fprintf(stderr, "cannot read %s\n", a.config.c_str()); return false; }
    CVars fresh;
    if (!applyIniSection(fresh, ini, "tier." + a.tier, errors)) {
        for (const std::string& e : errors) std::fprintf(stderr, "config: %s\n", e.c_str());
        return false;
    }
    for (const auto& [k, v] : a.set)
        if (!setCVar(fresh, k, v)) { std::fprintf(stderr, "unknown cvar %s\n", k.c_str()); return false; }
    cv = fresh;
    return true;
}

// --- Presentation ------------------------------------------------------------------------------------

class Swapchain {
public:
    Swapchain(rhi::Device& dev, bool vsync, bool hdr) : dev_(dev), vsync_(vsync), hdr_(hdr) {
        for (VkSemaphore& s : acquired_) s = semaphore();
    }
    ~Swapchain() {
        destroy();
        for (VkSemaphore s : acquired_) vkDestroySemaphore(dev_.handle(), s, nullptr);
    }
    Swapchain(const Swapchain&) = delete;
    Swapchain& operator=(const Swapchain&) = delete;

    VkExtent2D extent() const { return extent_; }
    bool hdr10() const { return format_.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT; }

    // False while the window has no area (minimised).
    bool create(uint32_t w, uint32_t h) {
        destroy();
        VkSurfaceCapabilitiesKHR caps{};
        rhi::vkCheck(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(dev_.physical(), dev_.surface(), &caps), "surface capabilities");
        if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT)) rhi::fatal("the surface cannot be a copy target");
        extent_ = caps.currentExtent.width != ~0u ? caps.currentExtent
                                                  : VkExtent2D{std::clamp(w, caps.minImageExtent.width, caps.maxImageExtent.width), std::clamp(h, caps.minImageExtent.height, caps.maxImageExtent.height)};
        if (!extent_.width || !extent_.height) return false;
        chooseFormat();

        uint32_t n = 0;
        vkGetPhysicalDeviceSurfacePresentModesKHR(dev_.physical(), dev_.surface(), &n, nullptr);
        std::vector<VkPresentModeKHR> modes(n);
        vkGetPhysicalDeviceSurfacePresentModesKHR(dev_.physical(), dev_.surface(), &n, modes.data());
        VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;  // the only mode every driver has
        if (!vsync_)
            for (VkPresentModeKHR m : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR})
                if (std::find(modes.begin(), modes.end(), m) != modes.end()) mode = m;

        VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        ci.surface = dev_.surface();
        ci.minImageCount = std::max(3u, caps.minImageCount);
        if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
        ci.imageFormat = format_.format;
        ci.imageColorSpace = format_.colorSpace;
        ci.imageExtent = extent_;
        ci.imageArrayLayers = 1;
        ci.imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        ci.preTransform = caps.currentTransform;
        ci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
        ci.presentMode = mode;
        ci.clipped = VK_TRUE;
        rhi::vkCheck(vkCreateSwapchainKHR(dev_.handle(), &ci, nullptr, &chain_), "vkCreateSwapchainKHR");
        vkGetSwapchainImagesKHR(dev_.handle(), chain_, &n, nullptr);
        images_.resize(n);
        vkGetSwapchainImagesKHR(dev_.handle(), chain_, &n, images_.data());
        for (uint32_t i = 0; i < n; ++i) rendered_.push_back(semaphore());  // one per image: it is free once the image is back
        return true;
    }

    // Copies `src` to the next image and submits the frame. False when the swapchain no longer fits the window.
    bool present(VkCommandBuffer cmd, rhi::FrameGraph& graph, rhi::Image& src) {
        const VkSemaphore ready = acquired_[dev_.frameSlot()];
        uint32_t i = 0;
        const VkResult got = vkAcquireNextImageKHR(dev_.handle(), chain_, UINT64_MAX, ready, VK_NULL_HANDLE, &i);
        if (got == VK_ERROR_OUT_OF_DATE_KHR) { dev_.endFrame(); return false; }
        if (got != VK_SUBOPTIMAL_KHR) rhi::vkCheck(got, "vkAcquireNextImageKHR");

        graph.transition(cmd, src, rhi::Use::CopySrc);
        barrier(cmd, images_[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_2_TRANSFER_WRITE_BIT);
        VkImageBlit2 r{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
        r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.srcOffsets[1] = {static_cast<int32_t>(src.desc.width), static_cast<int32_t>(src.desc.height), 1};
        r.dstOffsets[1] = {static_cast<int32_t>(extent_.width), static_cast<int32_t>(extent_.height), 1};
        VkBlitImageInfo2 b{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
        b.srcImage = src.handle;
        b.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b.dstImage = images_[i];
        b.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.regionCount = 1;
        b.pRegions = &r;
        b.filter = VK_FILTER_NEAREST;  // sizes match; the blit only swaps channel order where the surface wants BGRA
        vkCmdBlitImage2(cmd, &b);
        barrier(cmd, images_[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_2_TRANSFER_WRITE_BIT, 0);
        dev_.endFrame(ready, rendered_[i]);

        VkPresentInfoKHR p{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        p.waitSemaphoreCount = 1;
        p.pWaitSemaphores = &rendered_[i];
        p.swapchainCount = 1;
        p.pSwapchains = &chain_;
        p.pImageIndices = &i;
        const VkResult shown = vkQueuePresentKHR(dev_.queue(), &p);
        if (shown == VK_ERROR_OUT_OF_DATE_KHR || shown == VK_SUBOPTIMAL_KHR || got == VK_SUBOPTIMAL_KHR) return false;
        rhi::vkCheck(shown, "vkQueuePresentKHR");
        return true;
    }

private:
    VkSemaphore semaphore() const {
        const VkSemaphoreCreateInfo ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore s = VK_NULL_HANDLE;
        rhi::vkCheck(vkCreateSemaphore(dev_.handle(), &ci, nullptr, &s), "vkCreateSemaphore");
        return s;
    }
    void destroy() {
        dev_.waitIdle();
        vkQueueWaitIdle(dev_.queue());
        for (VkSemaphore s : rendered_) vkDestroySemaphore(dev_.handle(), s, nullptr);
        rendered_.clear();
        if (chain_) vkDestroySwapchainKHR(dev_.handle(), chain_, nullptr);
        chain_ = VK_NULL_HANDLE;
    }
    // The tone mapper writes encoded values, so the surface has to be UNORM: an sRGB one would encode them twice.
    void chooseFormat() {
        uint32_t n = 0;
        vkGetPhysicalDeviceSurfaceFormatsKHR(dev_.physical(), dev_.surface(), &n, nullptr);
        std::vector<VkSurfaceFormatKHR> f(n);
        vkGetPhysicalDeviceSurfaceFormatsKHR(dev_.physical(), dev_.surface(), &n, f.data());
        for (const VkSurfaceFormatKHR& x : f)
            if (hdr_ && x.colorSpace == VK_COLOR_SPACE_HDR10_ST2084_EXT && (x.format == VK_FORMAT_A2B10G10R10_UNORM_PACK32 || x.format == VK_FORMAT_A2R10G10B10_UNORM_PACK32)) { format_ = x; return; }
        for (const VkSurfaceFormatKHR& x : f)
            if (x.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR && (x.format == VK_FORMAT_R8G8B8A8_UNORM || x.format == VK_FORMAT_B8G8R8A8_UNORM)) { format_ = x; return; }
        rhi::fatal("the surface offers no 8-bit UNORM format");
    }
    static void barrier(VkCommandBuffer cmd, VkImage img, VkImageLayout from, VkImageLayout to, VkAccessFlags2 src, VkAccessFlags2 dst) {
        VkImageMemoryBarrier2 m{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        m.srcStageMask = m.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        m.srcAccessMask = src;
        m.dstAccessMask = dst;
        m.oldLayout = from;
        m.newLayout = to;
        m.srcQueueFamilyIndex = m.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        m.image = img;
        m.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        d.imageMemoryBarrierCount = 1;
        d.pImageMemoryBarriers = &m;
        vkCmdPipelineBarrier2(cmd, &d);
    }

    rhi::Device& dev_;
    bool vsync_, hdr_;
    VkSurfaceFormatKHR format_{};
    VkExtent2D extent_{};
    VkSwapchainKHR chain_ = VK_NULL_HANDLE;
    std::vector<VkImage> images_;
    std::vector<VkSemaphore> rendered_;
    VkSemaphore acquired_[rhi::kFramesInFlight]{};
};

// --- Game state ---------------------------------------------------------------------------------------

struct Game {
    const ShotInfo* shot = nullptr;
    bool freeCamera = false, frozen = false, headlights = false, cut = true, shoot = false, screenshot = false, printTimings = false, reload = false;
    uint32_t debugView = 0;
    double time = 2.0, seen = -100;  // `seen`: when a patrol last had eyes on the player
    DVec3 position;
    float yaw = 0, pitch = 0;        // degrees; yaw 0 looks along +Y
    double mouseX = 0, mouseY = 0;
    Weather weather;
    Heat heat;
    CVars cv;

    void play(const ShotInfo& s) {
        shot = &s;
        freeCamera = false;
        weather = Weather(s.weather);
        time = 2.0;
        cut = true;
    }
    void toggle(float& v, float on, const char* name) {
        v = v > 0 ? 0.0f : on;
        std::printf("%s %s\n", name, v > 0 ? "on" : "off");
    }
};

Vec3 direction(float yawDeg, float pitchDeg) {
    const float y = radians(yawDeg), p = radians(pitchDeg);
    return {std::sin(y) * std::cos(p), std::cos(y) * std::cos(p), std::sin(p)};
}

void onKey(GLFWwindow* w, int key, int, int action, int) {
    if (action != GLFW_PRESS) return;
    Game& g = *static_cast<Game*>(glfwGetWindowUserPointer(w));
    if (key >= GLFW_KEY_1 && key < GLFW_KEY_1 + static_cast<int>(shots().size())) { g.play(shots()[static_cast<size_t>(key - GLFW_KEY_1)]); return; }
    switch (key) {
        case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(w, 1); break;
        case GLFW_KEY_F: g.freeCamera = !g.freeCamera; if (!g.freeCamera) g.cut = true; break;
        case GLFW_KEY_N: g.weather.request(static_cast<WeatherState>((static_cast<int>(g.weather.state()) + 1) % static_cast<int>(WeatherState::Count))); std::printf("weather: %s\n", weatherName(g.weather.state())); break;
        case GLFW_KEY_C: g.heat.crime(1.0f, true); g.seen = g.time; std::printf("heat %d\n", g.heat.level()); break;
        case GLFW_KEY_L: g.headlights = !g.headlights; break;
        case GLFW_KEY_SPACE: g.frozen = !g.frozen; break;
        case GLFW_KEY_F1: g.debugView = (g.debugView + 1) % 8; break;
        case GLFW_KEY_F2: g.printTimings = true; break;
        case GLFW_KEY_F5: g.reload = true; break;
        case GLFW_KEY_F12: g.screenshot = true; break;
        case GLFW_KEY_P: g.toggle(g.cv.planarEnable, 1, "planar reflections"); break;
        case GLFW_KEY_R: g.toggle(g.cv.ssrEnable, 1, "screen-space reflections"); break;
        case GLFW_KEY_B: g.toggle(g.cv.bloomEnable, 1, "bloom"); break;
        case GLFW_KEY_V: g.toggle(g.cv.fogEnable, 1, "volumetric fog"); break;
        case GLFW_KEY_T: g.toggle(g.cv.taaEnable, 1, "temporal anti-aliasing"); break;
        case GLFW_KEY_O: g.toggle(g.cv.instHiZ, 1, "occlusion culling"); break;
        case GLFW_KEY_H: g.toggle(g.cv.hudEnable, 1, "HUD"); break;
        default: break;
    }
}
void onButton(GLFWwindow* w, int button, int action, int) {
    Game& g = *static_cast<Game*>(glfwGetWindowUserPointer(w));
    if (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS) g.shoot = true;
    if (button == GLFW_MOUSE_BUTTON_RIGHT) glfwSetInputMode(w, GLFW_CURSOR, action == GLFW_PRESS ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
}
void onMove(GLFWwindow* w, double x, double y) {
    Game& g = *static_cast<Game*>(glfwGetWindowUserPointer(w));
    if (glfwGetInputMode(w, GLFW_CURSOR) == GLFW_CURSOR_DISABLED && g.freeCamera) {
        g.yaw += static_cast<float>(x - g.mouseX) * 0.12f;
        g.pitch = std::clamp(g.pitch - static_cast<float>(y - g.mouseY) * 0.12f, -88.0f, 88.0f);
    }
    g.mouseX = x;
    g.mouseY = y;
}

CameraState freeCamera(GLFWwindow* w, Game& g, float dt) {
    CameraState c;
    c.forward = direction(g.yaw, g.pitch);
    const Vec3 right = normalize(cross(c.forward, {0, 0, 1}));
    auto down = [&](int k) { return glfwGetKey(w, k) == GLFW_PRESS ? 1.0f : 0.0f; };
    Vec3 move = c.forward * (down(GLFW_KEY_W) - down(GLFW_KEY_S)) + right * (down(GLFW_KEY_D) - down(GLFW_KEY_A)) + Vec3{0, 0, down(GLFW_KEY_E) - down(GLFW_KEY_Q)};
    move = move * (down(GLFW_KEY_LEFT_SHIFT) > 0 ? 140.0f : 14.0f);  // 140 m/s is the hover speed streaming is sized for
    g.position = {g.position.x + static_cast<double>(move.x * dt), g.position.y + static_cast<double>(move.y * dt), std::max(g.position.z + static_cast<double>(move.z * dt), -17.4)};
    c.position = g.position;
    c.velocity = move;
    c.groundZ = c.position.z > 205 ? 212.0f : (c.position.z < -6 ? -18.0f : 0.0f);
    c.mode = g.headlights ? Traversal::Driving : (c.position.z > 25 && c.position.z < 200 ? Traversal::Hover : Traversal::OnFoot);
    return c;
}

StreamView streamView(const CameraState& c) {
    StreamView v;
    v.x = c.position.x; v.y = c.position.y; v.z = c.position.z;
    v.velocity = c.velocity;
    v.forward = c.forward;
    v.mode = c.mode;
    return v;
}

int run(const Args& a) {
    if (!glfwInit()) { std::fprintf(stderr, "GLFW cannot open a display\n"); return 1; }
    if (!glfwVulkanSupported()) { std::fprintf(stderr, "no Vulkan loader found\n"); glfwTerminate(); return 1; }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(a.w, a.h, "AETHER-99", nullptr, nullptr);
    if (!window) { std::fprintf(stderr, "cannot create a window\n"); glfwTerminate(); return 1; }

    Game g;
    const ShotInfo* first = findShot(a.shot);
    if (!first) { std::fprintf(stderr, "no shot named %s\n", a.shot.c_str()); return 2; }
    if (!loadConfig(a, g.cv)) return 2;
    g.play(*first);
    g.freeCamera = a.freeCamera;
    glfwSetWindowUserPointer(window, &g);
    glfwSetKeyCallback(window, onKey);
    glfwSetMouseButtonCallback(window, onButton);
    glfwSetCursorPosCallback(window, onMove);

    rhi::Device::Options opt;
    opt.validation = a.validation;
    opt.adapter = a.adapter;
    opt.shaderDir = a.shaders;
    uint32_t n = 0;
    const char** ext = glfwGetRequiredInstanceExtensions(&n);
    opt.instanceExtensions.assign(ext, ext + n);
    if (a.hdr10) opt.instanceExtensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    opt.createSurface = [&](VkInstance i) {
        VkSurfaceKHR s = VK_NULL_HANDLE;
        rhi::vkCheck(glfwCreateWindowSurface(i, window, nullptr, &s), "glfwCreateWindowSurface");
        return s;
    };

    int errors = 0;
    {
        rhi::Device dev(opt);
        std::printf("%s%s\n\n%s\n", dev.caps().name.c_str(), dev.caps().software ? " (software)" : "", kHelp);
        Swapchain chain(dev, a.vsync, a.hdr10);
        DamageJournal journal;
        const int workers = std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 1, 6);
        std::unique_ptr<Renderer> renderer;
        std::unique_ptr<StreamingManager> stream;
        bool rebuild = true;
        CameraState before;  // the camera one frame ago
        int frame = 0, shotsTaken = 0;
        auto last = std::chrono::steady_clock::now();
        double titleAt = 0, cpuMs = 0;
        while (!glfwWindowShouldClose(window) && (!a.frames || frame < a.frames)) {
            glfwPollEvents();
            if (g.reload) { g.reload = false; if (loadConfig(a, g.cv)) std::puts("config reloaded"); }
            if (rebuild) {
                int w = 0, h = 0;
                glfwGetFramebufferSize(window, &w, &h);
                if (!chain.create(static_cast<uint32_t>(w), static_cast<uint32_t>(h))) { glfwWaitEvents(); continue; }
                const VkExtent2D e = chain.extent();
                if (!renderer || renderer->desc().outputW != e.width || renderer->desc().outputH != e.height) {
                    stream.reset();
                    renderer.reset();
                    Renderer::Desc d;
                    d.outputW = e.width;
                    d.outputH = e.height;
                    d.renderW = std::max(64u, static_cast<uint32_t>(static_cast<float>(e.width) * a.scale + 0.5f));
                    d.renderH = std::max(36u, static_cast<uint32_t>(static_cast<float>(e.height) * a.scale + 0.5f));
                    d.textureSize = 1024;
                    d.hdr10 = chain.hdr10();
                    g.cv.hdrOutput = chain.hdr10() ? 1.0f : 0.0f;
                    if (a.hdr10 && !chain.hdr10()) std::puts("this display offers no HDR10 surface, using SDR");
                    renderer = std::make_unique<Renderer>(dev, d, g.cv);
                    stream = std::make_unique<StreamingManager>(WorldDesc{}, renderer->scene(), journal, workers);
                    g.cut = true;
                }
                rebuild = false;
                last = std::chrono::steady_clock::now();
            }

            const auto now = std::chrono::steady_clock::now();
            const float dt = std::clamp(std::chrono::duration<float>(now - last).count(), 1.0f / 480.0f, 1.0f / 20.0f);
            last = now;
            const float step = g.frozen ? 0.0f : dt;
            g.time += static_cast<double>(step);
            g.weather.step(step);
            g.heat.step(step, g.time - g.seen < 6.0);

            CameraState cam = shotCamera(*g.shot, g.time);
            if (!g.freeCamera || frame == 0) {  // leaving the script continues from exactly here
                g.position = cam.position;
                g.yaw = std::atan2(cam.forward.x, cam.forward.y) * 180.0f / kPi;
                g.pitch = std::asin(std::clamp(cam.forward.z, -1.0f, 1.0f)) * 180.0f / kPi;
                before = shotCamera(*g.shot, g.time - static_cast<double>(step));
            }
            if (g.freeCamera) cam = freeCamera(window, g, dt);

            if (g.shoot) {
                g.shoot = false;
                const GpuScene::CoverHit hit = renderer->scene().raycastCover(cam.position, cam.forward, 120);
                if (hit.index >= 0) {
                    const DamageResult r = journal.hit(hit.cell, static_cast<uint32_t>(hit.index), 3200, 9000);
                    renderer->scene().setDamage(hit.cell, static_cast<uint32_t>(hit.index), r.damage);
                    static const char* stage[] = {"intact", "damaged", "destroyed"};
                    std::printf("hit cover at %.1f m: %s\n", static_cast<double>(hit.distance), stage[static_cast<int>(r.after)]);
                }
            }

            const auto cpu0 = std::chrono::steady_clock::now();
            VkCommandBuffer cmd = dev.beginFrame();
            if (g.cut) { stream->flush(streamView(cam)); renderer->scene().uploadNow(); }
            else stream->update(streamView(cam), {static_cast<size_t>(g.cv.streamUploadKB) * 1024, static_cast<int>(g.cv.streamMaxInFlight), g.cv.streamHysteresis, 12.0f});
            ShotInfo mood = *g.shot;
            mood.heat = g.freeCamera ? g.heat.level() : std::max(mood.heat, g.heat.level());
            FrameInput in;
            directFrame(mood, cam, before, g.time, step, g.weather.out(), in);
            in.realDt = dt;
            in.debugView = g.debugView;
            in.cameraCut = in.instantFade = g.cut;
            renderer->render(cmd, in, g.cv);
            g.cut = false;
            before = cam;
            rebuild = !chain.present(cmd, renderer->graph(), renderer->output());
            cpuMs = 0.9 * cpuMs + 0.1 * std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu0).count();

            if (g.screenshot) {
                g.screenshot = false;
                char name[64];
                std::snprintf(name, sizeof(name), "aether_%03d.png", shotsTaken++);
                if (writePng(name, renderer->desc().outputW, renderer->desc().outputH, renderer->readLdr())) std::printf("wrote %s\n", name);
            }
            double gpuMs = 0;
            for (const rhi::PassTiming& p : renderer->graph().timings()) gpuMs += p.ms;
            if (g.printTimings) {
                g.printTimings = false;
                for (const rhi::PassTiming& p : renderer->graph().timings()) std::printf("  %-18s %7.3f ms\n", p.name.c_str(), p.ms);
                std::printf("  %-18s %7.3f ms\n", "total", gpuMs);
            }
            const double clock = glfwGetTime();
            if (clock - titleAt > 0.25) {
                titleAt = clock;
                const FrameStats& st = renderer->stats();
                uint32_t draws = 0, tris = 0;
                for (const gpu::GpuCullStats& v : st.view) { draws += v.draws; tris += v.triangles; }
                char title[256];
                std::snprintf(title, sizeof(title), "AETHER-99 | %s | GPU %.2f ms | CPU %.2f ms | %u draws | %.2f M triangles | EV %.1f | %s", g.freeCamera ? "free camera" : g.shot->name, gpuMs, cpuMs, draws,
                              static_cast<double>(tris) * 1e-6, static_cast<double>(st.ev100), weatherName(g.weather.state()));
                glfwSetWindowTitle(window, title);
            }
            ++frame;
        }
        dev.waitIdle();
        std::printf("%d frames\n", frame);
        stream.reset();
        renderer.reset();
        errors = static_cast<int>(dev.validationErrors());
    }
    glfwDestroyWindow(window);
    glfwTerminate();
    if (errors) std::fprintf(stderr, "%d validation errors\n", errors);
    return errors ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    Args a = parse(argc, argv);
    findDataBeside(argv[0], a.config, a.shaders);
    return run(a);
}
