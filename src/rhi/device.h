// Thin Vulkan 1.3 layer: device selection, bindless descriptors, resources, uploads, readback.
//
// Hardware contract (checked at start-up, see requireFeatures in device.cpp):
//   required  Vulkan 1.3, descriptor indexing (bindless), drawIndirectCount, sampler min/max reduction,
//             dynamic rendering, synchronization2, shaderClipDistance, multiDrawIndirect
//   optional  pipeline statistics (overdraw checks), mesh shaders, ray query. Reported, never required.
#pragma once
#include <vulkan/vulkan.h>

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace aether::rhi {

constexpr uint32_t kFramesInFlight = 2;
constexpr uint32_t kMaxPush = 128;

struct Caps {
    std::string name;
    uint32_t apiVersion = 0;
    bool software = false;       // CPU implementation: GPU timings are meaningless as budgets
    bool pipelineStats = false;
    bool meshShader = false;
    bool rayQuery = false;
    float timestampNs = 1;
    uint64_t deviceLocalBytes = 0;
};

struct Buffer {
    VkBuffer handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    uint32_t index = ~0u;        // bindless storage-buffer slot
    template <class T> T* as() const { return static_cast<T*>(mapped); }
};

enum class Use : uint8_t { None, Color, Depth, Sampled, Storage, CopySrc, CopyDst, Present };

struct ImageDesc {
    const char* name = "";
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 1, height = 1, depth = 1, mips = 1, layers = 1;
    bool cube = false;
    bool storage = false, color = false, depthTarget = false;
    bool srgbView = false;       // sampled view uses the sRGB variant of a UNORM format
    bool arrayView = false;      // sample as an array even with one layer
    bool persistent = false;     // survives the frame, so it cannot be aliased
};

struct Image {
    VkImage handle = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize bytes = 0;
    ImageDesc desc;
    VkImageView view = VK_NULL_HANDLE;
    std::vector<VkImageView> views;       // everything owned, for destruction
    std::vector<VkImageView> attachment;  // [layer * mips + mip]
    uint32_t srv = ~0u;                   // all mips, SHADER_READ_ONLY_OPTIMAL
    std::vector<uint32_t> srvMip;         // single mip, GENERAL: for passes that read one mip and write the next
    std::vector<uint32_t> uav;            // storage, one per mip
    Use use = Use::None;                  // current state, maintained by FrameGraph
    int firstPass = -1, lastPass = -1;    // lifetime within frame `passFrame` of the graph, for the aliasing report
    uint32_t passFrame = 0;
    VkExtent2D extent(uint32_t mip = 0) const { return {std::max(1u, desc.width >> mip), std::max(1u, desc.height >> mip)}; }
};

// Premultiplied leaves the target's alpha alone; Additive accumulates it (the TAA reactive mask).
enum class Blend : uint8_t { None, Premultiplied, Additive };

struct GraphicsDesc {
    const char* vs = nullptr;
    const char* ps = nullptr;             // null for depth-only
    std::vector<VkFormat> color;
    VkFormat depth = VK_FORMAT_UNDEFINED;
    VkCompareOp compare = VK_COMPARE_OP_GREATER_OR_EQUAL;  // reverse-Z
    bool depthWrite = true;
    VkCullModeFlags cull = VK_CULL_MODE_BACK_BIT;
    Blend blend = Blend::None;            // applies to attachment 0
    float slopeBias = 0, constantBias = 0;
    bool depthClamp = false;
};

struct MemoryRecord { std::string name; VkDeviceSize bytes; bool image; bool transient; bool hostVisible; };

class Device {
public:
    struct Options {
        bool validation = false;
        std::vector<const char*> instanceExtensions;
        std::function<VkSurfaceKHR(VkInstance)> createSurface;  // null = headless
        std::string adapter;                                    // substring match; empty = best
        std::string shaderDir;
    };
    explicit Device(const Options& opt);
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    const Caps& caps() const { return caps_; }
    uint32_t validationErrors() const { return validationErrors_; }

    Buffer createBuffer(const char* name, VkDeviceSize size, bool hostVisible, VkBufferUsageFlags extra = 0);
    Image createImage(const ImageDesc& desc);
    void destroy(Buffer& b);
    void destroy(Image& i);
    VkSampler sampler(uint32_t slot) const { return samplers_[slot]; }

    VkPipeline createCompute(const char* shader);
    VkPipeline createGraphics(const GraphicsDesc& d);
    void destroy(VkPipeline p) { vkDestroyPipeline(device_, p, nullptr); }

    // Frame loop. beginFrame waits for the slot's previous use, so per-frame buffers indexed by
    // frameSlot() are free to write.
    VkCommandBuffer beginFrame();
    void endFrame(VkSemaphore wait = VK_NULL_HANDLE, VkSemaphore signal = VK_NULL_HANDLE);
    uint32_t frameSlot() const { return slot_; }
    void setFrameConstants(const void* data, size_t size);
    void waitIdle() { vkDeviceWaitIdle(device_); }

    // One-off work, blocking. For loading and tests, not for the frame loop.
    void immediate(const std::function<void(VkCommandBuffer)>& fn);
    void uploadBuffer(const Buffer& dst, const void* data, size_t bytes, size_t offset = 0);
    void uploadImage(Image& dst, std::span<const std::vector<uint8_t>> mipsPerLayer);

    void bindGlobals(VkCommandBuffer cmd, VkPipelineBindPoint point) const;
    void push(VkCommandBuffer cmd, const void* data, uint32_t size) const {
        vkCmdPushConstants(cmd, pipelineLayout_, VK_SHADER_STAGE_ALL, 0, size, data);
    }

    VkDevice handle() const { return device_; }
    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical() const { return physical_; }
    VkQueue queue() const { return queue_; }
    uint32_t queueFamily() const { return family_; }
    VkSurfaceKHR surface() const { return surface_; }
    const std::vector<MemoryRecord>& memoryRecords() const { return records_; }
    void label(VkCommandBuffer cmd, const char* name) const;
    void endLabel(VkCommandBuffer cmd) const;

private:
    void createInstance(const Options& opt);
    void pickPhysical(const Options& opt);
    void createDevice();
    void createDescriptors();
    void createFrames();
    uint32_t memoryType(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer) const;
    VkShaderModule loadShader(const char* name) const;
    uint32_t allocSlot(std::vector<uint32_t>& freeList, uint32_t& next, uint32_t cap, const char* what);
    void setName(VkObjectType type, uint64_t handle, const char* name) const;
    static VKAPI_ATTR VkBool32 VKAPI_CALL onMessage(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT*, void*);

    Caps caps_;
    std::string shaderDir_;
    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    uint32_t family_ = 0;
    uint32_t validationErrors_ = 0;
    VkPhysicalDeviceMemoryProperties memProps_{};

    VkDescriptorPool pool_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayouts_[2]{};
    VkDescriptorSet globalSet_ = VK_NULL_HANDLE;
    VkDescriptorSet frameSets_[kFramesInFlight]{};
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    std::vector<VkSampler> samplers_;
    uint32_t nextSampled_ = 0, nextStorage_ = 0, nextBuffer_ = 0;
    std::vector<uint32_t> freeSampled_, freeStorage_, freeBuffer_;

    struct Frame {
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
        Buffer constants;
    };
    Frame frames_[kFramesInFlight];
    uint32_t slot_ = kFramesInFlight - 1;
    VkCommandPool oneOffPool_ = VK_NULL_HANDLE;
    std::vector<MemoryRecord> records_;
    PFN_vkSetDebugUtilsObjectNameEXT setNameFn_ = nullptr;
    PFN_vkCmdBeginDebugUtilsLabelEXT beginLabelFn_ = nullptr;
    PFN_vkCmdEndDebugUtilsLabelEXT endLabelFn_ = nullptr;
};

[[noreturn]] void fatal(const std::string& what);
void vkCheck(VkResult r, const char* what);
uint32_t bytesPerPixel(VkFormat f);
const char* formatName(VkFormat f);

}  // namespace aether::rhi
