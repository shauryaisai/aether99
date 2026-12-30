#include "rhi/device.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>

#include "shared/gpu_types.h"

namespace aether::rhi {

namespace {
constexpr uint32_t kMaxSampled = 1024, kMaxStorage = 512, kMaxBuffers = 256;
}

void fatal(const std::string& what) {
    std::fprintf(stderr, "aether: fatal: %s\n", what.c_str());
    std::exit(2);
}
void vkCheck(VkResult r, const char* what) {
    if (r != VK_SUCCESS) fatal(std::string(what) + " failed with VkResult " + std::to_string(static_cast<int>(r)));
}

uint32_t bytesPerPixel(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UNORM: return 1;
        case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R8G8_UNORM: return 2;
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_D32_SFLOAT: return 4;
        case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: return 8;
        case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
        default: return 0;
    }
}
const char* formatName(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UNORM: return "R8";
        case VK_FORMAT_R16_SFLOAT: return "R16F";
        case VK_FORMAT_R8G8_UNORM: return "RG8";
        case VK_FORMAT_R8G8B8A8_UNORM: return "RGBA8";
        case VK_FORMAT_R8G8B8A8_SRGB: return "RGBA8_SRGB";
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return "RGB10A2";
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return "R11G11B10F";
        case VK_FORMAT_R16G16_SFLOAT: return "RG16F";
        case VK_FORMAT_R32_SFLOAT: return "R32F";
        case VK_FORMAT_R32G32_SFLOAT: return "RG32F";
        case VK_FORMAT_D32_SFLOAT: return "D32F";
        case VK_FORMAT_R16G16B16A16_SFLOAT: return "RGBA16F";
        case VK_FORMAT_R32G32B32A32_SFLOAT: return "RGBA32F";
        default: return "?";
    }
}

VKAPI_ATTR VkBool32 VKAPI_CALL Device::onMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT,
                                                 const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
    auto* self = static_cast<Device*>(user);
    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        if (self->validationErrors_++ < 20) std::fprintf(stderr, "[validation] %s\n", data->pMessage);
    }
    return VK_FALSE;
}

Device::Device(const Options& opt) : shaderDir_(opt.shaderDir) {
    if (shaderDir_.empty()) {
        const char* env = std::getenv("AETHER_SHADER_DIR");
        shaderDir_ = env ? env : AETHER_DEFAULT_SHADER_DIR;
    }
    createInstance(opt);
    if (opt.createSurface) surface_ = opt.createSurface(instance_);
    pickPhysical(opt);
    createDevice();
    createDescriptors();
    createFrames();
}

void Device::createInstance(const Options& opt) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "AETHER-99 slice";
    app.apiVersion = VK_API_VERSION_1_3;
    std::vector<const char*> ext = opt.instanceExtensions, layers;
    uint32_t n = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> have(n);
    vkEnumerateInstanceExtensionProperties(nullptr, &n, have.data());
    bool debugUtils = false, syncValidation = false;
    if (opt.validation) {
        uint32_t ln = 0;
        vkEnumerateInstanceLayerProperties(&ln, nullptr);
        std::vector<VkLayerProperties> lp(ln);
        vkEnumerateInstanceLayerProperties(&ln, lp.data());
        bool found = false;
        for (const auto& l : lp) found |= !std::strcmp(l.layerName, "VK_LAYER_KHRONOS_validation");
        if (!found) fatal("validation requested but VK_LAYER_KHRONOS_validation is not installed");
        layers.push_back("VK_LAYER_KHRONOS_validation");
        uint32_t en = 0;  // extensions provided by the layer itself
        vkEnumerateInstanceExtensionProperties(layers[0], &en, nullptr);
        std::vector<VkExtensionProperties> le(en);
        vkEnumerateInstanceExtensionProperties(layers[0], &en, le.data());
        have.insert(have.end(), le.begin(), le.end());
    }
    for (const auto& e : have) {
        debugUtils |= !std::strcmp(e.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        syncValidation |= opt.validation && !std::strcmp(e.extensionName, VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);
    }
    if (debugUtils) ext.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (syncValidation) ext.push_back(VK_EXT_VALIDATION_FEATURES_EXTENSION_NAME);

    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo = &app;
    ci.enabledExtensionCount = static_cast<uint32_t>(ext.size());
    ci.ppEnabledExtensionNames = ext.data();
    ci.enabledLayerCount = static_cast<uint32_t>(layers.size());
    ci.ppEnabledLayerNames = layers.data();
    VkValidationFeatureEnableEXT enables[] = {VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT};
    VkValidationFeaturesEXT vf{VK_STRUCTURE_TYPE_VALIDATION_FEATURES_EXT};
    vf.enabledValidationFeatureCount = 1;
    vf.pEnabledValidationFeatures = enables;
    if (syncValidation) ci.pNext = &vf;
    vkCheck(vkCreateInstance(&ci, nullptr, &instance_), "vkCreateInstance");
    if (opt.validation && debugUtils) {
        VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT;
        mi.pfnUserCallback = onMessage;
        mi.pUserData = this;
        auto fn = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
        if (fn) fn(instance_, &mi, nullptr, &messenger_);
    }
    if (debugUtils) {
        setNameFn_ = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(vkGetInstanceProcAddr(instance_, "vkSetDebugUtilsObjectNameEXT"));
        beginLabelFn_ = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(vkGetInstanceProcAddr(instance_, "vkCmdBeginDebugUtilsLabelEXT"));
        endLabelFn_ = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(vkGetInstanceProcAddr(instance_, "vkCmdEndDebugUtilsLabelEXT"));
    }
}

struct FeatureChain {
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    void link() { f2.pNext = &v11; v11.pNext = &v12; v12.pNext = &v13; v13.pNext = nullptr; }
};

// Names the first missing hard requirement, or returns null.
static const char* missingFeature(VkPhysicalDevice p) {
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(p, &props);
    if (props.apiVersion < VK_API_VERSION_1_3) return "Vulkan 1.3";
    FeatureChain c;
    c.link();
    vkGetPhysicalDeviceFeatures2(p, &c.f2);
    const auto& f = c.f2.features;
    if (!f.multiDrawIndirect || !f.drawIndirectFirstInstance) return "multiDrawIndirect + drawIndirectFirstInstance";
    if (!f.shaderClipDistance) return "shaderClipDistance";
    if (!f.shaderStorageImageWriteWithoutFormat || !f.shaderStorageImageExtendedFormats) return "format-less writes to extended storage formats";
    if (!f.shaderSampledImageArrayDynamicIndexing || !f.shaderStorageImageArrayDynamicIndexing || !f.shaderStorageBufferArrayDynamicIndexing) return "dynamic resource indexing";
    if (!f.independentBlend || !f.samplerAnisotropy || !f.depthClamp || !f.depthBiasClamp) return "independentBlend/anisotropy/depthClamp";
    if (!c.v12.drawIndirectCount) return "drawIndirectCount";
    if (!c.v12.runtimeDescriptorArray || !c.v12.descriptorBindingPartiallyBound || !c.v12.shaderSampledImageArrayNonUniformIndexing ||
        !c.v12.descriptorBindingSampledImageUpdateAfterBind || !c.v12.descriptorBindingStorageImageUpdateAfterBind ||
        !c.v12.descriptorBindingStorageBufferUpdateAfterBind) return "descriptor indexing (bindless)";
    if (!c.v12.scalarBlockLayout) return "scalarBlockLayout";
    if (!c.v12.samplerFilterMinmax) return "samplerFilterMinmax";
    if (!c.v12.hostQueryReset) return "hostQueryReset";
    if (!c.v13.dynamicRendering || !c.v13.synchronization2 || !c.v13.maintenance4 || !c.v13.shaderDemoteToHelperInvocation) return "dynamicRendering/synchronization2/maintenance4/demote";
    return nullptr;
}

void Device::pickPhysical(const Options& opt) {
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(instance_, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(instance_, &n, devs.data());
    int best = -1;
    std::string rejected;
    for (VkPhysicalDevice d : devs) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        if (!opt.adapter.empty() && std::string(p.deviceName).find(opt.adapter) == std::string::npos) continue;
        if (const char* miss = missingFeature(d)) {
            rejected += std::string("\n  ") + p.deviceName + ": missing " + miss;
            continue;
        }
        int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 : 1;
        if (score > best) { best = score; physical_ = d; }
    }
    if (!physical_) fatal("no Vulkan device meets the hardware contract" + rejected);

    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(physical_, &p);
    vkGetPhysicalDeviceMemoryProperties(physical_, &memProps_);
    caps_.name = p.deviceName;
    caps_.apiVersion = p.apiVersion;
    caps_.software = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;
    caps_.timestampNs = p.limits.timestampPeriod;
    for (uint32_t i = 0; i < memProps_.memoryHeapCount; ++i)
        if (memProps_.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) caps_.deviceLocalBytes = std::max<uint64_t>(caps_.deviceLocalBytes, memProps_.memoryHeaps[i].size);
    uint32_t en = 0;
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &en, nullptr);
    std::vector<VkExtensionProperties> ext(en);
    vkEnumerateDeviceExtensionProperties(physical_, nullptr, &en, ext.data());
    for (const auto& e : ext) {
        caps_.meshShader |= !std::strcmp(e.extensionName, "VK_EXT_mesh_shader");
        caps_.rayQuery |= !std::strcmp(e.extensionName, "VK_KHR_ray_query");
    }
    VkPhysicalDeviceFeatures f;
    vkGetPhysicalDeviceFeatures(physical_, &f);
    caps_.pipelineStats = f.pipelineStatisticsQuery;
}

void Device::createDevice() {
    uint32_t n = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &n, nullptr);
    std::vector<VkQueueFamilyProperties> q(n);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_, &n, q.data());
    bool found = false;
    for (uint32_t i = 0; i < n && !found; ++i) {
        VkBool32 present = VK_TRUE;
        if (surface_) vkGetPhysicalDeviceSurfaceSupportKHR(physical_, i, surface_, &present);
        if ((q[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && (q[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && present) { family_ = i; found = true; }
    }
    if (!found) fatal("no graphics+compute queue");
    float prio = 1;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qi.queueFamilyIndex = family_;
    qi.queueCount = 1;
    qi.pQueuePriorities = &prio;

    FeatureChain c;
    c.link();
    auto& f = c.f2.features;
    f.multiDrawIndirect = f.drawIndirectFirstInstance = f.shaderClipDistance = VK_TRUE;
    f.shaderStorageImageWriteWithoutFormat = f.shaderStorageImageExtendedFormats = VK_TRUE;
    f.independentBlend = f.samplerAnisotropy = f.depthClamp = f.depthBiasClamp = VK_TRUE;
    f.shaderSampledImageArrayDynamicIndexing = f.shaderStorageImageArrayDynamicIndexing = f.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
    f.pipelineStatisticsQuery = caps_.pipelineStats;
    c.v11.shaderDrawParameters = VK_TRUE;
    c.v12.drawIndirectCount = c.v12.scalarBlockLayout = c.v12.samplerFilterMinmax = c.v12.hostQueryReset = VK_TRUE;
    c.v12.descriptorIndexing = c.v12.runtimeDescriptorArray = c.v12.descriptorBindingPartiallyBound = VK_TRUE;
    c.v12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    c.v12.descriptorBindingSampledImageUpdateAfterBind = c.v12.descriptorBindingStorageImageUpdateAfterBind = VK_TRUE;
    c.v12.descriptorBindingStorageBufferUpdateAfterBind = VK_TRUE;
    c.v13.dynamicRendering = c.v13.synchronization2 = c.v13.maintenance4 = c.v13.shaderDemoteToHelperInvocation = VK_TRUE;

    std::vector<const char*> ext;
    if (surface_) ext.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    di.pNext = &c.f2;
    di.queueCreateInfoCount = 1;
    di.pQueueCreateInfos = &qi;
    di.enabledExtensionCount = static_cast<uint32_t>(ext.size());
    di.ppEnabledExtensionNames = ext.data();
    vkCheck(vkCreateDevice(physical_, &di, nullptr, &device_), "vkCreateDevice");
    vkGetDeviceQueue(device_, family_, 0, &queue_);
}

void Device::createDescriptors() {
    auto addSampler = [&](VkFilter filter, VkSamplerAddressMode mode, float aniso, bool compare) {
        VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.magFilter = si.minFilter = filter;
        si.mipmapMode = filter == VK_FILTER_LINEAR ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
        si.addressModeU = si.addressModeV = si.addressModeW = mode;
        si.anisotropyEnable = aniso > 1;
        si.maxAnisotropy = aniso;
        si.compareEnable = compare;
        si.compareOp = VK_COMPARE_OP_GREATER_OR_EQUAL;
        si.maxLod = VK_LOD_CLAMP_NONE;
        si.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
        VkSampler s;
        vkCheck(vkCreateSampler(device_, &si, nullptr, &s), "vkCreateSampler");
        samplers_.push_back(s);
    };
    // Order matches AE_SAMP_* in gpu_types.h.
    addSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1, false);
    addSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, 1, false);
    addSampler(VK_FILTER_NEAREST, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, 1, false);
    addSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_REPEAT, 8, false);
    addSampler(VK_FILTER_LINEAR, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER, 1, true);  // reverse-Z: border 0 = far = lit

    const VkDescriptorType types[4] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_DESCRIPTOR_TYPE_SAMPLER};
    const uint32_t counts[4] = {kMaxSampled, kMaxStorage, kMaxBuffers, AE_SAMPLER_COUNT};
    VkDescriptorSetLayoutBinding b[4]{};
    VkDescriptorBindingFlags flags[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        b[i] = {i, types[i], counts[i], VK_SHADER_STAGE_ALL, i == 3 ? samplers_.data() : nullptr};
        flags[i] = i == 3 ? 0u : VkDescriptorBindingFlags(VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo bf{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    bf.bindingCount = 4;
    bf.pBindingFlags = flags;
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.pNext = &bf;
    li.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    li.bindingCount = 4;
    li.pBindings = b;
    vkCheck(vkCreateDescriptorSetLayout(device_, &li, nullptr, &setLayouts_[0]), "bindless layout");
    VkDescriptorSetLayoutBinding ub{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL, nullptr};
    VkDescriptorSetLayoutCreateInfo ul{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    ul.bindingCount = 1;
    ul.pBindings = &ub;
    vkCheck(vkCreateDescriptorSetLayout(device_, &ul, nullptr, &setLayouts_[1]), "frame layout");

    VkDescriptorPoolSize ps[5];
    for (int i = 0; i < 4; ++i) ps[i] = {types[i], counts[i]};
    ps[4] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kFramesInFlight};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    pi.maxSets = 1 + kFramesInFlight;
    pi.poolSizeCount = 5;
    pi.pPoolSizes = ps;
    vkCheck(vkCreateDescriptorPool(device_, &pi, nullptr, &pool_), "descriptor pool");
    VkDescriptorSetLayout all[1 + kFramesInFlight] = {setLayouts_[0]};
    VkDescriptorSet sets[1 + kFramesInFlight];
    for (uint32_t i = 0; i < kFramesInFlight; ++i) all[1 + i] = setLayouts_[1];
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool_;
    ai.descriptorSetCount = 1 + kFramesInFlight;
    ai.pSetLayouts = all;
    vkCheck(vkAllocateDescriptorSets(device_, &ai, sets), "descriptor sets");
    globalSet_ = sets[0];
    for (uint32_t i = 0; i < kFramesInFlight; ++i) frameSets_[i] = sets[1 + i];

    VkPushConstantRange pr{VK_SHADER_STAGE_ALL, 0, kMaxPush};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 2;
    pl.pSetLayouts = setLayouts_;
    pl.pushConstantRangeCount = 1;
    pl.pPushConstantRanges = &pr;
    vkCheck(vkCreatePipelineLayout(device_, &pl, nullptr, &pipelineLayout_), "pipeline layout");
}

void Device::createFrames() {
    VkCommandPoolCreateInfo cp{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cp.queueFamilyIndex = family_;
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        Frame& f = frames_[i];
        vkCheck(vkCreateCommandPool(device_, &cp, nullptr, &f.pool), "command pool");
        VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        ca.commandPool = f.pool;
        ca.commandBufferCount = 1;
        vkCheck(vkAllocateCommandBuffers(device_, &ca, &f.cmd), "command buffer");
        VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fi.flags = VK_FENCE_CREATE_SIGNALED_BIT;
        vkCheck(vkCreateFence(device_, &fi, nullptr, &f.fence), "fence");
        f.constants = createBuffer("frame constants", (sizeof(gpu::FrameConstants) + 255) & ~size_t{255}, true, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
        VkDescriptorBufferInfo bi{f.constants.handle, 0, sizeof(gpu::FrameConstants)};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = frameSets_[i];
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(device_, 1, &w, 0, nullptr);
    }
    cp.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    vkCheck(vkCreateCommandPool(device_, &cp, nullptr, &oneOffPool_), "one-off pool");
}

Device::~Device() {
    vkDeviceWaitIdle(device_);
    for (Frame& f : frames_) {
        destroy(f.constants);
        vkDestroyFence(device_, f.fence, nullptr);
        vkDestroyCommandPool(device_, f.pool, nullptr);
    }
    vkDestroyCommandPool(device_, oneOffPool_, nullptr);
    vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
    vkDestroyDescriptorPool(device_, pool_, nullptr);
    for (VkDescriptorSetLayout l : setLayouts_) vkDestroyDescriptorSetLayout(device_, l, nullptr);
    for (VkSampler s : samplers_) vkDestroySampler(device_, s, nullptr);
    vkDestroyDevice(device_, nullptr);
    if (surface_) vkDestroySurfaceKHR(instance_, surface_, nullptr);
    if (messenger_) {
        auto fn = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (fn) fn(instance_, messenger_, nullptr);
    }
    vkDestroyInstance(instance_, nullptr);
}

void Device::setName(VkObjectType type, uint64_t handle, const char* name) const {
    if (!setNameFn_) return;
    VkDebugUtilsObjectNameInfoEXT ni{VK_STRUCTURE_TYPE_DEBUG_UTILS_OBJECT_NAME_INFO_EXT};
    ni.objectType = type;
    ni.objectHandle = handle;
    ni.pObjectName = name;
    setNameFn_(device_, &ni);
}

uint32_t Device::memoryType(uint32_t bits, VkMemoryPropertyFlags want, VkMemoryPropertyFlags prefer) const {
    for (VkMemoryPropertyFlags flags : {VkMemoryPropertyFlags(want | prefer), want})
        for (uint32_t i = 0; i < memProps_.memoryTypeCount; ++i)
            if ((bits & (1u << i)) && (memProps_.memoryTypes[i].propertyFlags & flags) == flags) return i;
    fatal("no suitable memory type");
}

uint32_t Device::allocSlot(std::vector<uint32_t>& freeList, uint32_t& next, uint32_t cap, const char* what) {
    if (!freeList.empty()) {
        uint32_t s = freeList.back();
        freeList.pop_back();
        return s;
    }
    if (next >= cap) fatal(std::string("out of bindless slots: ") + what);
    return next++;
}

Buffer Device::createBuffer(const char* name, VkDeviceSize size, bool hostVisible, VkBufferUsageFlags extra) {
    Buffer b;
    b.size = size;
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    ci.size = size;
    ci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | extra;
    vkCheck(vkCreateBuffer(device_, &ci, nullptr, &b.handle), "vkCreateBuffer");
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(device_, b.handle, &mr);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = hostVisible ? memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0)
                                     : memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    vkCheck(vkAllocateMemory(device_, &ai, nullptr, &b.memory), name);
    vkCheck(vkBindBufferMemory(device_, b.handle, b.memory, 0), "bind buffer");
    if (hostVisible) vkCheck(vkMapMemory(device_, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped), "map buffer");
    setName(VK_OBJECT_TYPE_BUFFER, reinterpret_cast<uint64_t>(b.handle), name);
    b.index = allocSlot(freeBuffer_, nextBuffer_, kMaxBuffers, name);
    VkDescriptorBufferInfo bi{b.handle, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = globalSet_;
    w.dstBinding = 2;
    w.dstArrayElement = b.index;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(device_, 1, &w, 0, nullptr);
    records_.push_back({name, mr.size, false, false, hostVisible});
    return b;
}

Image Device::createImage(const ImageDesc& d) {
    Image img;
    img.desc = d;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = d.depth > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ci.format = d.format;
    ci.extent = {d.width, d.height, d.depth};
    ci.mipLevels = d.mips;
    ci.arrayLayers = d.layers;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (d.storage) ci.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    if (d.color) ci.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (d.depthTarget) ci.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    if (d.cube) ci.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
    if (d.srgbView) ci.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    vkCheck(vkCreateImage(device_, &ci, nullptr, &img.handle), d.name);
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(device_, img.handle, &mr);
    img.bytes = mr.size;
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = memoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    vkCheck(vkAllocateMemory(device_, &ai, nullptr, &img.memory), d.name);
    vkCheck(vkBindImageMemory(device_, img.handle, img.memory, 0), "bind image");
    setName(VK_OBJECT_TYPE_IMAGE, reinterpret_cast<uint64_t>(img.handle), d.name);

    const VkImageAspectFlags aspect = d.depthTarget ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    auto makeView = [&](VkImageViewType type, VkFormat fmt, uint32_t mip, uint32_t mips, uint32_t layer, uint32_t layers, VkImageUsageFlags usage) {
        VkImageViewUsageCreateInfo ui{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        ui.usage = usage;
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.pNext = &ui;
        vi.image = img.handle;
        vi.viewType = type;
        vi.format = fmt;
        vi.subresourceRange = {aspect, mip, mips, layer, layers};
        VkImageView v;
        vkCheck(vkCreateImageView(device_, &vi, nullptr, &v), "image view");
        img.views.push_back(v);
        return v;
    };
    auto writeDesc = [&](uint32_t binding, uint32_t slot, VkImageView v, VkImageLayout layout) {
        VkDescriptorImageInfo ii{VK_NULL_HANDLE, v, layout};
        VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstSet = globalSet_;
        w.dstBinding = binding;
        w.dstArrayElement = slot;
        w.descriptorCount = 1;
        w.descriptorType = binding == 0 ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(device_, 1, &w, 0, nullptr);
    };
    const bool array = d.layers > 1 || d.arrayView;
    const VkImageViewType flat = d.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : (array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D);
    const VkFormat sampledFmt = d.srgbView ? VK_FORMAT_R8G8B8A8_SRGB : d.format;
    img.view = makeView(d.cube ? VK_IMAGE_VIEW_TYPE_CUBE : flat, sampledFmt, 0, d.mips, 0, d.layers, VK_IMAGE_USAGE_SAMPLED_BIT);
    img.srv = allocSlot(freeSampled_, nextSampled_, kMaxSampled, d.name);
    writeDesc(0, img.srv, img.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    if (d.storage)
        for (uint32_t m = 0; m < d.mips; ++m) {
            VkImageView v = makeView(flat, d.format, m, 1, 0, d.layers, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
            img.uav.push_back(allocSlot(freeStorage_, nextStorage_, kMaxStorage, d.name));
            writeDesc(1, img.uav.back(), v, VK_IMAGE_LAYOUT_GENERAL);
            img.srvMip.push_back(allocSlot(freeSampled_, nextSampled_, kMaxSampled, d.name));
            writeDesc(0, img.srvMip.back(), v, VK_IMAGE_LAYOUT_GENERAL);
        }
    if (d.color || d.depthTarget)
        for (uint32_t l = 0; l < d.layers; ++l)
            for (uint32_t m = 0; m < d.mips; ++m)
                img.attachment.push_back(makeView(VK_IMAGE_VIEW_TYPE_2D, d.format, m, 1, l, 1, d.color ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT));
    records_.push_back({d.name, mr.size, true, !d.persistent, false});
    return img;
}

void Device::destroy(Buffer& b) {
    if (!b.handle) return;
    vkDestroyBuffer(device_, b.handle, nullptr);
    vkFreeMemory(device_, b.memory, nullptr);
    freeBuffer_.push_back(b.index);
    b = Buffer{};
}

void Device::destroy(Image& i) {
    if (!i.handle) return;
    for (VkImageView v : i.views) vkDestroyImageView(device_, v, nullptr);
    vkDestroyImage(device_, i.handle, nullptr);
    vkFreeMemory(device_, i.memory, nullptr);
    freeSampled_.push_back(i.srv);
    for (uint32_t s : i.srvMip) freeSampled_.push_back(s);
    for (uint32_t s : i.uav) freeStorage_.push_back(s);
    std::erase_if(records_, [&](const MemoryRecord& r) { return r.image && r.name == i.desc.name; });
    i = Image{};
}

VkShaderModule Device::loadShader(const char* name) const {
    std::string path = shaderDir_ + "/" + name + ".spv";
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) fatal("cannot open shader " + path + " (set AETHER_SHADER_DIR if the build directory moved)");
    size_t n = static_cast<size_t>(f.tellg());
    std::vector<uint32_t> code(n / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(code.data()), static_cast<std::streamsize>(n));
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = n;
    ci.pCode = code.data();
    VkShaderModule m;
    vkCheck(vkCreateShaderModule(device_, &ci, nullptr, &m), name);
    return m;
}

VkPipeline Device::createCompute(const char* shader) {
    VkComputePipelineCreateInfo ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    ci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    ci.stage.module = loadShader(shader);
    ci.stage.pName = "main";
    ci.layout = pipelineLayout_;
    VkPipeline p;
    vkCheck(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &p), shader);
    vkDestroyShaderModule(device_, ci.stage.module, nullptr);
    setName(VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<uint64_t>(p), shader);
    return p;
}

VkPipeline Device::createGraphics(const GraphicsDesc& d) {
    VkPipelineShaderStageCreateInfo st[2] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}, {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}};
    st[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    st[0].module = loadShader(d.vs);
    st[0].pName = "main";
    if (d.ps) {
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        st[1].module = loadShader(d.ps);
        st[1].pName = "main";
    }
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = d.cull;
    rs.lineWidth = 1;
    rs.depthClampEnable = d.depthClamp;
    rs.depthBiasEnable = d.slopeBias != 0 || d.constantBias != 0;
    rs.depthBiasSlopeFactor = d.slopeBias;
    rs.depthBiasConstantFactor = d.constantBias;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = d.depth != VK_FORMAT_UNDEFINED;
    ds.depthWriteEnable = d.depthWrite;
    ds.depthCompareOp = d.compare;
    std::vector<VkPipelineColorBlendAttachmentState> ba(d.color.size());
    for (auto& a : ba) {
        a.colorWriteMask = 0xf;
        if (d.blend != Blend::None && &a == &ba[0]) {  // further attachments carry motion and overwrite
            const bool add = d.blend == Blend::Additive;
            a.blendEnable = VK_TRUE;
            a.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            a.dstColorBlendFactor = add ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            a.colorBlendOp = VK_BLEND_OP_ADD;
            a.srcAlphaBlendFactor = add ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ZERO;
            a.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            a.alphaBlendOp = VK_BLEND_OP_ADD;
        }
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = static_cast<uint32_t>(ba.size());
    cb.pAttachments = ba.data();
    VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_FRONT_FACE};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dy.dynamicStateCount = 3;
    dy.pDynamicStates = dyn;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    ri.colorAttachmentCount = static_cast<uint32_t>(d.color.size());
    ri.pColorAttachmentFormats = d.color.data();
    ri.depthAttachmentFormat = d.depth;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    ci.pNext = &ri;
    ci.stageCount = d.ps ? 2 : 1;
    ci.pStages = st;
    ci.pVertexInputState = &vi;
    ci.pInputAssemblyState = &ia;
    ci.pViewportState = &vp;
    ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms;
    ci.pDepthStencilState = &ds;
    ci.pColorBlendState = &cb;
    ci.pDynamicState = &dy;
    ci.layout = pipelineLayout_;
    VkPipeline p;
    vkCheck(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &ci, nullptr, &p), d.vs);
    vkDestroyShaderModule(device_, st[0].module, nullptr);
    if (d.ps) vkDestroyShaderModule(device_, st[1].module, nullptr);
    setName(VK_OBJECT_TYPE_PIPELINE, reinterpret_cast<uint64_t>(p), d.ps ? d.ps : d.vs);
    return p;
}

VkCommandBuffer Device::beginFrame() {
    slot_ = (slot_ + 1) % kFramesInFlight;
    Frame& f = frames_[slot_];
    vkCheck(vkWaitForFences(device_, 1, &f.fence, VK_TRUE, UINT64_MAX), "wait fence");
    vkCheck(vkResetFences(device_, 1, &f.fence), "reset fence");
    vkCheck(vkResetCommandPool(device_, f.pool, 0), "reset pool");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkCheck(vkBeginCommandBuffer(f.cmd, &bi), "begin command buffer");
    bindGlobals(f.cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
    bindGlobals(f.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
    return f.cmd;
}

void Device::endFrame(VkSemaphore wait, VkSemaphore signal) {
    Frame& f = frames_[slot_];
    vkCheck(vkEndCommandBuffer(f.cmd), "end command buffer");
    VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    ci.commandBuffer = f.cmd;
    VkSemaphoreSubmitInfo ws{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO}, ss{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO};
    ws.semaphore = wait;
    ws.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    ss.semaphore = signal;
    ss.stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &ci;
    si.waitSemaphoreInfoCount = wait ? 1 : 0;
    si.pWaitSemaphoreInfos = &ws;
    si.signalSemaphoreInfoCount = signal ? 1 : 0;
    si.pSignalSemaphoreInfos = &ss;
    vkCheck(vkQueueSubmit2(queue_, 1, &si, f.fence), "vkQueueSubmit2");
}

void Device::setFrameConstants(const void* data, size_t size) { std::memcpy(frames_[slot_].constants.mapped, data, size); }

void Device::bindGlobals(VkCommandBuffer cmd, VkPipelineBindPoint point) const {
    VkDescriptorSet sets[2] = {globalSet_, frameSets_[slot_]};
    vkCmdBindDescriptorSets(cmd, point, pipelineLayout_, 0, 2, sets, 0, nullptr);
}

void Device::immediate(const std::function<void(VkCommandBuffer)>& fn) {
    VkCommandBufferAllocateInfo ca{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ca.commandPool = oneOffPool_;
    ca.commandBufferCount = 1;
    VkCommandBuffer cmd;
    vkCheck(vkAllocateCommandBuffers(device_, &ca, &cmd), "one-off buffer");
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkCheck(vkBeginCommandBuffer(cmd, &bi), "begin one-off");
    bindGlobals(cmd, VK_PIPELINE_BIND_POINT_COMPUTE);
    fn(cmd);
    vkCheck(vkEndCommandBuffer(cmd), "end one-off");
    VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    ci.commandBuffer = cmd;
    VkSubmitInfo2 si{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    si.commandBufferInfoCount = 1;
    si.pCommandBufferInfos = &ci;
    vkCheck(vkQueueSubmit2(queue_, 1, &si, VK_NULL_HANDLE), "submit one-off");
    vkCheck(vkQueueWaitIdle(queue_), "queue idle");
    vkFreeCommandBuffers(device_, oneOffPool_, 1, &cmd);
}

void Device::uploadBuffer(const Buffer& dst, const void* data, size_t bytes, size_t offset) {
    Buffer st = createBuffer("staging", bytes, true);
    std::memcpy(st.mapped, data, bytes);
    immediate([&](VkCommandBuffer cmd) {
        VkBufferCopy r{0, offset, bytes};
        vkCmdCopyBuffer(cmd, st.handle, dst.handle, 1, &r);
    });
    destroy(st);
    std::erase_if(records_, [](const MemoryRecord& r) { return r.name == "staging"; });
}

void Device::uploadImage(Image& dst, std::span<const std::vector<uint8_t>> data) {
    size_t total = 0;
    for (const auto& d : data) total += d.size();
    Buffer st = createBuffer("staging", total, true);
    size_t off = 0;
    std::vector<VkBufferImageCopy> copies;
    for (uint32_t l = 0; l < dst.desc.layers; ++l)
        for (uint32_t m = 0; m < dst.desc.mips; ++m) {
            const auto& d = data[l * dst.desc.mips + m];
            std::memcpy(static_cast<uint8_t*>(st.mapped) + off, d.data(), d.size());
            VkBufferImageCopy c{};
            c.bufferOffset = off;
            c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, 1};
            c.imageExtent = {std::max(1u, dst.desc.width >> m), std::max(1u, dst.desc.height >> m), std::max(1u, dst.desc.depth >> m)};
            copies.push_back(c);
            off += d.size();
        }
    immediate([&](VkCommandBuffer cmd) {
        auto barrier = [&](VkImageLayout from, VkImageLayout to) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
            b.oldLayout = from;
            b.newLayout = to;
            b.image = dst.handle;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
            VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            di.imageMemoryBarrierCount = 1;
            di.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &di);
        };
        barrier(VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        vkCmdCopyBufferToImage(cmd, st.handle, dst.handle, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, static_cast<uint32_t>(copies.size()), copies.data());
        barrier(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    });
    dst.use = Use::Sampled;
    destroy(st);
    std::erase_if(records_, [](const MemoryRecord& r) { return r.name == "staging"; });
}

void Device::label(VkCommandBuffer cmd, const char* name) const {
    if (!beginLabelFn_) return;
    VkDebugUtilsLabelEXT l{VK_STRUCTURE_TYPE_DEBUG_UTILS_LABEL_EXT};
    l.pLabelName = name;
    beginLabelFn_(cmd, &l);
}
void Device::endLabel(VkCommandBuffer cmd) const { if (endLabelFn_) endLabelFn_(cmd); }

}  // namespace aether::rhi
