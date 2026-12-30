#include "rhi/frame_graph.h"

#include <algorithm>

namespace aether::rhi {

namespace {
struct UseInfo { VkPipelineStageFlags2 stage; VkAccessFlags2 access; VkImageLayout layout; bool writes; };

UseInfo info(Use u) {
    constexpr VkPipelineStageFlags2 kShaders = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
    switch (u) {
        case Use::Color: return {VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, true};
        case Use::Depth: return {VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT, VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, true};
        case Use::Sampled: return {kShaders, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, false};
        case Use::Storage: return {VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_IMAGE_LAYOUT_GENERAL, true};
        case Use::CopySrc: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, false};
        case Use::CopyDst: return {VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, true};
        case Use::Present: return {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, false};
        default: return {VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_IMAGE_LAYOUT_UNDEFINED, false};
    }
}

bool makeBarrier(Image& img, Use use, VkImageMemoryBarrier2& b) {
    UseInfo from = info(img.use), to = info(use);
    if (img.use == use && !from.writes) return false;  // read after read
    b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = from.stage;
    b.srcAccessMask = from.writes ? from.access : 0;
    b.dstStageMask = to.stage;
    b.dstAccessMask = to.access;
    b.oldLayout = from.layout;
    b.newLayout = to.layout;
    b.image = img.handle;
    VkImageAspectFlags aspect = img.desc.depthTarget ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    b.subresourceRange = {aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    img.use = use;
    return true;
}

constexpr VkQueryPipelineStatisticFlags kStats = VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT | VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT |
                                                 VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT | VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
}  // namespace

FrameGraph::FrameGraph(Device& dev) : dev_(dev) {
    for (Slot& s : slots_) {
        VkQueryPoolCreateInfo qi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qi.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qi.queryCount = kMaxPasses * 2;
        vkCheck(vkCreateQueryPool(dev_.handle(), &qi, nullptr, &s.time), "timestamp pool");
        if (!dev_.caps().pipelineStats) continue;
        qi.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        qi.queryCount = kMaxPasses;
        qi.pipelineStatistics = kStats;
        vkCheck(vkCreateQueryPool(dev_.handle(), &qi, nullptr, &s.stats), "statistics pool");
    }
}

FrameGraph::~FrameGraph() {
    for (Slot& s : slots_) {
        vkDestroyQueryPool(dev_.handle(), s.time, nullptr);
        if (s.stats) vkDestroyQueryPool(dev_.handle(), s.stats, nullptr);
    }
}

void FrameGraph::resolveSlot(Slot& s) {
    if (!s.pending) return;
    s.pending = false;
    timings_.clear();
    std::vector<uint64_t> t(s.names.size() * 2);
    if (t.empty()) return;
    vkGetQueryPoolResults(dev_.handle(), s.time, 0, static_cast<uint32_t>(t.size()), t.size() * 8, t.data(), 8, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    for (size_t i = 0; i < s.names.size(); ++i) {
        PassTiming p;
        p.name = s.names[i];
        p.ms = static_cast<double>(t[i * 2 + 1] - t[i * 2]) * dev_.caps().timestampNs * 1e-6;
        if (s.hasStats[i]) {
            uint64_t v[4] = {};
            vkGetQueryPoolResults(dev_.handle(), s.stats, static_cast<uint32_t>(i), 1, sizeof(v), v, sizeof(v), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
            p.primitives = v[0]; p.vsInvocations = v[1]; p.clippedPrims = v[2]; p.fsInvocations = v[3];
        }
        timings_.push_back(std::move(p));
    }
}

void FrameGraph::resolve() { resolveSlot(slots_[dev_.frameSlot()]); }

void FrameGraph::begin(VkCommandBuffer cmd) {
    cmd_ = cmd;
    ++frame_;
    Slot& s = slots_[dev_.frameSlot()];
    resolveSlot(s);
    s.names.clear();
    s.hasStats.clear();
    s.pending = true;
    vkResetQueryPool(dev_.handle(), s.time, 0, kMaxPasses * 2);
    if (s.stats) vkResetQueryPool(dev_.handle(), s.stats, 0, kMaxPasses);
    records_.clear();
}

void FrameGraph::pass(const char* name, uint32_t flags, const std::vector<ImgUse>& uses, const std::function<void(VkCommandBuffer)>& fn) {
    Slot& s = slots_[dev_.frameSlot()];
    const uint32_t id = static_cast<uint32_t>(s.names.size());
    if (id >= kMaxPasses) fatal("too many passes");

    std::vector<VkImageMemoryBarrier2> barriers;
    PassRecord rec;
    rec.name = name;
    rec.flags = flags;
    for (const ImgUse& u : uses) {
        VkImageMemoryBarrier2 b;
        if (u.image->passFrame != frame_) {
            u.image->passFrame = frame_;
            u.image->firstPass = static_cast<int>(id);
        }
        u.image->lastPass = static_cast<int>(id);
        (info(u.use).writes ? rec.writes : rec.reads).push_back(u.image->desc.name);
        if (makeBarrier(*u.image, u.use, b)) barriers.push_back(b);
    }
    records_.push_back(std::move(rec));

    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
                       VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = static_cast<uint32_t>(barriers.size());
    di.pImageMemoryBarriers = barriers.data();
    di.memoryBarrierCount = (flags & PassBuffers) ? 1 : 0;
    di.pMemoryBarriers = &mb;
    if (di.imageMemoryBarrierCount || di.memoryBarrierCount) vkCmdPipelineBarrier2(cmd_, &di);

    dev_.label(cmd_, name);
    vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, s.time, id * 2);
    const bool stats = (flags & PassGraphics) && s.stats;
    if (stats) vkCmdBeginQuery(cmd_, s.stats, id, 0);
    fn(cmd_);
    if (stats) vkCmdEndQuery(cmd_, s.stats, id);
    vkCmdWriteTimestamp2(cmd_, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, s.time, id * 2 + 1);
    dev_.endLabel(cmd_);
    s.names.push_back(name);
    s.hasStats.push_back(stats);
}

void FrameGraph::transition(VkCommandBuffer cmd, Image& img, Use use) {
    VkImageMemoryBarrier2 b;
    if (!makeBarrier(img, use, b)) return;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.imageMemoryBarrierCount = 1;
    di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cmd, &di);
}

void FrameGraph::colorBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    mb.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

void FrameGraph::computeBarrier(VkCommandBuffer cmd) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
    mb.dstStageMask |= VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT;
    mb.dstAccessMask |= VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT;
    VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    di.memoryBarrierCount = 1;
    di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &di);
}

const PassTiming* FrameGraph::find(const char* pass) const {
    for (const PassTiming& t : timings_) if (t.name == pass) return &t;
    return nullptr;
}
double FrameGraph::ms(const char* pass) const {
    const PassTiming* t = find(pass);
    return t ? t->ms : 0.0;
}

void beginRendering(VkCommandBuffer cmd, const std::vector<Attachment>& colors, const Attachment* depth, VkExtent2D ext) {
    auto fill = [](const Attachment& a, VkImageLayout layout) {
        VkRenderingAttachmentInfo i{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        i.imageView = a.image->attachment[a.layer * a.image->desc.mips + a.mip];
        i.imageLayout = layout;
        i.loadOp = a.load;
        i.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        i.clearValue = a.clear;
        return i;
    };
    std::vector<VkRenderingAttachmentInfo> c;
    for (const Attachment& a : colors) c.push_back(fill(a, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL));
    VkRenderingAttachmentInfo d{};
    if (depth) d = fill(*depth, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea = {{0, 0}, ext};
    ri.layerCount = 1;
    ri.colorAttachmentCount = static_cast<uint32_t>(c.size());
    ri.pColorAttachments = c.data();
    ri.pDepthAttachment = depth ? &d : nullptr;
    vkCmdBeginRendering(cmd, &ri);
    VkViewport vp{0, 0, static_cast<float>(ext.width), static_cast<float>(ext.height), 0, 1};
    VkRect2D sc{{0, 0}, ext};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
    vkCmdSetFrontFace(cmd, VK_FRONT_FACE_COUNTER_CLOCKWISE);
}

AliasReport analyseAliasing(const std::vector<const Image*>& images, uint32_t frame) {
    struct Block { VkDeviceSize off, size; int first, last; };
    std::vector<const Image*> sorted;
    AliasReport r;
    for (const Image* i : images)
        if (i->handle && !i->desc.persistent && i->passFrame == frame) sorted.push_back(i);
    std::sort(sorted.begin(), sorted.end(), [](const Image* a, const Image* b) { return a->bytes > b->bytes; });
    std::vector<Block> placed;
    for (const Image* i : sorted) {
        VkDeviceSize off = 0;
        for (bool moved = true; moved;) {  // lowest offset clear of every block alive at the same time
            moved = false;
            for (const Block& b : placed)
                if (i->firstPass <= b.last && i->lastPass >= b.first && off < b.off + b.size && off + i->bytes > b.off) { off = b.off + b.size; moved = true; }
        }
        placed.push_back({off, i->bytes, i->firstPass, i->lastPass});
        r.aliased = std::max(r.aliased, off + i->bytes);
        r.unaliased += i->bytes;
        ++r.images;
    }
    return r;
}

}  // namespace aether::rhi
