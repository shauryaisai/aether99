// Immediate-mode frame graph. Passes run in the order they are declared; each declares the images it
// touches, and the graph derives layout transitions and hazards, times the pass on the GPU, and records
// lifetimes. The pass table and VRAM/aliasing report in docs/01 are printed from this record.
#pragma once
#include <functional>
#include <initializer_list>
#include <string>
#include <vector>

#include "rhi/device.h"

namespace aether::rhi {

struct ImgUse { Image* image; Use use; };

enum PassFlags : uint32_t {
    PassNone = 0,
    PassBuffers = 1,     // consumes storage buffers written earlier in the frame
    PassGraphics = 2,    // collect pipeline statistics
    PassAsync = 4,       // candidate for the async compute queue (reported, not yet scheduled there)
};

struct PassTiming {
    std::string name;
    double ms = 0;
    uint64_t primitives = 0, vsInvocations = 0, clippedPrims = 0, fsInvocations = 0;
};
struct PassRecord {
    std::string name;
    uint32_t flags = 0;
    std::vector<std::string> reads, writes;
};

struct Attachment {
    Image* image = nullptr;
    VkAttachmentLoadOp load = VK_ATTACHMENT_LOAD_OP_LOAD;
    VkClearValue clear{};
    uint32_t mip = 0, layer = 0;
};

class FrameGraph {
public:
    explicit FrameGraph(Device& dev);
    ~FrameGraph();
    FrameGraph(const FrameGraph&) = delete;
    FrameGraph& operator=(const FrameGraph&) = delete;

    void begin(VkCommandBuffer cmd);
    void pass(const char* name, uint32_t flags, const std::vector<ImgUse>& uses, const std::function<void(VkCommandBuffer)>& fn);
    void transition(VkCommandBuffer cmd, Image& img, Use use);  // outside a pass (present, readback)

    // Results of the most recent frame that finished on the GPU. resolve() reads the current slot after a
    // device wait; begin() resolves the slot it is about to reuse.
    void resolve();
    const std::vector<PassTiming>& timings() const { return timings_; }
    double ms(const char* pass) const;
    const PassTiming* find(const char* pass) const;
    const std::vector<PassRecord>& records() const { return records_; }
    uint32_t frame() const { return frame_; }  // counts begin() calls; image lifetimes refer to it

    static void computeBarrier(VkCommandBuffer cmd);
    static void colorBarrier(VkCommandBuffer cmd);  // between rendering scopes that share attachments

private:
    static constexpr uint32_t kMaxPasses = 96;
    struct Slot {
        VkQueryPool time = VK_NULL_HANDLE, stats = VK_NULL_HANDLE;
        std::vector<std::string> names;
        std::vector<bool> hasStats;
        bool pending = false;
    };
    void resolveSlot(Slot& s);
    Device& dev_;
    Slot slots_[kFramesInFlight];
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    uint32_t frame_ = 0;
    std::vector<PassTiming> timings_;
    std::vector<PassRecord> records_;
};

void beginRendering(VkCommandBuffer cmd, const std::vector<Attachment>& colors, const Attachment* depth, VkExtent2D extent);
inline void endRendering(VkCommandBuffer cmd) { vkCmdEndRendering(cmd); }

// Greedy interval packing of the transient images used in frame `frame` of the graph.
struct AliasReport { VkDeviceSize unaliased = 0, aliased = 0; size_t images = 0; };
AliasReport analyseAliasing(const std::vector<const Image*>& images, uint32_t frame);

}  // namespace aether::rhi
