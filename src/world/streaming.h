// World streaming. Decides which cells should exist, generates them on worker threads and commits them to
// the GPU scene under a per-frame upload budget. Rules per traversal state are in streaming.cpp and docs/02.
#pragma once
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "world/damage.h"
#include "world/world.h"

namespace aether {

enum class Traversal : uint8_t { OnFoot, Driving, Hover, Interior, Count };

struct LayerRule {
    float radius;       // load radius, metres, measured to the cell's edge; 0 disables the layer
    float zMin, zMax;   // camera height band in which the layer is wanted
    float priority;     // lower streams first
};
struct StreamingRules {
    LayerRule layer[static_cast<int>(CellKind::Count)];
    float lookahead;    // seconds of velocity prediction
};
const StreamingRules& streamingRules(Traversal t);

struct StreamView {
    double x = 0, y = 0, z = 0;
    Vec3 velocity;
    Vec3 forward{0, 1, 0};
    Traversal mode = Traversal::OnFoot;
};

struct StreamBudget {
    size_t uploadBytes = 2u << 20;  // per update
    int maxInFlight = 24;
    float hysteresisCells = 1.0f;
    float bandHysteresis = 12.0f;   // metres of slack on the height bands
};

struct StreamStats {
    int wanted = 0, resident = 0, inFlight = 0, queued = 0;
    int committed = 0, evicted = 0, budgetStalls = 0, poolStalls = 0;  // this update
    size_t bytesCommitted = 0, residentBytes = 0;
};

// Receives finished cells. The renderer implements this; tests use a mock.
class IStreamSink {
public:
    virtual ~IStreamSink() = default;
    virtual bool commit(std::shared_ptr<CellPayload> payload) = 0;  // false = pool full, retried later
    virtual void release(CellKey key) = 0;
};

class StreamingManager {
public:
    // workers = 0 generates inline during update(), which makes offline renders deterministic.
    StreamingManager(const WorldDesc& world, IStreamSink& sink, const DamageJournal& journal, int workers);
    ~StreamingManager();
    StreamingManager(const StreamingManager&) = delete;
    StreamingManager& operator=(const StreamingManager&) = delete;

    void update(const StreamView& view, const StreamBudget& budget);
    void flush(const StreamView& view);  // blocks until everything wanted is resident
    const StreamStats& stats() const { return stats_; }
    bool isResident(CellKey key) const;
    bool isWanted(CellKey key, const StreamView& view) const;

private:
    enum class State : uint8_t { Loading, Ready, Resident };
    struct Entry {
        State state = State::Loading;
        std::shared_ptr<CellPayload> payload;
        size_t bytes = 0;
    };
    struct Candidate {
        CellKey key;
        float score;
    };
    void gatherWanted(const StreamView& view, std::vector<Candidate>& out) const;
    float cellDistance(CellKey key, const StreamView& view, float lookahead) const;
    void workerLoop();
    void collect();

    WorldDesc world_;
    IStreamSink& sink_;
    const DamageJournal& journal_;
    std::unordered_map<CellKey, Entry, CellKeyHash> entries_;
    StreamStats stats_;
    int inFlight_ = 0;

    std::mutex mutex_;
    std::condition_variable wake_, done_;
    std::deque<CellKey> jobs_;
    std::vector<std::shared_ptr<CellPayload>> finished_;
    std::vector<std::thread> threads_;
    bool quit_ = false;
};

}  // namespace aether
