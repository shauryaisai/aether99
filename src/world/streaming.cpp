#include "world/streaming.h"

#include <algorithm>
#include <cmath>

namespace aether {

// Columns: radius, camera height band, priority. Structure streams before props so silhouettes and
// collision arrive first; each traversal state trades street clutter for reach.
static const StreamingRules kRules[static_cast<int>(Traversal::Count)] = {
    // On foot: dense street level.
    {{{960, -100, 9000, 0.9f}, {384, -100, 9000, 0.4f}, {110, -100, 45, 1.3f}, {192, -30, 150, 1.0f}, {224, -30, 400, 1.2f}, {256, 4, 9000, 1.4f}, {300, -30, 260, 0.8f}}, 1.0f},
    // Driving: the same layers pulled forward along the velocity.
    {{{1152, -100, 9000, 0.9f}, {448, -100, 9000, 0.4f}, {110, -100, 45, 1.3f}, {208, -30, 150, 1.0f}, {224, -30, 400, 1.2f}, {256, 4, 9000, 1.4f}, {384, -30, 260, 0.8f}}, 2.5f},
    // Hover / aerial pursuit: long shell ring, roofs and lanes; the street layer drops out with altitude.
    {{{1728, -100, 9000, 0.7f}, {576, -100, 9000, 0.4f}, {64, -100, 45, 1.6f}, {144, -30, 150, 1.3f}, {288, -30, 400, 1.0f}, {448, 4, 9000, 0.9f}, {512, -30, 420, 0.8f}}, 3.0f},
    // Interior: the exterior shrinks to what a window or doorway can show, but never to nothing.
    {{{640, -100, 9000, 1.0f}, {256, -100, 9000, 0.5f}, {0, 0, 0, 1.0f}, {96, -30, 150, 1.0f}, {128, -30, 400, 1.2f}, {128, 4, 9000, 1.5f}, {256, -30, 260, 0.9f}}, 0.5f},
};

const StreamingRules& streamingRules(Traversal t) { return kRules[static_cast<int>(t)]; }

StreamingManager::StreamingManager(const WorldDesc& world, IStreamSink& sink, const DamageJournal& journal, int workers)
    : world_(world), sink_(sink), journal_(journal) {
    for (int i = 0; i < workers; ++i) threads_.emplace_back([this] { workerLoop(); });
}

StreamingManager::~StreamingManager() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        quit_ = true;
    }
    wake_.notify_all();
    for (std::thread& t : threads_) t.join();
}

void StreamingManager::workerLoop() {
    for (;;) {
        CellKey key;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this] { return quit_ || !jobs_.empty(); });
            if (quit_) return;
            key = jobs_.front();
            jobs_.pop_front();
        }
        auto payload = std::make_shared<CellPayload>(generateCell(world_, key));
        {
            std::lock_guard<std::mutex> lock(mutex_);
            finished_.push_back(std::move(payload));
        }
        done_.notify_all();
    }
}

void StreamingManager::collect() {
    std::vector<std::shared_ptr<CellPayload>> batch;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        batch.swap(finished_);
    }
    for (auto& p : batch) {
        --inFlight_;
        auto it = entries_.find(p->key);
        // Dropped while loading, or superseded by a second request for the same key.
        if (it == entries_.end() || it->second.state != State::Loading) continue;
        it->second.bytes = p->gpuBytes();
        it->second.payload = std::move(p);
        it->second.state = State::Ready;
    }
}

// Distance from the predicted path segment [p, p + v * lookahead] to the cell's square footprint.
float StreamingManager::cellDistance(CellKey key, const StreamView& v, float lookahead) const {
    const double span = key.kind == CellKind::Traffic ? kCellSize * kLaneRunCells : kCellSize;
    const double cx = key.x * static_cast<double>(kCellSize) + span * 0.5, cy = key.y * static_cast<double>(kCellSize) + span * 0.5;
    const double dx = v.velocity.x * lookahead, dy = v.velocity.y * lookahead;
    double best = 1e30;
    const int steps = (std::fabs(dx) + std::fabs(dy)) > 1.0 ? 4 : 0;
    for (int i = 0; i <= steps; ++i) {
        double t = steps ? static_cast<double>(i) / steps : 0.0;
        double ex = std::max(0.0, std::fabs(v.x + dx * t - cx) - span * 0.5);
        double ey = std::max(0.0, std::fabs(v.y + dy * t - cy) - span * 0.5);
        best = std::min(best, std::sqrt(ex * ex + ey * ey));
    }
    return static_cast<float>(best);
}

bool StreamingManager::isWanted(CellKey key, const StreamView& v) const {
    const StreamingRules& rules = streamingRules(v.mode);
    const LayerRule& r = rules.layer[static_cast<int>(key.kind)];
    return r.radius > 0 && v.z >= r.zMin && v.z <= r.zMax && cellDistance(key, v, rules.lookahead) <= r.radius;
}

void StreamingManager::gatherWanted(const StreamView& v, std::vector<Candidate>& out) const {
    const StreamingRules& rules = streamingRules(v.mode);
    for (int k = 0; k < static_cast<int>(CellKind::Count); ++k) {
        const LayerRule& r = rules.layer[k];
        if (r.radius <= 0 || v.z < r.zMin || v.z > r.zMax) continue;
        const CellKind kind = static_cast<CellKind>(k);
        const int step = kind == CellKind::Traffic ? kLaneRunCells : 1;
        const double dx = v.velocity.x * rules.lookahead, dy = v.velocity.y * rules.lookahead;
        auto lo = [&](double p, double d) { return static_cast<int>(std::floor((std::min(p, p + d) - r.radius) / (kCellSize * step))) - 1; };
        auto hi = [&](double p, double d) { return static_cast<int>(std::floor((std::max(p, p + d) + r.radius) / (kCellSize * step))) + 1; };
        for (int y = lo(v.y, dy); y <= hi(v.y, dy); ++y)
            for (int x = lo(v.x, dx); x <= hi(v.x, dx); ++x) {
                CellKey key{x * step, y * step, kind};
                float dist = cellDistance(key, v, rules.lookahead);
                if (dist > r.radius) continue;
                Vec3 c = cellOrigin(key);
                Vec3 to{static_cast<float>(c.x + 32 - v.x), static_cast<float>(c.y + 32 - v.y), 0};
                bool ahead = dot(to, v.forward) > 0 || dist < kCellSize;
                out.push_back({key, dist / r.radius * r.priority + (ahead ? 0.0f : 0.35f)});
            }
    }
    std::sort(out.begin(), out.end(), [](const Candidate& a, const Candidate& b) {
        if (a.score != b.score) return a.score < b.score;
        if (a.key.kind != b.key.kind) return a.key.kind < b.key.kind;
        return a.key.x != b.key.x ? a.key.x < b.key.x : a.key.y < b.key.y;
    });
}

void StreamingManager::update(const StreamView& view, const StreamBudget& budget) {
    stats_ = StreamStats{};
    collect();

    // Evict first so this frame's commits can reuse the space. A cell leaves only once it is outside the
    // load radius plus the hysteresis band, so standing on a boundary never thrashes.
    const StreamingRules& rules = streamingRules(view.mode);
    for (auto it = entries_.begin(); it != entries_.end();) {
        const LayerRule& r = rules.layer[static_cast<int>(it->first.kind)];
        float slack = budget.hysteresisCells * kCellSize;
        bool keep = r.radius > 0 && view.z >= r.zMin - budget.bandHysteresis && view.z <= r.zMax + budget.bandHysteresis &&
                    cellDistance(it->first, view, rules.lookahead) <= r.radius + slack;
        if (keep) { ++it; continue; }
        if (it->second.state == State::Resident) {
            sink_.release(it->first);
            ++stats_.evicted;
        }
        it = entries_.erase(it);  // in-flight results for this key are dropped in collect()
    }

    std::vector<Candidate> wanted;
    gatherWanted(view, wanted);
    stats_.wanted = static_cast<int>(wanted.size());

    // Issue generation jobs, nearest first.
    for (const Candidate& c : wanted) {
        if (entries_.count(c.key)) continue;
        if (inFlight_ >= budget.maxInFlight) { ++stats_.queued; continue; }
        entries_[c.key] = Entry{};
        ++inFlight_;
        if (threads_.empty()) {
            finished_.push_back(std::make_shared<CellPayload>(generateCell(world_, c.key)));
        } else {
            {
                std::lock_guard<std::mutex> lock(mutex_);
                jobs_.push_back(c.key);
            }
            wake_.notify_one();
        }
    }
    if (threads_.empty()) collect();

    // Commit under the upload budget. The first cell always goes through, so a cell larger than the
    // budget cannot block the queue for ever.
    for (const Candidate& c : wanted) {
        auto it = entries_.find(c.key);
        if (it == entries_.end() || it->second.state != State::Ready) continue;
        Entry& e = it->second;
        if (stats_.committed > 0 && stats_.bytesCommitted + e.bytes > budget.uploadBytes) { ++stats_.budgetStalls; break; }
        journal_.apply(*e.payload);
        if (!sink_.commit(e.payload)) { ++stats_.poolStalls; break; }
        e.payload.reset();
        e.state = State::Resident;
        stats_.bytesCommitted += e.bytes;
        ++stats_.committed;
    }
    for (const auto& [k, e] : entries_)
        if (e.state == State::Resident) { ++stats_.resident; stats_.residentBytes += e.bytes; }
    stats_.inFlight = inFlight_;
}

void StreamingManager::flush(const StreamView& view) {
    StreamBudget unlimited;
    unlimited.uploadBytes = ~size_t{0};
    unlimited.maxInFlight = 1 << 20;
    for (;;) {
        update(view, unlimited);
        if (stats_.poolStalls || (inFlight_ == 0 && stats_.queued == 0 && stats_.budgetStalls == 0)) {
            bool pending = false;
            for (const auto& [k, e] : entries_) pending |= e.state != State::Resident;
            if (!pending || stats_.poolStalls) return;
        }
        if (inFlight_ > 0 && !threads_.empty()) {
            std::unique_lock<std::mutex> lock(mutex_);
            done_.wait(lock, [this] { return !finished_.empty(); });
        }
    }
}

bool StreamingManager::isResident(CellKey key) const {
    auto it = entries_.find(key);
    return it != entries_.end() && it->second.state == State::Resident;
}

}  // namespace aether
