#include "app/director.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>

#include "core/rng.h"
#include "world/photometry.h"

namespace aether {

const std::vector<ShotInfo>& shots() {
    static const std::vector<ShotInfo> s = {
        {"boulevard", "Street-level drive up the wet hero boulevard under the mag-lev viaduct", WeatherState::AcidStorm, 0, 58},
        {"plaza", "Flooded plaza with the hologram monument, on foot", WeatherState::Drizzle, 0, 62},
        {"lobby", "Corporate atrium: polished floor, looking out to the flooded plaza", WeatherState::Drizzle, 0, 66},
        {"dock", "Orbital dock deck at 212 m, tether overhead", WeatherState::Clearing, 0, 64},
        {"skyline", "Hover pursuit altitude, canyon and smog layer", WeatherState::Overcast, 0, 66},
        {"trench", "Sub-level transit trench", WeatherState::Clearing, 0, 60},
        {"pursuit", "Heat 4: interceptors and searchlights over the boulevard", WeatherState::AcidStorm, 4, 62},
    };
    return s;
}
const ShotInfo* findShot(const std::string& name) {
    for (const ShotInfo& s : shots()) if (name == s.name) return &s;
    return nullptr;
}

// Centre of the widest gap between cars in the northbound middle lane, as an offset along the lane at t = 0.
// The player drives there at lane speed, so scripted runs never clip through traffic.
struct LaneSlot { float x, offset, speed, length; };
static const LaneSlot& playerSlot() {
    static const LaneSlot slot = [] {
        const CellPayload p = generateCell({}, {0, 0, CellKind::Traffic});
        LaneSlot best{39.7f, 0, 15.5f, 0};
        for (const InstanceGroup& g : p.groups) {
            if (!g.count || g.animDir.y < 0.5f || std::fabs(p.instances[g.first].position.x - 39.7f) > 0.2f || p.instances[g.first].position.z > 1.0f) continue;
            std::vector<float> y;
            for (uint32_t i = 0; i < g.count; ++i) y.push_back(p.instances[g.first + i].position.y - g.axisLo);
            std::sort(y.begin(), y.end());
            for (size_t i = 0; i < y.size(); ++i) {
                const float next = i + 1 < y.size() ? y[i + 1] : y[0] + g.length, gap = next - y[i];
                if (gap > best.length) best = {39.7f, y[i] + gap * 0.5f, g.speed, gap};
            }
        }
        return best;
    }();
    return slot;
}

CameraState shotCamera(const ShotInfo& s, double t) {
    CameraState c;
    const std::string n = s.name;
    const float ft = static_cast<float>(t);
    auto look = [](float yawDeg, float pitchDeg) {  // yaw 0 = +Y, positive turns towards +X
        const float y = radians(yawDeg), p = radians(pitchDeg);
        return Vec3{std::sin(y) * std::cos(p), std::cos(y) * std::cos(p), std::sin(p)};
    };
    if (n == "boulevard") {
        const LaneSlot& l = playerSlot();
        // Keep the run inside the first few blocks whatever the lane offset is.
        const double y = std::fmod(static_cast<double>(l.offset), 256.0) - 256.0 + static_cast<double>(l.speed) * t;
        c.hasCar = true;
        c.carArch = ArchCarGround;
        c.car = {static_cast<double>(l.x) + 0.12 * std::sin(t * 0.5), y + 3.4, 0};
        c.position = {c.car.x - 1.15, y - 4.1, 1.42};
        c.forward = look(5.5f + 0.7f * std::sin(ft * 0.6f), 4.0f);
        c.velocity = {0, l.speed, 0};
    } else if (n == "pursuit") {
        const float speed = 34.0f;  // hover car, skimming above street traffic
        const double y = -150.0 + static_cast<double>(speed) * t, sway = 1.6 * std::sin(t * 0.7);
        c.hasCar = true;
        c.carArch = ArchCarHover;
        c.car = {39.6 + sway, y + 7.6, 3.1 + 0.25 * std::sin(t * 1.3)};
        c.carForward = normalize(Vec3{static_cast<float>(1.6 * 0.7 * std::cos(t * 0.7)) / speed * 2.5f, 1, 0});
        c.carRoll = 0.22f * static_cast<float>(std::cos(t * 0.7));
        c.position = {39.0 + 0.6 * sway, y, 4.7};
        c.forward = look(1.5f + 1.2f * std::sin(ft * 0.7f), -1.5f);
        c.velocity = {0, speed, 0};
    } else if (n == "plaza") {
        c.position = {96.0 - 25.0 + 0.6 * t, 164.0 - 27.0, 1.25};
        c.forward = look(34.0f, 4.0f);
        c.velocity = {0.6f, 0, 0};
        c.mode = Traversal::OnFoot;
        c.groundZ = -0.45f;
    } else if (n == "lobby") {
        c.position = {80.0 - 2.0, 112.0 - 12.0 + 0.6 * t, 1.60};
        c.forward = look(6.0f, 1.0f);
        c.velocity = {0, 0.6f, 0};
        c.mode = Traversal::Interior;
        c.groundZ = 0.10f;
    } else if (n == "dock") {
        c.position = {208.0 - 3.0, 80.0 - 21.5 + 0.8 * t, 213.5};
        c.forward = look(9.0f, 4.0f);
        c.velocity = {0, 0.8f, 0};
        c.mode = Traversal::OnFoot;
        c.groundZ = 212.0f;
    } else if (n == "skyline") {
        c.position = {30.0, -40.0 + 38.0 * t, 92.0 + 4.0 * std::sin(t * 0.4)};
        c.forward = look(13.0f, -13.0f);
        c.velocity = {0, 38, 0};
        c.mode = Traversal::Hover;
    } else {
        c.position = {160.0 - 1.4, -30.0 + 9.0 * t, -16.1};  // between the mag-lev tracks
        c.forward = look(3.0f, 7.0f);
        c.velocity = {0, 9, 0};
        c.groundZ = -18.0f;
    }
    return c;
}

void directFrame(const ShotInfo& s, const CameraState& cam, double t, float dt, const WeatherOutput& weather, FrameInput& f) {
    directFrame(s, cam, shotCamera(s, t - static_cast<double>(dt)), t, dt, weather, f);
}

void directFrame(const ShotInfo& s, const CameraState& cam, const CameraState& prev, double t, float dt, const WeatherOutput& weather, FrameInput& f) {
    f.camera = cam.position;
    f.forward = cam.forward;
    f.fovY = 2.0f * std::atan(std::tan(radians(s.fovDeg) * 0.5f) * 9.0f / 16.0f * 1.25f);
    f.time = t;
    f.dt = dt;
    f.weather = weather;
    f.heat = static_cast<float>(s.heat) + (s.heat ? 0.35f : 0.0f);
    f.speedKmh = length(cam.velocity) * 3.6f;
    f.grip = tyreGrip(weather.wetness, weather.puddleLevel, length(cam.velocity));
    f.groundZ = cam.groundZ;
    f.trackPlayer = s.heat >= 3;
    f.objects.clear();
    f.lights.clear();

    const HeatResponse& r = heatResponse(s.heat);
    const float strobe = std::fmod(static_cast<float>(t) * r.strobeRate, 1.0f);
    // Interceptors weave above the player; each carries a gimballed searchlight up to the heat level's cap.
    for (int i = 0; i < r.interceptors; ++i) {
        const float ph = static_cast<float>(i) * 2.1f;
        auto place = [&](const CameraState& c, double at) {
            const float ft = static_cast<float>(at);
            return DVec3{c.position.x - 6.0 + static_cast<double>(9.0f * std::sin(ft * 0.6f + ph)), c.position.y + 24.0 + static_cast<double>(14.0f * static_cast<float>(i) + 5.0f * std::cos(ft * 0.45f + ph)),
                         9.5 + 2.5 * static_cast<double>(i) + 1.2 * std::sin(at * 0.8 + static_cast<double>(ph))};
        };
        const DVec3 p = place(cam, t), q = place(prev, t - static_cast<double>(dt));
        DynamicObject o;
        o.arch = ArchPatrolCraft;
        o.position = p;
        o.moved = {static_cast<float>(p.x - q.x), static_cast<float>(p.y - q.y), static_cast<float>(p.z - q.z)};
        const float roll = 0.18f * std::cos(static_cast<float>(t) * 0.6f + ph);
        o.rotation = quatAxisAngle({0, 0, 1}, kPi + 0.25f * std::sin(ph)) * quatAxisAngle({0, 1, 0}, roll);
        o.tint = {0.86f, 0.89f, 0.95f};
        o.emissive = 1.0f;
        o.wetness = weather.wetness;
        o.phase = 0.17f * static_cast<float>(i);
        f.objects.push_back(o);
        if (i < r.searchlights) {
            DynamicLight l;
            l.position = {p.x, p.y, p.z - 0.9};
            // Lead the target slightly and hunt around it, so the beam sweeps instead of locking on.
            const Vec3 aim{static_cast<float>(cam.position.x - p.x) + 3.0f * std::sin(static_cast<float>(t) * 1.1f + ph), static_cast<float>(cam.position.y - p.y) + 7.0f + 3.0f * std::cos(static_cast<float>(t) * 0.9f + ph), static_cast<float>(-p.z)};
            l.def.type = AE_LIGHT_SPOT;
            l.def.dir = normalize(aim);
            l.def.color = Vec3{0.90f, 0.95f, 1.0f} * 90000.0f;
            l.def.range = 110;
            l.def.cosInner = std::cos(radians(5.0f));
            l.def.cosOuter = std::cos(radians(7.5f));
            l.def.sourceRadius = 0.18f;
            l.def.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
            l.castShadow = true;
            l.priority = 6;
            f.lights.push_back(l);
        }
        // Alternating hazard strobes wash the canyon walls.
        DynamicLight b;
        b.position = {p.x, p.y, p.z + 0.8};
        const bool cool = (strobe < 0.5f) == ((i & 1) == 0);
        b.def.color = (cool ? Vec3{0.10f, 0.28f, 1.0f} : Vec3{1.0f, 0.10f, 0.16f}) * 2600.0f;
        b.def.range = 34;
        b.def.sourceRadius = 0.3f;
        b.def.flags = AE_LF_FOG;
        b.priority = 1.5f;
        f.lights.push_back(b);
    }
    // The player's vehicle and its headlights. In first-person shots the lights sit on an unseen bonnet.
    if (cam.mode == Traversal::Driving) {
        Vec3 fwd = normalize(Vec3{cam.forward.x, cam.forward.y, 0});
        DVec3 nose{cam.position.x + static_cast<double>(fwd.x * 1.2f), cam.position.y + static_cast<double>(fwd.y * 1.2f), static_cast<double>(cam.groundZ) + 0.68};
        float pitch = -0.045f;
        if (cam.hasCar) {
            const ArchInfo& info = archInfo(cam.carArch);
            DynamicObject o;
            o.arch = cam.carArch;
            o.position = cam.car;
            o.moved = {static_cast<float>(cam.car.x - prev.car.x), static_cast<float>(cam.car.y - prev.car.y), static_cast<float>(cam.car.z - prev.car.z)};
            o.rotation = quatAxisAngle({0, 0, 1}, std::atan2(-cam.carForward.x, cam.carForward.y)) * quatAxisAngle({0, 1, 0}, cam.carRoll);
            o.tint = {0.115f, 0.128f, 0.150f};  // graphite
            o.wetness = 1;
            o.phase = 0.31f;
            f.objects.push_back(o);
            fwd = cam.carForward;
            nose = {cam.car.x + static_cast<double>(fwd.x * (info.half.y + 0.1f)), cam.car.y + static_cast<double>(fwd.y * (info.half.y + 0.1f)), cam.car.z + static_cast<double>(info.center.z) - 0.1};
            if (cam.car.z > 1.0) pitch = -0.16f;
            DynamicLight tail;
            tail.position = {cam.car.x - static_cast<double>(fwd.x * (info.half.y + 0.12f)), cam.car.y - static_cast<double>(fwd.y * (info.half.y + 0.12f)), cam.car.z + static_cast<double>(info.center.z)};
            tail.def.type = AE_LIGHT_SPOT;
            tail.def.dir = normalize(Vec3{-fwd.x, -fwd.y, -0.25f});
            tail.def.cosInner = 0.75f;
            tail.def.cosOuter = 0.05f;
            tail.def.color = Vec3{1.0f, 0.045f, 0.03f} * 130.0f;
            tail.def.range = 9;
            tail.def.sourceRadius = 0.3f;
            tail.def.flags = AE_LF_VISIBLE_SOURCE | AE_LF_FOG;
            tail.priority = 3;
            f.lights.push_back(tail);
        }
        const Vec3 right = normalize(cross(fwd, {0, 0, 1}));
        for (float side : {-0.72f, 0.72f}) {
            DynamicLight h;
            h.position = {nose.x + static_cast<double>(right.x * side), nose.y + static_cast<double>(right.y * side), nose.z};
            h.def.type = AE_LIGHT_SPOT;
            h.def.dir = normalize(Vec3{fwd.x, fwd.y, pitch});
            h.def.color = Vec3{0.92f, 0.96f, 1.0f} * 5200.0f;
            h.def.range = 60;
            h.def.cosInner = 0.982f;
            h.def.cosOuter = 0.88f;
            h.def.sourceRadius = 0.08f;
            h.def.flags = AE_LF_FOG;
            h.def.fogScale = 0.35f;
            h.castShadow = side > 0;
            h.priority = 3;
            f.lights.push_back(h);
        }
    }
}

void findDataBeside(const char* exe, std::string& config, std::string& shaders) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path here = fs::path(exe ? exe : "").parent_path();
    if (config.empty()) {
        const fs::path p = here / "config" / "aether.ini";
        config = fs::exists(p, ec) ? p.string() : AETHER_SOURCE_DIR "/config/aether.ini";
    }
    if (shaders.empty() && !std::getenv("AETHER_SHADER_DIR") && fs::exists(here / "shaders" / "cull.spv", ec)) shaders = (here / "shaders").string();
}

}  // namespace aether
