// Scripted camera shots and the glue between simulation and renderer. Every shot is a pure function of time,
// so a benchmark, a screenshot and a regression test all see exactly the same frames.
#pragma once
#include <string>
#include <vector>

#include "render/renderer.h"
#include "sim/heat.h"
#include "sim/weather.h"
#include "world/streaming.h"

namespace aether {

struct ShotInfo {
    const char* name;
    const char* what;
    WeatherState weather;
    int heat;
    float fovDeg;
};
const std::vector<ShotInfo>& shots();
const ShotInfo* findShot(const std::string& name);

struct CameraState {
    DVec3 position;
    Vec3 forward;
    Vec3 velocity;
    Traversal mode = Traversal::Driving;
    float groundZ = 0;
    // The player's vehicle, when the shot is a chase view.
    bool hasCar = false;
    int carArch = 0;
    DVec3 car;
    Vec3 carForward{0, 1, 0};
    float carRoll = 0;
};
CameraState shotCamera(const ShotInfo& s, double t);

// Everything the simulation contributes to a frame: patrol craft, searchlights, the player's car. `prev` is the
// camera one frame earlier, for motion vectors; the short form takes it from the script.
void directFrame(const ShotInfo& s, const CameraState& cam, const CameraState& prev, double t, float dt, const WeatherOutput& weather, FrameInput& out);
void directFrame(const ShotInfo& s, const CameraState& cam, double t, float dt, const WeatherOutput& weather, FrameInput& out);

// Fills in the paths the command line left empty. Files next to the executable win, so a copied folder just runs;
// otherwise the paths recorded at build time apply.
void findDataBeside(const char* exe, std::string& config, std::string& shaders);

}  // namespace aether
