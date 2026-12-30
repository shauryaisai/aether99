// aether_slice: headless renderer for the vertical slice. Renders scripted shots to PNG, benchmarks them and
// exports the tables the documentation is built from. For a window, build aether_viewer.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>

#include "app/director.h"
#include "app/png.h"

using namespace aether;

namespace {

struct Args {
    std::string shot = "boulevard", out = "out", tier = "high", config, bench, graph, adapter, shaders;
    uint32_t w = 1280, h = 720;
    float scale = 1.0f;
    int frames = 32, every = 0;
    double start = 2.0;
    uint32_t debugView = 0, texture = 512;
    int pickX = -1, pickY = -1;
    bool validation = false, dumpCVars = false, list = false, hdr10 = false;
    std::vector<std::pair<std::string, float>> set;
    std::vector<std::string> dump;
};

[[noreturn]] void usage(int code) {
    std::puts(
        "aether_slice [options]\n"
        "  --shot NAME|all      scripted camera (see --list)\n"
        "  --size WxH           output resolution (1280x720)\n"
        "  --scale S            internal resolution scale, TAA upsamples (1.0)\n"
        "  --frames N           frames per shot; the last one is written (32)\n"
        "  --every N            also write every Nth frame\n"
        "  --start T            simulation time of the first frame, seconds (2)\n"
        "  --tier NAME          ultra, high, medium or low from config/aether.ini\n"
        "  --set CVAR=VALUE     override one CVar, repeatable\n"
        "  --debug-view N       1 albedo 2 normal 3 roughness 4 reflection source 5 AO 6 reflections 7 puddles\n"
        "  --pick X,Y           print every render target at one output pixel of the last frame\n"
        "  --dump-image NAME    write a render target of the last frame as raw float32 (OUT/NAME.f32), repeatable\n"
        "  --bench FILE         write per-pass timings, cull counters and memory as JSON\n"
        "  --dump-graph FILE    write the frame graph and resource lifetimes as JSON\n"
        "  --dump-cvars         print every CVar as a markdown table\n"
        "  --validation         enable the Vulkan validation layer; any error fails the run\n"
        "  --adapter TEXT       pick a GPU by name\n"
        "  --out DIR            output directory (out)");
    std::exit(code);
}

Args parse(int argc, char** argv) {
    Args a;
    auto next = [&](int& i) -> std::string {
        if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", argv[i]); usage(2); }
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--shot") a.shot = next(i);
        else if (k == "--size") { if (std::sscanf(next(i).c_str(), "%ux%u", &a.w, &a.h) != 2 || a.w < 64 || a.h < 64) usage(2); }
        else if (k == "--scale") a.scale = std::clamp(std::strtof(next(i).c_str(), nullptr), 0.25f, 1.0f);
        else if (k == "--frames") a.frames = std::max(1, std::atoi(next(i).c_str()));
        else if (k == "--every") a.every = std::atoi(next(i).c_str());
        else if (k == "--start") a.start = std::atof(next(i).c_str());
        else if (k == "--tier") a.tier = next(i);
        else if (k == "--config") a.config = next(i);
        else if (k == "--set") {
            const std::string v = next(i);
            const size_t eq = v.find('=');
            if (eq == std::string::npos) usage(2);
            a.set.emplace_back(v.substr(0, eq), std::strtof(v.c_str() + eq + 1, nullptr));
        } else if (k == "--debug-view") a.debugView = static_cast<uint32_t>(std::atoi(next(i).c_str()));
        else if (k == "--texture-size") a.texture = static_cast<uint32_t>(std::atoi(next(i).c_str()));
        else if (k == "--pick") { if (std::sscanf(next(i).c_str(), "%d,%d", &a.pickX, &a.pickY) != 2) usage(2); }
        else if (k == "--bench") a.bench = next(i);
        else if (k == "--dump-image") a.dump.push_back(next(i));
        else if (k == "--dump-graph") a.graph = next(i);
        else if (k == "--dump-cvars") a.dumpCVars = true;
        else if (k == "--validation") a.validation = true;
        else if (k == "--hdr10") a.hdr10 = true;
        else if (k == "--adapter") a.adapter = next(i);
        else if (k == "--shaders") a.shaders = next(i);
        else if (k == "--out") a.out = next(i);
        else if (k == "--list") a.list = true;
        else usage(k == "--help" || k == "-h" ? 0 : 2);
    }
    return a;
}

std::string json(const std::string& s) {
    std::string r = "\"";
    for (char c : s) { if (c == '"' || c == '\\') r += '\\'; r += c; }
    return r + "\"";
}

struct PassAccum { std::string name; double ms = 0, worst = 0; uint64_t prims = 0, vs = 0, clipped = 0, fs = 0; int n = 0; };

struct ShotResult {
    std::string name;
    std::vector<PassAccum> passes;
    FrameStats stats;
    StreamStats stream;
    double wallMs = 0;
};

void writeBench(const std::string& path, const Args& a, const rhi::Device& dev, const Renderer& r, const std::vector<ShotResult>& res) {
    std::ofstream f(path);
    f << "{\n  \"device\": " << json(dev.caps().name) << ",\n  \"software\": " << (dev.caps().software ? "true" : "false")
      << ",\n  \"render\": [" << r.desc().renderW << ", " << r.desc().renderH << "],\n  \"output\": [" << a.w << ", " << a.h << "],\n  \"tier\": " << json(a.tier) << ",\n  \"shots\": [\n";
    static const char* views[AE_VIEW_COUNT] = {"main.early", "main.late", "planar0", "planar1", "csm0", "csm1", "csm2", "spot0", "spot1", "spot2", "spot3", "probe0", "probe1", "probe2", "probe3", "probe4", "probe5"};
    for (size_t i = 0; i < res.size(); ++i) {
        const ShotResult& s = res[i];
        f << "    {\"name\": " << json(s.name) << ", \"wall_ms\": " << s.wallMs << ", \"resident_instances\": " << s.stats.instances << ", \"cull_batches\": " << s.stats.batches
          << ", \"lights\": " << s.stats.lights << ", \"light_candidates\": " << s.stats.lightCandidates << ", \"spot_shadows\": " << s.stats.spotShadows << ", \"ev100\": " << s.stats.ev100
          << ",\n     \"streaming\": {\"wanted\": " << s.stream.wanted << ", \"resident\": " << s.stream.resident << ", \"bytes\": " << s.stream.residentBytes << "},\n     \"passes\": [";
        for (size_t k = 0; k < s.passes.size(); ++k) {
            const PassAccum& p = s.passes[k];
            const double n = std::max(p.n, 1);
            f << (k ? ",\n       " : "\n       ") << "{\"name\": " << json(p.name) << ", \"ms\": " << p.ms / n << ", \"worst_ms\": " << p.worst << ", \"primitives\": " << static_cast<double>(p.prims) / n
              << ", \"vs\": " << static_cast<double>(p.vs) / n << ", \"clipped\": " << static_cast<double>(p.clipped) / n << ", \"fs\": " << static_cast<double>(p.fs) / n << "}";
        }
        f << "],\n     \"views\": [";
        bool first = true;
        for (uint32_t v = 0; v < AE_VIEW_COUNT; ++v) {
            if (!(s.stats.activeViews & (1u << v))) continue;
            const gpu::GpuCullStats& c = s.stats.view[v];
            f << (first ? "\n       " : ",\n       ") << "{\"name\": " << json(views[v]) << ", \"tested\": " << c.tested << ", \"frustum\": " << c.frustum
              << ", \"small\": " << c.tiny << ", \"occluded\": " << c.occluded << ", \"visible\": " << c.visible << ", \"triangles\": " << c.triangles << ", \"draws\": " << c.draws << ", \"overflow\": " << c.overflow << "}";
            first = false;
        }
        f << "],\n     \"planes\": [";
        for (size_t k = 0; k < s.stats.planes.size(); ++k) {
            const PlaneGroup& p = s.stats.planes[k];
            f << (k ? ", " : "") << "{\"kind\": " << static_cast<int>(p.kind) << ", \"state\": " << json(planeRejectName(p.reject)) << ", \"distance\": " << p.distance << ", \"coverage\": " << p.coverage << ", \"cells\": " << p.rects.size() << "}";
        }
        f << "]}" << (i + 1 < res.size() ? "," : "") << "\n";
    }
    f << "  ],\n  \"memory\": [";
    bool first = true;
    for (const rhi::MemoryRecord& m : dev.memoryRecords()) {
        f << (first ? "\n    " : ",\n    ") << "{\"name\": " << json(m.name) << ", \"bytes\": " << m.bytes << ", \"image\": " << (m.image ? "true" : "false") << ", \"transient\": " << (m.transient ? "true" : "false") << ", \"host\": " << (m.hostVisible ? "true" : "false") << "}";
        first = false;
    }
    f << "\n  ]\n}\n";
}

void writeGraph(const std::string& path, Renderer& r) {
    std::ofstream f(path);
    f << "{\n  \"passes\": [";
    bool first = true;
    auto list = [&](const std::vector<std::string>& v) { f << "["; for (size_t i = 0; i < v.size(); ++i) f << (i ? ", " : "") << json(v[i]); f << "]"; };
    for (const rhi::PassRecord& p : r.graph().records()) {
        f << (first ? "\n    " : ",\n    ") << "{\"name\": " << json(p.name) << ", \"async\": " << ((p.flags & rhi::PassAsync) ? "true" : "false") << ", \"reads\": ";
        list(p.reads);
        f << ", \"writes\": ";
        list(p.writes);
        f << "}";
        first = false;
    }
    f << "\n  ],\n  \"images\": [";
    first = true;
    const auto images = r.images();
    for (const rhi::Image* i : images) {
        const bool used = i->passFrame == r.graph().frame();
        f << (first ? "\n    " : ",\n    ") << "{\"name\": " << json(i->desc.name) << ", \"format\": " << json(rhi::formatName(i->desc.format)) << ", \"size\": [" << i->desc.width << ", " << i->desc.height << ", " << i->desc.depth
          << "], \"mips\": " << i->desc.mips << ", \"layers\": " << i->desc.layers << ", \"bytes\": " << i->bytes << ", \"persistent\": " << (i->desc.persistent ? "true" : "false") << ", \"first\": " << (used ? i->firstPass : -1) << ", \"last\": " << (used ? i->lastPass : -1) << "}";
        first = false;
    }
    const rhi::AliasReport al = rhi::analyseAliasing(images, r.graph().frame());
    f << "\n  ],\n  \"aliasing\": {\"unaliased\": " << al.unaliased << ", \"aliased\": " << al.aliased << ", \"images\": " << al.images << "}\n}\n";
}

}  // namespace

int main(int argc, char** argv) {
    Args a = parse(argc, argv);
    findDataBeside(argv[0], a.config, a.shaders);
    if (a.list) {
        for (const ShotInfo& s : shots()) std::printf("%-10s %s\n", s.name, s.what);
        return 0;
    }
    if (a.dumpCVars) {
        std::puts("| CVar | Default | Range | Meaning |\n|---|---:|---|---|");
        for (const CVarInfo& c : cvarTable()) std::printf("| `%s` | %g | %g .. %g | %s |\n", c.name, static_cast<double>(c.def), static_cast<double>(c.lo), static_cast<double>(c.hi), c.help);
        return 0;
    }
    CVars cv;
    std::string ini;
    std::vector<std::string> errors;
    if (!loadTextFile(a.config, ini)) { std::fprintf(stderr, "cannot read %s\n", a.config.c_str()); return 2; }
    if (!applyIniSection(cv, ini, "tier." + a.tier, errors)) {
        for (const std::string& e : errors) std::fprintf(stderr, "config: %s\n", e.c_str());
        return 2;
    }
    for (const auto& [k, v] : a.set)
        if (!setCVar(cv, k, v)) { std::fprintf(stderr, "unknown cvar %s\n", k.c_str()); return 2; }

    rhi::Device::Options opt;
    opt.validation = a.validation;
    opt.adapter = a.adapter;
    opt.shaderDir = a.shaders;
    rhi::Device dev(opt);
    std::printf("device: %s%s\n", dev.caps().name.c_str(), dev.caps().software ? " (software: timings are not GPU timings)" : "");
    std::filesystem::create_directories(a.out);

    std::vector<ShotResult> results;
    std::unique_ptr<Renderer> renderer;
    for (const ShotInfo& s : shots()) {
        if (a.shot != "all" && a.shot != s.name) continue;
        renderer.reset();
        Renderer::Desc d;
        d.outputW = a.w;
        d.outputH = a.h;
        d.renderW = std::max(64u, static_cast<uint32_t>(static_cast<float>(a.w) * a.scale + 0.5f));
        d.renderH = std::max(36u, static_cast<uint32_t>(static_cast<float>(a.h) * a.scale + 0.5f));
        d.textureSize = a.texture;
        d.hdr10 = a.hdr10;
        renderer = std::make_unique<Renderer>(dev, d, cv);
        DamageJournal journal;
        StreamingManager stream({}, renderer->scene(), journal, 0);
        const Weather weather(s.weather);
        const float dt = 1.0f / 60.0f;
        ShotResult res;
        res.name = s.name;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < a.frames; ++i) {
            const double t = a.start + static_cast<double>(i) * static_cast<double>(dt);
            const CameraState cam = shotCamera(s, t);
            StreamView sv;
            sv.x = cam.position.x; sv.y = cam.position.y; sv.z = cam.position.z;
            sv.velocity = cam.velocity;
            sv.forward = cam.forward;
            sv.mode = cam.mode;
            VkCommandBuffer cmd = dev.beginFrame();
            if (i == 0) { stream.flush(sv); renderer->scene().uploadNow(); }
            else stream.update(sv, {static_cast<size_t>(cv.streamUploadKB) * 1024, static_cast<int>(cv.streamMaxInFlight), cv.streamHysteresis, 12.0f});
            FrameInput in;
            directFrame(s, cam, t, dt, weather.out(), in);
            in.debugView = a.debugView;
            in.instantFade = i == 0;
            renderer->render(cmd, in, cv);
            dev.endFrame();
            if (i >= std::min(4, a.frames - 1)) {
                for (const rhi::PassTiming& p : renderer->graph().timings()) {
                    PassAccum* q = nullptr;
                    for (PassAccum& x : res.passes) if (x.name == p.name) q = &x;
                    if (!q) { res.passes.push_back({}); q = &res.passes.back(); q->name = p.name; }
                    q->ms += p.ms; q->worst = std::max(q->worst, p.ms); q->prims += p.primitives; q->vs += p.vsInvocations; q->clipped += p.clippedPrims; q->fs += p.fsInvocations; ++q->n;
                }
            }
            const bool last = i + 1 == a.frames;
            if (last || (a.every > 0 && i % a.every == 0)) {
                char name[256];
                if (last) std::snprintf(name, sizeof(name), "%s/%s.png", a.out.c_str(), s.name);
                else std::snprintf(name, sizeof(name), "%s/%s_%04d.png", a.out.c_str(), s.name, i);
                if (!writePng(name, a.w, a.h, renderer->readLdr())) { std::fprintf(stderr, "cannot write %s\n", name); return 1; }
            }
        }
        for (const std::string& n : a.dump) {
            rhi::Image* img = renderer->image(n);
            if (!img) { std::fprintf(stderr, "no image named %s\n", n.c_str()); return 2; }
            const std::vector<float> px = renderer->readFloat(*img);
            std::ofstream(a.out + "/" + n + ".f32", std::ios::binary).write(reinterpret_cast<const char*>(px.data()), static_cast<std::streamsize>(px.size() * 4));
            std::printf("%s: %ux%u, %zu channels\n", n.c_str(), img->desc.width, img->desc.height, px.size() / (img->desc.width * img->desc.height));
        }
        if (a.pickX >= 0) {
            for (const char* n : {"gbuffer.base", "gbuffer.normal", "gbuffer.material", "gbuffer.emissive", "gbuffer.motion", "depth", "ao", "ssr", "scene.lit", "taa.history0", "taa.history1"}) {
                rhi::Image* img = renderer->image(n);
                const std::vector<float> px = renderer->readFloat(*img);
                const size_t w = img->desc.width, h = img->desc.height, ch = px.size() / (w * h);
                const size_t x = static_cast<size_t>(a.pickX) * w / a.w, y = static_cast<size_t>(a.pickY) * h / a.h;
                std::printf("%-18s", n);
                for (size_t c = 0; c < ch; ++c) std::printf(" %10.4f", static_cast<double>(px[(y * w + x) * ch + c]));
                std::printf("\n");
            }
        }
        res.wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / a.frames;
        res.stats = renderer->stats();
        res.stream = stream.stats();
        std::printf("%-10s %4d frames, %7.1f ms/frame wall, %u instances resident, EV100 %.2f\n", s.name, a.frames, res.wallMs, res.stats.instances, static_cast<double>(res.stats.ev100));
        results.push_back(std::move(res));
        dev.waitIdle();
    }
    if (results.empty()) { std::fprintf(stderr, "no shot named %s\n", a.shot.c_str()); return 2; }
    if (!a.bench.empty()) writeBench(a.bench, a, dev, *renderer, results);
    if (!a.graph.empty()) writeGraph(a.graph, *renderer);
    renderer.reset();
    if (dev.validationErrors()) { std::fprintf(stderr, "%u validation errors\n", dev.validationErrors()); return 1; }
    return 0;
}
