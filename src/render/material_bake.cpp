// Tileable detail textures, generated on the CPU at load. Stand-ins for scanned or authored sets; the
// channel layout and the mean-albedo normalisation are what real content has to follow.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>

#include "render/materials.h"

namespace aether {
namespace {

float fractf(float v) { return v - std::floor(v); }
float hash2(int x, int y, uint32_t seed) {
    uint32_t h = static_cast<uint32_t>(x) * 0x8da6b343u ^ static_cast<uint32_t>(y) * 0xd8163841u ^ seed * 0xcb1ab31fu;
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; h *= 0x27d4eb2du; h ^= h >> 16;
    return static_cast<float>(h >> 8) / 16777216.0f;
}
int wrap(int a, int m) { int r = a % m; return r < 0 ? r + m : r; }
float fade(float t) { return t * t * t * (t * (t * 6 - 15) + 10); }

float vnoise(float u, float v, int px, int py, uint32_t seed) {  // value noise with integer period
    float x = u * static_cast<float>(px), y = v * static_cast<float>(py);
    int xi = static_cast<int>(std::floor(x)), yi = static_cast<int>(std::floor(y));
    float fx = fade(x - static_cast<float>(xi)), fy = fade(y - static_cast<float>(yi));
    auto h = [&](int a, int b) { return hash2(wrap(xi + a, px), wrap(yi + b, py), seed); };
    return lerp(lerp(h(0, 0), h(1, 0), fx), lerp(h(0, 1), h(1, 1), fx), fy);
}
float fbm(float u, float v, int px, int py, int oct, uint32_t seed) {
    float s = 0, a = 0.5f, t = 0;
    for (int i = 0; i < oct; ++i) { s += a * vnoise(u, v, px << i, py << i, seed + static_cast<uint32_t>(i) * 101u); t += a; a *= 0.5f; }
    return s / t;
}
struct Cell { float f1, f2, id; };
Cell worley(float u, float v, int p, uint32_t seed) {
    float x = u * static_cast<float>(p), y = v * static_cast<float>(p);
    int xi = static_cast<int>(std::floor(x)), yi = static_cast<int>(std::floor(y));
    Cell c{9, 9, 0};
    for (int j = -1; j <= 1; ++j)
        for (int i = -1; i <= 1; ++i) {
            int a = wrap(xi + i, p), b = wrap(yi + j, p);
            float dx = static_cast<float>(xi + i) + 0.1f + 0.8f * hash2(a, b, seed) - x, dy = static_cast<float>(yi + j) + 0.1f + 0.8f * hash2(a, b, seed + 7) - y;
            float d = std::sqrt(dx * dx + dy * dy);
            if (d < c.f1) { c.f2 = c.f1; c.f1 = d; c.id = hash2(a, b, seed + 13); } else c.f2 = std::min(c.f2, d);
        }
    return c;
}

struct Texel { Vec3 albedo; float height, rough, cavity; };

Texel evalLayer(int layer, float u, float v) {
    Texel t{{0.5f, 0.5f, 0.5f}, 0.5f, 1, 1};
    auto grey = [&](float g) { t.albedo = {g, g, g}; };
    switch (layer) {
        case AE_TEX_ASPHALT: {
            Cell big = worley(u, v, 96, 1), small = worley(u, v, 210, 2);
            float stone = smoothstep(0.62f, 0.18f, big.f1), grit = smoothstep(0.6f, 0.2f, small.f1);
            float wear = fbm(u, v, 6, 6, 4, 3);
            float crackN = std::fabs(fbm(u, v, 4, 4, 5, 4) - 0.5f);
            float crack = smoothstep(0.012f, 0.003f, crackN) * smoothstep(0.45f, 0.65f, fbm(u, v, 3, 3, 2, 5));
            t.height = saturate(0.22f + 0.50f * stone * (0.6f + 0.4f * big.id) + 0.16f * grit + 0.10f * wear - 0.6f * crack);
            float a = lerp(0.34f, lerp(0.38f, 1.05f, big.id * big.id), stone * (0.35f + 0.65f * wear)) * (0.85f + 0.3f * grit) * (1 - 0.6f * crack);
            t.albedo = {a, a * lerp(1.0f, 0.97f, big.id), a * lerp(1.0f, 0.93f, big.id)};
            t.rough = lerp(1.06f, 0.88f, stone * wear);
            t.cavity = saturate(0.45f + 0.75f * t.height) * (1 - 0.5f * crack);
            break;
        }
        case AE_TEX_CONCRETE: {
            float n = fbm(u, v, 5, 5, 6, 11), fine = fbm(u, v, 64, 64, 3, 12);
            Cell pit = worley(u, v, 26, 13);
            float hole = pit.id > 0.72f ? smoothstep(0.16f, 0.07f, pit.f1) : 0.0f;
            float seam = std::fabs(fractf(v * 4.0f) - 0.5f) > 0.494f ? 1.0f : 0.0f;  // formwork boards
            t.height = saturate(0.55f + 0.30f * (n - 0.5f) + 0.12f * (fine - 0.5f) - 0.45f * hole - 0.18f * seam);
            grey(0.5f * (0.68f + 0.64f * n) * (0.93f + 0.14f * fine) * (1 - 0.35f * hole) * (1 - 0.25f * seam));
            t.albedo.z *= 0.98f;
            t.rough = 0.94f + 0.14f * fine;
            t.cavity = 1 - 0.6f * hole - 0.35f * seam;
            break;
        }
        case AE_TEX_METAL: {
            float brush = fbm(u, v, 4, 220, 3, 21), dent = fbm(u, v, 5, 5, 3, 22), smudge = fbm(u, v, 9, 9, 4, 23);
            float s1 = std::fabs(fbm(u, v, 3, 9, 2, 24) - 0.5f);
            float scratch = smoothstep(0.0022f, 0.0004f, s1) * smoothstep(0.5f, 0.7f, fbm(u, v, 12, 12, 2, 25));
            t.height = saturate(0.5f + 0.10f * (brush - 0.5f) + 0.55f * (dent - 0.5f) - 0.2f * scratch);
            grey(0.5f * (0.94f + 0.12f * smudge));
            t.rough = 0.80f + 0.22f * brush + 0.34f * (smudge - 0.35f) - 0.25f * scratch;
            t.cavity = 1 - 0.25f * scratch;
            break;
        }
        case AE_TEX_CARBON: {  // 2 x 2 twill, 24 tows per tile
            const float n = 24;
            float x = u * n, y = v * n;
            int xi = static_cast<int>(x), yi = static_cast<int>(y);
            bool over = ((xi + yi) & 3) < 2;
            float fx = fractf(x) - 0.5f, fy = fractf(y) - 0.5f;
            float across = over ? fx : fy, along = over ? fy : fx;
            float fibre = vnoise(over ? u : v, over ? v : u, 24 * 14, 24, 31);
            t.height = saturate(0.45f + 0.5f * std::sqrt(std::max(0.0f, 0.25f - across * across)) - 0.25f * along * along + 0.05f * fibre);
            grey(0.5f * (over ? 1.12f : 0.88f) * (0.85f + 0.3f * fibre));
            t.rough = over ? 0.92f : 1.08f;
            t.cavity = saturate(1.15f - 0.9f * (std::fabs(across) * 2) * (std::fabs(across) * 2));
            break;
        }
        case AE_TEX_PAVING: {  // running bond, 4 x 4 slabs per tile
            const float n = 4;
            float y = v * n;
            int row = static_cast<int>(y);
            float x = u * n + (row & 1 ? 0.5f : 0.0f);
            int col = wrap(static_cast<int>(std::floor(x)), 4);
            float ex = std::min(fractf(x), 1 - fractf(x)), ey = std::min(fractf(y), 1 - fractf(y));
            float chip = 0.010f * fbm(u, v, 40, 40, 3, 41);
            float e = std::min(ex, ey) - chip;
            float slab = smoothstep(0.004f, 0.016f, e);
            float id = hash2(col, row, 42), grain = fbm(u, v, 120, 120, 2, 43), stain = fbm(u, v, 5, 5, 4, 44);
            float tilt = (hash2(col, row, 45) - 0.5f) * (fractf(x) - 0.5f) + (hash2(col, row, 46) - 0.5f) * (fractf(y) - 0.5f);
            t.height = saturate(slab * (0.72f + 0.10f * id + 0.16f * tilt + 0.05f * (grain - 0.5f)));
            grey(lerp(0.20f, 0.5f * (0.72f + 0.56f * id) * (0.88f + 0.24f * grain) * (0.78f + 0.44f * stain), slab));
            t.rough = lerp(1.15f, 0.90f + 0.2f * grain, slab);
            t.cavity = lerp(0.35f, 1.0f, smoothstep(0.0f, 0.05f, e));
            break;
        }
        case AE_TEX_FABRIC: {
            float a = std::sin(u * 2 * kPi * 128) * std::sin(v * 2 * kPi * 128), fold = fbm(u, v, 4, 4, 3, 51), n = fbm(u, v, 30, 30, 3, 52);
            t.height = saturate(0.5f + 0.12f * a + 0.35f * (fold - 0.5f));
            grey(0.5f * (0.86f + 0.28f * n) * (0.96f + 0.08f * a));
            t.rough = 0.92f + 0.16f * n;
            t.cavity = 0.92f + 0.08f * a;
            break;
        }
        case AE_TEX_DECK: {  // welded plates with a raised lozenge tread
            const float n = 28;
            float x = u * n, y = v * n;
            int xi = static_cast<int>(x), yi = static_cast<int>(y);
            float fx = fractf(x) - 0.5f, fy = fractf(y) - 0.5f;
            if ((xi + yi) & 1) std::swap(fx, fy);
            float bar = smoothstep(0.02f, -0.02f, std::sqrt(fx * fx * 14 + fy * fy) - 0.40f);
            float px = std::fabs(fractf(u * 2) - 0.5f), py = std::fabs(fractf(v) - 0.5f);
            float seam = std::max(px, py) > 0.4955f ? 1.0f : 0.0f, wear = fbm(u, v, 6, 6, 4, 61);
            t.height = saturate(0.40f + 0.38f * bar + 0.08f * (wear - 0.5f) - 0.35f * seam);
            grey(0.5f * (0.80f + 0.4f * wear) * (0.94f + 0.14f * bar) * (1 - 0.5f * seam));
            t.rough = lerp(1.12f, 0.82f, bar * smoothstep(0.35f, 0.65f, wear));
            t.cavity = 1 - 0.6f * seam - 0.12f * (1 - bar);
            break;
        }
        case AE_TEX_WEATHER: {  // r soot, g oxide thickness, b drip streaks
            float soot = fbm(u, v, 5, 5, 6, 71), ox = fbm(u, v, 7, 7, 6, 72);
            float drip = fbm(u, v, 70, 3, 4, 73) * (0.5f + fbm(u, v, 9, 4, 3, 74));
            t.albedo = {saturate((soot - 0.25f) * 1.7f), saturate((ox - 0.22f) * 1.75f), saturate(drip * 1.3f - 0.15f)};
            break;
        }
        default: break;
    }
    return t;
}

uint8_t toSrgb8(float c) {
    c = saturate(c);
    float s = c <= 0.0031308f ? 12.92f * c : 1.055f * std::pow(c, 1 / 2.4f) - 0.055f;
    return static_cast<uint8_t>(s * 255.0f + 0.5f);
}
uint8_t unorm8(float c) { return static_cast<uint8_t>(saturate(c) * 255.0f + 0.5f); }

// Peak relief divided by tile size, which turns height differences into slopes.
constexpr float kRelief[AE_TEX_LAYERS] = {0.0060f, 0.0030f, 0.0025f, 0.0060f, 0.0045f, 0.0040f, 0.0040f, 0.0f};

}  // namespace

BakedTextures bakeMaterialTextures(uint32_t size, int threads) {
    BakedTextures out;
    out.size = size;
    out.mips = 1;
    while ((size >> out.mips) > 0) ++out.mips;
    out.albedo.resize(AE_TEX_LAYERS * out.mips);
    out.normal.resize(AE_TEX_LAYERS * out.mips);
    struct Lin { Vec3 a; float h; float sx, sy, r, c, var; };
    std::atomic<int> next{0};
    auto work = [&] {
        for (int layer; (layer = next.fetch_add(1)) < AE_TEX_LAYERS;) {
            const int n = static_cast<int>(size);
            std::vector<Texel> t(static_cast<size_t>(n) * static_cast<size_t>(n));
            Vec3 mean{0, 0, 0};
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    Texel& q = t[static_cast<size_t>(y * n + x)];
                    q = evalLayer(layer, (static_cast<float>(x) + 0.5f) / static_cast<float>(n), (static_cast<float>(y) + 0.5f) / static_cast<float>(n));
                    mean += q.albedo;
                }
            mean = mean / static_cast<float>(n * n);
            const float k = layer == AE_TEX_WEATHER ? 1.0f : 0.5f / std::max(0.2126f * mean.x + 0.7152f * mean.y + 0.0722f * mean.z, 1e-4f);
            std::vector<Lin> cur(t.size());
            for (int y = 0; y < n; ++y)
                for (int x = 0; x < n; ++x) {
                    const Texel& q = t[static_cast<size_t>(y * n + x)];
                    auto h = [&](int a, int b) { return t[static_cast<size_t>(wrap(y + b, n) * n + wrap(x + a, n))].height; };
                    // height difference over two texels, times relief per tile, times texels per tile
                    float s = kRelief[layer] * static_cast<float>(n) * 0.5f;
                    Lin& l = cur[static_cast<size_t>(y * n + x)];
                    l = {q.albedo * k, q.height, (h(-1, 0) - h(1, 0)) * s, (h(0, -1) - h(0, 1)) * s, q.rough, q.cavity, 0};
                    l.sx = std::clamp(l.sx, -1.0f, 1.0f);
                    l.sy = std::clamp(l.sy, -1.0f, 1.0f);
                    l.var = l.sx * l.sx + l.sy * l.sy;  // second moment, averaged down the chain
                }
            for (uint32_t m = 0; m < out.mips; ++m) {
                const size_t w = std::max(1u, size >> m);
                auto& a = out.albedo[static_cast<size_t>(layer) * out.mips + m];
                auto& b = out.normal[static_cast<size_t>(layer) * out.mips + m];
                a.resize(w * w * 4);
                b.resize(w * w * 4);
                for (size_t i = 0; i < w * w; ++i) {
                    const Lin& l = cur[i];
                    a[i * 4] = toSrgb8(l.a.x); a[i * 4 + 1] = toSrgb8(l.a.y); a[i * 4 + 2] = toSrgb8(l.a.z); a[i * 4 + 3] = unorm8(l.h);
                    b[i * 4] = static_cast<uint8_t>(std::lround(l.sx * 127.0f) + 128);
                    b[i * 4 + 1] = static_cast<uint8_t>(std::lround(l.sy * 127.0f) + 128);
                    // Slopes that averaged away become roughness: alpha^2 grows by twice the lost variance.
                    float lost = std::max(l.var - l.sx * l.sx - l.sy * l.sy, 0.0f), r = l.r * 0.7f;
                    float eff = std::pow(r * r * r * r + lost, 0.25f) / 0.7f;
                    b[i * 4 + 2] = unorm8(eff * 0.5f);
                    b[i * 4 + 3] = unorm8(l.c);
                }
                if (w == 1) break;
                const size_t hw = w / 2;
                std::vector<Lin> nxt(hw * hw);
                for (size_t y = 0; y < hw; ++y)
                    for (size_t x = 0; x < hw; ++x) {
                        Lin s{{0, 0, 0}, 0, 0, 0, 0, 0, 0};
                        for (size_t j = 0; j < 4; ++j) {
                            const Lin& q = cur[(y * 2 + (j >> 1)) * w + x * 2 + (j & 1)];
                            s.a += q.a * 0.25f; s.h += q.h * 0.25f; s.sx += q.sx * 0.25f; s.sy += q.sy * 0.25f; s.r += q.r * 0.25f; s.c += q.c * 0.25f; s.var += q.var * 0.25f;
                        }
                        nxt[y * hw + x] = s;
                    }
                cur = std::move(nxt);
            }
        }
    };
    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();
    return out;
}

// Void-and-cluster (Ulichney 1993) on a 64 x 64 torus.
std::vector<uint8_t> blueNoise64() {
    constexpr int N = 64, T = N * N;
    std::vector<float> lut(T);
    for (int y = 0; y < N; ++y)
        for (int x = 0; x < N; ++x) {
            float dx = static_cast<float>(std::min(x, N - x)), dy = static_cast<float>(std::min(y, N - y));
            lut[static_cast<size_t>(y * N + x)] = std::exp(-(dx * dx + dy * dy) / (2 * 1.5f * 1.5f));
        }
    std::vector<float> energy(T, 0.0f);
    std::vector<uint8_t> on(T, 0);
    auto add = [&](int p, float s) {
        int px = p % N, py = p / N;
        for (int y = 0; y < N; ++y)
            for (int x = 0; x < N; ++x) energy[static_cast<size_t>(y * N + x)] += s * lut[static_cast<size_t>(((y - py) & (N - 1)) * N + ((x - px) & (N - 1)))];
    };
    auto tightest = [&] { int b = -1; for (int i = 0; i < T; ++i) if (on[static_cast<size_t>(i)] && (b < 0 || energy[static_cast<size_t>(i)] > energy[static_cast<size_t>(b)])) b = i; return b; };
    auto largestVoid = [&] { int b = -1; for (int i = 0; i < T; ++i) if (!on[static_cast<size_t>(i)] && (b < 0 || energy[static_cast<size_t>(i)] < energy[static_cast<size_t>(b)])) b = i; return b; };
    const int seedCount = T / 10;
    for (int i = 0, k = 0; k < seedCount; ++i) {
        int p = static_cast<int>(hash2(i, 5, 91) * static_cast<float>(T)) % T;
        if (on[static_cast<size_t>(p)]) continue;
        on[static_cast<size_t>(p)] = 1;
        add(p, 1);
        ++k;
    }
    for (int it = 0; it < 400; ++it) {  // relax the seed pattern until it stops moving
        int c = tightest();
        on[static_cast<size_t>(c)] = 0; add(c, -1);
        int v = largestVoid();
        on[static_cast<size_t>(v)] = 1; add(v, 1);
        if (v == c) break;
    }
    std::vector<int> rank(T, 0);
    std::vector<uint8_t> seedOn = on;
    std::vector<float> seedEnergy = energy;
    for (int r = seedCount - 1; r >= 0; --r) { int c = tightest(); on[static_cast<size_t>(c)] = 0; add(c, -1); rank[static_cast<size_t>(c)] = r; }
    on = seedOn;
    energy = seedEnergy;
    for (int r = seedCount; r < T; ++r) { int v = largestVoid(); on[static_cast<size_t>(v)] = 1; add(v, 1); rank[static_cast<size_t>(v)] = r; }
    std::vector<uint8_t> out(T);
    for (int i = 0; i < T; ++i) out[static_cast<size_t>(i)] = static_cast<uint8_t>(rank[static_cast<size_t>(i)] * 256 / T);
    return out;
}

}  // namespace aether
