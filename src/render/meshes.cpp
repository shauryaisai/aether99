#include "render/meshes.h"

#include <cmath>

#include "core/rng.h"

namespace aether {

namespace {

class Builder {
public:
    RawMesh m;
    uint8_t part = 0, limb = 0;
    uint32_t glow = 0;  // parts that emit light
    float ao = 1;

    // Stand-in quad for a small emitter of half extents h. See AE_LIMB_LENS for what the fields carry.
    void lens(Vec3 c, Vec3 h) {
        if (!(glow & (1u << part))) return;
        const uint8_t keep = limb;
        limb = static_cast<uint8_t>(AE_LIMB_LENS);
        const uint32_t i0 = push(c, {h.z, 0, 0}, {h.x, h.y});
        for (int k = 1; k < 4; ++k) push(c, {h.z, static_cast<float>(k), 0}, {h.x, h.y});
        idx(i0, i0 + 1, i0 + 2);
        idx(i0, i0 + 2, i0 + 3);
        limb = keep;
    }

    void tri(Vec3 a, Vec3 b, Vec3 c) {
        Vec3 n = normalize(cross(b - a, c - a));
        uint32_t i0 = push(a, n, {0, 0});
        push(b, n, {1, 0});
        push(c, n, {0, 1});
        idx(i0, i0 + 1, i0 + 2);
    }
    // a b c d counter-clockwise from outside; uv runs a(0,1) b(1,1) c(1,0) d(0,0).
    void quad(Vec3 a, Vec3 b, Vec3 c, Vec3 d) {
        Vec3 n = normalize(cross(b - a, d - a));
        quadN(a, b, c, d, n, n, n, n);
    }
    void quadN(Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 na, Vec3 nb, Vec3 nc, Vec3 nd) {
        uint32_t i0 = push(a, na, {0, 1});
        push(b, nb, {1, 1});
        push(c, nc, {1, 0});
        push(d, nd, {0, 0});
        idx(i0, i0 + 1, i0 + 2);
        idx(i0, i0 + 2, i0 + 3);
    }

    // Box with optional chamfer. The 24 face vertices keep face normals and the bevel strips share them, so
    // edges catch a highlight without extra vertices.
    void box(Vec3 c, Vec3 h, float bevel = 0, uint32_t skipFaces = 0) {
        static const Vec3 ax[3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
        uint32_t id[3][2][2][2];  // axis, side, u, v
        lens(c, h);
        for (int k = 0; k < 3; ++k)
            for (int s = 0; s < 2; ++s) {
                int u = (k + 1) % 3, v = (k + 2) % 3;
                float sg = s ? 1.0f : -1.0f;
                for (int iu = 0; iu < 2; ++iu)
                    for (int iv = 0; iv < 2; ++iv) {
                        Vec3 p = c;
                        p[k] += sg * h[k];
                        p[u] += (iu ? 1.0f : -1.0f) * (h[u] - bevel);
                        p[v] += (iv ? 1.0f : -1.0f) * (h[v] - bevel);
                        // Side faces get v along Z so signage and grilles stay upright.
                        Vec2 uv = k == 0 ? Vec2{s ? float(iu) : 1.0f - float(iu), 1.0f - float(iv)}
                                : k == 1 ? Vec2{s ? 1.0f - float(iv) : float(iv), 1.0f - float(iu)}
                                         : Vec2{float(iu), float(iv)};
                        id[k][s][iu][iv] = push(p, ax[k] * sg, uv);
                    }
                if (skipFaces & (1u << (k * 2 + s))) continue;
                uint32_t a = id[k][s][0][0], b = id[k][s][1][0], d = id[k][s][0][1], e = id[k][s][1][1];
                if (s) { idx(a, b, e); idx(a, e, d); } else { idx(a, e, b); idx(a, d, e); }
            }
        if (bevel <= 0) return;
        for (int k = 0; k < 3; ++k) {  // edges running along axis k join faces u and v
            int u = (k + 1) % 3, v = (k + 2) % 3;
            for (int su = 0; su < 2; ++su)
                for (int sv = 0; sv < 2; ++sv) {
                    // face u: its own (u', v') axes are (v, k); face v: (k, u)
                    uint32_t a = id[u][su][sv][0], b = id[u][su][sv][1];
                    uint32_t d = id[v][sv][0][su], e = id[v][sv][1][su];
                    if (su == sv) { idx(a, d, e); idx(a, e, b); } else { idx(a, e, d); idx(a, b, e); }
                }
        }
        for (int sx = 0; sx < 2; ++sx)
            for (int sy = 0; sy < 2; ++sy)
                for (int sz = 0; sz < 2; ++sz) {
                    uint32_t a = id[0][sx][sy][sz], b = id[1][sy][sz][sx], d = id[2][sz][sx][sy];
                    if ((sx + sy + sz) & 1) idx(a, b, d); else idx(a, d, b);
                }
    }

    void cylinder(Vec3 p0, Vec3 p1, float r0, float r1, int seg, bool cap0 = true, bool cap1 = true) {
        Vec3 w = normalize(p1 - p0);
        Vec3 u = normalize(cross(std::fabs(w.z) < 0.9f ? Vec3{0, 0, 1} : Vec3{1, 0, 0}, w)), v = cross(w, u);
        uint32_t base = static_cast<uint32_t>(m.v.size());
        float slope = (r0 - r1) / std::max(1e-5f, length(p1 - p0));
        for (int i = 0; i <= seg; ++i) {
            float a = 2 * kPi * static_cast<float>(i) / static_cast<float>(seg);
            Vec3 d = u * std::cos(a) + v * std::sin(a);
            Vec3 n = normalize(d + w * slope);
            push(p0 + d * r0, n, {static_cast<float>(i) / static_cast<float>(seg), 1});
            push(p1 + d * r1, n, {static_cast<float>(i) / static_cast<float>(seg), 0});
        }
        for (int i = 0; i < seg; ++i) {
            uint32_t a = base + static_cast<uint32_t>(i) * 2;
            idx(a, a + 2, a + 3);
            idx(a, a + 3, a + 1);
        }
        for (int e = 0; e < 2; ++e) {
            if (!(e ? cap1 : cap0)) continue;
            float r = e ? r1 : r0;
            if (r < 1e-4f) continue;
            Vec3 c = e ? p1 : p0, n = e ? w : -w;
            uint32_t b = push(c, n, {0.5f, 0.5f});
            for (int i = 0; i <= seg; ++i) {
                float a = 2 * kPi * static_cast<float>(i) / static_cast<float>(seg);
                push(c + (u * std::cos(a) + v * std::sin(a)) * r, n, {0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a)});
            }
            for (int i = 0; i < seg; ++i) {
                uint32_t a = b + 1 + static_cast<uint32_t>(i);
                if (e) idx(b, a, a + 1); else idx(b, a + 1, a);
            }
        }
    }

    void ellipsoid(Vec3 c, Vec3 r, int stacks, int slices) {
        uint32_t base = static_cast<uint32_t>(m.v.size());
        for (int j = 0; j <= stacks; ++j)
            for (int i = 0; i <= slices; ++i) {
                float t = kPi * static_cast<float>(j) / static_cast<float>(stacks), a = 2 * kPi * static_cast<float>(i) / static_cast<float>(slices);
                Vec3 d{std::sin(t) * std::cos(a), std::sin(t) * std::sin(a), std::cos(t)};
                push(c + d * r, normalize(Vec3{d.x / r.x, d.y / r.y, d.z / r.z}), {static_cast<float>(i) / static_cast<float>(slices), static_cast<float>(j) / static_cast<float>(stacks)});
            }
        uint32_t row = static_cast<uint32_t>(slices) + 1;
        for (int j = 0; j < stacks; ++j)
            for (int i = 0; i < slices; ++i) {
                uint32_t a = base + static_cast<uint32_t>(j) * row + static_cast<uint32_t>(i);
                if (j > 0) idx(a, a + row, a + 1);
                if (j < stacks - 1) idx(a + 1, a + row, a + row + 1);
            }
    }

    // Vehicle hull: stations along Y, a six-point half profile mirrored in X. Smooth along the length and
    // creased between panels.
    struct Station { float y, w, wc, zb, zs, zt; };
    void hull(const std::vector<Station>& st, uint8_t sill, uint8_t body, uint8_t glass, uint8_t roof) {
        auto pt = [&](const Station& s, int k) -> Vec3 {
            switch (k) {
                case 0: return {0, s.y, s.zb};
                case 1: return {s.w * 0.80f, s.y, s.zb};
                case 2: return {s.w, s.y, s.zb + (s.zs - s.zb) * 0.38f};
                case 3: return {s.w * 0.95f, s.y, s.zs};
                case 4: return {s.wc, s.y, s.zt};
                default: return {0, s.y, s.zt + 0.02f};
            }
        };
        const uint8_t parts[5] = {sill, sill, body, glass, roof};
        for (int side = 0; side < 2; ++side)
            for (int k = 0; k < 5; ++k) {
                part = parts[k];
                size_t n = st.size();
                std::vector<uint32_t> a(n), b(n);
                for (size_t i = 0; i < n; ++i) {
                    Vec3 p = pt(st[i], k), q = pt(st[i], k + 1);
                    Vec3 along = pt(st[std::min(i + 1, n - 1)], k) - pt(st[i > 0 ? i - 1 : 0], k) +
                                 pt(st[std::min(i + 1, n - 1)], k + 1) - pt(st[i > 0 ? i - 1 : 0], k + 1);
                    Vec3 nn = normalize(cross(along, q - p));
                    if (length(q - p) < 1e-4f) nn = {1, 0, 0};
                    if (side) { p.x = -p.x; q.x = -q.x; nn.x = -nn.x; }
                    a[i] = push(p, nn, {static_cast<float>(i) / static_cast<float>(n - 1), 1});
                    b[i] = push(q, nn, {static_cast<float>(i) / static_cast<float>(n - 1), 0});
                }
                for (size_t i = 0; i + 1 < n; ++i) {
                    if (side) { idx(a[i], b[i], b[i + 1]); idx(a[i], b[i + 1], a[i + 1]); }
                    else { idx(a[i], b[i + 1], b[i]); idx(a[i], a[i + 1], b[i + 1]); }
                }
            }
        part = body;
        for (int end = 0; end < 2; ++end) {  // nose and tail caps
            const Station& s = end ? st.back() : st.front();
            Vec3 ring[10];
            for (int k = 0; k < 6; ++k) ring[k] = pt(s, k);
            for (int k = 6; k < 10; ++k) { ring[k] = pt(s, 10 - k); ring[k].x = -ring[k].x; }
            for (int k = 1; k + 1 < 10; ++k) { if (end) tri(ring[0], ring[k + 1], ring[k]); else tri(ring[0], ring[k], ring[k + 1]); }
        }
    }

private:
    uint32_t push(Vec3 p, Vec3 n, Vec2 uv) {
        RawVertex v;
        v.p = p; v.n = n; v.uv = uv; v.part = part; v.limb = limb; v.ao = ao;
        m.v.push_back(v);
        return static_cast<uint32_t>(m.v.size() - 1);
    }
    void idx(uint32_t a, uint32_t b, uint32_t c) { m.i.push_back(a); m.i.push_back(b); m.i.push_back(c); }
};

constexpr uint32_t kNoBottom = 1u << 4;  // box face mask: -Z

void crowd(Builder& b, int lod, bool umbrella) {
    const int seg = lod == 0 ? 10 : (lod == 1 ? 6 : 4);
    const int st = lod == 0 ? 6 : (lod == 1 ? 4 : 3);
    // limb: 0 body, 1/2 legs, 3/4 arms. part: 0 cloth, 1 visor light, 2 umbrella canopy, 3 skin
    b.part = 0;
    if (lod < 3) {
        for (int s = 0; s < 2; ++s) {
            float x = s ? 0.095f : -0.095f;
            b.limb = static_cast<uint8_t>(1 + s);
            b.cylinder({x, 0, 0.05f}, {x, 0, 0.86f}, 0.055f, 0.085f, seg, false, false);
            if (lod < 2) b.box({x, 0.05f, 0.045f}, {0.05f, 0.13f, 0.045f}, 0.015f);
        }
        for (int s = 0; s < 2; ++s) {
            float x = s ? 0.245f : -0.245f;
            if (umbrella && s == 1) {  // raised arm holding the shaft
                b.limb = 0;
                b.cylinder({0.21f, 0.02f, 1.38f}, {0.27f, 0.20f, 1.16f}, 0.05f, 0.04f, seg, false, false);
                b.cylinder({0.27f, 0.20f, 1.16f}, {0.18f, 0.26f, 1.40f}, 0.04f, 0.035f, seg);
            } else {
                b.limb = static_cast<uint8_t>(3 + s);
                b.cylinder({x, 0, 0.82f}, {x * 0.92f, 0, 1.40f}, 0.04f, 0.055f, seg);
            }
        }
        b.limb = 0;
    } else {
        b.box({0, 0, 0.45f}, {0.16f, 0.10f, 0.45f}, 0, kNoBottom);
    }
    // Long coat: flared skirt, tapered torso, shoulders.
    b.cylinder({0, 0, 0.42f}, {0, 0, 1.02f}, 0.215f, 0.165f, seg, true, false);
    b.cylinder({0, 0, 1.02f}, {0, 0, 1.40f}, 0.165f, 0.215f, seg, false, false);
    b.cylinder({0, 0, 1.40f}, {0, 0, 1.51f}, 0.215f, 0.075f, seg, false, false);
    b.part = 3;
    b.ellipsoid({0, 0.01f, 1.64f}, {0.092f, 0.112f, 0.128f}, st, seg);
    if (lod < 2) {
        b.part = 0;
        b.ellipsoid({0, -0.02f, 1.665f}, {0.108f, 0.118f, 0.132f}, st, seg);  // hood
        b.part = 1;
        b.box({0, 0.118f, 1.655f}, {0.075f, 0.012f, 0.014f});
    }
    if (umbrella) {
        b.part = 4;
        if (lod < 2) b.cylinder({0.18f, 0.26f, 1.05f}, {0.10f, 0.12f, 2.16f}, 0.009f, 0.009f, 5);
        b.part = 2;
        int n = lod == 0 ? 12 : (lod == 1 ? 8 : 6);
        b.cylinder({0.08f, 0.10f, 1.98f}, {0.08f, 0.10f, 2.20f}, 0.60f, 0.03f, n, false, true);
        b.cylinder({0.08f, 0.10f, 1.975f}, {0.08f, 0.10f, 1.98f}, 0.58f, 0.60f, n, true, false);
    }
}

void car(Builder& b, int lod, bool hover) {
    using S = Builder::Station;
    // parts: 0 paint, 1 glass, 2 tail light, 3 head light, 4 trim, 5 underglow
    const float lift = hover ? 0.10f : 0.0f;
    std::vector<S> st;
    if (hover) {
        st = {{-2.35f, 0.88f, 0.70f, 0.34f, 0.86f, 0.93f}, {-1.95f, 1.00f, 0.72f, 0.24f, 0.92f, 1.10f},
              {-1.10f, 1.04f, 0.70f, 0.20f, 0.94f, 1.34f}, {-0.20f, 1.04f, 0.66f, 0.20f, 0.90f, 1.40f},
              {0.60f, 1.02f, 0.60f, 0.21f, 0.84f, 1.24f}, {1.35f, 0.96f, 0.62f, 0.24f, 0.74f, 0.88f},
              {2.05f, 0.80f, 0.55f, 0.32f, 0.60f, 0.66f}, {2.50f, 0.52f, 0.36f, 0.42f, 0.52f, 0.54f}};
    } else {
        st = {{-2.20f, 0.84f, 0.66f, 0.36f, 0.88f, 0.96f}, {-1.85f, 0.92f, 0.68f, 0.24f, 0.93f, 1.12f},
              {-1.00f, 0.94f, 0.66f, 0.18f, 0.93f, 1.33f}, {-0.10f, 0.94f, 0.62f, 0.18f, 0.89f, 1.36f},
              {0.70f, 0.93f, 0.58f, 0.18f, 0.84f, 1.14f}, {1.35f, 0.91f, 0.64f, 0.20f, 0.77f, 0.86f},
              {1.95f, 0.84f, 0.60f, 0.27f, 0.66f, 0.70f}, {2.30f, 0.68f, 0.48f, 0.36f, 0.56f, 0.58f}};
    }
    if (lod >= 1) st = {st[0], st[2], st[4], st[5], st[7]};
    if (lod >= 2) st = {st[0], st[1], st[3], st[4]};
    for (S& s : st) { s.zb += lift; s.zs += lift; s.zt += lift; }
    b.hull(st, 4, 0, 1, 1);
    const float rear = st.front().y, front = st.back().y;
    b.part = 2;
    b.box({0, rear - 0.015f, 0.80f + lift}, {0.78f, 0.025f, 0.030f});  // full-width tail bar
    if (lod < 2)
        for (float s : {-1.0f, 1.0f}) b.box({s * 0.72f, rear - 0.012f, 0.70f + lift}, {0.045f, 0.022f, 0.085f});
    // Tailgate relief: a dark diffuser with strakes and an ID panel, so the rear is not one flat reflector.
    b.part = 4;
    b.box({0, rear - 0.010f, 0.455f + lift}, {0.76f, 0.030f, 0.085f});
    if (lod < 2) {
        b.box({0, rear - 0.004f, 0.645f + lift}, {0.27f, 0.012f, 0.052f});
        b.box({0, rear - 0.006f, 0.895f + lift}, {0.70f, 0.030f, 0.012f});
    }
    if (lod == 0)
        for (float x : {-0.52f, -0.18f, 0.18f, 0.52f}) b.box({x, rear - 0.055f, 0.435f + lift}, {0.012f, 0.045f, 0.080f});
    b.part = 3;
    for (float s : {-1.0f, 1.0f}) b.box({s * (hover ? 0.36f : 0.46f), front - 0.10f, (hover ? 0.50f : 0.52f) + lift}, {0.15f, 0.115f, 0.022f});
    if (hover) {
        for (float s : {-1.0f, 1.0f})
            for (float y : {-1.55f, 1.05f}) {
                b.part = 4;
                b.box({s * 1.12f, y, 0.42f + lift}, {0.17f, 0.52f, 0.13f}, lod < 2 ? 0.05f : 0.0f);
                b.part = 5;
                b.box({s * 1.12f, y, 0.285f + lift}, {0.11f, 0.42f, 0.012f});
            }
        if (lod < 2) {
            b.part = 4;
            b.box({0, rear + 0.20f, 1.12f + lift}, {0.86f, 0.13f, 0.016f});
        }
    } else {
        b.part = 4;
        const int seg = lod == 0 ? 16 : (lod == 1 ? 10 : 6);
        for (float s : {-1.0f, 1.0f})
            for (float y : {-1.42f, 1.38f}) b.cylinder({s * 0.74f, y, 0.335f}, {s * 0.965f, y, 0.335f}, 0.335f, 0.32f, seg);
        if (lod == 0) {
            b.part = 5;
            for (float s : {-1.0f, 1.0f})
                for (float y : {-1.42f, 1.38f}) b.cylinder({s * 0.966f, y, 0.335f}, {s * 0.972f, y, 0.335f}, 0.215f, 0.20f, seg);
        }
    }
}

void truck(Builder& b, int lod) {
    const float bev = lod == 0 ? 0.12f : 0.0f;
    b.part = 0;
    b.box({0, -1.1f, 1.78f}, {1.38f, 4.1f, 1.32f}, bev);
    b.part = 4;
    b.box({0, -0.4f, 0.42f}, {1.18f, 4.6f, 0.16f}, bev * 0.4f);
    b.part = 0;
    using S = Builder::Station;
    std::vector<S> st = {{3.05f, 1.28f, 1.05f, 0.40f, 1.70f, 2.75f}, {3.9f, 1.28f, 1.02f, 0.40f, 1.62f, 2.66f},
                         {4.8f, 1.20f, 0.92f, 0.44f, 1.45f, 1.95f}, {5.45f, 0.98f, 0.70f, 0.55f, 1.15f, 1.28f}};
    b.hull(st, 4, 0, 1, 0);
    b.part = 2;
    for (float s : {-1.0f, 1.0f}) b.box({s * 1.18f, -5.215f, 1.75f}, {0.055f, 0.02f, 0.95f});
    b.box({0, -5.215f, 0.62f}, {1.1f, 0.02f, 0.035f});
    b.part = 3;
    for (float s : {-1.0f, 1.0f}) b.box({s * 0.62f, 5.36f, 0.95f}, {0.20f, 0.13f, 0.04f});
    for (float s : {-1.0f, 1.0f})
        for (float y : {-3.9f, -0.6f, 2.8f}) {
            b.part = 4;
            b.box({s * 1.48f, y, 0.52f}, {0.22f, 0.95f, 0.20f}, bev * 0.5f);
            b.part = 5;
            b.box({s * 1.48f, y, 0.305f}, {0.15f, 0.82f, 0.015f});
        }
    if (lod < 2) {  // cargo ribs and running lights
        b.part = 4;
        for (float y = -4.6f; y < 3.0f; y += 1.5f)
            for (float s : {-1.0f, 1.0f}) b.box({s * 1.40f, y, 1.78f}, {0.025f, 0.05f, 1.2f});
        b.part = 3;
        for (float s : {-1.0f, 1.0f}) b.box({s * 1.385f, -1.1f, 3.03f}, {0.02f, 3.9f, 0.018f});
    }
}

void maglev(Builder& b, int lod) {
    using S = Builder::Station;
    std::vector<S> st = {{-11.0f, 1.44f, 1.06f, 0.25f, 1.75f, 3.25f}, {-10.2f, 1.50f, 1.16f, 0.10f, 1.80f, 3.38f},
                         {10.2f, 1.50f, 1.16f, 0.10f, 1.80f, 3.38f}, {11.0f, 1.44f, 1.06f, 0.25f, 1.75f, 3.25f}};
    b.hull(st, 4, 0, 1, 0);
    b.part = 2;
    b.box({0, -11.03f, 0.95f}, {1.2f, 0.03f, 0.05f});
    b.part = 3;
    b.box({0, 11.03f, 0.95f}, {0.9f, 0.03f, 0.03f});
    b.part = 5;  // beltline accent
    for (float s : {-1.0f, 1.0f}) b.box({s * 1.497f, 0, 1.16f}, {0.012f, 10.0f, 0.025f});
    if (lod < 2) {
        b.part = 4;
        for (float y = -9.0f; y <= 9.01f; y += lod == 0 ? 4.5f : 9.0f)
            for (float s : {-1.0f, 1.0f}) b.box({s * 1.47f, y, 1.3f}, {0.05f, 0.62f, 1.05f});
    }
}

void barrier(Builder& b, int lod, int stage) {
    Rng r(0xC0FEu + static_cast<uint64_t>(stage));
    auto profile = [&](float y0, float y1, float topZ, Vec3 shift, float lean) {
        // Splayed-base concrete section, extruded along Y.
        const float px[4] = {0.31f, 0.27f, 0.12f, 0.085f}, pz[4] = {0.0f, 0.09f, 0.36f, 1.0f};
        auto pt = [&](int k, float sg, float y) {
            float z = std::min(pz[k], topZ);
            return Vec3{sg * px[k] + z * lean, y, z} + shift;
        };
        for (int k = 0; k < 3; ++k) {
            b.quad(pt(k, 1, y0), pt(k, 1, y1), pt(k + 1, 1, y1), pt(k + 1, 1, y0));
            b.quad(pt(k, -1, y1), pt(k, -1, y0), pt(k + 1, -1, y0), pt(k + 1, -1, y1));
            b.quad(pt(k, -1, y0), pt(k, 1, y0), pt(k + 1, 1, y0), pt(k + 1, -1, y0));
            b.quad(pt(k, 1, y1), pt(k, -1, y1), pt(k + 1, -1, y1), pt(k + 1, 1, y1));
        }
        b.quad(pt(3, 1, y0), pt(3, 1, y1), pt(3, -1, y1), pt(3, -1, y0));
    };
    b.part = 0;
    if (stage == 0) {
        profile(-1.45f, 1.45f, 1.0f, {}, 0);
        b.part = 1;
        if (lod == 0) {
            for (float s : {-1.0f, 1.0f}) b.box({s * 0.101f, 0, 0.80f}, {0.012f, 1.2f, 0.022f});
        } else {
            b.quad({0.113f, -1.2f, 0.778f}, {0.113f, 1.2f, 0.778f}, {0.113f, 1.2f, 0.822f}, {0.113f, -1.2f, 0.822f});
            b.quad({-0.113f, 1.2f, 0.778f}, {-0.113f, -1.2f, 0.778f}, {-0.113f, -1.2f, 0.822f}, {-0.113f, 1.2f, 0.822f});
        }
    } else if (stage == 1) {
        profile(-1.45f, -0.30f, 1.0f, {0.02f, 0, 0}, 0.05f);
        profile(0.42f, 1.45f, 0.86f, {-0.05f, 0.04f, 0}, -0.10f);
        profile(-0.30f, 0.42f, 0.42f, {}, 0);
    }
    if (stage > 0) {  // spalled chunks and exposed rebar
        int n = stage == 1 ? 7 : 16;
        if (lod > 0) n /= 2;
        for (int i = 0; i < n; ++i) {
            float s = r.range(0.06f, stage == 1 ? 0.13f : 0.24f);
            float z = stage == 1 ? s * 0.7f : r.range(s * 0.6f, 0.34f);
            const Vec3 at{r.range(-0.42f, 0.42f) * (stage == 1 ? 1.0f : 1.6f), r.range(-1.3f, 1.3f), z};
            b.box(at, {s, s * r.range(0.6f, 1.2f), s * 0.6f}, s * 0.25f);
        }
        b.part = 2;
        if (lod == 0)
            for (int i = 0; i < 4; ++i) {
                float y = r.range(-0.25f, 0.35f), x = r.range(-0.08f, 0.08f);
                b.cylinder({x, y, 0.10f}, {x + r.range(-0.15f, 0.15f), y + r.range(-0.2f, 0.2f), 0.68f}, 0.010f, 0.010f, 5);
            }
    }
}

void kiosk(Builder& b, int lod, int stage) {
    const float bev = lod == 0 ? 0.035f : 0;
    // parts: 0 shell, 1 lit front, 2 trim, 3 sign strip
    if (stage < 2) {
        float lean = stage == 1 ? 0.10f : 0.0f;
        b.part = 0;
        b.box({0, 0.45f, 1.3f}, {1.3f, 0.45f, 1.3f}, bev);
        b.box({0, -0.20f, 0.5f}, {1.3f, 0.30f, 0.5f}, bev);
        b.part = 2;
        b.box({0, -0.25f, 1.03f}, {1.36f, 0.38f, 0.03f});
        b.box({0, -0.05f, 2.72f - lean}, {1.42f, 0.98f, 0.07f}, bev);
        b.part = 1;
        b.box({stage == 1 ? 0.35f : 0.0f, -0.012f, 1.72f}, {stage == 1 ? 0.75f : 1.18f, 0.012f, 0.52f});
        b.part = 3;
        b.box({0, -1.03f, 2.72f - lean}, {1.30f, 0.012f, 0.055f});
        if (stage == 1) {
            b.part = 0;
            Rng r(77);
            for (int i = 0; i < 8; ++i) {
                float s = r.range(0.05f, 0.14f);
                b.box({r.range(-1.5f, 1.5f), r.range(-1.2f, -0.6f), s * 0.7f}, {s, s, s * 0.6f}, s * 0.2f);
            }
        }
    } else {
        Rng r(78);
        for (int i = 0; i < (lod ? 9 : 18); ++i) {
            b.part = static_cast<uint8_t>(i % 5 == 0 ? 2 : 0);
            float s = r.range(0.12f, 0.42f);
            const Vec3 at{r.range(-1.3f, 1.3f), r.range(-1.0f, 1.0f), r.range(0.05f, 0.4f) + s * 0.2f};
            b.box(at, {s, s * r.range(0.4f, 1.1f), s * 0.35f}, s * 0.1f);
        }
    }
}

}  // namespace

int meshLodCount(int a) {
    switch (a) {
        case ArchCrowdA: case ArchCrowdUmbrella: return 4;
        case ArchCarGround: case ArchCarHover: case ArchTruckHover: case ArchMaglev:
        case ArchHvac: case ArchStreetLamp: case ArchPylon: case ArchNeonTube: case ArchPipe:
        case ArchGuardrail: case ArchDrone: case ArchPatrolCraft: case ArchSkybridge: return 3;
        case ArchBarrier: case ArchBarrierDamaged: case ArchBarrierRubble: case ArchKiosk: case ArchKioskDamaged: case ArchKioskRubble:
        case ArchRailBeam: case ArchVent: case ArchAntenna: case ArchTether: case ArchAwning: case ArchDebrisCan:
        case ArchSignBlade: case ArchSignWall: return 2;
        default: return 1;
    }
}

RawMesh buildMesh(int arch, int lod, uint32_t emissiveParts) {
    Builder b;
    b.glow = emissiveParts;
    const float bev = lod == 0 ? 1.0f : 0.0f;
    switch (arch) {
        case ArchAsphalt: case ArchPlaza: case ArchDockDeck: case ArchLobbyFloor:
            b.quad({-0.5f, -0.5f, 0}, {0.5f, -0.5f, 0}, {0.5f, 0.5f, 0}, {-0.5f, 0.5f, 0});
            break;
        case ArchSidewalk: case ArchTowerConcrete: case ArchTowerGlass: case ArchTowerIndustrial: case ArchPodium:
            b.box({0, 0, 0.5f}, {0.5f, 0.5f, 0.5f}, 0, kNoBottom);
            break;
        case ArchLedge: case ArchRetainingWall: case ArchPanel: case ArchLightPanel:
            b.box({0, 0, 0.5f}, {0.5f, 0.5f, 0.5f});
            break;
        case ArchPylon: {
            const int seg = lod == 0 ? 8 : 4;
            b.part = 0;
            b.cylinder({0, 0, 0}, {0, 0, 0.7f}, 1.05f, 1.0f, seg);
            b.cylinder({0, 0, 0.7f}, {0, 0, 11.6f}, 0.78f, 0.52f, seg, false, false);
            b.box({0, 0, 12.55f}, {4.9f, 0.62f, 0.42f}, 0.12f * bev);
            for (float s : {-1.0f, 1.0f}) {
                b.cylinder({s * 0.3f, 0, 10.2f}, {s * 3.4f, 0, 12.3f}, 0.24f, 0.18f, seg);
                b.box({s * 3.4f, 0, 13.25f}, {0.42f, 0.42f, 0.42f}, 0.06f * bev);
            }
            b.part = 1;
            for (float s : {-1.0f, 1.0f}) b.box({0, s * 0.735f, 4.2f}, {0.035f, 0.02f, 2.6f});
            b.box({0, 0, 12.10f}, {4.4f, 0.05f, 0.022f});
            if (lod < 2) {
                b.part = 2;
                b.cylinder({0.62f, 0.45f, 0.2f}, {0.42f, 0.34f, 12.0f}, 0.07f, 0.07f, 6, false, false);
                b.box({0, 0, 2.4f}, {0.86f, 0.86f, 0.06f});
                b.box({0, 0, 7.6f}, {0.70f, 0.70f, 0.06f});
            }
            break;
        }
        case ArchRailBeam:
            b.part = 0;
            b.box({0, 0, 0.45f}, {0.50f, 16, 0.45f}, 0.05f * bev);
            b.box({0, 0, 0.98f}, {0.90f, 16, 0.10f});
            b.box({0, 0, -0.06f}, {0.72f, 16, 0.08f});
            b.part = 1;
            for (float s : {-1.0f, 1.0f}) b.box({s * 0.915f, 0, 0.98f}, {0.012f, 16, 0.022f});
            if (lod == 0) {
                b.part = 0;
                for (float y = -14; y < 15; y += 4)
                    for (float s : {-1.0f, 1.0f}) b.box({s * 0.62f, y, 0.45f}, {0.13f, 0.09f, 0.42f});
            }
            break;
        case ArchSkybridge:
            b.part = 0;
            b.box({0, 0, 0.15f}, {21, 2.45f, 0.25f}, 0.06f * bev);
            b.box({0, 0, 5.1f}, {21, 2.35f, 0.18f}, 0.06f * bev);
            for (float x = -20; x <= 20.1f; x += lod == 0 ? 4.0f : (lod == 1 ? 10.0f : 20.0f))
                for (float s : {-1.0f, 1.0f}) b.box({x, s * 2.36f, 2.65f}, {0.14f, 0.12f, 2.4f});
            b.part = 1;
            for (float s : {-1.0f, 1.0f}) b.box({0, s * 2.27f, 2.65f}, {20.9f, 0.04f, 2.28f});
            b.part = 2;
            for (float s : {-1.0f, 1.0f}) {
                b.box({0, s * 2.47f, -0.02f}, {20.6f, 0.018f, 0.045f});
                b.box({0, s * 2.40f, 5.16f}, {20.6f, 0.018f, 0.035f});
            }
            break;
        case ArchSignBlade: case ArchSignWall: {
            // Unit box: local -Y (and +Y on blades) carries the artwork; the frame stands proud of it.
            b.part = 1;
            b.box({0, 0, 0.5f}, {0.5f, 0.42f, 0.5f}, 0, arch == ArchSignBlade ? (1u << 2) | (1u << 3) : (1u << 2));
            b.part = 0;
            b.quad({-0.5f, -0.42f, 0}, {0.5f, -0.42f, 0}, {0.5f, -0.42f, 1}, {-0.5f, -0.42f, 1});
            if (arch == ArchSignBlade) b.quad({0.5f, 0.42f, 0}, {-0.5f, 0.42f, 0}, {-0.5f, 0.42f, 1}, {0.5f, 0.42f, 1});
            if (lod == 0) {
                b.part = 1;
                for (float s : {-1.0f, 1.0f}) {
                    b.box({s * 0.515f, 0, 0.5f}, {0.025f, 0.5f, 0.54f});
                    b.box({0, 0, 0.5f + s * 0.515f}, {0.54f, 0.5f, 0.015f});
                }
            }
            break;
        }
        case ArchHoloPanel:
            b.quad({-0.5f, 0, 0}, {0.5f, 0, 0}, {0.5f, 0, 1}, {-0.5f, 0, 1});
            b.quad({0.5f, 0, 0}, {-0.5f, 0, 0}, {-0.5f, 0, 1}, {0.5f, 0, 1});
            break;
        case ArchNeonTube: case ArchTether:
            b.cylinder({0, 0, 0}, {0, 0, 1}, 1, 1, lod == 0 ? 8 : (lod == 1 ? 5 : 3), lod == 0, lod == 0);
            break;
        case ArchHvac:
            b.part = 0;
            b.box({0, -0.06f, 0.55f}, {0.70f, 0.38f, 0.48f}, 0.04f * bev);
            b.part = 1;
            b.box({0, -0.445f, 0.55f}, {0.60f, 0.008f, 0.40f});
            if (lod == 0) {
                b.part = 0;
                for (int i = 0; i < 7; ++i) b.box({0, -0.462f, 0.22f + 0.11f * static_cast<float>(i)}, {0.60f, 0.016f, 0.012f});
                b.part = 1;
                b.cylinder({0, -0.06f, 1.03f}, {0, -0.06f, 1.10f}, 0.30f, 0.30f, 14);
            }
            if (lod < 2) {
                b.part = 2;
                for (float s : {-1.0f, 1.0f}) b.box({s * 0.55f, 0.18f, 0.03f}, {0.035f, 0.28f, 0.03f});
                b.cylinder({0.62f, 0.10f, 0.02f}, {0.62f, 0.10f, 0.40f}, 0.03f, 0.03f, 5);
            }
            break;
        case ArchPipe: {
            const int seg = lod == 0 ? 10 : (lod == 1 ? 6 : 4);
            b.cylinder({0, 0, 0}, {0, 0, 1}, 1, 1, seg, false, true);
            if (lod < 2)
                for (int i = 1; i < 6; ++i) {
                    float z = static_cast<float>(i) / 6.0f;
                    b.cylinder({0, 0, z - 0.003f}, {0, 0, z + 0.003f}, 1.3f, 1.3f, seg);
                }
            break;
        }
        case ArchGuardrail:
            b.part = 0;
            if (lod < 2)
                for (float y : {-1.9f, 0.0f, 1.9f}) b.box({0, y, 0.48f}, {0.045f, 0.045f, 0.48f}, 0.01f * bev);
            for (float z : {0.44f, 0.76f}) b.box({-0.075f, 0, z}, {0.022f, 2.0f, 0.075f}, 0.012f * bev);
            b.box({0, 0, 1.0f}, {0.055f, 2.0f, 0.03f}, 0.012f * bev);
            b.part = 1;
            b.box({-0.058f, 0, 1.0f}, {0.006f, 1.9f, 0.012f});
            break;
        case ArchBarrier: barrier(b, lod, 0); break;
        case ArchBarrierDamaged: barrier(b, lod, 1); break;
        case ArchBarrierRubble: barrier(b, lod, 2); break;
        case ArchKiosk: kiosk(b, lod, 0); break;
        case ArchKioskDamaged: kiosk(b, lod, 1); break;
        case ArchKioskRubble: kiosk(b, lod, 2); break;
        case ArchDebrisCan:
            b.cylinder({-0.075f, 0, 0.035f}, {0.075f, 0.01f, 0.035f}, 0.033f, 0.033f, lod ? 5 : 9);
            break;
        case ArchDebrisPanel:
            b.box({-0.16f, 0, 0.022f}, {0.24f, 0.30f, 0.010f});
            b.quad({0.08f, -0.30f, 0.032f}, {0.42f, -0.26f, 0.17f}, {0.42f, 0.26f, 0.15f}, {0.08f, 0.30f, 0.032f});
            b.quad({0.08f, 0.30f, 0.020f}, {0.42f, 0.26f, 0.138f}, {0.42f, -0.26f, 0.158f}, {0.08f, -0.30f, 0.020f});
            break;
        case ArchDebrisChunk: {
            Rng r(5);
            Vec3 p[6] = {{0.2f, 0, 0.08f}, {-0.19f, 0.02f, 0.09f}, {0.03f, 0.2f, 0.07f}, {-0.02f, -0.2f, 0.10f}, {0.03f, 0.01f, 0.21f}, {0, 0, 0}};
            const int f[8][3] = {{0, 2, 4}, {2, 1, 4}, {1, 3, 4}, {3, 0, 4}, {2, 0, 5}, {1, 2, 5}, {3, 1, 5}, {0, 3, 5}};
            for (const auto& t : f) b.tri(p[t[0]], p[t[1]], p[t[2]]);
            break;
        }
        case ArchCrowdA: crowd(b, lod, false); break;
        case ArchCrowdUmbrella: crowd(b, lod, true); break;
        case ArchCarGround: car(b, lod, false); break;
        case ArchCarHover: car(b, lod, true); break;
        case ArchTruckHover: truck(b, lod); break;
        case ArchMaglev: maglev(b, lod); break;
        case ArchStreetLamp: {
            const int seg = lod == 0 ? 8 : 4;
            b.part = 0;
            b.cylinder({0, 0, 0}, {0, 0, 0.5f}, 0.20f, 0.15f, seg);
            b.cylinder({0, 0, 0.5f}, {0, 0, 8.0f}, 0.095f, 0.06f, seg, false, true);
            b.cylinder({0, 0, 7.7f}, {1.35f, 0, 8.25f}, 0.05f, 0.045f, seg);
            b.box({1.75f, 0, 8.26f}, {0.42f, 0.13f, 0.055f}, 0.03f * bev);
            b.part = 1;
            b.box({1.75f, 0, 8.195f}, {0.36f, 0.095f, 0.012f});
            b.part = 2;
            if (lod < 2) b.box({0.105f, 0, 3.0f}, {0.012f, 0.02f, 1.6f});
            break;
        }
        case ArchDrone:
            b.part = 0;
            b.ellipsoid({0, 0, 0}, {0.26f, 0.34f, 0.12f}, lod == 0 ? 8 : 4, lod == 0 ? 12 : 6);
            for (float sx : {-1.0f, 1.0f})
                for (float sy : {-1.0f, 1.0f}) {
                    b.part = 0;
                    if (lod < 2) b.cylinder({sx * 0.12f, sy * 0.15f, 0.03f}, {sx * 0.55f, sy * 0.55f, 0.08f}, 0.03f, 0.02f, 5);
                    b.part = 2;
                    b.cylinder({sx * 0.55f, sy * 0.55f, 0.10f}, {sx * 0.55f, sy * 0.55f, 0.115f}, 0.27f, 0.27f, lod == 0 ? 14 : 6);
                }
            b.part = 1;
            b.box({0, 0, -0.135f}, {0.07f, 0.07f, 0.02f});
            b.box({0, 0.34f, 0}, {0.05f, 0.02f, 0.02f});
            break;
        case ArchAntenna:
            b.part = 0;
            b.cylinder({0, 0, 0}, {0, 0, 0.985f}, 0.16f, 0.05f, lod ? 3 : 6, false, true);
            if (lod == 0)
                for (float z : {0.35f, 0.55f, 0.75f}) {
                    b.box({0, 0, z}, {1.5f * (1 - z), 0.03f, 0.0018f});
                    b.box({0, 0, z + 0.01f}, {0.03f, 1.5f * (1 - z), 0.0018f});
                }
            b.part = 1;
            b.box({0, 0, 0.992f}, {0.12f, 0.12f, 0.008f});
            break;
        case ArchAwning:
            b.part = 0;
            b.quad({-2, -1.6f, -0.26f}, {2, -1.6f, -0.26f}, {2, 0, 0.26f}, {-2, 0, 0.26f});
            b.quad({2, -1.6f, -0.30f}, {-2, -1.6f, -0.30f}, {-2, 0, 0.22f}, {2, 0, 0.22f});
            b.box({0, -1.6f, -0.28f}, {2.0f, 0.02f, 0.02f});
            b.part = 1;
            b.box({0, -1.625f, -0.28f}, {1.95f, 0.006f, 0.010f});
            if (lod == 0) {
                b.part = 0;
                for (float s : {-1.0f, 1.0f}) b.cylinder({s * 1.9f, -1.5f, -0.24f}, {s * 1.9f, 0, -0.05f}, 0.015f, 0.015f, 5);
            }
            break;
        case ArchPatrolCraft: {
            using S = Builder::Station;
            std::vector<S> st = {{-5.6f, 0.7f, 0.5f, -0.35f, 0.35f, 0.65f}, {-4.0f, 1.5f, 1.0f, -0.75f, 0.45f, 1.05f},
                                 {-1.0f, 1.9f, 1.15f, -0.95f, 0.45f, 1.30f}, {2.2f, 1.7f, 1.0f, -0.90f, 0.35f, 1.20f},
                                 {4.6f, 1.0f, 0.6f, -0.60f, 0.10f, 0.45f}, {5.9f, 0.35f, 0.2f, -0.30f, -0.05f, 0.02f}};
            b.hull(st, 4, 0, 1, 0);
            const float bv = lod == 0 ? 0.12f : 0.0f;
            for (float s : {-1.0f, 1.0f}) {
                b.part = 4;
                b.box({s * 2.6f, -1.6f, -0.1f}, {0.62f, 2.2f, 0.45f}, bv);
                b.box({s * 1.9f, -1.2f, 0.0f}, {0.6f, 0.7f, 0.10f});
                b.part = 5;
                b.box({s * 2.6f, -1.6f, -0.565f}, {0.42f, 1.9f, 0.015f});
                b.part = 2;
                b.box({s * 2.6f, -3.82f, -0.1f}, {0.5f, 0.02f, 0.05f});
            }
            b.part = 3;
            b.cylinder({0, 2.6f, -1.05f}, {0, 2.75f, -1.28f}, 0.32f, 0.40f, lod == 0 ? 14 : (lod == 1 ? 8 : 5));
            b.lens({0, 2.675f, -1.165f}, {0.36f, 0.36f, 0.135f});  // the whole lamp housing glows
            break;
        }
        case ArchVent:
            b.part = 0;
            b.cylinder({0, 0, 0}, {0, 0, 0.9f}, 0.55f, 0.52f, lod ? 8 : 16, false, false);
            b.cylinder({0, 0, 0.9f}, {0, 0, 1.05f}, 0.60f, 0.60f, lod ? 8 : 16);
            b.part = 1;
            b.cylinder({0, 0, 1.05f}, {0, 0, 1.09f}, 0.46f, 0.46f, lod ? 8 : 16);
            break;
        default: break;
    }
    return std::move(b.m);
}

gpu::GpuVertex packVertex(const RawVertex& v, const ArchInfo& info) {
    auto snorm = [](float p, float c, float h) {
        float n = std::clamp((p - c) / h, -1.0f, 1.0f);
        return static_cast<uint32_t>(static_cast<int32_t>(std::lround(n * 32767.0f)) & 0xffff);
    };
    gpu::GpuVertex o;
    o.positionXY = snorm(v.p.x, info.center.x, info.half.x) | (snorm(v.p.y, info.center.y, info.half.y) << 16);
    uint32_t meta = (v.part & 15u) | ((v.limb & 15u) << 4) | (static_cast<uint32_t>(saturate(v.ao) * 255.0f + 0.5f) << 8);
    o.positionZPart = snorm(v.p.z, info.center.z, info.half.z) | (meta << 16);
    o.normal = v.limb == AE_LIMB_LENS ? floatToHalf(v.n.x) | (static_cast<uint32_t>(v.n.y) << 16) : packOctSnorm16(v.n);
    o.uv = floatToHalf(v.uv.x) | (static_cast<uint32_t>(floatToHalf(v.uv.y)) << 16);
    return o;
}

}  // namespace aether
