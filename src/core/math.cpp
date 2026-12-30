#include "core/math.h"

namespace aether {

Mat4 inverse(const Mat4& a) {
    // Gauss-Jordan in double precision; called a handful of times per frame.
    double w[4][8];
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            w[r][c] = a.at(r, c);
            w[r][c + 4] = r == c ? 1.0 : 0.0;
        }
    for (int c = 0; c < 4; ++c) {
        int p = c;
        for (int r = c + 1; r < 4; ++r)
            if (std::fabs(w[r][c]) > std::fabs(w[p][c])) p = r;
        if (std::fabs(w[p][c]) < 1e-30) return Mat4{};
        for (int k = 0; k < 8; ++k) std::swap(w[c][k], w[p][k]);
        double inv = 1.0 / w[c][c];
        for (int k = 0; k < 8; ++k) w[c][k] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == c) continue;
            double f = w[r][c];
            for (int k = 0; k < 8; ++k) w[r][k] -= f * w[c][k];
        }
    }
    Mat4 o;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) o.at(r, c) = static_cast<float>(w[r][c + 4]);
    return o;
}

void extractFrustum(const Mat4& m, Vec4 out[6]) {
    auto row = [&](int r) { return Vec4{m.at(r, 0), m.at(r, 1), m.at(r, 2), m.at(r, 3)}; };
    Vec4 r0 = row(0), r1 = row(1), r2 = row(2), r3 = row(3);
    auto add = [](Vec4 a, Vec4 b, float s) { return Vec4{a.x + b.x * s, a.y + b.y * s, a.z + b.z * s, a.w + b.w * s}; };
    out[0] = add(r3, r0, 1.0f);
    out[1] = add(r3, r0, -1.0f);
    out[2] = add(r3, r1, 1.0f);
    out[3] = add(r3, r1, -1.0f);
    out[4] = add(r3, r2, -1.0f);  // reverse-Z near plane: w - z >= 0
    out[5] = r2;                  // z >= 0: far plane (ortho) or behind-camera (infinite perspective)
    for (int i = 0; i < 6; ++i) {
        float l = length(Vec3{out[i].x, out[i].y, out[i].z});
        if (l > 1e-8f) {
            out[i] = {out[i].x / l, out[i].y / l, out[i].z / l, out[i].w / l};
        } else {
            out[i] = {0, 0, 0, 1};  // degenerate (infinite far plane): always inside
        }
    }
}

bool aabbInFrustum(const Vec4 planes[6], Vec3 c, Vec3 h) {
    for (int i = 0; i < 6; ++i) {
        const Vec4& p = planes[i];
        float d = p.x * c.x + p.y * c.y + p.z * c.z + p.w;
        float r = std::fabs(p.x) * h.x + std::fabs(p.y) * h.y + std::fabs(p.z) * h.z;
        if (d + r < 0) return false;
    }
    return true;
}

uint16_t floatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        man |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half = man >> shift;
        if ((man >> (shift - 1)) & 1u) ++half;
        return static_cast<uint16_t>(sign | half);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7c00u);
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (man >> 13);
    if (man & 0x1000u) ++half;  // round half up; carries into the exponent correctly
    return static_cast<uint16_t>(half);
}

float halfToFloat(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t man = h & 0x3ffu;
    uint32_t x;
    if (exp == 0) {
        if (man == 0) {
            x = sign;
        } else {
            int e = -1;
            do { man <<= 1; ++e; } while (!(man & 0x400u));
            x = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000u | (man << 13);
    } else {
        x = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// Smallest-three quaternion: 2-bit index of the dropped component, 3 x 10-bit signed values.
uint32_t packQuat1010102(Quat q) {
    float c[4] = {q.x, q.y, q.z, q.w};
    int big = 0;
    for (int i = 1; i < 4; ++i)
        if (std::fabs(c[i]) > std::fabs(c[big])) big = i;
    float s = c[big] < 0 ? -1.0f : 1.0f;
    uint32_t v = static_cast<uint32_t>(big) << 30;
    int slot = 0;
    for (int i = 0; i < 4; ++i) {
        if (i == big) continue;
        float n = c[i] * s * 1.41421356f;  // components lie in +-1/sqrt(2)
        uint32_t u = static_cast<uint32_t>(std::clamp(n * 0.5f + 0.5f, 0.0f, 1.0f) * 1022.0f + 0.5f);
        v |= u << (slot * 10);
        ++slot;
    }
    return v;
}

Quat unpackQuat1010102(uint32_t v) {
    int big = static_cast<int>(v >> 30);
    float c[4];
    float sum = 0;
    int slot = 0;
    for (int i = 0; i < 4; ++i) {
        if (i == big) continue;
        float n = static_cast<float>((v >> (slot * 10)) & 1023u) / 1022.0f * 2.0f - 1.0f;
        c[i] = n / 1.41421356f;
        sum += c[i] * c[i];
        ++slot;
    }
    c[big] = std::sqrt(std::max(0.0f, 1.0f - sum));
    return {c[0], c[1], c[2], c[3]};
}

uint32_t packOctSnorm16(Vec3 n) {
    float s = 1.0f / (std::fabs(n.x) + std::fabs(n.y) + std::fabs(n.z));
    float x = n.x * s, y = n.y * s;
    if (n.z < 0) {
        float ox = (1.0f - std::fabs(y)) * (x >= 0 ? 1.0f : -1.0f);
        float oy = (1.0f - std::fabs(x)) * (y >= 0 ? 1.0f : -1.0f);
        x = ox; y = oy;
    }
    auto q = [](float v) { return static_cast<uint32_t>(static_cast<int32_t>(std::lround(std::clamp(v, -1.0f, 1.0f) * 32767.0f)) & 0xffff); };
    return q(x) | (q(y) << 16);
}

Vec3 unpackOctSnorm16(uint32_t v) {
    float x = std::max(static_cast<float>(static_cast<int16_t>(v & 0xffff)) / 32767.0f, -1.0f);
    float y = std::max(static_cast<float>(static_cast<int16_t>(v >> 16)) / 32767.0f, -1.0f);
    Vec3 n{x, y, 1.0f - std::fabs(x) - std::fabs(y)};
    float t = std::max(-n.z, 0.0f);
    n.x += n.x >= 0 ? -t : t;
    n.y += n.y >= 0 ? -t : t;
    return normalize(n);
}

}  // namespace aether
