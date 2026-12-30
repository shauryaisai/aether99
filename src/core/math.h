// AETHER-99 core math. Right-handed, Z-up, metres.
// View space is x-right, y-down, z-forward so it maps to Vulkan clip space without a Y flip.
// Matrices are column-major, column-vector convention (M * v), matching HLSL mul(M, v).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace aether {

constexpr float kPi = 3.14159265358979323846f;

struct Vec2 { float x = 0, y = 0; };

struct Vec3 {
    float x = 0, y = 0, z = 0;
    float& operator[](int i) { return (&x)[i]; }
    float operator[](int i) const { return (&x)[i]; }
};
struct Vec4 { float x = 0, y = 0, z = 0, w = 0; };

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator-(Vec3 a) { return {-a.x, -a.y, -a.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(float s, Vec3 a) { return a * s; }
inline Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline Vec3 operator/(Vec3 a, float s) { return a * (1.0f / s); }
inline Vec3& operator+=(Vec3& a, Vec3 b) { a = a + b; return a; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(Vec3 a) { return std::sqrt(dot(a, a)); }
inline Vec3 normalize(Vec3 a) { float l = length(a); return l > 0 ? a / l : a; }
inline Vec3 vmin(Vec3 a, Vec3 b) { return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)}; }
inline Vec3 vmax(Vec3 a, Vec3 b) { return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)}; }

inline float saturate(float v) { return std::clamp(v, 0.0f, 1.0f); }
inline float lerp(float a, float b, float t) { return a + (b - a) * t; }
inline Vec3 lerp(Vec3 a, Vec3 b, float t) { return a + (b - a) * t; }
inline float smoothstep(float e0, float e1, float x) {
    float t = saturate((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}
inline float radians(float d) { return d * kPi / 180.0f; }

struct AABB {
    Vec3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
    void grow(Vec3 p) { lo = vmin(lo, p); hi = vmax(hi, p); }
    void grow(const AABB& b) { lo = vmin(lo, b.lo); hi = vmax(hi, b.hi); }
    Vec3 center() const { return (lo + hi) * 0.5f; }
    Vec3 half() const { return (hi - lo) * 0.5f; }
    bool valid() const { return hi.x >= lo.x; }
};

struct Quat { float x = 0, y = 0, z = 0, w = 1; };

inline Quat quatAxisAngle(Vec3 axis, float a) {
    float s = std::sin(a * 0.5f);
    return {axis.x * s, axis.y * s, axis.z * s, std::cos(a * 0.5f)};
}
inline Quat operator*(Quat a, Quat b) {
    return {a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z};
}
inline Vec3 rotate(Quat q, Vec3 v) {
    Vec3 u{q.x, q.y, q.z};
    Vec3 t = cross(u, v) * 2.0f;
    return v + t * q.w + cross(u, t);
}

// Column-major 4x4.
struct alignas(16) Mat4 {
    float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    float& at(int row, int col) { return m[col * 4 + row]; }
    float at(int row, int col) const { return m[col * 4 + row]; }
};

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int c = 0; c < 4; ++c)
        for (int row = 0; row < 4; ++row) {
            float s = 0;
            for (int k = 0; k < 4; ++k) s += a.at(row, k) * b.at(k, c);
            r.at(row, c) = s;
        }
    return r;
}
inline Vec4 operator*(const Mat4& a, Vec4 v) {
    return {a.at(0, 0) * v.x + a.at(0, 1) * v.y + a.at(0, 2) * v.z + a.at(0, 3) * v.w,
            a.at(1, 0) * v.x + a.at(1, 1) * v.y + a.at(1, 2) * v.z + a.at(1, 3) * v.w,
            a.at(2, 0) * v.x + a.at(2, 1) * v.y + a.at(2, 2) * v.z + a.at(2, 3) * v.w,
            a.at(3, 0) * v.x + a.at(3, 1) * v.y + a.at(3, 2) * v.z + a.at(3, 3) * v.w};
}

inline Mat4 translation(Vec3 t) {
    Mat4 r;
    r.at(0, 3) = t.x; r.at(1, 3) = t.y; r.at(2, 3) = t.z;
    return r;
}

// Rotation-only view matrix. Rendering is camera-relative, so translation is applied on the CPU
// in double precision and never reaches the GPU.
inline Mat4 viewRotation(Vec3 fwd, Vec3 up = {0, 0, 1}) {
    Vec3 f = normalize(fwd);
    Vec3 r = cross(f, up);
    r = length(r) < 1e-5f ? Vec3{1, 0, 0} : normalize(r);
    Vec3 d = cross(f, r);  // down
    Mat4 v;
    v.at(0, 0) = r.x; v.at(0, 1) = r.y; v.at(0, 2) = r.z;
    v.at(1, 0) = d.x; v.at(1, 1) = d.y; v.at(1, 2) = d.z;
    v.at(2, 0) = f.x; v.at(2, 1) = f.y; v.at(2, 2) = f.z;
    return v;
}

// Reverse-Z, infinite far: ndc.z = near / viewZ (1 at the near plane, 0 at infinity).
inline Mat4 perspectiveReverseZ(float tanHalfX, float tanHalfY, float zNear) {
    Mat4 p;
    std::memset(p.m, 0, sizeof(p.m));
    p.at(0, 0) = 1.0f / tanHalfX;
    p.at(1, 1) = 1.0f / tanHalfY;
    p.at(2, 3) = zNear;
    p.at(3, 2) = 1.0f;
    return p;
}

// Reverse-Z orthographic: ndc.z = 1 at zNear, 0 at zFar.
inline Mat4 orthoReverseZ(float l, float r, float t, float b, float zNear, float zFar) {
    Mat4 p;
    std::memset(p.m, 0, sizeof(p.m));
    p.at(0, 0) = 2.0f / (r - l); p.at(0, 3) = -(r + l) / (r - l);
    p.at(1, 1) = 2.0f / (b - t); p.at(1, 3) = -(b + t) / (b - t);
    p.at(2, 2) = 1.0f / (zNear - zFar); p.at(2, 3) = -zFar / (zNear - zFar);
    p.at(3, 3) = 1.0f;
    return p;
}

Mat4 inverse(const Mat4& a);

// Householder reflection about the plane dot(n, p) + d = 0.
inline Mat4 reflection(Vec3 n, float d) {
    Mat4 r;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) r.at(i, j) = (i == j ? 1.0f : 0.0f) - 2.0f * n[i] * n[j];
        r.at(i, 3) = -2.0f * d * n[i];
    }
    return r;
}

// Inward-facing frustum planes (left, right, top, bottom, near). The far plane is infinite, so slot 5
// holds an always-true plane unless the caller supplies a draw distance.
void extractFrustum(const Mat4& viewProj, Vec4 out[6]);

bool aabbInFrustum(const Vec4 planes[6], Vec3 center, Vec3 half);

// --- Bit packing; the HLSL decoders are in shaders/common.hlsli and shaders/instance.hlsli ---
uint16_t floatToHalf(float f);
float halfToFloat(uint16_t h);
uint32_t packQuat1010102(Quat q);
Quat unpackQuat1010102(uint32_t v);
uint32_t packOctSnorm16(Vec3 n);
Vec3 unpackOctSnorm16(uint32_t v);
inline uint32_t packUnorm8x4(float a, float b, float c, float d) {
    auto q = [](float v) { return static_cast<uint32_t>(saturate(v) * 255.0f + 0.5f); };
    return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
}

}  // namespace aether
