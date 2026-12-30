// Material library. Turns interpolated scene attributes into a Surface for the G-buffer or the lite
// forward pass. Texture detail comes from the baked arrays (material_bake.cpp); layout, signage and
// windows are procedural with analytic filtering so nothing shimmers.
#ifndef AETHER_MATERIALS_HLSLI
#define AETHER_MATERIALS_HLSLI
#include "common.hlsli"
#include "brdf.hlsli"
#include "wetness.hlsli"

struct MaterialInput {
    GpuMaterial m;
    float3 posRel;
    float3 eye;          // camera relative
    float3 N;            // geometric world normal
    float3 objPos;       // object space, metres
    float3 scale;
    float4 rot;
    float2 uv;
    float3 tint;
    float emissiveScale; // instance scale * flicker
    float thin;           // 1 for tubes thinner than a few pixels, which show their average colour
    float wetMask;
    float phase;
    float ao;
    float noise;         // per-pixel blue noise
    bool lite;           // planar / probe views: no parallax, no ripples
    // screen-space derivatives, taken before any branching
    float3 ddxPos, ddyPos;
    float2 ddxUv, ddyUv;
};

struct TexSample { float3 albedo; float height; float2 slope; float roughness; float cavity; };

TexSample SampleLayer(uint layer, float2 uv, float2 dx, float2 dy) {
    float4 a = TEX2DARRAY(gFrame.texMatAlbedo).SampleGrad(SAMP(AE_SAMP_ANISO_WRAP), float3(uv, layer), dx, dy);
    float4 n = TEX2DARRAY(gFrame.texMatNormal).SampleGrad(SAMP(AE_SAMP_ANISO_WRAP), float3(uv, layer), dx, dy);
    TexSample t;
    t.albedo = a.rgb * 2.0;  // baked with mean 0.5, so baseColor stays the calibrated mean albedo
    t.height = a.a;
    t.slope = (n.xy * 255.0 - 128.0) / 127.0;  // 128 is exactly flat
    t.roughness = n.z * 2.0;
    t.cavity = n.w;
    return t;
}

struct Triplanar { TexSample t; float3 nObj; };

Triplanar SampleTriplanar(uint layer, float3 p, float3 n, float scale, float3 dx, float3 dy, float strength) {
    float3 w = pow(abs(n), 6.0);
    w /= w.x + w.y + w.z;
    Triplanar r;
    r.t = (TexSample)0;
    float3 grad = 0;
    p *= scale; dx *= scale; dy *= scale;
    [branch] if (w.x > 0.02) {
        TexSample s = SampleLayer(layer, p.yz, dx.yz, dy.yz);
        r.t.albedo += s.albedo * w.x; r.t.height += s.height * w.x; r.t.roughness += s.roughness * w.x; r.t.cavity += s.cavity * w.x;
        grad += float3(0, s.slope) * w.x;
    }
    [branch] if (w.y > 0.02) {
        TexSample s = SampleLayer(layer, p.xz, dx.xz, dy.xz);
        r.t.albedo += s.albedo * w.y; r.t.height += s.height * w.y; r.t.roughness += s.roughness * w.y; r.t.cavity += s.cavity * w.y;
        grad += float3(s.slope.x, 0, s.slope.y) * w.y;
    }
    [branch] if (w.z > 0.02) {
        TexSample s = SampleLayer(layer, p.xy, dx.xy, dy.xy);
        r.t.albedo += s.albedo * w.z; r.t.height += s.height * w.z; r.t.roughness += s.roughness * w.z; r.t.cavity += s.cavity * w.z;
        grad += float3(s.slope, 0) * w.z;
    }
    r.nObj = normalize(n + grad * strength);
    return r;
}

// Soot, oxide and drip streaks projected in world space, so neighbouring instances weather as one surface.
void ApplyWeathering(inout Surface s, GpuMaterial m, float3 wp, float3 N, float3 dx, float3 dy, float phase) {
    if (m.soot + m.oxide + m.grime <= 0.0) return;
    float3 w = pow(abs(N), 4.0);
    w /= w.x + w.y + w.z;
    const float k = 0.11;
    float4 a = 0;
    [branch] if (w.x > 0.03) a += TEX2DARRAY(gFrame.texMatAlbedo).SampleGrad(SAMP(AE_SAMP_LINEAR_WRAP), float3(wp.yz * k, AE_TEX_WEATHER), dx.yz * k, dy.yz * k) * w.x;
    [branch] if (w.y > 0.03) a += TEX2DARRAY(gFrame.texMatAlbedo).SampleGrad(SAMP(AE_SAMP_LINEAR_WRAP), float3(wp.xz * k, AE_TEX_WEATHER), dx.xz * k, dy.xz * k) * w.y;
    [branch] if (w.z > 0.03) a += TEX2DARRAY(gFrame.texMatAlbedo).SampleGrad(SAMP(AE_SAMP_LINEAR_WRAP), float3(wp.xy * k, AE_TEX_WEATHER), dx.xy * k, dy.xy * k) * w.z;
    float vertical = 1.0 - saturate(abs(N.z) * 1.4);
    float sootMask = saturate((a.r * 1.25 + a.b * vertical * 0.75 - 0.72) * 2.2) * m.soot;
    float groundGrime = exp(-max(wp.z, 0.0) * 0.55) * m.grime * (0.35 + a.r);
    float oxideMask = saturate((a.g - 0.58 + 0.14 * s.ao) * 3.6) * m.oxide;
    // Titanium oxide film: thickness drives interference from straw through violet to blue. It tints F0.
    float3 oxideTint = 0.5 + 0.5 * cos(6.2831853 * (float3(0.0, 0.33, 0.62) + a.g * 1.5 + phase * 0.4));
    float3 oxideColor = lerp(float3(0.20, 0.085, 0.035), lerp(s.baseColor, oxideTint * 0.55, 0.45), s.metallic);
    s.baseColor = lerp(s.baseColor, oxideColor, oxideMask);
    s.roughness = lerp(s.roughness, 0.62, oxideMask * 0.8);
    s.metallic = lerp(s.metallic, s.metallic * 0.45, oxideMask);
    float dirt = saturate(sootMask + groundGrime);
    s.baseColor = lerp(s.baseColor, float3(0.022, 0.020, 0.019), dirt * 0.8);
    s.roughness = lerp(s.roughness, 0.88, dirt * 0.7);
    s.metallic *= 1.0 - dirt * 0.8;
    s.coat *= 1.0 - dirt * 0.7;
}

// --- Facades ---------------------------------------------------------------------------------------

float3 RoomLight(float h) {
    return h < 0.42 ? float3(1.0, 0.70, 0.40) : h < 0.72 ? float3(1.0, 0.90, 0.76) : h < 0.90 ? float3(0.62, 0.86, 1.0) : (h < 0.95 ? float3(1.0, 0.22, 0.55) : float3(0.30, 0.95, 0.85));
}

// Keeps every component away from zero without changing its sign. Clamping to +1e-4 instead makes a slightly
// negative component hit the far wall at a negative distance, and exp(-z) then overflows along one pixel column.
float3 NonZeroDir(float3 d) { return select(abs(d) < 1e-4, select(d < 0.0, -1e-4, 1e-4), d); }

// Interior mapping (van Dongen 2008): ray versus room box behind the glass. Returns radiance relative to
// the room's peak.
float3 Interior(float2 p, float3 d, float3 room, float h, float3 light) {
    d = NonZeroDir(d);
    float3 ro = float3(p, 0.0);
    float3 t3 = float3(((d.x > 0 ? room.x : 0.0) - ro.x) / d.x, ((d.y > 0 ? room.y : 0.0) - ro.y) / d.y, room.z / d.z);
    float t = min(t3.x, min(t3.y, t3.z));
    float3 q = ro + d * t;
    float3 wall = lerp(0.42, light, 0.35) * (0.55 + 0.45 * Hash11(h * 91.0));
    float3 c;
    if (t == t3.z) {  // back wall with furniture and the odd figure
        c = wall * 0.62;
        float f = Hash11(floor(q.x * 1.6) + h * 57.0);
        c *= q.y < 0.7 + f * 1.2 ? 0.30 : 1.0;
        c *= abs(q.x - room.x * (0.25 + 0.5 * f)) < 0.24 && q.y < 1.75 && f > 0.62 ? 0.12 : 1.0;
    } else if (t == t3.y) {
        if (d.y > 0) {
            float strip = step(abs(frac(q.z * 0.55 + h) - 0.5), 0.16) * step(abs(q.x / room.x - 0.5), 0.36);
            c = lerp(wall * 0.5, light * 3.2, strip);
        } else c = wall * 0.26;
    } else c = wall * 0.72;
    c *= 0.40 + 0.60 * exp(-q.z * 0.28);
    // Occupied layer 1.3 m in: desks, screens, plants and people, mostly dark against the lit room.
    const float z1 = 1.3 / max(d.z, 1e-4);
    [branch] if (z1 < t) {
        float2 f = p + d.xy * z1;
        float slot = floor(f.x / 1.35), r = Hash11(slot * 5.17 + h * 71.0), x = (frac(f.x / 1.35) - 0.5) * 1.35, y = f.y;
        float solid = 0, screen = 0;
        if (r < 0.52) {
            solid = step(y, 0.76) * step(0.69, y) + step(abs(abs(x) - 0.55), 0.03) * step(y, 0.72);
            screen = step(abs(x - 0.1), 0.27) * step(0.86, y) * step(y, 1.20) * step(0.14, r);
            solid += step(abs(x + 0.33), 0.13) * step(0.45, y) * step(y, 1.02) * step(r, 0.30);
        } else if (r < 0.66) {
            // Potted plant: three overlapping clumps of foliage.
            solid = step(abs(x), 0.15) * step(y, 0.40) + step(length(float2(x + 0.06, y - 0.72)), 0.27) +
                    step(length(float2((x - 0.13) * 1.3, y - 1.02)), 0.25) + step(length(float2((x + 0.14) * 1.4, y - 1.20)), 0.22);
        } else if (r < 0.80) {
            solid = step(abs(x), lerp(0.13, 0.22, smoothstep(0.7, 1.40, y))) * step(y, 1.50) + step(length(float2(x, y - 1.66)), 0.115);
        }
        c = lerp(c, light * 0.035, saturate(solid));
        c = lerp(c, lerp(float3(0.35, 0.75, 1.0), light, 0.25) * (0.55 + 0.45 * step(0.5, frac(y * 11.0 + r * 7.0))) * 0.8, screen);
    }
    return c;
}

// A character of an invented script: strokes on a 3x4 lattice, filtered to its mean when small.
float Glyph(float2 p, float seed, float fw) {
    float2 g = p * float2(3.0, 4.0);
    float v = 0;
    [unroll] for (int k = 0; k < 5; ++k) {
        float h = Hash11(seed * 17.3 + k * 5.71), h2 = Hash11(seed * 9.1 + k * 3.37);
        if (h < 0.5) {  // horizontal stroke
            float y = floor(h2 * 5.0), x0 = floor(h * 4.0), len = 1.0 + floor(frac(h * 31.0) * 2.99);
            v = max(v, (1.0 - AaStep(0.17, abs(g.y - y * 0.92 - 0.16), fw * 4.0)) * AaStep(x0 - 0.1, g.x, fw * 3.0) * (1.0 - AaStep(x0 + len + 0.1, g.x, fw * 3.0)));
        } else {
            float x = floor(h2 * 4.0), y0 = floor(frac(h * 13.0) * 3.0), len = 1.0 + floor(frac(h * 47.0) * 2.99);
            v = max(v, (1.0 - AaStep(0.15, abs(g.x - x * 0.90 - 0.15), fw * 3.0)) * AaStep(y0 - 0.1, g.y, fw * 4.0) * (1.0 - AaStep(y0 + len + 0.1, g.y, fw * 4.0)));
        }
    }
    return lerp(v, 0.30, smoothstep(0.16, 0.45, fw));
}

// Shop window: a lit display behind the glass, shelves on the back wall and a glyph transom above.
// Same ray-box walk as Interior(), with content on two planes so it shifts correctly as you pass.
float3 ShopInterior(float2 p, float3 d, float2 room, float h, float3 light, float3 accent, float fw) {
    const float depth = 3.4;
    d = NonZeroDir(d);
    float3 t3 = float3(((d.x > 0 ? room.x : 0.0) - p.x) / d.x, ((d.y > 0 ? room.y : 0.0) - p.y) / d.y, depth / d.z);
    float t = min(t3.x, min(t3.y, t3.z));
    float3 q = float3(p, 0) + d * t, c;
    const float blur = saturate(fw * 9.0);  // shelf goods dissolve into their mean with distance
    if (t == t3.z) {
        float row = floor(q.y / 0.52), v = frac(q.y / 0.52), w = 0.17 + 0.16 * Hash11(row * 3.7 + h * 41.0);
        float item = floor(q.x / w), r1 = Hash21(float2(item, row) + h * 77.0), r2 = Hash21(float2(row, item) + h * 19.0 + 5.0);
        float3 goods = lerp(lerp(0.75, accent, step(0.55, r2)), float3(0.9, 0.55, 0.25), step(0.82, r2)) * (0.25 + 0.75 * r1);
        float on = step(v, 0.35 + 0.45 * r1) * step(0.07, frac(q.x / w)) * step(0.12, r2);
        float3 shelf = lerp(0.10, goods, on) * lerp(0.55, 1.25, v) + accent * smoothstep(0.90, 0.97, v) * 1.3;
        c = lerp(shelf, 0.30 * lerp(1.0, accent, 0.4), blur) * light;
        c = q.y > 0.52 * 5.0 ? light * 0.32 : c;
    } else if (t == t3.y) {
        float tube = smoothstep(0.10, 0.06, abs(frac(q.z / 1.15) - 0.5)) * step(abs(q.x / room.x - 0.5), 0.42);
        c = d.y > 0 ? lerp(light * 0.30, light * 3.0, tube) : light * 0.16;
    } else c = lerp(light, accent, 0.45) * 0.42;
    c *= 0.55 + 0.45 * exp(-q.z * 0.35);
    // Window display 0.8 m in: plinths, goods and dress forms, rim-lit by the shop.
    float2 f = p + d.xy * (0.8 / d.z);
    if (all(f > 0.0) && f.x < room.x) {
        float slot = floor(f.x / 1.05), r = Hash11(slot * 7.13 + h * 93.0), x = (frac(f.x / 1.05) - 0.5) * 1.05, y = f.y;
        float plinth = step(abs(x), 0.36) * step(y, 0.32 + 0.35 * frac(r * 9.0));
        float form = 0;
        if (r > 0.58) {
            float torso = step(abs(x), lerp(0.13, 0.21, smoothstep(0.75, 1.42, y))) * step(0.55, y) * step(y, 1.50);
            form = max(torso, step(length(float2(x, y - 1.68)), 0.115));
        } else if (r > 0.22) {
            float top = 0.32 + 0.35 * frac(r * 9.0);
            form = step(abs(x), 0.10 + 0.16 * frac(r * 31.0)) * step(y, top + 0.16 + 0.35 * frac(r * 17.0));
        }
        float body = saturate(plinth + form) * (1.0 - blur * 0.6);
        c = lerp(c, light * lerp(0.05, 0.16, saturate(y * 0.6)) * lerp(1.0, accent, 0.5), body);
    }
    return c;
}

void EvalFacade(inout Surface s, MaterialInput i, float2 fw) {
    const uint style = i.m.variant;
    float3 nO = InvRotateQ(i.rot, i.N);
    float3 dims = i.scale;
    const bool xFace = abs(nO.x) > abs(nO.y);
    float sgn = xFace ? sign(nO.x) : -sign(nO.y);
    float lateral = (xFace ? i.objPos.y : i.objPos.x) * sgn;
    float width = style == AE_FACADE_BRIDGE ? 41.8 : (xFace ? dims.y : dims.x);
    float height = style == AE_FACADE_BRIDGE ? 4.56 : dims.z;
    float2 p = float2(lateral + width * 0.5, style == AE_FACADE_BRIDGE ? i.objPos.z - 0.37 : i.objPos.z);
    // Cell size, window rectangle (fractions of the cell), glass recess (m), chance of a window, chance lit.
    float2 target; float4 rect; float recess, chance, litChance;
    if (style == AE_FACADE_CONCRETE)        { target = float2(3.1, 3.5); rect = float4(0.15, 0.25, 0.85, 0.87); recess = 0.30; chance = 0.93; litChance = 0.26; }
    else if (style == AE_FACADE_GLASS)      { target = float2(1.7, 3.7); rect = float4(0.03, 0.13, 0.97, 0.975); recess = 0.07; chance = 1.0; litChance = 0.34; }
    else if (style == AE_FACADE_INDUSTRIAL) { target = float2(4.2, 4.4); rect = float4(0.36, 0.16, 0.64, 0.90); recess = 0.22; chance = 0.60; litChance = 0.30; }
    else if (style == AE_FACADE_BRIDGE)     { target = float2(2.6, 4.56); rect = float4(0.03, 0.05, 0.97, 0.95); recess = 0.03; chance = 1.0; litChance = 0.85; }
    else                                    { target = float2(4.4, 4.2); rect = float4(0.07, 0.05, 0.93, 0.80); recess = 0.38; chance = 0.96; litChance = 0.66; }
    float2 cells = max(1.0, round(float2(width, height) / target));
    float2 cell = float2(width, height) / cells;
    float2 g = p / cell, id = floor(g), f = g - id;
    float faceSeed = i.phase * 251.0 + (xFace ? 3.0 : 7.0) + sgn * 1.7;
    float h = Hash21(id + faceSeed * 13.1), h2 = Hash21(id * 1.37 + faceSeed * 5.3 + 9.0);
    // Offices light up floor by floor; homes window by window.
    float floorLit = Hash21(float2(id.y, faceSeed));
    float litH = style == AE_FACADE_GLASS ? lerp(h, floorLit, 0.7) : h;
    float2 fc = max(fw / cell, 1e-4);
    float exists = h2 < chance ? 1.0 : 0.0;
    float2 wf = float2(FilteredPulse(g.x, rect.x, rect.z, fc.x), FilteredPulse(g.y, rect.y, rect.w, fc.y));
    float window = wf.x * wf.y * exists;
    // Prefilter: once cells are a few pixels wide, dissolve into the average facade.
    float detail = 1.0 - smoothstep(0.30, 0.75, max(fc.x, fc.y));

    float3 light = style == AE_FACADE_PODIUM ? lerp(RoomLight(h2), i.tint, 0.1) : RoomLight(frac(h2 * 7.3));
    float lit = litH < litChance ? 1.0 : 0.0;
    float shutter = style == AE_FACADE_PODIUM && id.y < 0.5 && h > 0.86 ? 1.0 : 0.0;
    float level = lit * (0.25 + 0.75 * Hash11(h * 311.0 + 0.7));
    if (style == AE_FACADE_PODIUM) level = lit * (0.7 + 0.9 * h2) * (id.y < 0.5 ? 1.0 : 0.35);

    float3 interior = 0;
    float reveal = 0;
    float3 revealN = i.N;
    [branch] if (detail > 0.02 && window > 0.0) {
        float3 vO = InvRotateQ(i.rot, normalize(i.posRel - i.eye));
        float3 d = float3((xFace ? vO.y : vO.x) * sgn, vO.z, xFace ? -vO.x * sign(nO.x) : -vO.y * sign(nO.y));
        d.z = max(d.z, 0.02);
        float2 lo = rect.xy * cell, hi = rect.zw * cell, q = f * cell;
        float2 onGlass = q + d.xy * (recess / d.z);  // where the ray meets the recessed glass
        float2 outside = max(lo - onGlass, onGlass - hi);
        reveal = step(0.0, max(outside.x, outside.y));
        if (reveal > 0.5) {
            float3 rO = outside.x > outside.y ? (xFace ? float3(0, -sign(d.x) * sgn, 0) : float3(-sign(d.x) * sgn, 0, 0)) : float3(0, 0, -sign(d.y));
            revealN = RotateQ(i.rot, rO);
        } else if (shutter < 0.5) {
            float2 size = hi - lo, w = onGlass - lo;
            float v = w.y / size.y, fwM = max(fw.x, fw.y);
            if (style == AE_FACADE_PODIUM && id.y < 0.5) {
                float3 accent = lerp(i.tint, RoomLight(frac(h * 5.1)), 0.25);
                interior = ShopInterior(w, d, size, h, light, accent, fwM) * level;
                if (v > 0.80) {  // transom sign
                    float ch = size.y * 0.13, x = w.x / (ch * 0.95) - (size.x / (ch * 0.95) - 5.0) * 0.5;
                    float2 g2 = float2(frac(x) * 1.2 - 0.1, (1.0 - (v - 0.80) / 0.20 - 0.18) / 0.64);
                    float in_ = step(0.0, x) * step(x, 5.0) * step(0.0, g2.y) * step(g2.y, 1.0) * step(0.0, g2.x) * step(g2.x, 1.0);
                    interior = accent * 0.10 + accent * 3.4 * in_ * Glyph(g2, floor(x) * 1.7 + floor(h * 97.0), fwM / ch);
                }
            } else {
                interior = Interior(onGlass, d, float3(cell.x, cell.y, 4.2 + 2.0 * h2), h, light) * level;
                float drawn = h2 > 0.45 && style != AE_FACADE_PODIUM ? saturate(h * 1.9 - 0.35) : 0.0;  // how far the blind or curtain is closed
                if (h2 > 0.72) {  // roller blind, brightest near the ceiling light
                    float slats = lerp(0.65 + 0.35 * step(0.5, frac(onGlass.y * 13.0)), 0.82, saturate(fwM * 20.0));
                    if (v > 1.0 - drawn) interior = light * level * 0.26 * slats * lerp(0.45, 1.25, v);
                } else if (abs(w.x / size.x - 0.5) > 0.5 - 0.5 * drawn) {  // curtains with folds
                    float fold = lerp(0.6 + 0.4 * sin(w.x * 46.0 + 3.0 * h), 0.6, saturate(fwM * 16.0));
                    interior = light * lerp(1.0, float3(0.9, 0.55, 0.45), 0.6 * step(0.86, h2 * 1.4)) * level * 0.24 * fold * lerp(0.5, 1.2, v);
                }
            }
            float mull = style == AE_FACADE_CONCRETE ? FilteredPulse(g.x, 0.488, 0.512, fc.x) : 0.0;
            if (style == AE_FACADE_PODIUM && id.y >= 0.5) {  // steel frames divide the wide upper bays
                float third = (f.x - rect.x) / (rect.z - rect.x) * 3.0;
                mull = max(FilteredPulse(third + 0.5, 0.485, 0.515, fc.x * 3.0) * step(0.5, third) * step(third, 2.5), FilteredPulse(g.y, 0.565, 0.580, fc.y));
            }
            interior *= 1.0 - mull;
        }
    }
    float glassMask = window * (1.0 - reveal) * (1.0 - shutter);
    // Average emission used at distance, still varying per cell group so towers keep a texture of light.
    float group = Hash21(floor(id / 3.0) + faceSeed);
    float3 farGlow = lerp(light, float3(1.0, 0.82, 0.62), 0.5) * litChance * 0.40 * (0.35 + 1.3 * group) * (rect.z - rect.x) * (rect.w - rect.y) * chance;
    float nits = i.m.emissiveNits;
    float3 glow = lerp(farGlow, interior * glassMask, detail) * nits;

    float glass = lerp((rect.z - rect.x) * (rect.w - rect.y) * chance, glassMask, detail);
    s.baseColor = lerp(s.baseColor, float3(0.018, 0.022, 0.026), glass);
    s.metallic *= 1.0 - glass;
    s.f0 = lerp(s.f0, 0.045, glass);
    s.roughness = lerp(s.roughness, 0.07, glass);
    s.ao *= lerp(1.0, 0.42, reveal * detail * window);
    if (reveal * detail * window > 0.5) s.N = revealN;
    else if (glass > 0.5) {  // panes are never perfectly coplanar; tiny per-pane tilt breaks up reflections
        float2 tilt = (Hash22(id + faceSeed) - 0.5) * 0.012;
        s.N = normalize(i.N + RotateQ(i.rot, xFace ? float3(0, tilt.x, tilt.y) : float3(tilt.x, 0, tilt.y)));
    }
    if (shutter * window > 0.5 && detail > 0.1) {  // roller shutter
        float rib = frac(p.y * 9.0);
        s.baseColor = lerp(0.16, 0.10, rib) * lerp(1.0, i.tint, 0.4);
        s.roughness = 0.42;
        s.metallic = 0.7;
        s.N = normalize(i.N + float3(0, 0, (rib - 0.5) * 0.55 * detail));
    }
    // Panel joints between floors and bays.
    float joint = max(FilteredPulse(g.x + 0.5, 0.490, 0.510, fc.x), FilteredPulse(g.y, 0.0, 0.014, fc.y)) * detail * (1.0 - window);
    s.baseColor *= 1.0 - 0.55 * joint;
    s.ao *= 1.0 - 0.4 * joint;
    // Thin accent lines on some industrial and glass floors.
    if (style == AE_FACADE_INDUSTRIAL || style == AE_FACADE_GLASS) {
        float on = Hash21(float2(id.y * 3.1, faceSeed * 0.7)) > 0.90 ? 1.0 : 0.0;
        glow += on * FilteredPulse(g.y, 0.03, 0.05, fc.y) * lerp(float3(0.1, 0.7, 1.0), float3(1.0, 0.25, 0.15), step(0.5, i.phase)) * 160.0;
    }
    s.emissive += glow;
}

// --- Signage ---------------------------------------------------------------------------------------

// Returns radiance relative to the panel's nits. Mean over the panel is about 0.38, which is what
// chunk_gen.cpp assumes for the light each sign casts.
float3 SignArt(float2 uv, float2 size, float2 fwUv, float seed, float3 tint, float time) {
    float2 m = uv * size;                 // metres, origin top-left
    float2 fwM = fwUv * size;
    float h = Hash11(seed * 97.1 + 0.31), h2 = Hash11(seed * 41.7 + 0.77);
    float3 second = h2 < 0.35 ? float3(0.95, 0.93, 0.88) : (h2 < 0.7 ? tint.gbr : lerp(tint.brg, 1.0, 0.25));
    float3 bg = tint * lerp(0.10, 0.34, h2);
    float3 c = bg * (0.75 + 0.5 * uv.y);
    float border = min(min(m.x, size.x - m.x), min(m.y, size.y - m.y));
    float fwB = max(fwM.x, fwM.y);
    const bool tall = size.y > size.x * 1.7;
    if (tall) {  // stacked characters
        float cw = size.x * 0.72, chh = cw * 1.12;
        float n = max(1.0, floor((size.y - 0.5) / (chh * 1.12)));
        float pitch = (size.y - 0.4) / n;
        float row = floor((m.y - 0.2) / pitch);
        float2 q = float2((m.x - size.x * 0.14) / cw, (m.y - 0.2 - row * pitch) / chh);
        float inside = step(0.0, q.x) * step(q.x, 1.0) * step(0.0, q.y) * step(q.y, 1.0);
        float gl = inside * Glyph(q, seed * 53.0 + row, max(fwM.x / cw, fwM.y / chh));
        float sweep = 0.8 + 0.35 * smoothstep(0.9, 1.0, frac(time * 0.22 + seed - row / max(n, 1.0) * 0.5));
        c = lerp(c, lerp(tint, 1.0, 0.22) * 1.05 * sweep, gl);
    } else {
        float u = m.x / size.y;
        if (h < 0.34) {  // two ticker rows
            float row = floor(uv.y * 2.0), ch = size.y * 0.34;
            float x = m.x / (ch * 0.86) + time * (row > 0.5 ? 0.6 : -0.4) + seed * 20.0;
            float2 q = float2(frac(x) * 1.22 - 0.11, (frac(uv.y * 2.0) - 0.14) / 0.72);
            float inside = step(0.0, q.x) * step(q.x, 1.0) * step(0.0, q.y) * step(q.y, 1.0);
            c = lerp(c, (row > 0.5 ? second : lerp(tint, 1.0, 0.25)) * 1.05, inside * Glyph(q, floor(x) * 1.3 + row * 7.0 + floor(seed * 31.0), fwB / ch));
        } else if (h < 0.67) {  // concentric emblem over a gradient
            float2 q = float2(m.x - size.x * (0.28 + 0.3 * h2), m.y - size.y * 0.5) / size.y;
            float r = length(q), fwR = fwB / size.y;
            float rings = 0.5 + 0.5 * sin(r * 46.0 - time * 1.4);
            rings = lerp(smoothstep(0.35, 0.65, rings), 0.5, saturate(fwR * 12.0));
            c = lerp(tint * 0.25, second, smoothstep(0.0, 1.0, uv.x) * 0.55);
            c = lerp(c, lerp(tint, 1.0, 0.18) * 1.1, rings * (1.0 - AaStep(0.40, r, fwR)));
            c += second * (1.0 - AaStep(0.012, abs(r - 0.43), fwR)) * 0.9;
        } else {  // equaliser bars
            float bar = floor(u * 9.0), a = Hash11(bar + floor(seed * 61.0));
            float lvl = 0.25 + 0.6 * abs(sin(time * (0.7 + a) + a * 6.28));
            float on = FilteredPulse(u * 9.0, 0.14, 0.86, fwM.x / size.y * 9.0) * AaStep(1.0 - lvl, uv.y, fwUv.y);
            c = lerp(c, lerp(tint, second, uv.y), on);
        }
    }
    // Border tube and LED dot pitch (15 mm), visible only up close.
    c += lerp(tint, 1.0, 0.35) * (1.0 - AaStep(0.05, abs(border - 0.10), fwB)) * 0.9;
    float2 dots = abs(frac(m / 0.015) - 0.5);
    float dotFade = 1.0 - smoothstep(0.2, 0.5, fwB / 0.015);
    c *= lerp(1.0, 1.55 * smoothstep(0.55, 0.30, length(dots) * 1.2), dotFade * 0.8);
    return c;
}

// --- Ground ----------------------------------------------------------------------------------------

float2 ParallaxOffset(uint layer, float2 uv, float2 dx, float2 dy, float3 V, float depthUv, float steps, float noise) {
    // Steep parallax with one secant refinement. V is towards the viewer in the ground frame.
    float2 dir = V.xy / max(V.z, 0.12) * depthUv;
    float n = max(ceil(steps * lerp(1.0, 0.35, saturate(V.z))), 3.0);
    float stepH = 1.0 / n, h = 1.0 - stepH * noise * 0.5, prevH = 1.0, prevT = 1.0;
    float2 du = dir * stepH, at = uv - dir * (1.0 - h);
    float t = TEX2DARRAY(gFrame.texMatAlbedo).SampleGrad(SAMP(AE_SAMP_LINEAR_WRAP), float3(at, layer), dx, dy).a;
    [loop] for (float k = 0; k < n && t < h; k += 1.0) {
        prevH = h; prevT = t;
        h -= stepH; at -= du;
        t = TEX2DARRAY(gFrame.texMatAlbedo).SampleGrad(SAMP(AE_SAMP_LINEAR_WRAP), float3(at, layer), dx, dy).a;
    }
    float a = prevH - prevT, b = t - h;
    float w = saturate(a / max(a + b, 1e-4));
    return at + du * (1.0 - w);
}

void EvalGround(inout Surface s, MaterialInput i, out float puddle, out float film) {
    float3 wp = WorldPos(i.posRel);
    float3 V = normalize(i.eye - i.posRel);
    const uint kind = i.m.variant;
    const float top = saturate(i.N.z * 4.0 - 3.0);
    float dist = length(i.posRel - i.eye);
    float2 dx = i.ddxPos.xy, dy = i.ddyPos.xy;
    float mpp = max(length(dx), length(dy));  // metres per pixel along the worst axis

    float2 uv = wp.xy * i.m.uvScale, uvDx = dx * i.m.uvScale, uvDy = dy * i.m.uvScale;
    [branch] if (top > 0.5 && !i.lite && (gFrame.materialFlags & 1u) && i.m.heightScale > 0.0 && dist < gFrame.pomDistance) {
        float fade = 1.0 - smoothstep(gFrame.pomDistance * 0.6, gFrame.pomDistance, dist);
        uv = ParallaxOffset(i.m.textureLayer, uv, uvDx, uvDy, V, i.m.heightScale * i.m.uvScale * fade, gFrame.pomSteps, i.noise);
    }
    TexSample t;
    if (top > 0.5) t = SampleLayer(i.m.textureLayer, uv, uvDx, uvDy);
    else t = SampleTriplanar(i.m.textureLayer, wp, i.N, i.m.uvScale, i.ddxPos, i.ddyPos, 1.0).t;

    // Large-scale variation: resurfacing patches, stains, tyre-polished lanes.
    float macro = Fbm(wp.xy * 0.085, 4), mid = Fbm(wp.xy * 0.42 + 31.0, 3);
    float3 base = i.m.baseColor * t.albedo * lerp(0.72, 1.28, macro);
    float rough = i.m.roughness * t.roughness;
    float height = macro * 0.62 + mid * 0.22;
    float oil = 0, led = 0;
    if (kind == AE_GROUND_ROAD) {
        const bool alongY = i.scale.x < 40.0 && i.scale.y > 40.0, alongX = i.scale.y < 40.0 && i.scale.x > 40.0;
        float2 patchId = floor(wp.xy * float2(0.13, 0.055));
        float patch = Hash21(patchId + 3.0);
        base *= patch > 0.72 ? 0.62 : 1.0;
        height -= patch > 0.80 ? 0.05 : 0.0;
        if (alongY || alongX) {
            float across = alongY ? i.objPos.x : i.objPos.y, along = alongY ? wp.y : wp.x;
            float half = (alongY ? i.scale.x : i.scale.y) * 0.5;
            float a = abs(across), fwA = max(alongY ? length(float2(dx.x, dy.x)) : length(float2(dx.y, dy.y)), 1e-4), fwL = max(alongY ? length(float2(dx.y, dy.y)) : length(float2(dx.x, dy.x)), 1e-4);
            const float lane = alongY ? 3.6 : 3.4, first = alongY ? 2.0 : 0.0;
            float inLane = (a - first) / lane;
            // Wheel tracks are polished and slightly sunk, so they hold water first; the gutter floods.
            float track = exp(-Sq((abs(frac(inLane) - 0.5) * lane - 0.78) / 0.30)) * step(first, a);
            rough = lerp(rough, rough * 0.80, track);
            height -= track * 0.10 + smoothstep(half - 2.4, half - 0.2, a) * 0.20 - 0.05 * (1.0 - a / half);
            oil = saturate(exp(-Sq((frac(inLane) - 0.5) * lane / 0.42)) * step(first, a) * smoothstep(0.46, 0.75, mid) * 1.5);
            float marks = 0;
            [unroll] for (int k = 0; k < 3; ++k) {
                float x = first + lane * float(k);
                float dash = (k == 0) ? 1.0 : FilteredPulse(along / 9.0, 0.0, 0.42, fwL / 9.0);
                marks = max(marks, FilteredPulse((a - x) / 40.0 + 0.5, 0.5 - 0.0016, 0.5 + 0.0016, fwA / 40.0) * dash);
            }
            marks *= smoothstep(0.30, 0.52, t.height * 0.5 + mid * 0.62);  // worn paint
            base = lerp(base, 0.46, marks * 0.85);
            rough = lerp(rough, 0.55, marks);
            height += marks * 0.02;
            // Smart-lane studs along both gutters.
            led = FilteredPulse((a - (half - 0.55)) / 40.0 + 0.5, 0.5 - 0.0011, 0.5 + 0.0011, fwA / 40.0) * FilteredPulse(along / 3.0, 0.0, 0.34, fwL / 3.0);
        } else oil = smoothstep(0.62, 0.8, mid) * 0.5;
    } else if (kind == AE_GROUND_PLAZA) {
        height = macro * 0.20 + mid * 0.10;  // laid almost flat: floods edge to edge
    } else if (kind == AE_GROUND_DECK) {
        float2 c = i.objPos.xy;
        float r = length(c), fwR = max(mpp, 1e-4);
        float ring = 1.0 - AaStep(0.22, abs(r - 13.8), fwR);
        float cross_ = (1.0 - AaStep(0.30, min(abs(c.x), abs(c.y)), fwR)) * step(r, 9.0) * step(5.0, r);
        float hazard = FilteredPulse((c.x + c.y) * 0.45, 0.0, 0.5, fwR * 0.6) * step(22.4, max(abs(c.x), abs(c.y)));
        float paint = max(ring, cross_) * smoothstep(0.22, 0.5, mid);
        base = lerp(base, 0.52, paint);
        base = lerp(base, float3(0.60, 0.30, 0.02), hazard * 0.85);
        s.metallic = lerp(s.metallic, 0.0, max(paint, hazard));
        rough = lerp(rough, 0.5, max(paint, hazard));
        height = macro * 0.42 + mid * 0.16;
    } else if (kind == AE_GROUND_LOBBY) {  // large honed slabs, slightly different in tone, brass in the joints
        float2 g = i.objPos.xy / 2.6;
        base = i.m.baseColor * lerp(0.72, 1.30, Hash21(floor(g + 0.5))) * lerp(0.85, 1.15, mid);
        float2 fwG = max(float2(length(float2(dx.x, dy.x)), length(float2(dx.y, dy.y))) / 2.6, 1e-4);
        float brass = max(FilteredPulse(g.x, 0.4965, 0.5035, fwG.x), FilteredPulse(g.y, 0.4965, 0.5035, fwG.y));
        base = lerp(base, float3(0.76, 0.56, 0.30), brass);
        s.metallic = brass;
        rough = lerp(i.m.roughness, 0.24, brass);
    }
    height += (t.height - 0.5) * (kind == AE_GROUND_PAVING ? 0.22 : 0.16);

    s.baseColor = saturate(base);
    s.roughness = saturate(rough);
    s.ao *= lerp(1.0, t.cavity, 0.8);
    if (top > 0.5) s.N = normalize(float3(t.slope * i.m.normalStrength, 1.0));
    ApplyWeathering(s, i.m, wp, i.N, i.ddxPos, i.ddyPos, i.phase);

    // Oil film: iridescent F0 on the wet lane centre.
    if (oil > 0.0) {
        float thick = 0.6 + 1.7 * Fbm(wp.xy * 1.7 + 5.0, 3);
        float3 film3 = 0.5 + 0.5 * cos(6.2831853 * (thick * float3(1.0, 1.22, 1.48) + float3(0.0, 0.33, 0.67)));
        s.baseColor = lerp(s.baseColor, film3 * 0.5, oil * 0.16);
        s.metallic = max(s.metallic, oil * 0.16);
        s.roughness = lerp(s.roughness, 0.22, oil * 0.6);
    }
    s.emissive += led * lerp(float3(0.05, 0.65, 1.0), float3(1.0, 0.45, 0.08), step(0.5, frac(wp.x * 0.004))) * 90.0;

    puddle = 0;
    film = 0;
    if (gFrame.materialFlags & 2u) {
        film = saturate(gFrame.wetness * i.wetMask);
        float level = gFrame.puddleLevel * 0.62 + (kind == AE_GROUND_PLAZA ? 0.40 * saturate(gFrame.puddleLevel * 3.0) : 0.0);
        puddle = PuddleMask(level, saturate(height), 0.05) * top * saturate(gFrame.puddleLevel * 8.0);
        // Alias control: the shoreline cannot be sharper than the pixel.
        puddle = lerp(puddle, smoothstep(-0.10, 0.16, level - (macro * 0.62 + mid * 0.22)) * top * saturate(gFrame.puddleLevel * 8.0), saturate(mpp * 2.2));
        puddle *= saturate(i.wetMask * 2.0);  // sheltered ground collects no water
        // Saturated margin around standing water: the film thickens before the surface floods.
        float margin = smoothstep(-0.20, 0.0, level - height) * top;
        s.roughness = lerp(s.roughness, s.roughness * 0.62, margin * film);
        WetInput w;
        w.film = film;
        w.puddle = puddle;
        w.porosity = i.m.porosity;
        Ripple rp;
        rp.slope = 0; rp.variance = 0;
        if (puddle > 0.0 && !i.lite)
            rp = RainRipples(wp.xy, gFrame.time, saturate(gFrame.rainRate / 26.0) * 0.9, gFrame.rippleStrength, mpp, gFrame.rippleFadePixels);
        w.ripple = normalize(float3(-rp.slope, 1.0));
        w.rippleVariance = rp.variance;
        ApplyWetness(s, w);
    }
}

// --- Dispatcher ------------------------------------------------------------------------------------

Surface EvaluateMaterial(MaterialInput i, out float puddle) {
    GpuMaterial m = i.m;
    Surface s;
    s.baseColor = m.baseColor;
    s.roughness = m.roughness;
    s.metallic = m.metallic;
    s.f0 = m.f0;
    s.ao = i.ao;
    s.coat = m.coat;
    s.coatRoughness = m.coatRoughness;
    s.N = i.N;
    s.emissive = 0;
    puddle = 0;
    float film = 0;
    // Derivative-based footprint for facades, valid on both face orientations.
    float3 fwO = abs(InvRotateQ(i.rot, i.ddxPos)) + abs(InvRotateQ(i.rot, i.ddyPos));

    if (m.shaderClass == AE_MAT_GROUND) {
        EvalGround(s, i, puddle, film);
        return s;
    }
    if (m.shaderClass == AE_MAT_NEON) {
        float NoV = abs(dot(i.N, normalize(i.eye - i.posRel)));
        // Hot centre, saturated limb. 0.7071 is the mean of the smoothstep across the tube: a thin tube must not
        // change colour with the part of it a pixel centre happens to hit.
        float3 core = lerp(i.tint, 1.0, 0.35 * lerp(smoothstep(0.35, 1.0, NoV), 0.7071, i.thin));
        s.baseColor = 0.03;
        s.emissive = core * m.emissiveNits * i.emissiveScale;
        return s;
    }
    if (m.shaderClass == AE_MAT_EMISSIVE) {
        s.emissive = m.emissiveColor * lerp(1.0, i.tint, m.flake) * m.emissiveNits * i.emissiveScale;
        return s;
    }
    if (m.shaderClass == AE_MAT_GLASS) return s;  // laminated glass: no texture detail, never absorbs water
    if (m.shaderClass == AE_MAT_SIGN) {
        float2 fw = abs(i.ddxUv) + abs(i.ddyUv);
        s.baseColor = 0.02;
        s.roughness = 0.12;
        s.emissive = SignArt(i.uv, max(i.scale.xz, 0.2), fw, i.phase, i.tint, gFrame.time) * m.emissiveNits * i.emissiveScale;
        return s;
    }

    float3 wp = WorldPos(i.posRel);
    float3 nO = InvRotateQ(i.rot, i.N);
    float3 p = i.objPos + i.phase * 7.0;
    Triplanar tp = SampleTriplanar(m.textureLayer, p, nO, m.uvScale, InvRotateQ(i.rot, i.ddxPos), InvRotateQ(i.rot, i.ddyPos), m.normalStrength);
    s.baseColor = saturate(m.baseColor * i.tint * tp.t.albedo);
    s.roughness = saturate(m.roughness * tp.t.roughness);
    s.ao *= lerp(1.0, tp.t.cavity, 0.7);
    s.N = RotateQ(i.rot, tp.nObj);

    if (m.shaderClass == AE_MAT_PAINT) {
        // Carbon-ceramic: coloured base with metallic flake under a clear coat.
        float2 fp = (abs(nO.z) > 0.6 ? i.objPos.xy : i.objPos.yz) * 340.0;
        float flake = Hash21(floor(fp)) * saturate(1.0 - length(i.ddxPos) * 170.0);
        s.metallic = m.metallic * (0.55 + 0.45 * flake);
        s.baseColor = saturate(i.tint * m.baseColor * (0.85 + 0.6 * flake * m.flake));
        s.roughness = m.roughness;
        s.N = i.N;
    }
    if (m.shaderClass == AE_MAT_FACADE && abs(nO.z) < 0.7) {
        const bool xFace = abs(nO.x) > abs(nO.y);
        EvalFacade(s, i, float2(xFace ? fwO.y : fwO.x, fwO.z));
    }
    ApplyWeathering(s, m, wp, i.N, i.ddxPos, i.ddyPos, i.phase);

    if (gFrame.materialFlags & 2u) {
        film = saturate(gFrame.wetness * i.wetMask) * lerp(0.55, 1.0, saturate(i.N.z + 0.4));
        // Water running down vertical faces.
        float vertical = 1.0 - abs(i.N.z);
        if (m.drip > 0.0 && vertical > 0.5) {
            float lane = (abs(i.N.x) > abs(i.N.y) ? wp.y : wp.x) * 5.0;
            float run = ValueNoise(float2(lane, wp.z * 0.35 + gFrame.time * 0.5)) * ValueNoise(float2(lane * 2.7, wp.z * 1.1 + gFrame.time * 1.3));
            film = saturate(film + (smoothstep(0.30, 0.55, run) - 0.25) * m.drip * gFrame.wetness);
        }
        WetInput w;
        w.film = film;
        w.puddle = 0;
        w.porosity = m.porosity;
        w.ripple = i.N;
        w.rippleVariance = 0;
        ApplyWetness(s, w);
        if (m.shaderClass == AE_MAT_PAINT && !i.lite && gFrame.rainRate > 0.1 && i.N.z > 0.15) {  // beads on the clear coat
            float2 g = (i.objPos.xy + i.phase) * 95.0;
            float px = length(i.ddxPos) * 95.0;
            float2 h = Hash22(floor(g));
            float2 d = frac(g) - 0.5 - (h - 0.5) * 0.45;
            float r = 0.18 + 0.20 * h.x;
            float bead = saturate(1.0 - length(d) / r) * saturate(1.2 - px * 1.6);
            s.N = normalize(s.N + float3(d / r, 0) * step(0.001, bead) * 0.55 * saturate(1.2 - px * 1.6));
        }
    }
    return s;
}
#endif
