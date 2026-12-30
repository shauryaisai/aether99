// Sky for planar and probe views, drawn after geometry at the far plane (depth 0 in reverse-Z).
#include "fog.hlsli"

struct SkyPush { float4x4 invViewProj; float4 plane; float3 eye; uint planar; };
AE_PUSH(SkyPush, pc);
struct SkyOut { float4 pos : SV_Position; float2 ndc : TEXCOORD0; };

SkyOut SkyVS(uint vid : SV_VertexID) {
    SkyOut o;
    float2 q = float2((vid << 1) & 2, vid & 2) * 2.0 - 1.0;
    o.pos = float4(q, 0.0, 1.0);
    o.ndc = q;
    return o;
}
float4 SkyPS(SkyOut i) : SV_Target0 {
    float4 h = mul(pc.invViewProj, float4(i.ndc, gFrame.nearZ, 1.0));
    float3 d = normalize(h.xyz / h.w - pc.eye);
    float3 c = SkyRadiance(d, pc.planar != 0u);
    // Same far-field haze as the main view: march to where the smog layer has thinned out.
    float3 start = pc.eye;
    if (pc.planar) {
        float de = dot(pc.plane, float4(pc.eye, 1)), dn = dot(pc.plane.xyz, d);
        if (dn > 1e-4) start = pc.eye + d * max(-de / dn, 0.0);
    }
    c = AnalyticFog(c, start, start + d * 1500.0);
    return float4(min(c * gFrame.preExposure, 64000.0), 1500.0);
}
