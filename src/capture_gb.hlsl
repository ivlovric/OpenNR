// [capch 2026-12-13] G-buffer pack for the OpenNR plugin capture (Capture page channel toggles).
// One thread per capture pixel (CaptureScale 1 = render pixel 1:1). Reads the game / RR textures through SRVs (float view),
// writes 8 dwords (16 halves) per pixel: albedo RGB, spec albedo RGB, normal XYZ, roughness, hit_dist, reactive, transparency, exposure, 2 spare.
// Channels whose bit is not set in C.mask are written as 0.
struct GbParams { uint rendW, rendH, capW, capH; uint S, mask, roughMode, pad0; uint4 pad1; uint4 pad2; };
ConstantBuffer<GbParams> C : register(b0);
Texture2D<float4> tDiff   : register(t0);
Texture2D<float4> tSpec   : register(t1);
Texture2D<float4> tNrm    : register(t2);
Texture2D<float4> tRgh    : register(t3);
Texture2D<float4> tHit    : register(t4);
Texture2D<float4> tReact  : register(t5);
Texture2D<float4> tTransp : register(t6);
Texture2D<float4> tExpo   : register(t7);
RWByteAddressBuffer gOut  : register(u0);

uint h2(float a, float b) {
    a = isfinite(a) ? a : 0.0; b = isfinite(b) ? b : 0.0;
    return f32tof16(clamp(a, -65504.0, 65504.0)) | (f32tof16(clamp(b, -65504.0, 65504.0)) << 16);
}
[numthreads(8, 8, 1)] void CSCapGb(uint3 id : SV_DispatchThreadID) {
    if (id.x >= C.capW || id.y >= C.capH) return;
    const uint S = max(C.S, 1u);
    const int3 p = int3(min(id.xy * S + S / 2, uint2(C.rendW - 1, C.rendH - 1)), 0);
    const float4 z = 0;
    float4 d = (C.mask & 1)  ? tDiff.Load(p) : z;
    float4 s = (C.mask & 2)  ? tSpec.Load(p) : z;
    float4 n = (C.mask & 4)  ? tNrm.Load(p)  : z;
    float  r = 0.0;
    if (C.mask & 8) r = (C.roughMode == 1) ? tNrm.Load(p).a : tRgh.Load(p).r;
    float  h = (C.mask & 16)  ? tHit.Load(p).r    : 0.0;
    float  re = (C.mask & 32) ? tReact.Load(p).r  : 0.0;
    float  tr = (C.mask & 64) ? tTransp.Load(p).r : 0.0;
    float  ex = (C.mask & 128) ? tExpo.Load(int3(0, 0, 0)).r : 0.0;
    const uint o = (id.y * C.capW + id.x) * 32;
    gOut.Store4(o,      uint4(h2(d.r, d.g), h2(d.b, s.r), h2(s.g, s.b), h2(n.x, n.y)));
    gOut.Store4(o + 16, uint4(h2(n.z, r), h2(h, re), h2(tr, ex), 0u));
}
