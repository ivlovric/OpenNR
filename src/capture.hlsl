// [capture 2026-11-27] RT-pair capture inside the OpenNR provider (replaces the ReShade RTPairCapture add-on capture path).
// Inputs are the resources the game hands to the upscaler (ffxDispatchDescUpscale): render-res colour (pre-tonemap, jittered,
// pre-UI), raw device depth, motion vectors. All work runs on the game's command list inside ffxDispatch, BEFORE the net.
//   CSCapAcc : MV accumulation since the previous SAVED frame, render-res, backward chaining (same as add-on mvacc_cs.hlsl):
//              acc_new(p) = m(p) + acc_old(p + m(p))  bilinear; z = valid (chain stayed on screen), w = composed frames
//   CSCapSum : running sum of colour + luma^2 (single-pair N-frame average and noise.std)
//   CSCapOut : capture-res pack (S x S block): area-mean colour, nearest depth (min linear, raw Z of that pixel),
//              mean accumulated MV / S, single-frame MV / S, 6 dwords per pixel into a raw buffer
struct CapParams {
    uint rendW, rendH, mvW, mvH;        // 0..3
    float mvSX, mvSY, mul, farPlane;    // 4..7  mvSX/Y: MV texel * mvS = UV offset (motionVectorScale / mvW,H); mul: extra multiplier
    uint flags, capW, capH, S;          // 8..11 flags: 1 depth inverted, 2 reset acc, 4 invalidate chain, 8 colour from Sum (avg), 16 sum reset, 32 have MV
    uint avgN, frameId, pad0, pad1;     // 12..15
};
ConstantBuffer<CapParams> C : register(b0);
Texture2D<float4> gCol : register(t0);
Texture2D<float>  gDep : register(t1);
Texture2D<float2> gMv  : register(t2);
RWStructuredBuffer<float4> gAccOld : register(u0);
RWStructuredBuffer<float4> gAccNew : register(u1);
RWStructuredBuffer<float4> gSum    : register(u2);
RWByteAddressBuffer        gOut    : register(u3);

float2 mvAt(uint2 p) {   // single-frame game MV at render pixel p, in render pixels (backward: prev = p + m)
    if ((C.flags & 32) == 0) return 0;
    float2 uv = (float2(p) + 0.5) / float2(C.rendW, C.rendH);
    int2 mc = min(int2(uv * float2(C.mvW, C.mvH)), int2(C.mvW, C.mvH) - 1);
    float2 m = gMv.Load(int3(max(mc, 0), 0)) * float2(C.mvSX, C.mvSY) * float2(C.rendW, C.rendH) * C.mul;
    return (all(isfinite(m))) ? m : 0;
}
float4 bilAcc(float2 q) {
    float2 mx = float2(C.rendW, C.rendH) - 1.0;
    q = clamp(q, 0.0, mx);
    int2 i0 = int2(floor(q)); int2 i1 = min(i0 + 1, int2(mx)); float2 f = q - float2(i0);
    float4 a = gAccOld[i0.y * C.rendW + i0.x], b = gAccOld[i0.y * C.rendW + i1.x];
    float4 c = gAccOld[i1.y * C.rendW + i0.x], d = gAccOld[i1.y * C.rendW + i1.x];
    return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}
[numthreads(8, 8, 1)] void CSCapAcc(uint3 id : SV_DispatchThreadID) {
    if (id.x >= C.rendW || id.y >= C.rendH) return;
    float2 m = mvAt(id.xy);
    float2 q = float2(id.xy) + m;
    bool inside = all(q >= -0.5) && all(q <= float2(C.rendW, C.rendH) - 0.5);
    float4 prev = float4(0, 0, 1, 0);
    if ((C.flags & 2) == 0) prev = bilAcc(q);
    float v = inside ? prev.z : 0.0;
    if (C.flags & 4) v = 0.0;            // game reset / missing MV inside the span: chain broken
    gAccNew[id.y * C.rendW + id.x] = float4(m + prev.xy, v, prev.w + 1.0);
}
float lumOf(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float3 colAt(uint2 p) { float3 c = gCol.Load(int3(p, 0)).rgb; return all(isfinite(c)) ? c : 0; }
[numthreads(8, 8, 1)] void CSCapSum(uint3 id : SV_DispatchThreadID) {
    if (id.x >= C.rendW || id.y >= C.rendH) return;
    float3 c = colAt(id.xy); float l = lumOf(c);
    uint i = id.y * C.rendW + id.x;
    float4 s = (C.flags & 16) ? 0 : gSum[i];
    gSum[i] = s + float4(c, l * l);
}
float linOf(float raw) {   // ReShade linearisation, near = 1 (same as opennr.hlsl gdepthOf and the add-on depth.linear)
    float d = (C.flags & 1) ? 1.0 - raw : raw;
    return saturate(d / (C.farPlane - d * (C.farPlane - 1.0)));
}
uint h2(float a, float b) { return f32tof16(clamp(a, -65504.0, 65504.0)) | (f32tof16(clamp(b, -65504.0, 65504.0)) << 16); }
[numthreads(8, 8, 1)] void CSCapOut(uint3 id : SV_DispatchThreadID) {
    if (id.x >= C.capW || id.y >= C.capH) return;
    const uint S = max(C.S, 1u);
    float3 col = 0; float sd = 0; float best = 2.0, braw = 0.0;
    float2 acc = 0; float valid = 1.0, cnt = 0;
    const bool avg = (C.flags & 8) != 0; const float invN = 1.0 / float(max(C.avgN, 1u));
    for (uint dy = 0; dy < S; dy++) for (uint dx = 0; dx < S; dx++) {
        uint2 p = min(id.xy * S + uint2(dx, dy), uint2(C.rendW - 1, C.rendH - 1));
        uint i = p.y * C.rendW + p.x;
        if (avg) { float4 s = gSum[i]; float3 m = s.rgb * invN; col += m; float l = lumOf(m); sd += sqrt(max(0.0, s.w * invN - l * l)); }
        else col += colAt(p);
        float raw = gDep.Load(int3(p, 0)); float lin = linOf(raw);
        if (lin < best) { best = lin; braw = raw; }
        float4 a = gAccNew[i]; acc += a.xy; valid = min(valid, a.z); cnt += a.w;
    }
    const float inv = 1.0 / float(S * S);
    col *= inv; sd *= inv; acc *= inv / float(S); cnt *= inv;
    uint2 pc = min(id.xy * S + S / 2, uint2(C.rendW - 1, C.rendH - 1));
    float2 m1 = mvAt(pc) / float(S);
    uint o = (id.y * C.capW + id.x) * 24;
    gOut.Store4(o, uint4(h2(col.r, col.g), h2(col.b, valid), asuint(braw), h2(acc.x, acc.y)));
    gOut.Store2(o + 16, uint2(h2(cnt, m1.x), h2(m1.y, sd)));
}
