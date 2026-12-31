// [genstyle 2026-12-05] OpenNR generative style mode passes. Same root signature as opennr.hlsl:
//   b0 48 root constants (S below, NOT the opennr Params), table1: t0 depth, t1 MV, t2 colour (unused), u0 output (RW, in place)
//   t3 (root SRV) residual from the sidecar: half4 per pixel (uint2), resW x resH, upload heap
//   t4 font, t5 (root SRV) style state read, u3 (root UAV) style state write, u1 (root UAV) packed RGBA8 down image, u4 stats
// State per gen pixel: [2i] = acc.rgb (display-domain residual, low band), lin depth ; [2i+1] = map0.xy, map1.xy
// (uv in the request frame k for the current pixel: lets a residual that arrives N frames later land on the right geometry).
#include "font_table.hlsl"
struct SParams {
    uint dispW, dispH, genW, genH;            // 0..3
    uint rendW, rendH, mvW, mvH;              // 4..7
    float mvScaleX, mvScaleY, exposure, farPlane;  // 8..11
    uint flags, tonemap, textLen, resWH;      // 12..15  resWH = resW | resH << 16
    float alpha, gain, chromaLim, meanLum;    // 16..19  chromaLim < 0: off
    float zth, fade, split, hudY;             // 20..23  split <= 0: off
    uint pad0, pad1, pad2, pad3;              // 24..27
    uint4 text[5];                            // 28..47  80 chars
};
// flags: 1 depth inverted, 4 non-linear (sRGB) colour, 32 have MV, 64 reset/no state, 128 start req map0, 256 start map1,
//        512 arrival from map0, 1024 arrival from map1, 2048 HUD text, 4096 luma only, 8192 acc empty (first arrival = replace)
ConstantBuffer<SParams> S : register(b0);
Texture2D<float> gDepth : register(t0);
Texture2D<float2> gMV : register(t1);
StructuredBuffer<uint2> gRes : register(t3);
StructuredBuffer<float4> gState : register(t5);
RWTexture2D<float4> gOut : register(u0);
RWStructuredBuffer<uint> gDown : register(u1);
RWStructuredBuffer<float4> gStateRW : register(u3);
RWStructuredBuffer<int> gStats : register(u4);

float3 srgbOETF(float3 l) { l = saturate(l); return select(l <= 0.0031308, l * 12.92, 1.055 * pow(l, 1.0 / 2.4) - 0.055); }
float3 srgbEOTF(float3 s) { s = saturate(s); return select(s <= 0.04045, s / 12.92, pow((s + 0.055) / 1.055, 2.4)); }
static const float A_ = 2.51, B_ = 0.03, C_ = 2.43, D_ = 0.59, E_ = 0.14;
float3 acesFit(float3 x) { return saturate((x * (A_ * x + B_)) / (x * (C_ * x + D_) + E_)); }
float3 acesInv(float3 y) { y = min(saturate(y), 0.999); float3 a = A_ - C_ * y, b = B_ - D_ * y; return (-b + sqrt(max(b * b + 4.0 * a * E_ * y, 0))) / max(2.0 * a, 1e-6); }
float3 toDisplay(float3 c) {   // same transform as opennr.hlsl (sRGB(Reinhard(hdr * ev)) by default)
    if (S.flags & 4) return saturate(c);
    c = max(c, 0) * S.exposure;
    float3 t = (S.tonemap == 0) ? acesFit(c) : (S.tonemap == 1) ? c / (1.0 + c) : saturate(c);
    return srgbOETF(t);
}
float3 fromDisplay(float3 s) {
    if (S.flags & 4) return saturate(s);
    float3 t = srgbEOTF(s);
    float3 c = (S.tonemap == 0) ? acesInv(t) : (S.tonemap == 1) ? min(t, 0.999) / (1.0 - min(t, 0.999)) : t;
    return c / max(S.exposure, 1e-6);
}
float lum(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float linDepthAt(float2 uv) {   // linear depth 0..1 (ReShade linearisation, near = 1), relative threshold like the offline v3 (ZTH * z)
    int2 dp = clamp(int2(uv * float2(S.rendW, S.rendH)), 0, int2(S.rendW - 1, S.rendH - 1));
    uint dw, dh; gDepth.GetDimensions(dw, dh);   // [depthfix 2026-12-24] depth may be smaller than the render size
    if (dw != S.rendW || dh != S.rendH) dp = clamp(int2((float2(dp) + 0.5) * float2(dw, dh) / max(float2(S.rendW, S.rendH), 1.0)), 0, int2(dw, dh) - 1);
    float raw = gDepth.Load(int3(dp, 0)); float d = (S.flags & 1) ? 1.0 - raw : raw;
    return saturate(d / (S.farPlane - d * (S.farPlane - 1.0)));
}
float2 mvAt(float2 uv) {   // uv offset to the previous frame (FFX: prev = uv + mv)
    if ((S.flags & 32) == 0) return 0;
    int2 rp = clamp(int2(uv * float2(S.mvW, S.mvH)), 0, int2(S.mvW - 1, S.mvH - 1));
    return gMV.Load(int3(rp, 0)) * float2(S.mvScaleX, S.mvScaleY);
}

// ---- 1: final output (display res, HDR) -> display domain, box-downsample to gen res, RGBA8 + log-luma stats
groupshared int gsLog, gsCnt;
[numthreads(8, 8, 1)] void CSStyleDown(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupThreadID) {
    if (gid.x == 0 && gid.y == 0) { gsLog = 0; gsCnt = 0; }
    GroupMemoryBarrierWithGroupSync();
    if (id.x < S.genW && id.y < S.genH) {
        float2 sx = float2(S.dispW, S.dispH) / float2(S.genW, S.genH);
        uint nx = clamp((uint)ceil(sx.x - 1e-3), 1, 4), ny = clamp((uint)ceil(sx.y - 1e-3), 1, 4);
        float3 acc = 0, accHdr = 0;
        for (uint j = 0; j < ny; j++) for (uint i = 0; i < nx; i++) {
            int2 q = int2((id.xy + (float2(i, j) + 0.5) / float2(nx, ny)) * sx);
            float3 hdr = gOut[min(q, int2(S.dispW - 1, S.dispH - 1))].rgb;
            accHdr += max(hdr, 0); acc += toDisplay(hdr);
        }
        acc /= (nx * ny); accHdr /= (nx * ny);
        uint4 b = uint4(saturate(float4(acc, 1)) * 255.0 + 0.5);
        gDown[id.y * S.genW + id.x] = b.r | (b.g << 8) | (b.b << 16) | (255u << 24);
        float ll = log(max(lum(accHdr), 1e-4));
        InterlockedAdd(gsLog, int(ll * 1000.0 + (ll >= 0 ? 0.5 : -0.5)));
        InterlockedAdd(gsCnt, 1);
    }
    GroupMemoryBarrierWithGroupSync();
    if (gid.x == 0 && gid.y == 0 && gsCnt > 0) { InterlockedAdd(gStats[0], gsLog); InterlockedAdd(gStats[1], gsCnt); }
}

// ---- 2: warp the style state with the game MV (gen res), depth disocclusion, temporal blend of a newly arrived residual
float4 stBil(float2 uv, uint k) {   // bilinear state field k (0 acc+depth, 1 maps), align_corners = False
    float2 sp = uv * float2(S.genW, S.genH) - 0.5; int2 p0 = (int2)floor(sp); float2 f = sp - p0; int2 m = int2(S.genW - 1, S.genH - 1);
    int2 a = clamp(p0, 0, m), b = clamp(p0 + int2(1, 0), 0, m), c = clamp(p0 + int2(0, 1), 0, m), d = clamp(p0 + 1, 0, m);
    float4 A = gState[2 * (a.y * S.genW + a.x) + k], B = gState[2 * (b.y * S.genW + b.x) + k];
    float4 C = gState[2 * (c.y * S.genW + c.x) + k], D = gState[2 * (d.y * S.genW + d.x) + k];
    return lerp(lerp(A, B, f.x), lerp(C, D, f.x), f.y);
}
float stDepthNearest(float2 uv) {
    int2 p = clamp(int2(uv * float2(S.genW, S.genH)), 0, int2(S.genW - 1, S.genH - 1));
    return gState[2 * (p.y * S.genW + p.x)].w;
}
float3 resAt(uint2 r) { uint2 v = gRes[r.y * (S.resWH & 0xffff) + r.x]; return float3(f16tof32(v.x), f16tof32(v.x >> 16), f16tof32(v.y)); }
float3 resBil(float2 uv) {
    uint rw = S.resWH & 0xffff, rh = S.resWH >> 16;
    float2 sp = saturate(uv) * float2(rw, rh) - 0.5; int2 p0 = (int2)floor(sp); float2 f = sp - p0; int2 m = int2(rw - 1, rh - 1);
    float3 A = resAt(clamp(p0, 0, m)), B = resAt(clamp(p0 + int2(1, 0), 0, m)), C = resAt(clamp(p0 + int2(0, 1), 0, m)), D = resAt(clamp(p0 + 1, 0, m));
    return lerp(lerp(A, B, f.x), lerp(C, D, f.x), f.y);
}
bool disoccAt(float2 uv) {   // offline v3: |warp(z_prev) - z| > ZTH * z, or out of bounds
    float2 q = uv + mvAt(uv);
    if (any(q < 0) || any(q > 1)) return true;
    float z = linDepthAt(uv), zp = stDepthNearest(q);
    return abs(zp - z) > S.zth * max(z, 1e-3);
}
[numthreads(8, 8, 1)] void CSStyleWarp(uint3 id : SV_DispatchThreadID) {
    if (id.x >= S.genW || id.y >= S.genH) return;
    const float2 texel = 1.0 / float2(S.genW, S.genH);
    const float2 uv = (id.xy + 0.5) * texel;
    const float z = linDepthAt(uv);
    const bool fresh = (S.flags & 64) != 0;
    float3 accW = 0; float4 maps = float4(uv, uv); bool dd = true;
    if (!fresh) {
        const float2 q = uv + mvAt(uv);
        dd = false;   // 3x3 max-pool of the disocclusion mask (offline: F.max_pool2d(d, 3, 1, 1))
        [unroll] for (int j = -1; j <= 1; j++) [unroll] for (int i = -1; i <= 1; i++) {
            float2 u2 = (clamp(int2(id.xy) + int2(i, j), 0, int2(S.genW - 1, S.genH - 1)) + 0.5) * texel;
            if (disoccAt(u2)) dd = true;
        }
        accW = dd ? stBil(uv, 0).rgb : stBil(q, 0).rgb;   // disoccluded: unwarped neighbourhood (low band, until the next arrival replaces it)
        maps = stBil(saturate(q), 1);
    }
    float3 acc = accW * S.fade;
    if (S.flags & (512 | 1024)) {   // arrival first (uses the warped map of its request), then a new request may reset a map
        float3 rn = resBil((S.flags & 512) ? maps.xy : maps.zw);
        acc = ((S.flags & 8192) || dd || fresh) ? rn : S.alpha * accW + (1.0 - S.alpha) * rn;
    } else if (fresh) acc = 0;
    if (S.flags & 128) maps.xy = uv;
    if (S.flags & 256) maps.zw = uv;
    const uint o = 2 * (id.y * S.genW + id.x);
    gStateRW[o] = float4(acc, z); gStateRW[o + 1] = maps;
}

// ---- 3: add the residual to the final output (display res), effect controls, optional split view + HUD line
bool textPixel(uint2 p) {
    const uint X0 = 10, Y0 = (uint)S.hudY;
    if (p.x < X0 || p.y < Y0) return false;
    uint cx = (p.x - X0) / FONT_W, cy = p.y - Y0;
    if (cy >= FONT_H || cx >= S.textLen) return false;
    uint ch = (S.text[cx >> 4][(cx >> 2) & 3] >> ((cx & 3) * 8)) & 0xff; if (ch < 32 || ch > 126) return false;
    uint bit = cy * FONT_W + (p.x - X0) % FONT_W, gi = (ch - 32) * 3;
    return (FONT[gi + (bit >> 5)] >> (bit & 31)) & 1;
}
bool textEdge(uint2 p) {
    [unroll] for (int dy = -1; dy <= 1; dy++) [unroll] for (int dx = -1; dx <= 1; dx++)
        if ((dx != 0 || dy != 0) && textPixel(uint2(int2(p) + int2(dx, dy)))) return true;
    return false;
}
[numthreads(8, 8, 1)] void CSStyleApply(uint3 id : SV_DispatchThreadID) {
    if (id.x >= S.dispW || id.y >= S.dispH) return;
    float4 c = gOut[id.xy];
    float3 outC = c.rgb;
    const bool left = S.split > 0 && id.x < S.split * S.dispW;
    if ((S.flags & 64) == 0 && S.gain > 1e-5 && !left) {
        float2 uv = (id.xy + 0.5) / float2(S.dispW, S.dispH);
        float3 a = stBil(uv, 0).rgb;
        a -= S.meanLum;                                  // brightness compensation (0 when off)
        float L = lum(a); float3 ch = a - L;
        if (S.flags & 4096) ch = 0;                      // luma only
        else if (S.chromaLim >= 0) { float n = length(ch); if (n > S.chromaLim) ch *= S.chromaLim / max(n, 1e-6); }
        a = (L + ch) * S.gain;
        float3 t = toDisplay(c.rgb), t2 = saturate(t + a);
        outC = (S.flags & 4) ? t2 : c.rgb + (fromDisplay(t2) - fromDisplay(t));
    }
    if (S.split > 0 && abs((float)id.x - S.split * S.dispW) < 1.5) outC = fromDisplay(float3(0.8, 0.8, 0.16));
    if (S.flags & 2048) {
        if (textPixel(id.xy)) outC = fromDisplay(float3(0.95, 0.8, 0.45));
        else if (id.y + 2 >= (uint)S.hudY && id.y < (uint)S.hudY + FONT_H + 2 && textEdge(id.xy)) outC = outC * 0.25;
    }
    gOut[id.xy] = float4(outC, c.a);
}
