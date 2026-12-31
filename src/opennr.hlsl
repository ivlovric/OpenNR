// OpenNR provider passes. One root signature for all entry points:
//   b0  : 48 root constants (P), t0 depth (SRV), t1 motion vectors (SRV), t2 colour (SRV, passthrough),
//   u0  : output colour (RW, in-place), u1 : net rgb input (NCHW), u2 : net gdepth input,
//   t3  : delta buffer (NCHW 3 planes, net res), t4 : font bitmap,
//   u3/t5 : history float4 (mv.xy, gdepth, _) x NHIST, u4 : stats (logSum, count, ok, total)
//   t6 : previous packed rgb (NCHW), u5 : last display (NCHW 3), u6 : hist rgb (NCHW 3), u7 : has (1)
#include "font_table.hlsl"
#define NHIST 8
struct Params {
    uint dispW, dispH, netW, netH;       // 0..3
    uint rendW, rendH, flags, mode;      // 4..7  flags: 1 depthInverted, 2 hdr, 4 nonLinear(sRGB), 8 haveDelta (8192: it is a full rgb image, manifest output.mode = rgb), 16 overlay, 32 haveMV, 64 final-output pass (split divider), 128 voxel debug view (t6 = debug image, pad0 = w | h<<16)
    float strength, exposure, farPlane, gain; // 8..11
    float split, mvScaleX, mvScaleY, age; // 12..15
    uint tonemap, textLen, mvW, mvH;     // 16..19  tonemap: 0 ACES fit, 1 Reinhard, 2 none
    uint frameId, srcFrame, histN, pad0; // 20..23
    float depthTol, maxLag, smooth, evUsed; // 24..27
    uint4 text[5];                       // 28..47  80 chars
};
ConstantBuffer<Params> P : register(b0);
Texture2D<float> gDepth : register(t0);
// [depthfix 2026-12-24] depth may be smaller than the render size (standalone dynamic resolution, e.g. 1716x968 vs 2560x1440):
// map a render-res depth pixel onto the actual depth texture (identity when the sizes match).
int2 depthAt(int2 q) {
    uint dw, dh; gDepth.GetDimensions(dw, dh);
    if (dw == P.rendW && dh == P.rendH) return q;
    float2 t = (float2(q) + 0.5) * float2(dw, dh) / max(float2(P.rendW, P.rendH), 1.0);
    return clamp(int2(t), int2(0, 0), int2(dw, dh) - 1);
}
Texture2D<float2> gMV : register(t1);
Texture2D<float4> gColorIn : register(t2);
StructuredBuffer<float> gDelta : register(t3);
StructuredBuffer<float4> gHist : register(t5);
RWTexture2D<float4> gOut : register(u0);
RWStructuredBuffer<float> gNetIn : register(u1);
RWStructuredBuffer<float> gNetDep : register(u2);
RWStructuredBuffer<float4> gHistRW : register(u3);
RWStructuredBuffer<uint> gStats : register(u4);
// R24 temporal history: previous packed rgb (NCHW) + current-frame hist/has tensors
StructuredBuffer<float> gPrevRgb : register(t6);
Texture2D<float> gReactive : register(t7);
Texture2D<float> gTransp : register(t8);
RWStructuredBuffer<float> gLastDisp : register(u5);   // NCHW 3ch, unwarped previous display
RWStructuredBuffer<float> gHistRgb : register(u6);    // NCHW 3ch, reprojected history (+ rgb fill)
RWStructuredBuffer<float> gHas : register(u7);        // 1ch, 0/1

float3 srgbOETF(float3 l) { l = saturate(l); return select(l <= 0.0031308, l * 12.92, 1.055 * pow(l, 1.0 / 2.4) - 0.055); }
float3 srgbEOTF(float3 s) { s = saturate(s); return select(s <= 0.04045, s / 12.92, pow((s + 0.055) / 1.055, 2.4)); }
static const float A_ = 2.51, B_ = 0.03, C_ = 2.43, D_ = 0.59, E_ = 0.14;
float3 acesFit(float3 x) { return saturate((x * (A_ * x + B_)) / (x * (C_ * x + D_) + E_)); }
float3 acesInv(float3 y) { y = min(saturate(y), 0.999); float3 a = A_ - C_ * y, b = B_ - D_ * y; return (-b + sqrt(max(b * b + 4.0 * a * E_ * y, 0))) / max(2.0 * a, 1e-6); }
// scene colour -> display-like sRGB 0..1 (the domain the nets were trained on) and back
float3 toDisplay(float3 c) {
    if (P.flags & 4) return saturate(c);                     // already non-linear sRGB
    c = max(c, 0) * P.exposure;
    float3 t = (P.tonemap == 0) ? acesFit(c) : (P.tonemap == 1) ? c / (1.0 + c) : saturate(c);
    return srgbOETF(t);
}
float3 fromDisplay(float3 s) {
    if (P.flags & 4) return saturate(s);
    float3 t = srgbEOTF(s);
    float3 c = (P.tonemap == 0) ? acesInv(t) : (P.tonemap == 1) ? min(t, 0.999) / (1.0 - min(t, 0.999)) : t;
    return c / max(P.exposure, 1e-6);
}
float gdepthOf(float raw) {
    float d = (P.flags & 1) ? 1.0 - raw : raw;
    // [rebuild2 2026-12-18] Hogwarts Legacy (UE4) hands FSR a linear view-space depth in an R32_FLOAT texture (raw 150..1400,
    // create flags without DEPTH_INVERTED): treated as device depth the ReShade linearisation saturated to 0 -> net gdepth all 0,
    // voxel pose never fitted (depth median 0) and the voxel debug views were black. Device depth is always <= 1, so raw > 1 = linear
    // view depth: map it to the same linear 0..1 range with the ReShade far plane (far objects clamp to 1 = sky, as before).
    float lin = raw > 1.0 ? saturate(raw / max(P.farPlane, 1.0)) : saturate(d / (P.farPlane - d * (P.farPlane - 1.0)));   // ReShade linearisation, near = 1
    return log2(1.0 + 1000.0 * lin) / log2(1001.0);
}
float lum(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float sampleMask(Texture2D<float> tex, float2 uv) {
    uint mw = 0, mh = 0; tex.GetDimensions(mw, mh);
    if (mw == 0 || mh == 0) return 0.0;
    int2 q = clamp(int2(uv * float2(mw, mh)), int2(0, 0), int2(mw, mh) - 1);
    return saturate(tex.Load(int3(q, 0)));
}

// ---- pass 0: passthrough copy colour (render res) -> output (display res), used when no real upscaler is chained
[numthreads(8, 8, 1)] void CSCopy(uint3 id : SV_DispatchThreadID) {
    if (id.x >= P.dispW || id.y >= P.dispH) return;
    float2 sp = (id.xy + 0.5) * float2(P.rendW, P.rendH) / float2(P.dispW, P.dispH) - 0.5;
    int2 p0 = (int2)floor(sp); float2 f = sp - p0; int2 m = int2(P.rendW - 1, P.rendH - 1);
    float4 a = gColorIn.Load(int3(clamp(p0, 0, m), 0)), b = gColorIn.Load(int3(clamp(p0 + int2(1, 0), 0, m), 0));
    float4 c = gColorIn.Load(int3(clamp(p0 + int2(0, 1), 0, m), 0)), d = gColorIn.Load(int3(clamp(p0 + 1, 0, m), 0));
    gOut[id.xy] = lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
}

float2 mvAtDisplay(float2 uv) {
    int2 rp = min(int2(uv * float2(P.mvW, P.mvH)), int2(P.mvW - 1, P.mvH - 1));
    return gMV.Load(int3(max(rp, 0), 0)) * float2(P.mvScaleX, P.mvScaleY);
}

// ---- pass 1: pack output colour + depth into the net input at net res, and write MV/depth history + log-luma stats
groupshared int gsLog, gsCnt;
[numthreads(8, 8, 1)] void CSPack(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupThreadID) {
    if (gid.x == 0 && gid.y == 0) { gsLog = 0; gsCnt = 0; }
    GroupMemoryBarrierWithGroupSync();
    if (id.x < P.netW && id.y < P.netH) {
        float2 sx = float2(P.dispW, P.dispH) / float2(P.netW, P.netH);
        uint nx = clamp((uint)ceil(sx.x - 1e-3), 1, 4), ny = clamp((uint)ceil(sx.y - 1e-3), 1, 4);
        float3 acc = 0, accHdr = 0;
        for (uint j = 0; j < ny; j++) for (uint i = 0; i < nx; i++) {
            int2 q = int2((id.xy + (float2(i, j) + 0.5) / float2(nx, ny)) * sx);
            float3 hdr = gOut[min(q, int2(P.dispW - 1, P.dispH - 1))].rgb;
            accHdr += max(hdr, 0);
            acc += toDisplay(hdr);
        }
        acc /= (nx * ny); accHdr /= (nx * ny);
        float2 sz = float2(P.rendW, P.rendH) / float2(P.netW, P.netH);
        uint mx = clamp((uint)ceil(sz.x - 1e-3), 1, 4), my = clamp((uint)ceil(sz.y - 1e-3), 1, 4);
        float g = 1.0;
        for (uint j2 = 0; j2 < my; j2++) for (uint i2 = 0; i2 < mx; i2++) {
            int2 q = int2((id.xy + (float2(i2, j2) + 0.5) / float2(mx, my)) * sz);
            g = min(g, gdepthOf(gDepth.Load(int3(depthAt(min(q, int2(P.rendW - 1, P.rendH - 1))), 0))));
        }
        uint n = P.netW * P.netH, o = id.y * P.netW + id.x;
        gNetIn[o] = acc.r; gNetIn[n + o] = acc.g; gNetIn[2 * n + o] = acc.b; gNetDep[o] = g;
        if (P.pad0 & 1u) {   // [hdrvox2] P.pad0 bit 0: u5 = this slot's histRgb -> exposure-normalised linear HDR (the ACES/Reinhard input), for the voxel write when Tonemap = None
            float3 e = (P.flags & 4) ? accHdr : accHdr * P.exposure;
            gLastDisp[o] = e.r; gLastDisp[n + o] = e.g; gLastDisp[2 * n + o] = e.b;
        }
        float2 uv = (id.xy + 0.5) / float2(P.netW, P.netH);
        float2 mv = (P.flags & 1024) ? mvAtDisplay(uv) : 0;   // [vk] ring MV whenever the game gives MV (voxel pose); reprojection still gated by 32
        uint h = (P.frameId % NHIST) * n + o;
        float react = (P.flags & 32768u) ? max(sampleMask(gReactive, uv), sampleMask(gTransp, uv)) : 0.0;
        gHistRW[h] = float4(mv, g, react);
        float ll = log(max(lum(accHdr), 1e-4));
        InterlockedAdd(gsLog, int(ll * 10000.0 + (ll >= 0 ? 0.5 : -0.5)));
        InterlockedAdd(gsCnt, 1);
    }
    GroupMemoryBarrierWithGroupSync();
    if (gid.x == 0 && gid.y == 0 && gsCnt > 0) {
        InterlockedAdd(gStats[0], asuint(gsLog / gsCnt));
        InterlockedAdd(gStats[1], 1);
    }
}

float4 histAt(uint slot, float2 uv) {   // point sample history (depth-safe)
    int2 p = clamp(int2(uv * float2(P.netW, P.netH)), 0, int2(P.netW - 1, P.netH - 1));
    return gHist[slot * (P.netW * P.netH) + p.y * P.netW + p.x];
}
// [mvfix] disocclusion handling (flags 256 fix, 512 MV check; bits 16..23 rel tol x100, 24..31 abs tol in net px x10)
float depthDiffMin(uint slot, float2 uv, float dNow) {   // min |depth_src - depth_now| over the 2x2 bilinear footprint (net res)
    float2 sp = uv * float2(P.netW, P.netH) - 0.5; int2 p0 = (int2)floor(sp); int2 m = int2(P.netW - 1, P.netH - 1);
    float r = 1e9;
    [unroll] for (int k = 0; k < 4; k++) {
        int2 q = clamp(p0 + int2(k & 1, k >> 1), 0, m);
        r = min(r, abs(gHist[slot * (P.netW * P.netH) + q.y * P.netW + q.x].z - dNow));
    }
    return r;
}
// MV of the source frame at the reprojected point vs the MV used for the last step: a surface tracked consistently has
// (nearly) the same backward motion in consecutive frames; a pixel uncovered behind a moving object lands on the occluder,
// whose MV differs. Stand-in for the training fwd/bwd flow check (the game gives no forward flow).
bool mvConsistent(float2 mLast, float2 uvSrc) {
    if ((P.flags & 512) == 0) return true;
    float2 k = float2(P.netW, P.netH);
    float2 a = mLast * k, b = histAt(P.srcFrame % NHIST, uvSrc).xy * k;
    float tRel = float((P.flags >> 16) & 0xff) * 0.01, tAbs = float((P.flags >> 24) & 0xff) * 0.1;
    return length(a - b) <= tAbs + tRel * max(length(a), length(b));
}
float3 deltaAt(float2 uv) {   // bilinear, align_corners = False (same as F.interpolate)
    float2 sp = uv * float2(P.netW, P.netH) - 0.5; int2 p0 = (int2)floor(sp); float2 f = sp - p0;
    int2 m = int2(P.netW - 1, P.netH - 1); uint n = P.netW * P.netH;
    float3 r = 0;
    const bool tb = (P.flags & 2048) != 0;   // [tblend] delta' (planes 3..5 of lastDisplay, written by CSFormDisp) instead of the published delta
    [unroll] for (int k = 0; k < 4; k++) {
        int2 q = clamp(p0 + int2(k & 1, k >> 1), 0, m); float w = ((k & 1) ? f.x : 1 - f.x) * ((k >> 1) ? f.y : 1 - f.y);
        uint o = q.y * P.netW + q.x;
        r += w * (tb ? float3(gPrevRgb[3 * n + o], gPrevRgb[4 * n + o], gPrevRgb[5 * n + o]) : float3(gDelta[o], gDelta[n + o], gDelta[2 * n + o]));
    }
    return r;
}
float3 deltaSmooth(float2 uv) {   // optional 3x3 low-frequency blur in net space
    float2 texel = 1.0 / float2(P.netW, P.netH);
    float3 r = 0; float wsum = 0;
    [unroll] for (int j = -1; j <= 1; j++) [unroll] for (int i = -1; i <= 1; i++) {
        float w = (i == 0 && j == 0) ? 4 : (i == 0 || j == 0) ? 2 : 1;
        r += w * deltaAt(uv + float2(i, j) * texel); wsum += w;
    }
    return r / wsum;
}
float3 heat(float t) { t = saturate(t); return saturate(float3(1.5 - abs(4 * t - 3), 1.5 - abs(4 * t - 2), 1.5 - abs(4 * t - 1))); }
bool textPixel(uint2 p) {   // [intab] scale 1 (6x11 px glyphs, small), was 2
    const uint S = 1, X0 = 10, Y0 = 10;
    if (p.x < X0 || p.y < Y0) return false;
    uint cx = (p.x - X0) / (FONT_W * S), cy = (p.y - Y0) / S;
    if (cy >= FONT_H || cx >= P.textLen) return false;
    uint ch = (P.text[cx >> 4][(cx >> 2) & 3] >> ((cx & 3) * 8)) & 0xff; if (ch < 32 || ch > 126) return false;
    uint bit = cy * FONT_W + ((p.x - X0) / S) % FONT_W, gi = (ch - 32) * 3;
    return (FONT[gi + (bit >> 5)] >> (bit & 31)) & 1;
}
// [intab] no background box any more: only a 1 px outline around the glyphs (was a 60 %-darkened box behind the whole line)
bool textEdge(uint2 p) {
    [unroll] for (int dy = -1; dy <= 1; dy++) [unroll] for (int dx = -1; dx <= 1; dx++)
        if ((dx != 0 || dy != 0) && textPixel(uint2(int2(p) + int2(dx, dy)))) return true;
    return false;
}

// ---- pass 2: apply reprojected delta (accumulated MVs + depth reject + lag fade) + debug views + overlay
// mode: 0 result, 1 heatmap |dLum|, 2 signed (red brighter / blue darker), 3 split (left original | right result), 4 delta only
groupshared uint gsOk, gsN;
[numthreads(8, 8, 1)] void CSApply(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupThreadID) {
    if (gid.x == 0 && gid.y == 0) { gsOk = 0; gsN = 0; }
    GroupMemoryBarrierWithGroupSync();
    const bool live = id.x < P.dispW && id.y < P.dispH;
    float4 c = live ? gOut[id.xy] : 0;
    float3 y = live ? toDisplay(c.rgb) : 0, outC = c.rgb, dd = 0;
    if (live && (P.flags & 8)) {
        float2 uv = (id.xy + 0.5) / float2(P.dispW, P.dispH);
        const float2 uv0 = uv;
        const bool fix = (P.flags & 256) != 0;
        bool ok = true, chained = false;
        float2 mLast = 0;
        uint lag = (uint)max(P.age, 0);
        if ((P.flags & 32) && lag > 0 && !(P.flags & 16384)) {   // [genrgb] 16384: source already reprojected to this frame
            if (P.histN >= lag && (!fix || lag < NHIST)) {   // [mvfix] lag >= NHIST: the source ring slot is overwritten
                mLast = mvAtDisplay(uv); uv += mLast; chained = true;
                for (uint i = 1; i < lag; i++) {
                    mLast = histAt((P.frameId - i) % NHIST, uv).xy; uv += mLast;
                    if (any(uv < 0) || any(uv > 1)) { ok = false; break; }
                }
            } else {
                uv += mvAtDisplay(uv) * P.age;   // history not warm yet: constant-velocity fallback
            }
        }
        if (any(uv < 0) || any(uv > 1)) ok = false;
        int2 dp = min(int2(uv0 * float2(P.rendW, P.rendH)), int2(P.rendW - 1, P.rendH - 1));
        const float dNow = gdepthOf(gDepth.Load(int3(depthAt(dp), 0)));
        if (ok && P.depthTol > 0 && !(P.flags & 16384)) {
            float dd = fix ? depthDiffMin(P.srcFrame % NHIST, uv, dNow) : abs(histAt(P.srcFrame % NHIST, uv).z - dNow);
            if (dd > P.depthTol) ok = false;
        }
        if (ok && fix && chained) ok = mvConsistent(mLast, uv);
        if (!ok && fix && lag > 0 && lag < NHIST) {
            // [mvfix] uncovered pixel (or off-screen source): before, it got NO net result (raw game image) -> a halo that trails
            // every moving silhouette. Fall back to the result at the same screen position if the depth there matches.
            if (P.depthTol <= 0 || depthDiffMin(P.srcFrame % NHIST, uv0, dNow) <= P.depthTol) { uv = uv0; ok = true; }
        }
        float fade = ok ? 1.0 : 0.0;
        if (fade > 0 && P.age > P.maxLag && P.maxLag > 0 && !(P.flags & 16384))   // [genrgb] no lag fade for a generative output
            fade *= saturate(1.0 - (P.age - P.maxLag) / P.maxLag);
        InterlockedAdd(gsOk, ok ? 1 : 0);
        InterlockedAdd(gsN, 1);
        // strength 0 or faded-out: leave FSR/copy output untouched (round-trip identity)
        if (P.strength > 1e-6 && fade > 0) {
            float3 del = deltaAt(uv);
            if (P.smooth > 0) del = lerp(del, deltaSmooth(uv), saturate(P.smooth));
            // [outmode] flag 8192: the published buffer is the model's full image (manifest output.mode = rgb): display = model output
            // (Strength 1 = exactly the output; < 1 blends toward the game image). Else: display = rgb + delta (residual models).
            float3 y2 = (P.flags & 8192) ? lerp(y, saturate(del), saturate(P.strength) * fade) : saturate(y + P.strength * fade * del); dd = y2 - y;
            float3 res = c.rgb + (fromDisplay(y2) - fromDisplay(y));
            outC = res;
            if (P.mode == 1) outC = fromDisplay(heat(abs(lum(dd)) * P.gain));
            else if (P.mode == 2) { float s = lum(dd) * P.gain; float base = lum(y) * 0.35; outC = fromDisplay(saturate(base + (s > 0 ? float3(1, 0.35, 0.1) * s : float3(0.1, 0.4, 1) * -s))); }
            else if (P.mode == 3) { float sx = P.split * P.dispW; outC = (id.x < sx) ? c.rgb : res; }   // [hist4] divider line: final-output pass only (flag 64)
            else if (P.mode == 4) outC = fromDisplay(saturate(0.5 + dd * P.gain));
        }
    }
    // [hist4] split divider and status text are drawn only into the FINAL output (after the upscaler), never into the
    // net input, our history or the upscaler input; display 0.8 instead of 1.0 so the inverse tonemap stays moderate
    if (live && (P.flags & 128)) {   // [voxmem] voxel debug view (net-res image from the vox pass, t6), final output only
        uint vw = P.pad0 & 0xffff, vh = P.pad0 >> 16;
        uint2 q = min(uint2(float2(id.xy) * float2(vw, vh) / float2(P.dispW, P.dispH)), uint2(vw - 1, vh - 1));
        uint e = asuint(gPrevRgb[q.y * vw + q.x]);
        float3 dc = (e == 0xffffffffu) ? float3(0.02, 0.02, 0.03) : float3((e >> 8) & 15, (e >> 4) & 15, e & 15) / 15.0;
        outC = fromDisplay(dc * 0.8);   // capped like the overlay text (no bloom from inverted-tonemap whites)
    }
    if (live && (P.flags & 64) && P.mode == 3 && abs((float)id.x - P.split * P.dispW) < 1.5) outC = fromDisplay(float3(0.8, 0.8, 0.16));
    if (live && (P.flags & 16)) {
        // [hist4] display 0.8, not 1.0: fromDisplay(1) inverts the tonemap to ~1000x HDR -> game bloom/glare around the text
        // [intab] glyph = light grey; thin dark outline only on the 1 px ring around each glyph, rest of the image untouched
        if (textPixel(id.xy)) outC = fromDisplay(float3(0.85, 0.85, 0.85));
        else if (id.y < 10 + FONT_H + 2 && textEdge(id.xy)) outC = outC * 0.25;
    }
    if (live) gOut[id.xy] = float4(outC, c.a);
    GroupMemoryBarrierWithGroupSync();
    if (gid.x == 0 && gid.y == 0) { InterlockedAdd(gStats[2], gsOk); InterlockedAdd(gStats[3], gsN); }
}

// ---- R24 history: training uses in-bounds + fwd/bwd flow + depth |gdepth|<0.006 (pack_r23t vnet).
// In-game we only have the game MV buffer (t->t-1), not a reverse flow, so has_history =
// in-bounds after the MV walk + depth consistency at 0.006 (gdepth). Missing fwd/bwd is documented.
#define HIST_DEPTH_TOL 0.006

float3 nchw3At(StructuredBuffer<float> buf, int2 p)
{
    int2 m = int2(P.netW - 1, P.netH - 1);
    p = clamp(p, 0, m);
    uint n = P.netW * P.netH, o = (uint)p.y * P.netW + (uint)p.x;
    return float3(buf[o], buf[n + o], buf[2 * n + o]);
}
float3 nchw3BilinAC(StructuredBuffer<float> buf, float2 sxsy)   // align_corners=True, like catmull_rom_warp
{
    float2 sp = sxsy; int2 p0 = (int2)floor(sp); float2 f = sp - p0;
    float3 r = 0;
    [unroll] for (int k = 0; k < 4; k++) {
        float w = ((k & 1) ? f.x : 1 - f.x) * ((k >> 1) ? f.y : 1 - f.y);
        r += w * nchw3At(buf, p0 + int2(k & 1, k >> 1));
    }
    return r;
}
float3 nchw3CR(StructuredBuffer<float> buf, float2 px)          // 5-tap Catmull-Rom, px = pixel index (0..W-1)
{
    float2 f = px - floor(px);
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2, o12 = w2 / max(w12, 1e-6);
    float2 c = floor(px) + o12;
    float3 acc = nchw3BilinAC(buf, c) * (w12.x * w12.y);
    acc += nchw3BilinAC(buf, float2(floor(px).x - 1, c.y)) * (w0.x * w12.y);
    acc += nchw3BilinAC(buf, float2(floor(px).x + 2, c.y)) * (w3.x * w12.y);
    acc += nchw3BilinAC(buf, float2(c.x, floor(px).y - 1)) * (w12.x * w0.y);
    acc += nchw3BilinAC(buf, float2(c.x, floor(px).y + 2)) * (w12.x * w3.y);
    return acc / (w12.x * w12.y + w0.x * w12.y + w3.x * w12.y + w12.x * w0.y + w12.x * w3.y);
}
float histDepthLin(uint slot, float2 uv)
{
    float2 sp = uv * float2(P.netW, P.netH) - 0.5; int2 p0 = (int2)floor(sp); float2 f = sp - p0;
    int2 m = int2(P.netW - 1, P.netH - 1);
    float r = 0;
    [unroll] for (int k = 0; k < 4; k++) {
        int2 q = clamp(p0 + int2(k & 1, k >> 1), 0, m);
        float w = ((k & 1) ? f.x : 1 - f.x) * ((k >> 1) ? f.y : 1 - f.y);
        r += w * gHist[slot * (P.netW * P.netH) + q.y * P.netW + q.x].z;
    }
    return r;
}

// [holofix 2026-12-27] Animated/translucent holographic screens & reactive surfaces:
// 1) Game reactive + transparency/composition masks (populated by CP2077/DLSS/FSR games for holo screens,
//    translucent UI, glass, and particles) directly attenuate temporal history trust.
// 2) All-luminance luma + chroma temporal discontinuity reject catches animated/flashing screens even
//    without game masks (e.g. Standalone mode) and across mid-tone/colored screens, while keeping static scenes at 1.0.
static const float HOLO_MASK_LO = 0.05, HOLO_MASK_HI = 0.35;
static const float HOLO_CHANGE_LO = 0.16, HOLO_CHANGE_HI = 0.42;
float holoHistoryTrust(float3 cur, float3 hist, float reactMask)
{
    float maskTrust = 1.0 - smoothstep(HOLO_MASK_LO, HOLO_MASK_HI, saturate(reactMask));
    if (maskTrust <= 0.0) return 0.0;
    const float3 kL = float3(0.2126, 0.7152, 0.0722);
    float3 c = saturate(cur), h = saturate(hist);
    float lc = dot(c, kL), lh = dot(h, kL);
    float lumaDiff = abs(lh - lc);
    float3 d = abs(h - c);
    float maxCh = max(d.r, max(d.g, d.b));
    float chromaDiff = max(maxCh - lumaDiff, 0.0);
    float norm = max(max(lc, lh), 0.12);
    float relChange = (lumaDiff + 1.25 * chromaDiff) / norm;
    float changeTrust = 1.0 - smoothstep(HOLO_CHANGE_LO, HOLO_CHANGE_HI, relChange);
    return maskTrust * changeTrust;
}

// Form unwarped previous display = saturate(prev_packed_rgb + published_delta). Run BEFORE CSPack
// so the previous pack slot is still intact if lag is a multiple of NIN.
[numthreads(8, 8, 1)] void CSFormDisp(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= P.netW || id.y >= P.netH) return;
    uint n = P.netW * P.netH, o = id.y * P.netW + id.x;
    float3 d = (P.flags & 8192) ? saturate(float3(gDelta[o], gDelta[n + o], gDelta[2 * n + o]))   // [outmode] rgb: the output is the display
                                : saturate(float3(gPrevRgb[o], gPrevRgb[n + o], gPrevRgb[2 * n + o]) + float3(gDelta[o], gDelta[n + o], gDelta[2 * n + o]));
    // [tblend 2026-12-02] extra temporal blend in net space, DLSS-NR form: display = neural + w * has * (hist - neural).
    // neural = prev_packed + published delta (the net's own output incl. its learned blend); hist/has = the reprojected previous
    // display tensors of that same frame (CSHist, MV reprojection + depth + MV-consistency reject). Recursive: lastDisplay (-> next
    // hist) holds the blended value. delta' = blended - prev goes to planes 3..5 (applied by CSApply). Off (flag 2048 clear): old path.
    if (P.flags & 2048) {
        const float wb = asfloat(P.pad0);
        float hs = gHas[o];
        float3 prev = float3(gPrevRgb[o], gPrevRgb[n + o], gPrevRgb[2 * n + o]);
        float3 h = float3(gHistRgb[o], gHistRgb[n + o], gHistRgb[2 * n + o]);
        d = d + (wb * hs) * (h - d);
        float3 dl = (P.flags & 8192) ? d : d - prev;   // [outmode] rgb mode: CSApply reads planes 3..5 as the image
        gLastDisp[3 * n + o] = dl.r; gLastDisp[4 * n + o] = dl.g; gLastDisp[5 * n + o] = dl.b;
    }
    gLastDisp[o] = d.r; gLastDisp[n + o] = d.g; gLastDisp[2 * n + o] = d.b;
}

// Reproject lastDisplay with game MVs into the current pack slot (hist, has).
// Where invalid, hist is a copy of the current packed rgb (same as training).
groupshared uint gsHas, gsHN, gsDiff;
[numthreads(8, 8, 1)] void CSHist(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupThreadID)
{
    if (gid.x == 0 && gid.y == 0) { gsHas = 0; gsHN = 0; gsDiff = 0; }
    GroupMemoryBarrierWithGroupSync();
    if (id.x < P.netW && id.y < P.netH) {
        uint n = P.netW * P.netH, o = id.y * P.netW + id.x;
        float3 cur = float3(gNetIn[o], gNetIn[n + o], gNetIn[2 * n + o]);
        float gNow = gNetDep[o];
        bool ok = (P.flags & 8) != 0;
        float2 uv = (id.xy + 0.5) / float2(P.netW, P.netH);
        uint lag = (uint)max(P.age, 0);
        const bool fix = (P.flags & 256) != 0;
        bool chained = false; float2 mLast = 0;
        if (ok && (P.flags & 32) && lag > 0) {
            if (P.histN >= lag && (!fix || lag < NHIST)) {
                mLast = mvAtDisplay(uv); uv += mLast; chained = true;
                for (uint i = 1; i < lag; i++) {
                    mLast = histAt((P.frameId - i) % NHIST, uv).xy; uv += mLast;
                    if (any(uv < 0) || any(uv > 1)) { ok = false; break; }
                }
            } else {
                uv += mvAtDisplay(uv) * P.age;
            }
        }
        // training in-bounds: warped pixel index in [0, W-1] x [0, H-1]
        float2 px = uv * float2(P.netW, P.netH) - 0.5;
        if (px.x < 0 || px.y < 0 || px.x > (P.netW - 1) || px.y > (P.netH - 1)) ok = false;
        if (any(uv < 0) || any(uv > 1)) ok = false;
        if (ok && HIST_DEPTH_TOL > 0)
            ok = abs(histDepthLin(P.srcFrame % NHIST, uv) - gNow) <= HIST_DEPTH_TOL;
        if (ok && fix && chained) ok = mvConsistent(mLast, uv);   // [mvfix] closer to the training has-mask (fwd/bwd flow check)
        float3 h = cur;
        float hv = 0.0;
        if (ok) {
            h = nchw3CR(gPrevRgb, px);   // gPrevRgb is rebound to lastDisplay for this pass
            float reactNow = gHist[(P.frameId % NHIST) * n + o].w;
            float reactPrev = histAt(P.srcFrame % NHIST, uv).w;
            hv = holoHistoryTrust(cur, h, max(reactNow, reactPrev));   // [holofix] reactive/transp mask + luma/chroma discontinuity reject
            h = lerp(cur, h, hv);
        }
        gHistRgb[o] = h.r; gHistRgb[n + o] = h.g; gHistRgb[2 * n + o] = h.b;
        gHas[o] = hv;
        // [hist3] diagnostics: has fraction and mean |hist - cur| (milli) over has pixels
        InterlockedAdd(gsHN, 1);
        if (ok) { InterlockedAdd(gsHas, 1); InterlockedAdd(gsDiff, (uint)(min(dot(abs(h - cur), 1.0 / 3.0), 1.0) * 1000.0 + 0.5)); }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gid.x == 0 && gid.y == 0 && gsHN > 0) { InterlockedAdd(gStats[4], gsHas); InterlockedAdd(gStats[5], gsHN); InterlockedAdd(gStats[6], gsDiff); }
}

// ---- [tblend2 2026-12-02] FINAL-image temporal blend (DLSS-NR form): out = neural + w * m * (hist - neural), in the display domain.
// neural = the final output of this frame (net + chained upscaler), hist = previous FINAL output (kept by the plugin, planar RGB in
// gPrevRgb = t6, at display res), reprojected with the game motion vectors (Catmull-Rom). m = disocclusion mask: in-bounds, depth of the
// previous frame (ring slot srcFrame, net res) matches, MV consistency (same test as the net history). The blended result is written
// back to the output and to the history buffer (gLastDisp = u5), so it is recursive. flags: 4096 = history valid, 32 = MVs usable;
// pad0 = w (float bits). Stats: stats[7] = pixels with m > 0.5, stats[8] = pixels.
float3 fin3At(int2 p)
{
    int2 m = int2(P.dispW - 1, P.dispH - 1); p = clamp(p, 0, m);
    uint n = P.dispW * P.dispH, o = (uint)p.y * P.dispW + (uint)p.x;
    return float3(gPrevRgb[o], gPrevRgb[n + o], gPrevRgb[2 * n + o]);
}
float3 fin3BilinAC(float2 sp)
{
    int2 p0 = (int2)floor(sp); float2 f = sp - p0; float3 r = 0;
    [unroll] for (int k = 0; k < 4; k++) {
        float w = ((k & 1) ? f.x : 1 - f.x) * ((k >> 1) ? f.y : 1 - f.y);
        r += w * fin3At(p0 + int2(k & 1, k >> 1));
    }
    return r;
}
float3 fin3CR(float2 px)   // 5-tap Catmull-Rom, px = pixel index
{
    float2 f = px - floor(px);
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2, o12 = w2 / max(w12, 1e-6);
    float2 c = floor(px) + o12;
    float3 acc = fin3BilinAC(c) * (w12.x * w12.y);
    acc += fin3BilinAC(float2(floor(px).x - 1, c.y)) * (w0.x * w12.y);
    acc += fin3BilinAC(float2(floor(px).x + 2, c.y)) * (w3.x * w12.y);
    acc += fin3BilinAC(float2(c.x, floor(px).y - 1)) * (w12.x * w0.y);
    acc += fin3BilinAC(float2(c.x, floor(px).y + 2)) * (w12.x * w3.y);
    return acc / (w12.x * w12.y + w0.x * w12.y + w3.x * w12.y + w12.x * w0.y + w12.x * w3.y);
}
#define FIN_DEPTH_TOL 0.012
groupshared uint gsFM, gsFN;
[numthreads(8, 8, 1)] void CSFinal(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupThreadID)
{
    if (gid.x == 0 && gid.y == 0) { gsFM = 0; gsFN = 0; }
    GroupMemoryBarrierWithGroupSync();
    const bool live = id.x < P.dispW && id.y < P.dispH;
    if (live) {
        const uint n = P.dispW * P.dispH, o = id.y * P.dispW + id.x;
        float4 c = gOut[id.xy];
        float3 cur = c.rgb, outC = cur;
        float m = 0;
        if (P.flags & 4096) {
            const float2 uv = (id.xy + 0.5) / float2(P.dispW, P.dispH);
            const float2 mv = mvAtDisplay(uv);
            const float2 puv = uv + mv;
            bool ok = all(puv >= 0) && all(puv <= 1);
            if (ok) {
                int2 dp = min(int2(uv * float2(P.rendW, P.rendH)), int2(P.rendW - 1, P.rendH - 1));
                const float dNow = gdepthOf(gDepth.Load(int3(depthAt(dp), 0)));
                ok = depthDiffMin(P.srcFrame % NHIST, puv, dNow) <= FIN_DEPTH_TOL && mvConsistent(mv, puv);
            }
            if (ok) {
                float3 hist = max(fin3CR(puv * float2(P.dispW, P.dispH) - 0.5), 0);
                if (all(isfinite(hist)) && all(isfinite(cur))) {
                    m = 1;
                    const float w = asfloat(P.pad0);
                    float3 y = toDisplay(cur), yh = toDisplay(hist);
                    float react = (P.flags & 32768u) ? max(sampleMask(gReactive, uv), sampleMask(gTransp, uv)) : 0.0;
                    react = max(react, histAt(P.srcFrame % NHIST, puv).w);
                    m = holoHistoryTrust(y, yh, react);   // [holofix] reactive/transp mask + luma/chroma discontinuity reject
                    float3 yb = lerp(y, yh, w * m);
                    outC = cur + (fromDisplay(yb) - fromDisplay(y));
                }
            }
        }
        gOut[id.xy] = float4(outC, c.a);
        gLastDisp[o] = outC.r; gLastDisp[n + o] = outC.g; gLastDisp[2 * n + o] = outC.b;
        if (m > 0.5) InterlockedAdd(gsFM, 1);
        InterlockedAdd(gsFN, 1);
    }
    GroupMemoryBarrierWithGroupSync();
    if (gid.x == 0 && gid.y == 0) { InterlockedAdd(gStats[7], gsFM); InterlockedAdd(gStats[8], gsFN); }
}

// ---- [genrgb 2026-12-05] manifest output.mode = rgb (generative nets, net time >> frame time): recursive reprojection of the model
// output at net res, DLSS-NR style. Every frame: G_f = warp(G_{f-1}, MV_f), depth-tested against frame f-1; rejected / off-screen
// pixels = current rgb (has = 0). On a new publish of frame pf: G_f = published output sampled through the accumulated MV offset
// field (current pixel -> its position in frame pf), started when frame pf was submitted to the net (anchor).
// u3 (gHistRW) = offset buffer: 2 x GEN_MAXN float4 ping-pong, xy = anchor 0, zw = anchor 1. lastDisp: planes 3..5 = G_f
// (CSApply, flags 2048|16384), planes 0..2 = G_{f-1} (CSGenCopy). hist/has of the slot = G_f / valid (net input next run).
// pad0: 1 consume publish, 2 its anchor, 4/8 reset anchor 0/1, 16 G_{f-1} valid, 32 offset ping-pong side, 64 no offset.
#define GEN_MAXN 2088960u
float3 genLd(float2 uv) {
    float2 sp = uv * float2(P.netW, P.netH) - 0.5; int2 p0 = (int2)floor(sp); float2 fr = sp - p0;
    int2 mx = int2(P.netW - 1, P.netH - 1); uint n = P.netW * P.netH; float3 r = 0;
    [unroll] for (int k = 0; k < 4; k++) {
        int2 q = clamp(p0 + int2(k & 1, k >> 1), 0, mx); float w = ((k & 1) ? fr.x : 1 - fr.x) * ((k >> 1) ? fr.y : 1 - fr.y);
        uint o = q.y * P.netW + q.x; r += w * float3(gLastDisp[o], gLastDisp[n + o], gLastDisp[2 * n + o]);
    }
    return r;
}
float3 genPub(float2 uv) {
    float2 sp = uv * float2(P.netW, P.netH) - 0.5; int2 p0 = (int2)floor(sp); float2 fr = sp - p0;
    int2 mx = int2(P.netW - 1, P.netH - 1); uint n = P.netW * P.netH; float3 r = 0;
    [unroll] for (int k = 0; k < 4; k++) {
        int2 q = clamp(p0 + int2(k & 1, k >> 1), 0, mx); float w = ((k & 1) ? fr.x : 1 - fr.x) * ((k >> 1) ? fr.y : 1 - fr.y);
        uint o = q.y * P.netW + q.x; r += w * float3(gDelta[o], gDelta[n + o], gDelta[2 * n + o]);
    }
    return r;
}
[numthreads(8, 8, 1)] void CSGen(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= P.netW || id.y >= P.netH) return;
    const uint n = P.netW * P.netH, o = id.y * P.netW + id.x, g = P.pad0, pin = (g >> 5) & 1;
    const float2 uv = (id.xy + 0.5) / float2(P.netW, P.netH);
    const float2 mv = (P.flags & 32) ? mvAtDisplay(uv) : 0;
    const float2 up = uv + mv;
    const int2 qp = clamp((int2)floor(up * float2(P.netW, P.netH)), 0, int2(P.netW - 1, P.netH - 1));
    const float4 Oo = gHistRW[pin * GEN_MAXN + qp.y * P.netW + qp.x];
    if (g & 128u) {
        // [klein-hist] Accumulate UV offsets + alive + anchor gdepth for latent-space diffuser history
        bool stepIn = ((P.flags & 32) != 0) && all(up >= 0) && all(up <= 1);
        float4 OnH;
        if (g & 256u) {
            OnH = float4(0, 0, 0, 0);
        } else if (g & 4u) {
            float ancDep = (stepIn && P.histN >= 2) ? histDepthLin((P.frameId + NHIST - 1) % NHIST, up) : gNetDep[o];
            OnH = float4(mv, stepIn ? 1.0 : 0.0, ancDep);
        } else {
            float2 acc = mv + Oo.xy;
            float2 uAnc = uv + acc;
            bool alive = stepIn && (Oo.z > 0.5) && all(uAnc >= 0) && all(uAnc <= 1);
            OnH = float4(acc, alive ? 1.0 : 0.0, Oo.w);
        }
        gHistRW[(1 - pin) * GEN_MAXN + o] = OnH;
        bool okH = (OnH.z > 0.5) && (abs(OnH.w - gNetDep[o]) <= HIST_DEPTH_TOL);
        gHistRgb[o] = OnH.x;
        gHistRgb[n + o] = OnH.y;
        gHistRgb[2 * n + o] = 0.0;
        gHas[o] = okH ? 1.0 : 0.0;
        return;
    }
    float4 On = float4(mv + Oo.xy, mv + Oo.zw);
    if (g & 4) On.xy = 0;
    if (g & 8) On.zw = 0;
    gHistRW[(1 - pin) * GEN_MAXN + o] = On;
    const float3 cur = float3(gNetIn[o], gNetIn[n + o], gNetIn[2 * n + o]);
    float3 gc = cur; bool ok = false;
    if (g & 1) {
        const float2 u2 = uv + ((g & 64) ? float2(0, 0) : (((g >> 1) & 1) ? On.zw : On.xy));
        ok = all(u2 >= 0) && all(u2 <= 1);
        if (ok) gc = saturate(genPub(u2));
    } else if (g & 16) {
        ok = all(up >= 0) && all(up <= 1);
        if (ok && (P.flags & 32) && P.histN >= 2) ok = abs(histDepthLin((P.frameId + NHIST - 1) % NHIST, up) - gNetDep[o]) <= HIST_DEPTH_TOL;
        if (ok) gc = genLd(up);
    }
    gLastDisp[3 * n + o] = gc.r; gLastDisp[4 * n + o] = gc.g; gLastDisp[5 * n + o] = gc.b;
    gHistRgb[o] = gc.r; gHistRgb[n + o] = gc.g; gHistRgb[2 * n + o] = gc.b;
    gHas[o] = ok ? 1.0 : 0.0;
}
[numthreads(8, 8, 1)] void CSGenCopy(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= P.netW || id.y >= P.netH) return;
    const uint n = P.netW * P.netH, o = id.y * P.netW + id.x;
    gLastDisp[o] = gLastDisp[3 * n + o]; gLastDisp[n + o] = gLastDisp[4 * n + o]; gLastDisp[2 * n + o] = gLastDisp[5 * n + o];
}
