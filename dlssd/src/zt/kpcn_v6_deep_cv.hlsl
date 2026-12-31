// [kpcn Neural KPCN 2026-12-17] Neural KPCN (7,408 params; K1A 32-32-32-32-16, K2 32-32-32-16, K3 32-16-16-16) forward port of kpcn_v5_torch VARIANTS["deep"]; weights from the portable fp16 weights.bin.
// Standard HLSL compute (cs_6_0, FP32 MLP from fp16 weights) - one entry per pass, selected with -D. Root: b0 20 dwords, t0-t15, u0-u7.
#include "common.hlsli"
#define KP_GF  gPad0      // 1 = real G-buffer (albedo + normals), 0 = dropout path (alb 1, depth normals)
#define KP_FX  asfloat(gPad1)  // focal length in px (depth normals only)
Texture2D<float4> T0 : register(t0); Texture2D<float4> T1 : register(t1); Texture2D<float4> T2 : register(t2); Texture2D<float4> T3 : register(t3);
Texture2D<float4> T4 : register(t4); Texture2D<float4> T5 : register(t5); Texture2D<float4> T6 : register(t6); Texture2D<float4> T7 : register(t7);
Texture2D<float4> T8 : register(t8); Texture2D<float4> T9 : register(t9); Texture2D<float4> T10 : register(t10); Texture2D<float4> T11 : register(t11);
Texture2D<float4> T12 : register(t12); Texture2D<float4> T13 : register(t13); Buffer<float> WB : register(t15);
static const int2 OFF9[9] = { int2(-1,-1), int2(0,-1), int2(1,-1), int2(-1,0), int2(0,0), int2(1,0), int2(-1,1), int2(0,1), int2(1,1) };
int2 CL(int2 q) { return clamp(q, int2(0, 0), int2(gDim) - 1); }
float Lu(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }
float SP(float x) { x = clamp(x, -20.0, 20.0); return log(1.0 + exp(x)); }
float L1p(float y) { return (y < 1e-4) ? y - 0.5 * y * y : log(1.0 + y); }
float LE(float t, float e) { return L1p(max(t, 0.0) * e); }
float med3(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }
float LogZ(float vz) { return (log(max(vz, 1e-3)) - 4.0) * 0.25; }
float Fin(float v) { return (isnan(v) || isinf(v)) ? 0.0 : v; }
float3 Fin3(float3 v) { return float3(Fin(v.x), Fin(v.y), Fin(v.z)); }
float3 SanH(float3 v) { return float3(isnan(v.x) ? 0 : clamp(v.x, -6e4, 6e4), isnan(v.y) ? 0 : clamp(v.y, -6e4, 6e4), isnan(v.z) ? 0 : clamp(v.z, -6e4, 6e4)); }
float4 Bil(Texture2D<float4> t, float px, float py) {   // grid_sample bilinear, border, align_corners=False
    float tx = px - 0.5, ty = py - 0.5; float x0 = floor(tx), y0 = floor(ty); float fx = tx - x0, fy = ty - y0;
    int2 a = int2(x0, y0);
    float4 s00 = t[CL(a)], s10 = t[CL(a + int2(1, 0))], s01 = t[CL(a + int2(0, 1))], s11 = t[CL(a + int2(1, 1))];
    return lerp(lerp(s00, s10, fx), lerp(s01, s11, fx), fy);
}
int2 Near(float px, float py) { return CL(int2(floor(px), floor(py))); }
float3 CR5(Texture2D<float4> t, float px, float py) {   // bench catmull_rom5
    float tpx = px - 0.5, tpy = py - 0.5; float x1 = floor(tpx), y1 = floor(tpy); float fx = tpx - x1, fy = tpy - y1;
    float wx0 = fx * (-0.5 + fx * (1 - 0.5 * fx)), wx1 = 1 + fx * fx * (-2.5 + 1.5 * fx), wx2 = fx * (0.5 + fx * (2 - 1.5 * fx)), wx3 = fx * fx * (-0.5 + 0.5 * fx);
    float wy0 = fy * (-0.5 + fy * (1 - 0.5 * fy)), wy1 = 1 + fy * fy * (-2.5 + 1.5 * fy), wy2 = fy * (0.5 + fy * (2 - 1.5 * fy)), wy3 = fy * fy * (-0.5 + 0.5 * fy);
    float wx12 = wx1 + wx2, wy12 = wy1 + wy2; float ox = wx2 / wx12, oy = wy2 / wy12;
    float cx0 = x1 - 0.5, cx12 = x1 + ox + 0.5, cx3 = x1 + 2.5, cy0 = y1 - 0.5, cy12 = y1 + oy + 0.5, cy3 = y1 + 2.5;
    float w0 = wx12 * wy12, w1 = wx12 * wy0, w2 = wx12 * wy3, w3 = wx0 * wy12, w4 = wx3 * wy12;
    float3 acc = Bil(t, cx12, cy12).rgb * w0 + Bil(t, cx12, cy0).rgb * w1 + Bil(t, cx12, cy3).rgb * w2 + Bil(t, cx0, cy12).rgb * w3 + Bil(t, cx3, cy12).rgb * w4;
    return acc / (w0 + w1 + w2 + w3 + w4);
}
// ---- MLP weights (fp16 .linalg weights.bin converted to fp32 by the host, exact) in groupshared
#ifndef SM610
groupshared float GW[3696];
void LoadW(uint gi, uint base, uint n) { for (uint i = gi; i < n; i += 256) GW[i] = WB[base + i]; GroupMemoryBarrierWithGroupSync(); }
#define LAYER(IN, OUT, NIN, NOUT, OFF, RELU) [loop] for (uint o_ = 0; o_ < NOUT; o_++) { float s_ = GW[OFF + NIN * NOUT + o_]; [unroll] for (uint i_ = 0; i_ < NIN; i_++) s_ += GW[OFF + o_ * NIN + i_] * IN[i_]; OUT[o_] = RELU ? max(s_, 0.0) : s_; }
#else
// [Neural KPCN SM 6.10 2026-12-17] cooperative vectors (dx::linalg, thread scope, F16): per-layer weight matrices are converted ONCE on the host
// from the portable row-major fp16 weights.bin into the GPU's own MUL_OPTIMAL layout (GetLinearAlgebraMatrixConversionDestinationInfo +
// ConvertLinearAlgebraMatrix, any vendor); byte offsets of each converted matrix come from a small table (vendor-specific sizes, 128 B aligned).
#include <dx/linalg.h>
using namespace dx::linalg;
ByteAddressBuffer WR : register(t16);   // portable fp16 weights.bin (W row-major [out][in], then bias, per layer) - biases read from here
ByteAddressBuffer WT : register(t17);   // uint byte offset of layer l's MUL_OPTIMAL matrix inside WO
ByteAddressBuffer WO : register(t18);   // MUL_OPTIMAL matrices (runtime converted)
typedef Matrix<ComponentType::F16, 32, 32, MatrixUse::A, MatrixScope::Thread> MAT_32x32;
typedef Matrix<ComponentType::F16, 16, 32, MatrixUse::A, MatrixScope::Thread> MAT_16x32;
typedef Matrix<ComponentType::F16, 16, 16, MatrixUse::A, MatrixScope::Thread> MAT_16x16;
#if defined(KP_K1A)
#define KP_WBASE 0
#elif defined(KP_K23) && KP_STRIDE == 2
#define KP_WBASE 3696
#else
#define KP_WBASE 6336
#endif
uint LIdx(uint g) { return g == 0 ? 0 : g == 1056 ? 1 : g == 2112 ? 2 : g == 3168 ? 3 : g == 3696 ? 4 : g == 4752 ? 5 : g == 5808 ? 6 : g == 6336 ? 7 : g == 6864 ? 8 : 9; }
#define LoadW(a, b, c)
#define LAYER(IN, OUT, NIN, NOUT, OFF, RELU) { const uint g_ = KP_WBASE + OFF; \
    vector<float16_t, NIN> x_; [unroll] for (uint i_ = 0; i_ < NIN; i_++) x_[i_] = (float16_t)IN[i_]; \
    MAT_##NOUT##x##NIN m_ = MAT_##NOUT##x##NIN::Load<MatrixLayout::MulOptimal>(WO, WT.Load(LIdx(g_) * 4), 0); \
    vector<float16_t, NOUT> b_ = WR.Load<vector<float16_t, NOUT> >((g_ + NIN * NOUT) * 2); \
    vector<float16_t, NOUT> y_ = MultiplyAdd<float16_t>(m_, x_, b_); \
    [unroll] for (uint o_ = 0; o_ < NOUT; o_++) OUT[o_] = RELU ? max((float)y_[o_], 0.0) : (float)y_[o_]; }
#endif
// geo_feats(logz, n, s)[j != 4] (v2)
void Geo(Texture2D<float4> tZ, Texture2D<float4> tN, int2 p, int s, float lz, float3 n, inout float f[32], uint at) {
    uint k = 0;
    [unroll] for (uint j = 0; j < 9; j++) { if (j == 4) continue; int2 q = CL(p + OFF9[j] * s);
        f[at + k] = min(abs(LogZ(tZ[q].x) - lz) * 8.0 + 2.0 * (1.0 - dot(tN[q].xyz, n)), 4.0); k++; }
}
float GradZ(Texture2D<float4> tZ, int2 p) {
    float a = LogZ(tZ[CL(p + int2(1, 0))].x) - LogZ(tZ[CL(p - int2(1, 0))].x), b = LogZ(tZ[CL(p + int2(0, 1))].x) - LogZ(tZ[CL(p - int2(0, 1))].x);
    return min((abs(a) + abs(b)) * 0.5, 2.0);
}
// gated_k (v4): softmax over 9 taps (stride s) of base logits - learned edge stops; self-supervised outlier damping
float LgK(float3 c, float e) { return L1p(clamp(Lu(c) * e, 0.0, ZT_HMAX)); }
float3 Gated(Texture2D<float4> tC, Texture2D<float4> tZ, Texture2D<float4> tN, int2 p, int s, float e, float b9[9], float g4[4], float vz, float3 n) {
    float wl = SP(g4[0]) + 0.25, wff = SP(g4[1]) + 1.0, wz = SP(g4[2]), wn = SP(g4[3]);
    float L0 = LgK(tC[p].rgb, e);
    float h[3];
    [unroll] for (int r = -1; r <= 1; r++) { int y = r * s;
        h[r + 1] = med3(LgK(tC[CL(p + int2(-s, y))].rgb, e), LgK(tC[CL(p + int2(0, y))].rgb, e), LgK(tC[CL(p + int2(s, y))].rgb, e)); }
    // replicate pad of the horizontal median map == clamped rows (rows clamped inside CL above)
    float outl = clamp(L0 - med3(h[0], h[1], h[2]) - 1.0, 0.0, 10.0); wl = wl / (1.0 + 2.0 * outl);
    float lg[9]; float3 cj[9]; float mx = -1e30;
    [unroll] for (uint j = 0; j < 9; j++) {
        int2 q = CL(p + OFF9[j] * s); cj[j] = tC[q].rgb;
        if (j == 4) lg[j] = b9[4];
        else {
            float dL = LgK(cj[j], e) - L0;
            float dZ = clamp(abs(tZ[q].x - vz) / (abs(vz) + 1e-3), 0.0, 10.0);
            float dN = 1.0 - saturate(dot(tN[q].xyz, n));
            lg[j] = b9[j] - wl * abs(dL) - wff * max(dL, 0.0) - wz * dZ - wn * dN;
        }
        mx = max(mx, lg[j]);
    }
    float ws = 0; float3 o = 0;
    [unroll] for (uint j2 = 0; j2 < 9; j2++) { float w = exp(lg[j2] - mx); ws += w; o += cj[j2] * w; }
    return o / ws;
}

#if defined(KP_PREP)
// t0 colour t1 diffuse t2 specular t3 normals t4 depth t5 mv | u0 X(demod rgb, luma hdr) u1 alb u2 nrm u3 vz u4 mv(xy, valid) u5 hdr luma
RWTexture2D<float4> U0 : register(u0); RWTexture2D<float4> U1 : register(u1); RWTexture2D<float4> U2 : register(u2);
RWTexture2D<float4> U3 : register(u3); RWTexture2D<float4> U4 : register(u4); RWTexture2D<float4> U5 : register(u5);
float VZof(float d) {   // training convention: vz = 0.1 / Z (reverse-Z, infinite far); else camera z or 0.1 / (1 - d)
    if (gInv != 0) return 0.1 / max(d, 1e-7);
    if (gHasCam != 0) { float dd = d - gA; if (abs(dd) < 1e-12) dd = 1e-12; float z = gB / dd; return (z > 0 && z < 1e9) ? z : 1e9; }
    return 0.1 / max(1.0 - d, 1e-7);
}
float VZat(int2 q) { return gHasDep != 0 ? VZof(T4[CL(q)].x) : 1.0; }
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy);
    float3 c = T0[p].rgb; c = float3(isnan(c.x) ? 0 : c.x, isnan(c.y) ? 0 : c.y, isnan(c.z) ? 0 : c.z); c = clamp(c, 0.0, 6e4);
    float vz = VZat(p);
    float3 a = 1.0, n;
    if (KP_GF != 0) {
        a = 0; if (gHasDiff != 0) a += T1[p].rgb; if (gHasSpec != 0) a += T2[p].rgb; a = saturate(Fin3(a));
        float3 t = T3[p].xyz; if (gNrmKind == 2) t = t * 2.0 - 1.0; t = Fin3(t);
        n = dot(t, t) > 1e-12 ? t * rsqrt(dot(t, t)) : float3(0, 0, 1);
    } else {   // depth_normals(vz, fx)
        float s = KP_FX / max(vz, 1e-4);
        float dx = (VZat(p + int2(1, 0)) - VZat(p - int2(1, 0))) * 0.5 * s, dy = (VZat(p + int2(0, 1)) - VZat(p - int2(0, 1))) * 0.5 * s;
        n = normalize(float3(-dx, -dy, 1.0));
    }
    float2 mv = gHasMV != 0 ? T5[p].xy * float2(gMvx, gMvy) : float2(0, 0);
    float mvv = gHasMV != 0 ? 1.0 : 0.0;
    if (any(isnan(mv)) || any(abs(mv) > 1e5)) { mv = 0; mvv = 0; }
    float3 x = c / (a + ZT_ALB_EPS);
    U0[p] = float4(x, Lu(c)); U1[p] = float4(a, 1); U2[p] = float4(n, 0); U3[p] = vz; U4[p] = float4(mv, mvv, 0); U5[p] = Lu(c);
}
#elif defined(KP_EXPH)
// auto_e: 0.25 / median(avg_pool2d(luma(hdr), 9, 1, 4)) (count_include_pad) - median from a 2048-bin log2 histogram of every 2nd pixel
// t0 hdr luma | u0 histogram R32_UINT 2048x1
RWTexture2D<uint> UH : register(u0);
groupshared float LT[40 * 40];
groupshared uint GH[2048];
[numthreads(16, 16, 1)]
void CSMain(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex, uint3 gt : SV_GroupThreadID) {
    for (uint i = gi; i < 2048; i += 256) GH[i] = 0;
    int2 o = int2(gid.xy) * 32 - 4;   // 32x32 px block (16x16 samples, stride 2) + 4 apron
    for (uint k = gi; k < 1600; k += 256) { int2 q = o + int2(k % 40, k / 40); LT[k] = (all(q >= 0) && all(q < int2(gDim))) ? T0[q].x : 0.0; }
    GroupMemoryBarrierWithGroupSync();
    int2 lp = int2(gt.xy) * 2 + 4; int2 pp = o + lp;
    if (all(pp < int2(gDim))) {
        float s = 0; [loop] for (int dy = -4; dy <= 4; dy++) [unroll] for (int dx = -4; dx <= 4; dx++) s += LT[(lp.y + dy) * 40 + lp.x + dx];
        float m = max(s / 81.0, 1e-12); float b = clamp((log2(m) + 40.0) * 32.0, 0.0, 2047.0);
        InterlockedAdd(GH[uint(b)], 1);
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint j = gi; j < 2048; j += 256) if (GH[j]) InterlockedAdd(UH[uint2(j, 0)], GH[j]);
}
#elif defined(KP_EXPR)
// t0 unused | u0 histogram (read + cleared) u1 E (R32F 1x1): e   gP0 > 0 -> override e (test harness)
RWTexture2D<uint> UH : register(u0); RWTexture2D<float> UE : register(u1);
groupshared uint GH[2048];
[numthreads(256, 1, 1)]
void CSMain(uint gi : SV_GroupIndex) {
    for (uint i = gi; i < 2048; i += 256) { GH[i] = UH[uint2(i, 0)]; UH[uint2(i, 0)] = 0; }
    GroupMemoryBarrierWithGroupSync();
    if (gi != 0) return;
    uint tot = 0; for (uint a = 0; a < 2048; a++) tot += GH[a];
    float e = 1.0;
    if (tot > 0) {
        uint half_ = (tot - 1) / 2, run = 0; uint b = 0;
        for (b = 0; b < 2048; b++) { if (run + GH[b] > half_) break; run += GH[b]; }
        float frac = (float(half_ - run) + 0.5) / float(max(GH[min(b, 2047u)], 1u));
        float med = exp2((float(b) + frac) / 32.0 - 40.0);
        e = 0.25 / max(med, 1e-4);
    }
    if (gP0 > 0) e = gP0;
    UE[uint2(0, 0)] = e;
}
#elif defined(KP_K1A)
// t0 X t1 alb t2 nrm_c t3 vz_c t4 mv t5 col_p t6 mom_p t7 len_p t8 vz_p t9 nrm_p t10 E | u0 XC(xc, alpha) u1 HS(hist, valid) u2 HM(hmom, ln, hasm) u3..u6 O1[2..15]
RWTexture2D<float4> U0 : register(u0); RWTexture2D<float4> U1 : register(u1); RWTexture2D<float4> U2 : register(u2);
RWTexture2D<float4> U3 : register(u3); RWTexture2D<float4> U4 : register(u4); RWTexture2D<float4> U5 : register(u5); RWTexture2D<float4> U6 : register(u6);
[numthreads(16, 16, 1)]
void CSMain(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    LoadW(gi, 0, 3696);
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy); const int s0 = 4;
    float e = T10[int2(0, 0)].x;
    float3 x = T0[p].rgb; float3 n = T2[p].xyz; float vz = T3[p].x; float4 mvd = T4[p];
    float3 hist = 0; float valid = 0, hlen = 0, hvar = 0; float2 hm = 0;
    if (gMode != 0) {
        float px = p.x + 0.5 + mvd.x, py = p.y + 0.5 + mvd.y;
        hist = max(SanH(CR5(T5, px, py)), 0.0);
        int2 qn = Near(px, py); hlen = T7[qn].x; hm = Bil(T6, px, py).xy; hm = SanH(float3(hm, 0)).xy;
        bool inb = px > 0.5 && px < gDim.x - 0.5 && py > 0.5 && py < gDim.y - 0.5;
        float pz = T8[qn].x; float3 pn = T9[qn].xyz;
        float gx = abs(T3[CL(p + int2(1, 0))].x - T3[CL(p - int2(1, 0))].x) * 0.5, gy = abs(T3[CL(p + int2(0, 1))].x - T3[CL(p - int2(0, 1))].x) * 0.5;
        bool zok = abs(pz - vz) <= 0.08 * vz + 1.5 * (gx + gy);
        bool nok = dot(n, pn) > (KP_GF != 0 ? 0.9 : 0.8);
        valid = (inb && mvd.z > 0.5 && zok && nok) ? 1.0 : 0.0;
        hvar = max(hm.y - hm.x * hm.x, 0.0) * valid;
    }
    float ln = valid > 0.5 ? min(hlen + 1.0, 32.0) : 1.0;
    float lz = LogZ(vz), gz = GradZ(T3, p);
    float lx = Lu(x), L = LE(lx, e);
    float Ln[9]; float mu = 0;
    [unroll] for (uint j = 0; j < 9; j++) { Ln[j] = LE(Lu(T0[CL(p + OFF9[j] * s0)].rgb), e); mu += Ln[j]; }
    mu /= 9.0; float va = 0; [unroll] for (uint j1 = 0; j1 < 9; j1++) va += (Ln[j1] - mu) * (Ln[j1] - mu); va /= 9.0;
    float f[32];
    f[0] = LE(x.r, e); f[1] = LE(x.g, e); f[2] = LE(x.b, e);
    f[3] = LE(hist.r, e) * valid; f[4] = LE(hist.g, e) * valid; f[5] = LE(hist.b, e) * valid;
    f[6] = mu; f[7] = sqrt(va + 1e-6); f[8] = n.x; f[9] = n.y; f[10] = n.z; f[11] = (float)KP_GF; f[12] = gz; f[13] = valid; f[14] = 1.0 / ln;
    uint k = 15; [unroll] for (uint j2 = 0; j2 < 9; j2++) { if (j2 == 4) continue; f[k] = Ln[j2] - L; k++; }
    Geo(T3, T2, p, s0, lz, n, f, 23);
    f[31] = L1p(e * sqrt(hvar + 1e-6));
    float h1[32], h2[32], h3[32], o[32];
    LAYER(f, h1, 32, 32, 0, true)
    LAYER(h1, h2, 32, 32, 1056, true)
    LAYER(h2, h3, 32, 32, 2112, true)
    LAYER(h3, o, 32, 16, 3168, false)
    float a = 1.0 / (1.0 + exp(-o[0])); float c = SP(o[1]) + 1.0;
    float hl = Lu(hist) * valid;
    float hr[3];
    [unroll] for (int r = -1; r <= 1; r++) hr[r + 1] = med3(Lu(T0[CL(p + int2(-1, r))].rgb), Lu(T0[CL(p + int2(0, r))].rgb), Lu(T0[CL(p + int2(1, r))].rgb));
    float ref = max(hl, med3(hr[0], hr[1], hr[2])) + 0.02 / e;
    float3 xc = x * min(c * ref / max(lx, 1e-6), 1.0);
    float alpha = valid > 0.5 ? max(a, 1.0 / ln) : 1.0;
    U0[p] = float4(xc, alpha); U1[p] = float4(hist, valid); U2[p] = float4(hm, ln, gMode != 0 ? 1.0 : 0.0);
    U3[p] = float4(o[2], o[3], o[4], o[5]); U4[p] = float4(o[6], o[7], o[8], o[9]); U5[p] = float4(o[10], o[11], o[12], o[13]); U6[p] = float4(o[14], o[15], 0, 0);
}
#elif defined(KP_K1B)
// t0 XC t1 HS t2 HM | u0 ACC u1 mom_c u2 len_c
RWTexture2D<float4> U0 : register(u0); RWTexture2D<float4> U1 : register(u1); RWTexture2D<float4> U2 : register(u2);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy);
    float4 xa = T0[p]; float4 hs = T1[p]; float4 hm = T2[p];
    float3 xc = xa.rgb, hc = hs.rgb; float alpha = xa.w;
    if (gMode != 0) {   // var_clip(hist, xc, 1.75): YCoCg 3x3 avg_pool count_include_pad=False
        float3 m1 = 0, m2 = 0; float cnt = 0;
        [unroll] for (int dy = -1; dy <= 1; dy++) [unroll] for (int dx = -1; dx <= 1; dx++) {
            int2 q = p + int2(dx, dy); if (any(q < 0) || any(q >= int2(gDim))) continue;
            float3 y = RGB2YCoCg(T0[q].rgb); m1 += y; m2 += y * y; cnt += 1; }
        m1 /= cnt; m2 /= cnt; float3 sd = sqrt(max(m2 - m1 * m1, 0.0));
        float3 hy = min(max(RGB2YCoCg(hs.rgb), m1 - 1.75 * sd), m1 + 1.75 * sd);
        hc = max(YCoCg2RGB(hy), 0.0);
    }
    float3 acc = hc + (xc - hc) * alpha;
    float lxc = Lu(xc); float2 cm = float2(lxc, lxc * lxc);
    float2 mom = (hm.w > 0.5 && hs.w > 0.5) ? hm.xy + (cm - hm.xy) * max(alpha, 0.2) : cm;
    U0[p] = float4(acc, 0); U1[p] = float4(mom, 0, 0); U2[p] = hm.z;
}
#elif defined(KP_K1C)
// t0 ACC t1 vz_c t2 nrm_c t3..t5 O1 t10 E | u0 P1R
RWTexture2D<float4> U0 : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy); float e = T10[int2(0, 0)].x;
    float4 a = T3[p], b = T4[p], c = T5[p];
    float b9[9] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, c.x }; float g4[4] = { c.y, c.z, c.w, T6[p].x };
    U0[p] = float4(Gated(T0, T1, T2, p, 4, e, b9, g4, T1[p].x, T2[p].xyz), 0);
}
#elif defined(KP_K1D)
// t0 P1R t6 O1d t10 E | u0 col_c (history state) u1 OUTA
RWTexture2D<float4> U0 : register(u0); RWTexture2D<float4> U1 : register(u1);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy); float e = T10[int2(0, 0)].x;
    float3 p1 = T0[p].rgb; float lp1 = Lu(p1);
    float kc = SP(T6[p].y) + 3.0;
    float hr[3];
    [unroll] for (int r = -1; r <= 1; r++) hr[r + 1] = med3(Lu(T0[CL(p + int2(-2, 2 * r))].rgb), Lu(T0[CL(p + int2(0, 2 * r))].rgb), Lu(T0[CL(p + int2(2, 2 * r))].rgb));
    float T = kc * (med3(hr[0], hr[1], hr[2]) + 0.02 / e);
    float rr = lp1 / max(T, 1e-8);
    float sc = rr > 1.0 ? (1.0 + log(rr)) / rr : 1.0;
    p1 *= sc;
    U0[p] = float4(p1, 0); U1[p] = float4(p1, 0);
}
#elif defined(KP_K23)
// m2 (stride 2, KP_STRIDE=2, weights 2640) / m3 (stride 1, weights 4224, final remod).  t0 OUT_in t1 vz_c t2 nrm_c t3 alb t4 mom_c t5 len_c t6 XC t10 E | u0 OUT
RWTexture2D<float4> U0 : register(u0);
[numthreads(16, 16, 1)]
void CSMain(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
#if KP_STRIDE == 2
    LoadW(gi, 3696, 2640);
#else
    LoadW(gi, 6336, 1072);
#endif
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy); const int s = KP_STRIDE; float e = T10[int2(0, 0)].x;
    float3 o3 = T0[p].rgb; float3 n = T2[p].xyz; float vz = T1[p].x; float3 alb = T3[p].rgb;
    float2 mom = T4[p].xy; float ln = T5[p].x; float alpha = T6[p].w;
    float Lp = LE(Lu(o3), e);
    float Ln[9]; float mu = 0;
    [unroll] for (uint j = 0; j < 9; j++) { Ln[j] = LE(Lu(T0[CL(p + OFF9[j] * s)].rgb), e); mu += Ln[j]; }
    mu /= 9.0; float va = 0; [unroll] for (uint j1 = 0; j1 < 9; j1++) va += (Ln[j1] - mu) * (Ln[j1] - mu); va /= 9.0;
    float var_t = max(mom.y - mom.x * mom.x, 0.0);
    float f[32];
    f[0] = LE(o3.r, e); f[1] = LE(o3.g, e); f[2] = LE(o3.b, e); f[3] = mu - Lp; f[4] = sqrt(va + 1e-6); f[5] = L1p(e * sqrt(var_t + 1e-6));
    f[6] = n.x; f[7] = n.y; f[8] = n.z; f[9] = (float)KP_GF; f[10] = GradZ(T1, p);
    f[11] = saturate(alb.r); f[12] = saturate(alb.g); f[13] = saturate(alb.b); f[14] = 1.0 / ln;
    uint k = 15; [unroll] for (uint j2 = 0; j2 < 9; j2++) { if (j2 == 4) continue; f[k] = Ln[j2] - Lp; k++; }
    Geo(T1, T2, p, s, LogZ(vz), n, f, 23);
    f[31] = alpha;
    float h1[32], o[32];
#if KP_STRIDE == 2
    float h2[32];
    LAYER(f, h1, 32, 32, 0, true)
    LAYER(h1, h2, 32, 32, 1056, true)
    LAYER(h2, o, 32, 16, 2112, false)
#else
    float h2[16];
    LAYER(f, h1, 32, 16, 0, true)
    LAYER(h1, h2, 16, 16, 528, true)
    LAYER(h2, o, 16, 16, 800, false)
#endif
    float b9[9] = { o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8] }; float g4[4] = { o[9], o[10], o[11], o[12] };
    float3 r = Gated(T0, T1, T2, p, s, e, b9, g4, vz, n);
#if KP_STRIDE == 1
    r = r * (alb + ZT_ALB_EPS);
    r = clamp(float3(isnan(r.x) ? 0 : r.x, isnan(r.y) ? 0 : r.y, isnan(r.z) ? 0 : r.z), 0.0, ZT_HMAX);
    U0[p] = float4(r, 1);
#else
    U0[p] = float4(r, 0);
#endif
}
#endif
