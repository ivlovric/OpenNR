// [hybrid2 2026-12-14] long history (standard TAA-style accumulation, no colour clamp; NN decides): demod colour, Catmull-Rom 4x4 reprojection when all
// 4 bilinear taps pass the depth/normal test (clamped to their min/max), else valid-weighted bilinear; len cap 64. Out: rgb, len.
#include "common.hlsli"
Texture2D<float4> tCol : register(t0); Texture2D<float4> tAlb : register(t1); Texture2D<float4> tNrm : register(t2); Texture2D<float> tZ : register(t3);
Texture2D<float4> tMV : register(t4); Texture2D<float4> tPrev : register(t5); Texture2D<float> tPZ : register(t6); Texture2D<float4> tPN : register(t7); Texture2D<float4> tAP : register(t8);
RWTexture2D<float4> uAcc : register(u0); RWTexture2D<float4> uAA : register(u1);
Texture2D<float4> tFast : register(t9);   // [deghost 2026-12-14] ReLAX fast history (current frame, demodulated) for the standard anti-lag history clamp
float4 CRW(float f) { return float4(f * (-0.5 + f * (1.0 - 0.5 * f)), 1.0 + f * f * (-2.5 + 1.5 * f), f * (0.5 + f * (2.0 - 1.5 * f)), f * f * (-0.5 + 0.5 * f)); }
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy), maxP = int2(gDim) - 1;
    float3 c = min(tCol[p].rgb / (tAlb[p].rgb + ZT_ALB_EPS), ZT_HMAX);
    float3 n = tNrm[p].xyz; float d = tZ[p];
    float4 h = 0; float ws = 0; int nok = 0; float3 ha = 0; float wa = 0; float3 alb = tAlb[p].rgb;
    float2 pp = float2(p) + tMV[p].xy; int2 i0 = int2(floor(pp)); float2 f = pp - float2(i0);
    if (gMode != 0)
    {
        [unroll] for (int t = 0; t < 4; ++t)
        {
            int2 o = int2(t & 1, t >> 1); int2 q = i0 + o;
            float w = (o.x ? f.x : 1 - f.x) * (o.y ? f.y : 1 - f.y);
            bool inside = all(q >= 0) && all(q <= maxP); q = clamp(q, 0, maxP);
            bool ok = inside && abs(tPZ[q] - d) < gP0 * d && dot(tPN[q].xyz, n) > 0.8;
            if (ok) { h += w * tPrev[q]; ws += w; nok++; ha += w * tAP[q].rgb; wa += w; }
        }
        if (nok == 4)
        {
            float4 wx = CRW(f.x), wy = CRW(f.y); float4 s = 0, mn = 1e30, mx = -1e30;
            [unroll] for (int y = 0; y < 4; y++)
            [unroll] for (int x = 0; x < 4; x++)
            {
                int2 q = clamp(i0 + int2(x - 1, y - 1), int2(0, 0), maxP); float4 v = tPrev[q]; s += wx[x] * wy[y] * v;
                if (x >= 1 && x <= 2 && y >= 1 && y <= 2) { mn = min(mn, v); mx = max(mx, v); }
            }
            h = clamp(s, mn, mx); ws = 1;
        }
    }
    float4 hh = ws > 0.05 ? h / ws : float4(c, 0);
    // [deghost 2026-12-14] standard ReLAX anti-lag: clamp the long history to the fast history 5x5 mean +- gP1*sigma (YCoCg), shorten history length
    // when the clamp kicks in (same rule as relax_clamp.hlsl). gP1 <= 0 keeps the old unclamped behaviour (gP1 < 0: history off, ablation only).
    if (gP1 < 0) hh = float4(c, 0);
    else if (gP1 > 0 && ws > 0.05)
    {
        float3 m1 = 0, m2 = 0;
        [unroll] for (int y = -2; y <= 2; ++y)
        [unroll] for (int x = -2; x <= 2; ++x) { float3 v = RGB2YCoCg(tFast[clamp(p + int2(x, y), 0, maxP)].rgb); m1 += v; m2 += v * v; }
        float3 mu = m1 / 25.0, sg = sqrt(max(m2 / 25.0 - mu * mu, 0));
        float3 sy = RGB2YCoCg(hh.rgb), cy = clamp(sy, mu - gP1 * sg, mu + gP1 * sg);
        float dl = abs(sy.x - cy.x) / (sg.x + 1e-4 + 0.02 * mu.x);
        hh = float4(max(YCoCg2RGB(cy), 0), hh.w / (1.0 + 0.5 * dl));
    }
    float len = min(hh.w + 1.0, 64.0); float a = max(1.0 / len, 1.0 / 64.0);
    float3 hal = wa > 0.05 ? ha / wa : alb; uAA[p] = float4(lerp(hal, alb, a), 1);
    uAcc[p] = float4(min(max(lerp(hh.rgb, c, a), 0), ZT_HMAX), len);
}
