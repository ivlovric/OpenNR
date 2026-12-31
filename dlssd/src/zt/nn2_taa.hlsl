// [hybrid2 2026-12-14] standard TAA resolve on the denoised output: Catmull-Rom history (all 4 taps pass depth/normal test), YCoCg 3x3 variance clip
// (mean +- 1.25 sigma, within min/max), blend 0.1. Out: final colour (alpha from tCur) + next history.
#include "common.hlsli"
Texture2D<float4> tCur : register(t0); Texture2D<float4> tPrev : register(t1); Texture2D<float4> tMV : register(t2); Texture2D<float> tZ : register(t3);
Texture2D<float> tPZ : register(t4); Texture2D<float4> tNrm : register(t5); Texture2D<float4> tPN : register(t6);
RWTexture2D<float4> uOut : register(u0); RWTexture2D<float4> uHist : register(u1);
float4 CRW(float f) { return float4(f * (-0.5 + f * (1.0 - 0.5 * f)), 1.0 + f * f * (-2.5 + 1.5 * f), f * (0.5 + f * (2.0 - 1.5 * f)), f * f * (-0.5 + 0.5 * f)); }
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy), maxP = int2(gDim) - 1;
    float4 cur = tCur[p]; float3 m1 = 0, m2 = 0, mn = 1e30, mx = -1e30;
    [unroll] for (int j = 0; j < 9; j++) { float3 y = RGB2YCoCg(tCur[clamp(p + int2(j % 3 - 1, j / 3 - 1), int2(0, 0), maxP)].rgb); m1 += y; m2 += y * y; mn = min(mn, y); mx = max(mx, y); }
    m1 /= 9.0; m2 /= 9.0; float3 sg = sqrt(max(m2 - m1 * m1, 0.0)); float3 lo = max(mn, m1 - 1.25 * sg), hi = min(mx, m1 + 1.25 * sg);
    float3 res = cur.rgb;
    if (gMode != 0)
    {
        float3 n = tNrm[p].xyz; float d = tZ[p]; float2 pp = float2(p) + tMV[p].xy; int2 i0 = int2(floor(pp)); float2 f = pp - float2(i0);
        int nok = 0;
        [unroll] for (int t = 0; t < 4; ++t) { int2 q = i0 + int2(t & 1, t >> 1); bool inside = all(q >= 0) && all(q <= maxP); q = clamp(q, 0, maxP); if (inside && abs(tPZ[q] - d) < gP0 * d && dot(tPN[q].xyz, n) > 0.8) nok++; }
        if (nok == 4)
        {
            float4 wx = CRW(f.x), wy = CRW(f.y); float3 s = 0;
            [unroll] for (int y = 0; y < 4; y++)
            [unroll] for (int x = 0; x < 4; x++) s += wx[x] * wy[y] * tPrev[clamp(i0 + int2(x - 1, y - 1), int2(0, 0), maxP)].rgb;
            float3 hy = clamp(RGB2YCoCg(max(s, 0.0)), lo, hi);
            res = lerp(YCoCg2RGB(hy), cur.rgb, 0.1);
        }
    }
    res = max(res, 0.0); uOut[p] = float4(res, cur.a); uHist[p] = float4(res, 1);
}
