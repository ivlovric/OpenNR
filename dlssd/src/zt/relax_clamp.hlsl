// [relax 2026-12-13] ReLAX history clamping (anti-lag) + variance estimate.
// Slow history clamped to fast-history 5x5 mean +- gP0*sigma (YCoCg); history length reduced when clamping kicks in.
// Variance: temporal luma moments, spatial 7x7 of the demodulated input while len < 4. Writes next-frame slow history and the a-trous input.
#include "common.hlsli"
Texture2D<float4> tSlow : register(t0); Texture2D<float4> tFast : register(t1); Texture2D<float2> tMom : register(t2);
Texture2D<float4> tCol : register(t3); Texture2D<float4> tAlb : register(t4);
RWTexture2D<float4> uHist : register(u0); RWTexture2D<float4> uFilt : register(u1);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy), maxP = int2(gDim) - 1;
    float4 s = tSlow[p];
    float3 m1 = 0, m2 = 0;
    [unroll] for (int y = -2; y <= 2; ++y)
    [unroll] for (int x = -2; x <= 2; ++x) { float3 v = RGB2YCoCg(tFast[clamp(p + int2(x, y), 0, maxP)].rgb); m1 += v; m2 += v * v; }
    float3 mu = m1 / 25.0, sg = sqrt(max(m2 / 25.0 - mu * mu, 0));
    float3 sy = RGB2YCoCg(s.rgb);
    float3 cy = clamp(sy, mu - gP0 * sg, mu + gP0 * sg);
    float dl = abs(sy.x - cy.x) / (sg.x + 1e-4 + 0.02 * mu.x);
    float len = max(1.0, s.w / (1.0 + gP1 * dl));
    float3 hc = max(YCoCg2RGB(cy), 0);
    float var;
    if (len < 4.0)
    {
        float a1 = 0, a2 = 0;
        [unroll] for (int y = -3; y <= 3; ++y)
        [unroll] for (int x = -3; x <= 3; ++x) { int2 q = clamp(p + int2(x, y), 0, maxP); float lq = Luma(min(tCol[q].rgb / (tAlb[q].rgb + ZT_ALB_EPS), ZT_HMAX)); a1 += lq; a2 += lq * lq; }
        a1 /= 49.0; var = max(a2 / 49.0 - a1 * a1, 0) * (4.0 / max(len, 1.0));
    }
    else { float2 m = tMom[p]; var = max(m.y - m.x * m.x, 0) / len; }
    uHist[p] = float4(hc, len);
    uFilt[p] = float4(hc, var);
}
