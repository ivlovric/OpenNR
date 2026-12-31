// [hybrid2 2026-12-14] edge-aware 3x3 a-trous on a pyramid level (guides: log z, normal, albedo log-luma, log-luma). gMode 0: input = level A rgb, 1: input = tF. gStep = step.
#include "common.hlsli"
Texture2D<float4> tA : register(t0); Texture2D<float4> tB : register(t1); Texture2D<float4> tF : register(t2);
RWTexture2D<float4> uF : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy), maxP = int2(gDim) - 1; int st = int(gStep);
    float4 a = tA[p]; float4 b = tB[p]; float3 c = gMode == 0 ? a.rgb : tF[p].rgb; float lc = log(Luma(c) + 1e-3);
    float3 s = 0; float ws = 0;
    [unroll] for (int j = 0; j < 9; j++)
    {
        int2 o = int2(j % 3 - 1, j / 3 - 1); int2 q = clamp(p + o * st, int2(0, 0), maxP);
        float4 aq = tA[q]; float4 bq = tB[q]; float3 cq = gMode == 0 ? aq.rgb : tF[q].rgb;
        float h = (o.x == 0 ? 0.5 : 0.25) * (o.y == 0 ? 0.5 : 0.25); float3 dn = bq.xyz - b.xyz;
        float dist = 10.0 * abs(aq.w - a.w) + 4.0 * dot(dn, dn) + 2.0 * abs(bq.w - b.w) + gP0 * abs(log(Luma(cq) + 1e-3) - lc);
        float w = h * exp(-min(dist, 30.0)); s += w * cq; ws += w;
    }
    uF[p] = float4(s / max(ws, 1e-8), 0);
}
