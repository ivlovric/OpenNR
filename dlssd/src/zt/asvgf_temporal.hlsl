// [zt] A-SVGF temporal accumulation (bench asvgf_temporal.hlsl + albedo demodulation, canonical MV prev = cur + mv, gMode history flag).
// Bilinear 2x2 reprojection with per-tap depth+normal test, 3x3 YCoCg clamp k=1.25, exp. accumulation (len <= 32), luma moments -> variance.
#include "common.hlsli"
Texture2D<float4> tColor      : register(t0);
Texture2D<float4> tNormal     : register(t1);
Texture2D<float>  tDepth      : register(t2);
Texture2D<float4> tMV         : register(t3);
Texture2D<float4> tHist       : register(t4);
Texture2D<float2> tMom        : register(t5);
Texture2D<float>  tPrevDepth  : register(t6);
Texture2D<float4> tPrevNormal : register(t7);
Texture2D<float4> tAlb        : register(t8);
RWTexture2D<float4> uHistOut  : register(u0);
RWTexture2D<float2> uMomOut   : register(u1);
RWTexture2D<float4> uFiltIn   : register(u2);
float3 Demod(int2 q) { return min(tColor[q].rgb / (tAlb[q].rgb + ZT_ALB_EPS), ZT_HMAX); }
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy);
    int2 maxP = int2(gDim) - 1;
    float3 c = Demod(p);
    float3 n = tNormal[p].xyz;
    float d = tDepth[p];
    float3 m1 = 0, m2 = 0;
    [unroll] for (int dy = -1; dy <= 1; ++dy)
    [unroll] for (int dx = -1; dx <= 1; ++dx)
    { float3 y = RGB2YCoCg(Demod(clamp(p + int2(dx, dy), 0, maxP))); m1 += y; m2 += y * y; }
    float3 mu = m1 * (1.0 / 9.0);
    float3 sigma = sqrt(max(m2 * (1.0 / 9.0) - mu * mu, 0));
    float4 hist = 0; float2 mom = 0; float wsum = 0;
    if (gMode != 0)
    {
        float2 pp = float2(p) + tMV[p].xy;
        int2 i0 = int2(floor(pp));
        float2 f = pp - float2(i0);
        [unroll] for (int t = 0; t < 4; ++t)
        {
            int2 o = int2(t & 1, t >> 1);
            int2 q = i0 + o;
            float w = (o.x ? f.x : 1 - f.x) * (o.y ? f.y : 1 - f.y);
            bool inside = all(q >= 0) && all(q <= maxP);
            q = clamp(q, 0, maxP);
            float pd = tPrevDepth[q];
            float3 pn = tPrevNormal[q].xyz;
            bool ok = inside && abs(pd - d) < 0.03 * d && dot(pn, n) > 0.9;
            w = ok ? w : 0;
            hist += w * tHist[q];
            mom  += w * tMom[q];
            wsum += w;
        }
    }
    float len = 0;
    if (wsum > 0.01) { hist /= wsum; mom /= wsum; len = hist.w; }
    else { hist = float4(c, 0); mom = 0; }
    float3 hy = RGB2YCoCg(hist.rgb);
    hy = clamp(hy, mu - 1.25 * sigma, mu + 1.25 * sigma);
    float3 hc = YCoCg2RGB(hy);
    len = min(len + 1.0, 32.0);
    float alpha = max(1.0 / len, 0.05);
    float alphaM = max(1.0 / len, 0.2);
    float l = Luma(c);
    float2 m = lerp(mom, float2(l, l * l), alphaM);
    float3 outc = max(lerp(hc, c, alpha), 0);
    float var = (len < 4.0) ? max(sigma.x * sigma.x, 0) : max(m.y - m.x * m.x, 0);
    uHistOut[p] = float4(min(outc, ZT_HMAX), len);
    uMomOut[p] = m;
    uFiltIn[p] = float4(outc, var);
}
