// FLR output temporal accumulation (CR5 warp, geo rejection, 3x3 YCoCg clip k=1.5, a_out 0.2, Lmax 16) + remodulation.
#include "flr_common.hlsli"
Texture2D<float4> tFit : register(t0);
Texture2D<float4> tPrevOut : register(t1);
Texture2D<float4> tNrm : register(t2);
Texture2D<float> tDepth : register(t3);
Texture2D<float4> tPrevNrm : register(t4);
Texture2D<float> tPrevDepth : register(t5);
Texture2D<float4> tMV : register(t6);
Texture2D<float4> tAlb : register(t7);
RWTexture2D<float4> uOut : register(u0);
RWTexture2D<float4> uFinal : register(u1);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy), mx = int2(gDim) - 1;
    float3 f = tFit[p].rgb, o = f; float ln = 1;
    if (gMode)
    {
        float3 m1 = 0, m2 = 0; float cnt = 0;
        [unroll] for (int dy = -1; dy <= 1; ++dy) [unroll] for (int dx = -1; dx <= 1; ++dx)
        { int2 q = p + int2(dx, dy); if (all(q >= 0) && all(q <= mx)) { float3 y = fYC(tFit[q].rgb); m1 += y; m2 += y * y; cnt += 1; } }
        m1 /= cnt; m2 /= cnt; float3 sd = sqrt(max(m2 - m1 * m1, 0));
        float4 mv = tMV[p]; float2 pp = float2(p) + 0.5 + mv.xy;
        float3 h = max(CR5(tPrevOut, pp), 0); float hl = tPrevOut[clamp(int2(floor(pp)), 0, mx)].w;
        bool v = GeoValid(p, pp, mv.z, tDepth, tNrm, tPrevDepth, tPrevNrm);
        ln = v ? min(hl + 1, 16.0) : 1.0; float a = max(0.2, 1.0 / ln);
        h = max(fRGB(clamp(fYC(h), m1 - 1.5 * sd, m1 + 1.5 * sd)), 0);
        o = h + (f - h) * a;
    }
    uOut[p] = float4(min(o, HMAX), ln);
    uFinal[p] = float4(min(o * (tAlb[p].rgb + ALB_EPS), HMAX), 1);
}
