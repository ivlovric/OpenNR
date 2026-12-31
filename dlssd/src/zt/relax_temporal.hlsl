// [relax 2026-12-13] ReLAX temporal accumulation (training-free). Demodulated colour, bilinear 2x2 reprojection (prev = cur + mv),
// per-tap disocclusion test (relative view-depth + normal), slow history (len cap 32 diffuse-like, shorter for low roughness), fast history (cap gP1), luma moments.
#include "common.hlsli"
Texture2D<float4> tCol : register(t0); Texture2D<float4> tAlb : register(t1); Texture2D<float4> tNrm : register(t2); Texture2D<float> tZ : register(t3);
Texture2D<float4> tMV : register(t4); Texture2D<float4> tSlow : register(t5); Texture2D<float4> tFast : register(t6); Texture2D<float2> tMom : register(t7);
Texture2D<float> tPZ : register(t8); Texture2D<float4> tPN : register(t9);
RWTexture2D<float4> uSlow : register(u0); RWTexture2D<float4> uFast : register(u1); RWTexture2D<float2> uMom : register(u2);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy), maxP = int2(gDim) - 1;
    float3 c = min(tCol[p].rgb / (tAlb[p].rgb + ZT_ALB_EPS), ZT_HMAX);
    float4 nr = tNrm[p]; float3 n = nr.xyz; float rough = nr.w; float d = tZ[p];
    float l = Luma(c);
    float4 hs = 0, hf = 0; float2 hm = 0; float ws = 0;
    if (gMode != 0)
    {
        float2 pp = float2(p) + tMV[p].xy;
        int2 i0 = int2(floor(pp)); float2 f = pp - float2(i0);
        [unroll] for (int t = 0; t < 4; ++t)
        {
            int2 o = int2(t & 1, t >> 1); int2 q = i0 + o;
            float w = (o.x ? f.x : 1 - f.x) * (o.y ? f.y : 1 - f.y);
            bool inside = all(q >= 0) && all(q <= maxP); q = clamp(q, 0, maxP);
            bool ok = inside && abs(tPZ[q] - d) < gP0 * d && dot(tPN[q].xyz, n) > 0.8;
            w = ok ? w : 0;
            hs += w * tSlow[q]; hf += w * tFast[q]; hm += w * tMom[q]; ws += w;
        }
    }
    float len = 0;
    if (ws > 0.05) { hs /= ws; hf /= ws; hm /= ws; len = hs.w; } else { hs = float4(c, 0); hf = float4(c, 0); hm = float2(l, l * l); }
    float cap = lerp(8.0, 32.0, smoothstep(0.1, 0.45, rough));   // short history on mirror-like pixels (reflections do not follow surface MV)
    len = min(len + 1.0, cap);
    float a = max(1.0 / len, 1.0 / cap);
    float af = max(1.0 / len, 1.0 / gP1);
    uSlow[p] = float4(min(max(lerp(hs.rgb, c, a), 0), ZT_HMAX), len);
    uFast[p] = float4(min(max(lerp(hf.rgb, c, af), 0), ZT_HMAX), len);
    uMom[p] = lerp(hm, float2(l, l * l), a);
}
