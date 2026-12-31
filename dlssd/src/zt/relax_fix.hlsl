// [relax 2026-12-13] ReLAX history fix: pixels with history length < 4 get a sparse 5x5 depth/normal-weighted reconstruction, stride 2^(4-len) (8/4/2 px).
#include "common.hlsli"
Texture2D<float4> tSlow : register(t0); Texture2D<float4> tFast : register(t1); Texture2D<float4> tNrm : register(t2); Texture2D<float> tZ : register(t3);
RWTexture2D<float4> uSlow : register(u0); RWTexture2D<float4> uFast : register(u1);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy), maxP = int2(gDim) - 1;
    float4 s = tSlow[p]; float4 fa = tFast[p];
    float len = s.w;
    if (len < 3.5)
    {
        int st = len < 1.5 ? 8 : (len < 2.5 ? 4 : 2);
        float3 n = tNrm[p].xyz; float d = tZ[p];
        float3 ss = s.rgb, sf = fa.rgb; float wsum = 1;
        [unroll] for (int y = -2; y <= 2; ++y)
        [unroll] for (int x = -2; x <= 2; ++x)
        {
            if (x == 0 && y == 0) continue;
            int2 q = clamp(p + int2(x, y) * st, 0, maxP);
            float w = exp(-abs(tZ[q] - d) / (0.02 * d + 1e-6)) * pow(saturate(dot(tNrm[q].xyz, n)), 16.0);
            float4 sq = tSlow[q]; w *= 1.0 + sq.w;   // prefer neighbours with longer history
            ss += w * sq.rgb; sf += w * tFast[q].rgb; wsum += w;
        }
        s.rgb = ss / wsum; fa.rgb = sf / wsum;
    }
    uSlow[p] = s; uFast[p] = fa;
}
