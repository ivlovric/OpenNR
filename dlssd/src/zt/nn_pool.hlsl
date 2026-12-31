// [hybrid 2026-12-13] guided pyramid level: mean of 4x4 children (in-bounds only). A = (demod rgb, log z), B = (normal xyz, log(luma(albedo)+0.03)).
// gMode 0: children = full-res trunk output/G-buffer; 1: children = previous level (tA/tB). gPad0/gPad1 = child dims.
#include "common.hlsli"
Texture2D<float4> tD : register(t0); Texture2D<float4> tNrm : register(t1); Texture2D<float> tZ : register(t2); Texture2D<float4> tAlb : register(t3);
Texture2D<float4> tA : register(t4); Texture2D<float4> tB : register(t5);
RWTexture2D<float4> uA : register(u0); RWTexture2D<float4> uB : register(u1);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    float4 sa = 0, sb = 0; float cnt = 0;
    for (uint yy = 0; yy < 4; yy++)
    for (uint xx = 0; xx < 4; xx++)
    {
        uint2 q = id.xy * 4 + uint2(xx, yy); if (q.x >= gPad0 || q.y >= gPad1) continue;
        float4 a, b;
        if (gMode == 0) { a = float4(max(tD[q].rgb, 0.0), log(clamp(tZ[q], 1e-6, 60000.0))); b = float4(tNrm[q].xyz, log(Luma(tAlb[q].rgb) + 0.03)); }
        else { a = tA[q]; b = tB[q]; }
        sa += a; sb += b; cnt += 1;
    }
    uA[id.xy] = sa / max(cnt, 1.0); uB[id.xy] = sb / max(cnt, 1.0);
}
