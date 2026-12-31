// FLR low-res solve pass: one thread per SSxSS cell.
#include "flr_common.hlsli"
Texture2DArray<float4> tMom : register(t0);
RWTexture2DArray<float4> uPar : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy * SS >= gDim)) return;
    float mom[NMS * 4]; float par[NPS * 4];
    [unroll] for (uint s = 0; s < NMS; ++s) { float4 v = tMom[uint3(id.xy, s)]; mom[4 * s] = v.x; mom[4 * s + 1] = v.y; mom[4 * s + 2] = v.z; mom[4 * s + 3] = v.w; }
    SolveCell(mom, par);
    [unroll] for (uint s2 = 0; s2 < NPS; ++s2) uPar[uint3(id.xy, s2)] = float4(par[4 * s2], par[4 * s2 + 1], par[4 * s2 + 2], par[4 * s2 + 3]);
}
