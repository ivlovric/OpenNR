// FLR reconstruction: bilinear (HW, align_corners=False) upsample of the MODEL (mu, W, muy), y = muy + (g - mu) W, non-finite -> input, clamp [0, 4*max7x7(acc)+1].
#include "flr_common.hlsli"
Texture2D<float4> tAcc : register(t0);
Texture2D<float4> tNrm : register(t1);
Texture2D<float> tDepth : register(t2);
Texture2D<float4> tAlb : register(t3);
Texture2DArray<float4> tPar : register(t4);
RWTexture2D<float4> uFit : register(u0);
groupshared float3 T[14 * 14];
groupshared float3 Hm[14 * 8];
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex, uint3 gid : SV_GroupID, uint3 lt : SV_GroupThreadID)
{
    int2 o = int2(gid.xy * 8) - 3, mx = int2(gDim) - 1;
    for (uint t = gi; t < 196; t += 64) { int2 q = o + int2(t % 14, t / 14); T[t] = (all(q >= 0) && all(q <= mx)) ? tAcc[q].rgb : float3(-1e30, -1e30, -1e30); }
    GroupMemoryBarrierWithGroupSync();
    for (uint t2 = gi; t2 < 112; t2 += 64) { uint r = t2 / 8, c = t2 % 8; float3 m = T[r * 14 + c]; [unroll] for (uint k = 1; k < 7; ++k) m = max(m, T[r * 14 + c + k]); Hm[t2] = m; }
    GroupMemoryBarrierWithGroupSync();
    if (any(id.xy >= gDim)) return;
    float3 hi = Hm[lt.y * 8 + lt.x]; [unroll] for (uint k2 = 1; k2 < 7; ++k2) hi = max(hi, Hm[(lt.y + k2) * 8 + lt.x]);
    hi = hi * 4.0 + 1.0;
    int2 p = int2(id.xy);
    float3 x = tAcc[p].rgb;
    float g[NK]; Guides(tDepth[p], tNrm[p].xyz, tAlb[p].rgb, g);
    uint2 cells = (gDim + SS - 1) / SS; float2 uv = (float2(p) + 0.5) / float2(cells * SS);   // [zt] low-res grid is ceil(W/SS) x ceil(H/SS)
    float par[NPS * 4];
    [unroll] for (uint s = 0; s < NPS; ++s) { float4 v = tPar.SampleLevel(sLin, float3(uv, s), 0); par[4 * s] = v.x; par[4 * s + 1] = v.y; par[4 * s + 2] = v.z; par[4 * s + 3] = v.w; }
    float3 fit = float3(par[4 * NP], par[4 * NP + 1], par[4 * NP + 2]);
    [unroll] for (uint i = 0; i < NP; ++i) fit += (g[i + 1] - par[i]) * float3(par[NP + 3 * i], par[NP + 3 * i + 1], par[NP + 3 * i + 2]);
    bool bad = !all(isfinite(fit));
    fit = bad ? x : fit;
    // [flrfix 2026-12-13] per-channel clamp to the 5x5 neighbourhood range of the pre-accumulated demodulated input (+25% margin):
    // a regression value outside the local range is extrapolation (edge leakage / unstable slope) and produced coloured blocks.
    float3 lmn = x, lmx = x;
    [unroll] for (int dy = -2; dy <= 2; ++dy) [unroll] for (int dx = -2; dx <= 2; ++dx)
    {
        int2 q = clamp(p + int2(dx, dy), int2(0, 0), mx);
        float3 v = tAcc[q].rgb; lmn = min(lmn, v); lmx = max(lmx, v);
    }
    float3 mg = 0.25 * (lmx - lmn);
    fit = clamp(fit, max(lmn - mg, 0.0), min(lmx + mg, hi));
    uFit[p] = float4(min(fit, HMAX), bad ? 1.0 : 0.0);
}

