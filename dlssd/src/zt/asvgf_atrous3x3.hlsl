// [zt] 3x3 edge-avoiding a-trous (bench asvgf_atrous3x3.hlsl, unchanged weights). gMode bit0 = last pass: remodulate with albedo into the output (alpha from the game colour).
#include "common.hlsli"
Texture2D<float4> tIn     : register(t0);
Texture2D<float4> tNormal : register(t1);
Texture2D<float>  tDepth  : register(t2);
Texture2D<float4> tAlb    : register(t3);
Texture2D<float4> tColor  : register(t4);
RWTexture2D<float4> uOut  : register(u0);
static const float kW[2] = { 1.0 / 2.0, 1.0 / 4.0 };
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy);
    int2 maxP = int2(gDim) - 1;
    int step = int(gStep);
    float4 cc = tIn[p];
    float3 c = cc.rgb;
    float d = tDepth[p];
    float3 n = tNormal[p].xyz;
    float l = Luma(c);
    float gv = 0;
    [unroll] for (int vy = -1; vy <= 1; ++vy)
    [unroll] for (int vx = -1; vx <= 1; ++vx)
    { float k = (vx == 0 ? 0.5 : 0.25) * (vy == 0 ? 0.5 : 0.25); gv += k * tIn[clamp(p + int2(vx, vy), 0, maxP)].w; }
    float gz = max(abs(tDepth[min(p + int2(1, 0), maxP)] - d), abs(tDepth[min(p + int2(0, 1), maxP)] - d));
    const float sigmaL = 4.0, sigmaZ = 1.0;
    float lumDen = sigmaL * sqrt(max(gv, 1e-6)) + 1e-4;
    float3 sumC = c * (kW[0] * kW[0]);
    float sumV = (kW[0] * kW[0] * kW[0] * kW[0]) * cc.w;
    float wsum = kW[0] * kW[0];
    [unroll] for (int yy = -1; yy <= 1; ++yy)
    [unroll] for (int xx = -1; xx <= 1; ++xx)
    {
        if (xx == 0 && yy == 0) continue;
        int2 q = p + int2(xx, yy) * step;
        if (any(q < 0) || any(q > maxP)) continue;
        float4 cq4 = tIn[q];
        float dq = tDepth[q];
        float3 nq = tNormal[q].xyz;
        float h = kW[abs(xx)] * kW[abs(yy)];
        float wz = abs(dq - d) / (sigmaZ * gz * float(step) * length(float2(xx, yy)) + 1e-3);
        float nd = max(dot(n, nq), 0);
        float n2 = nd * nd, n4 = n2 * n2, n8 = n4 * n4, n16 = n8 * n8, n32 = n16 * n16, n64 = n32 * n32;
        float wn = n64 * n64;
        float wl = abs(Luma(cq4.rgb) - l) / lumDen;
        float w = h * wn * exp(-wl - wz);
        sumC += w * cq4.rgb;
        sumV += w * w * cq4.w;
        wsum += w;
    }
    float inv = 1.0 / max(wsum, 1e-4);
    float3 o = sumC * inv;
    if (gMode & 1) uOut[p] = float4(min(max(o, 0) * (tAlb[p].rgb + ZT_ALB_EPS), ZT_HMAX), tColor[p].a);
    else uOut[p] = float4(o, sumV * inv * inv);
}
