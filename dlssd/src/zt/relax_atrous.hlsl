// [relax 2026-12-13] ReLAX spatial filter: 5x5 B3-spline a-trous, 5 passes (strides 1,2,4,8,16), edge stops: depth (gradient-scaled),
// normal^gP1, roughness, luminance vs sqrt(3x3 gaussian variance) * phiL; phiL widened while history is short (ReLAX: blur weakens as history grows).
// gMode bit0 = last pass -> remodulate with albedo into the output (alpha from the game colour).
#include "common.hlsli"
Texture2D<float4> tIn : register(t0); Texture2D<float4> tNrm : register(t1); Texture2D<float> tZ : register(t2);
Texture2D<float4> tAlb : register(t3); Texture2D<float4> tCol : register(t4); Texture2D<float4> tHist : register(t5);
RWTexture2D<float4> uOut : register(u0);
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy), maxP = int2(gDim) - 1;
    int step = int(gStep);
    float4 cc = tIn[p]; float l = Luma(cc.rgb);
    float4 nr = tNrm[p]; float3 n = nr.xyz; float r = nr.w; float d = tZ[p];
    float len = tHist[p].w;
    float gv = 0;
    [unroll] for (int vy = -1; vy <= 1; ++vy)
    [unroll] for (int vx = -1; vx <= 1; ++vx) { float k = (vx == 0 ? 0.5 : 0.25) * (vy == 0 ? 0.5 : 0.25); gv += k * tIn[clamp(p + int2(vx, vy), 0, maxP)].w; }
    float gz = max(max(abs(tZ[min(p + int2(1, 0), maxP)] - d), abs(tZ[max(p - int2(1, 0), 0)] - d)), max(abs(tZ[min(p + int2(0, 1), maxP)] - d), abs(tZ[max(p - int2(0, 1), 0)] - d)));
    gz = min(gz, 0.05 * d);
    float phiL = gP0 * (1.0 + 2.0 * saturate(1.0 - len / 12.0));
    float lumDen = phiL * sqrt(max(gv, 1e-8)) + 1e-4 + 0.002 * l;
    const float kB[3] = { 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0 };
    float3 sumC = 0; float sumV = 0, wsum = 0;
    [unroll] for (int yy = -2; yy <= 2; ++yy)
    [unroll] for (int xx = -2; xx <= 2; ++xx)
    {
        int2 q = p + int2(xx, yy) * step;
        if (any(q < 0) || any(q > maxP)) continue;
        float4 cq = tIn[q]; float4 nq = tNrm[q]; float dq = tZ[q];
        float h = kB[abs(xx)] * kB[abs(yy)];
        float wz = abs(dq - d) / (gz * float(step) * length(float2(xx, yy)) + 0.002 * d + 1e-6);
        float wn = pow(saturate(dot(n, nq.xyz)), gP1);
        float wr = abs(nq.w - r) * 6.0;
        float wl = abs(Luma(cq.rgb) - l) / lumDen;
        float w = (xx == 0 && yy == 0) ? h : h * wn * exp(-wl - wz - wr);
        sumC += w * cq.rgb; sumV += w * w * cq.w; wsum += w;
    }
    float inv = 1.0 / max(wsum, 1e-6);
    float3 o = sumC * inv;
    if (gMode & 1) uOut[p] = float4(min(max(o, 0) * (tAlb[p].rgb + ZT_ALB_EPS), ZT_HMAX), tCol[p].a);
    else uOut[p] = float4(o, sumV * inv * inv);
}
