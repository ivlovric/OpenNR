// Temporal FLR (Fast Local Regression) shared code. OpenNR HLSL bench, 2026-12-11. Mirrors denoiser_bench\bench_flr.py (FLR, blur=none) + bench_denoisers BMFR temporal stages.
#include "common.hlsli"
SamplerState sLin : register(s0);   // static: linear, clamp
#define ALB_EPS 0.03
#define SKY_Z 60000.0
#define HMAX 65000.0
#ifndef NK
#define NK 8
#endif
#ifndef SS
#define SS 8
#endif
#define NP (NK - 1)
#define NPAR (4 * NK - 1)
#define NPS ((NPAR + 3) / 4)
#define NXX (NK * (NK + 1) / 2)
#define NMOM (NXX + 3 * NK)
#define NMS ((NMOM + 3) / 4)
#define NCOL (NK + 3)
#define LAM 1.0
#define VAR_FLOOR 1e-4

float3 fYC(float3 c) { return float3(dot(c, float3(0.25, 0.5, 0.25)), dot(c, float3(0.5, 0.0, -0.5)), dot(c, float3(-0.25, 0.5, -0.25))); }
float3 fRGB(float3 y) { return float3(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z); }

void Guides(float vz, float3 n, float3 al, out float g[NK])
{
    g[0] = 1.0; g[1] = clamp((log(max(vz, 1.0)) - 4.0) / 4.0, -2.0, 2.0); g[2] = n.x; g[3] = n.y; g[4] = n.z;
#if NK == 8
    g[5] = al.r; g[6] = al.g; g[7] = al.b;
#endif
}

// 5-tap Catmull-Rom via HW bilinear (identical tap layout to bench_denoisers.catmull_rom5, border clamp)
float3 CR5(Texture2D<float4> t, float2 p)
{
    float2 tp = p - 0.5, x1 = floor(tp), f = tp - x1;
    float2 w0 = f * (-0.5 + f * (1 - 0.5 * f)), w1 = 1 + f * f * (-2.5 + 1.5 * f), w2 = f * (0.5 + f * (2 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2, o = w2 / w12;
    float2 c0 = x1 - 0.5, c12 = x1 + o + 0.5, c3 = x1 + 2.5;
    float2 inv = 1.0 / float2(gDim);
    float3 a = t.SampleLevel(sLin, float2(c12.x, c12.y) * inv, 0).rgb * (w12.x * w12.y)
             + t.SampleLevel(sLin, float2(c12.x, c0.y) * inv, 0).rgb * (w12.x * w0.y)
             + t.SampleLevel(sLin, float2(c12.x, c3.y) * inv, 0).rgb * (w12.x * w3.y)
             + t.SampleLevel(sLin, float2(c0.x, c12.y) * inv, 0).rgb * (w0.x * w12.y)
             + t.SampleLevel(sLin, float2(c3.x, c12.y) * inv, 0).rgb * (w3.x * w12.y);
    return a / (w12.x * w12.y + w12.x * w0.y + w12.x * w3.y + w0.x * w12.y + w3.x * w12.y);
}

// bench_denoisers.geo_valid (dz_rel 0.08, ndot 0.9, sky handling)
bool GeoValid(int2 p, float2 pp, float mvv, Texture2D<float> tD, Texture2D<float4> tN, Texture2D<float> tPD, Texture2D<float4> tPN)
{
    float2 dim = float2(gDim); int2 mx = int2(gDim) - 1;
    bool inb = pp.x > 0.5 && pp.x < dim.x - 0.5 && pp.y > 0.5 && pp.y < dim.y - 0.5;
    int2 q = clamp(int2(floor(pp)), 0, mx);
    float pz = tPD[q]; float3 pn = tPN[q].xyz;
    float vz = tD[p];
    float gx = abs(tD[int2(min(p.x + 1, mx.x), p.y)] - tD[int2(max(p.x - 1, 0), p.y)]) * 0.5;
    float gy = abs(tD[int2(p.x, min(p.y + 1, mx.y))] - tD[int2(p.x, max(p.y - 1, 0))]) * 0.5;
    bool zok = abs(pz - vz) <= 0.08 * vz + 1.5 * (gx + gy);
    bool nok = dot(tN[p].xyz, pn) > 0.9;
    bool sky = vz > SKY_Z;
    return inb && ((mvv > 0.5 && zok && nok) || (sky && pz > SKY_Z));
}

void Decode(uint m, out uint a, out uint b)
{
    if (m < NXX) { uint i = 0, r = m; [loop] while (r >= NK - i) { r -= NK - i; i++; } a = i; b = i + r; }
    else { uint k = m - NXX; a = k / 3; b = NK + k % 3; }
}

// flr_solve: variance-normalised ridge (lam=1), Cholesky (pivot guard 1e-8), nan->0. mom = raw mean moments (unique Mxx, then Mxy).
void SolveCell(float mom[NMS * 4], out float par[NPS * 4])
{
    float Mxx[NK][NK]; float Mxy[NK][3];
    uint m = 0;
    [unroll] for (uint i = 0; i < NK; ++i) [unroll] for (uint j = i; j < NK; ++j) { Mxx[i][j] = mom[m]; Mxx[j][i] = mom[m]; m++; }
    [unroll] for (uint i2 = 0; i2 < NK; ++i2) [unroll] for (uint c = 0; c < 3; ++c) { Mxy[i2][c] = mom[m]; m++; }
    float mu[NP], sg[NP], A[NP][NP], B[NP][3], L[NP][NP];
    float muy[3] = { Mxy[0][0], Mxy[0][1], Mxy[0][2] };
    [unroll] for (uint a = 0; a < NP; ++a) { mu[a] = Mxx[0][a + 1]; }
    [unroll] for (uint a2 = 0; a2 < NP; ++a2) sg[a2] = sqrt(max(Mxx[a2 + 1][a2 + 1] - mu[a2] * mu[a2], 0.0) + VAR_FLOOR);
    [unroll] for (uint r = 0; r < NP; ++r)
    {
        [unroll] for (uint s = 0; s < NP; ++s) { A[r][s] = (r == s) ? (1.0 + LAM) : clamp((Mxx[r + 1][s + 1] - mu[r] * mu[s]) / (sg[r] * sg[s]), -1.0, 1.0); L[r][s] = 0; }
        [unroll] for (uint c2 = 0; c2 < 3; ++c2) B[r][c2] = (Mxy[r + 1][c2] - mu[r] * muy[c2]) / sg[r];
    }
    [unroll] for (uint j2 = 0; j2 < NP; ++j2)
    {
        float v[NP];
        [unroll] for (uint k = j2; k < NP; ++k) { float s2 = A[k][j2]; [unroll] for (uint q = 0; q < j2; ++q) s2 -= L[k][q] * L[j2][q]; v[k] = s2; }
        float d = sqrt(max(v[j2], 1e-8)); L[j2][j2] = d;
        [unroll] for (uint k2 = j2 + 1; k2 < NP; ++k2) L[k2][j2] = v[k2] / d;
    }
    [unroll] for (uint z = 0; z < NPS * 4; ++z) par[z] = 0;
    [unroll] for (uint c3 = 0; c3 < 3; ++c3)
    {
        float y[NP], xw[NP];
        [unroll] for (uint i3 = 0; i3 < NP; ++i3) { float s3 = B[i3][c3]; [unroll] for (uint q2 = 0; q2 < i3; ++q2) s3 -= L[i3][q2] * y[q2]; y[i3] = s3 / L[i3][i3]; }
        [unroll] for (int i4 = NP - 1; i4 >= 0; --i4) { float s4 = y[i4]; [unroll] for (uint q3 = i4 + 1; q3 < NP; ++q3) s4 -= L[q3][i4] * xw[q3]; xw[i4] = s4 / L[i4][i4]; }
        [unroll] for (uint i5 = 0; i5 < NP; ++i5) { float wv = isfinite(xw[i5]) ? xw[i5] : 0.0; par[NP + i5 * 3 + c3] = wv / sg[i5]; }
        par[4 * NP + c3] = muy[c3];
    }
    [unroll] for (uint a3 = 0; a3 < NP; ++a3) par[a3] = mu[a3];
}
