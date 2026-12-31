// [hybrid2 2026-12-14] shared feature code (must match hyb2.py feats2()).
#include "common.hlsli"
Texture2D<float4> tD : register(t0); Texture2D<float4> tNrm : register(t1); Texture2D<float> tZ : register(t2);
Texture2D<float4> tAlb : register(t3); Texture2D<float4> tCol : register(t4); Texture2D<float4> tHist : register(t5);
Texture2D<float4> tA4 : register(t6); Texture2D<float4> tB4 : register(t7); Texture2D<float4> tA16 : register(t8); Texture2D<float4> tB16 : register(t9);
Texture2D<float4> tA64 : register(t10); Texture2D<float4> tB64 : register(t11);
Texture2D<float4> tF4 : register(t12); Texture2D<float4> tF16 : register(t13); Texture2D<float4> tF64 : register(t14); Texture2D<float4> tAcc : register(t15); Texture2D<float4> tAA : register(t16);   // [hybrid3] temporally accumulated albedo (anti-aliased) for remodulation
RWTexture2D<float4> uOut : register(u0);
#include "nn2_weights.hlsli"
float LZ(float z) { return log(clamp(z, 1e-6, 60000.0)); }
float3 DP(int2 q) { return max(tD[q].rgb, 0.0); }
float3 AC(int2 q) { return max(tAcc[q].rgb, 0.0); }
float LL(float3 d) { return log(Luma(d) + 1e-3); }
void Up2(Texture2D<float4> A, Texture2D<float4> B, Texture2D<float4> Fl, float s, int2 p, float lz, float3 n, float la, float3 dp, out float3 U, out float3 Ub, out float den)
{
    uint w, h; A.GetDimensions(w, h);
    float u = (p.x + 0.5) / s - 0.5, v = (p.y + 0.5) / s - 0.5;
    float x0 = clamp(floor(u), 0.0, float(w) - 1.0), y0 = clamp(floor(v), 0.0, float(h) - 1.0);
    float fx = saturate(u - x0), fy = saturate(v - y0);
    int ix0 = int(x0), iy0 = int(y0), ix1 = min(ix0 + 1, int(w) - 1), iy1 = min(iy0 + 1, int(h) - 1);
    float3 num = 0, nub = 0; den = 0;
    [unroll] for (int k = 0; k < 4; k++)
    {
        int2 c = int2((k & 1) ? ix1 : ix0, (k & 2) ? iy1 : iy0);
        float wb = ((k & 1) ? fx : 1.0 - fx) * ((k & 2) ? fy : 1.0 - fy);
        float4 a = A[c]; float4 b = B[c]; float3 dn = b.xyz - n;
        float dist = 10.0 * abs(a.w - lz) + 4.0 * dot(dn, dn) + 2.0 * abs(b.w - la);
        float wg = wb * exp(-min(dist, 30.0)); num += Fl[c].rgb * wg; nub += a.rgb * wg; den += wg;
    }
    U = (num + 1e-3 * dp) / (den + 1e-3); Ub = (nub + 1e-3 * dp) / (den + 1e-3);
}
void Feats(int2 p, int2 maxP, out float f[48], out float3 cand[17])
{
    float3 dp = DP(p); float l = Luma(dp); float lp = log(l + 1e-3);
    float4 nr = tNrm[p]; float3 n = nr.xyz; float r = nr.w; float lz = LZ(tZ[p]); float la = log(Luma(tAlb[p].rgb) + 0.03);
    f[0] = 0.25 * lp; f[1] = clamp((dp.r - dp.g) / (l + 1e-3), -4.0, 4.0) * 0.25; f[2] = clamp((dp.b - dp.g) / (l + 1e-3), -4.0, 4.0) * 0.25;
    float s1 = 0, s2 = 0, a1 = 0, a2 = 0; float3 ac = AC(p); float lac = LL(ac); float3 am = 0;
    [unroll] for (int j = 0; j < 9; j++)
    {
        int2 q = clamp(p + int2(j % 3 - 1, j / 3 - 1), int2(0, 0), maxP); float3 dq = DP(q); cand[j] = dq;
        float lq = log(Luma(dq) + 1e-3); s1 += lq; s2 += lq * lq;
        float3 aq = AC(q); float lqa = LL(aq); a1 += lqa; a2 += lqa * lqa; am += aq;
        if (j != 4) { f[3 + j - (j > 4 ? 1 : 0)] = clamp(lq - lp, -4.0, 4.0) * 0.25; f[38 + j - (j > 4 ? 1 : 0)] = clamp(lqa - lac, -4.0, 4.0) * 0.25; }
    }
    float3 U, Ub; float den;
    Up2(tA4, tB4, tF4, 4.0, p, lz, n, la, dp, U, Ub, den); cand[9] = U; cand[12] = dp * clamp((Luma(U) + 1e-3) / (Luma(Ub) + 1e-3), 0.25, 4.0); f[11] = clamp(LL(U) - lp, -4.0, 4.0) * 0.25; f[14] = den; f[32] = clamp(LL(Ub) - lp, -4.0, 4.0) * 0.25;
    Up2(tA16, tB16, tF16, 16.0, p, lz, n, la, dp, U, Ub, den); cand[10] = U; cand[13] = dp * clamp((Luma(U) + 1e-3) / (Luma(Ub) + 1e-3), 0.25, 4.0); f[12] = clamp(LL(U) - lp, -4.0, 4.0) * 0.25; f[15] = den; f[33] = clamp(LL(Ub) - lp, -4.0, 4.0) * 0.25;
    Up2(tA64, tB64, tF64, 64.0, p, lz, n, la, dp, U, Ub, den); cand[11] = U; cand[14] = dp * clamp((Luma(U) + 1e-3) / (Luma(Ub) + 1e-3), 0.25, 4.0); f[13] = clamp(LL(U) - lp, -4.0, 4.0) * 0.25; f[16] = den; f[34] = clamp(LL(Ub) - lp, -4.0, 4.0) * 0.25;
    cand[15] = ac; cand[16] = am / 9.0;
    f[17] = n.x; f[18] = n.y; f[19] = n.z; f[20] = r; f[21] = 0.25 * la;
    static const int2 o4[4] = { int2(1, 0), int2(-1, 0), int2(0, 1), int2(0, -1) };
    float dz = 0, dl = 0;
    [unroll] for (int t = 0; t < 4; t++)
    {
        int2 q = clamp(p + o4[t], int2(0, 0), maxP);
        dz = max(dz, abs(LZ(tZ[q]) - lz)); f[23 + t] = 1.0 - saturate(dot(tNrm[q].xyz, n)); dl = max(dl, abs(log(Luma(tAlb[q].rgb) + 0.03) - la));
    }
    f[22] = min(dz * 10.0, 1.0); f[27] = min(tHist[p].w / 32.0, 1.0);
    float m1 = s1 / 9.0, m2 = s2 / 9.0; f[28] = sqrt(max(m2 - m1 * m1, 0.0)) * 0.5; f[29] = min(dl, 1.0); f[30] = 1.0; f[31] = 0.0;
    f[35] = clamp(lac - lp, -4.0, 4.0) * 0.25; f[36] = min(tAcc[p].w / 64.0, 1.0);
    float b1 = a1 / 9.0, b2 = a2 / 9.0; f[37] = sqrt(max(b2 - b1 * b1, 0.0)) * 0.5; f[46] = 0.0; f[47] = 0.0;
}
float3 Blend(float o[32], float3 cand[17])
{
    float mx = o[0]; [unroll] for (int j = 1; j < 17; j++) mx = max(mx, o[j]);
    float3 s = 0; float ws = 0; [unroll] for (int k = 0; k < 17; k++) { float e = exp(o[k] - mx); s += e * cand[k]; ws += e; }
    return s / ws * exp(0.25 * tanh(o[17]));
}
void WriteOut(int2 p, float3 dm) { uOut[p] = float4(min(max(dm, 0.0) * (tAA[p].rgb + ZT_ALB_EPS), ZT_HMAX), tCol[p].a); }

// [deghost 2026-12-14] standard neighbourhood clamp of the NN result to the ReLAX trunk 3x3 (cand[0..8] = trunk output around p), YCoCg mean +- gP1*sigma.
// Keeps the NN from producing blotches/trails the ReLAX trunk does not have (e.g. glossy wet floors). gP1 <= 0: off.
float3 NNClamp(float3 o, float3 cand[17])
{
    if (gP1 <= 0) return o;
    float3 m1 = 0, m2 = 0;
    [unroll] for (int j = 0; j < 9; j++) { float3 v = RGB2YCoCg(max(cand[j], 0)); m1 += v; m2 += v * v; }
    m1 /= 9.0; float3 sg = sqrt(max(m2 / 9.0 - m1 * m1, 0));
    return max(YCoCg2RGB(clamp(RGB2YCoCg(o), m1 - gP1 * sg, m1 + gP1 * sg)), 0);
}
