// [hybrid2 2026-12-14] final NN pass: 48 features -> MLP 48-32-32-32 (ReLU) -> softmax over 17 candidates (9 fine, 3 filtered levels, 3 detail-kept level ratios, long history, long history 3x3), bounded gain, remod.
// default: HLSL cs_6_0 FP32 fallback. -DSM610: SM 6.10 LinAlg Wave MMA (F16 8x16x16), 128 px per group.
// gMode: 0 normal | 1 dump (trunk demod, len) | 2 dump (z, rough, albedo luma) | 3 trunk only | 4 dump (long history rgb, len)
#include "nn2_common.hlsli"
bool Special(int2 p)
{
    if (gMode == 1) { uOut[p] = float4(tD[p].rgb, tHist[p].w); return true; }
    if (gMode == 2) { uOut[p] = float4(min(tZ[p], 60000.0), tNrm[p].w, Luma(tAlb[p].rgb), 0); return true; }
    if (gMode == 3) { WriteOut(p, tD[p].rgb); return true; }
    if (gMode == 4) { uOut[p] = tAcc[p]; return true; }
    if (gMode == 5) { uOut[p] = float4(tAA[p].rgb, 1); return true; }
    return false;
}
#ifndef SM610
#ifdef HALFMLP
typedef float16_t MT;
#else
typedef float MT;
#endif
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy);
    if (Special(p)) return;
    float f[48]; float3 cand[17]; Feats(p, int2(gDim) - 1, f, cand);
    MT h1[32], h2[32]; float o[32];
    [unroll] for (int i = 0; i < 32; i++) { MT s = (MT)B1[i]; [unroll] for (int k = 0; k < 48; k++) s += (MT)W1[i * 48 + k] * (MT)f[k]; h1[i] = max(s, (MT)0); }
    [unroll] for (int i2 = 0; i2 < 32; i2++) { MT s = (MT)B2[i2]; [unroll] for (int k = 0; k < 32; k++) s += (MT)W2[i2 * 32 + k] * h1[k]; h2[i2] = max(s, (MT)0); }
    [unroll] for (int i3 = 0; i3 < 18; i3++) { MT s = (MT)B3[i3]; [unroll] for (int k = 0; k < 32; k++) s += (MT)W3[i3 * 32 + k] * h2[k]; o[i3] = (float)s; }
    [unroll] for (int i4 = 18; i4 < 32; i4++) o[i4] = 0;
    WriteOut(p, NNClamp(Blend(o, cand), cand));
}
#else
#include <dx/linalg.h>
using namespace dx::linalg;
ByteAddressBuffer gWts : register(t17);
#if defined(COOP)
#ifdef OPTL
ByteAddressBuffer gWtsO : register(t18);
#define LDW(M, OFF, OPT, STR) M::Load<MatrixLayout::MulOptimal>(gWtsO, OPT, 0)
#else
#define LDW(M, OFF, OPT, STR) M::Load<MatrixLayout::RowMajor>(gWts, OFF, STR)
#endif
#ifndef REPS
#define REPS 1
#endif
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy);
    if (Special(p)) return;
    float f[48]; float3 cand[17]; Feats(p, int2(gDim) - 1, f, cand);
#ifdef FEATONLY
    { float o0[32]; [unroll] for (int a0 = 0; a0 < 32; a0++) o0[a0] = f[a0] * 0.01; WriteOut(p, NNClamp(Blend(o0, cand), cand)); return; }
#endif
    vector<float16_t, 48> x; [unroll] for (int k = 0; k < 48; k++) x[k] = (float16_t)f[k];
    vector<float16_t, 32> b1, b2, b3;
    [unroll] for (int i = 0; i < 32; i++) { b1[i] = asfloat16(gWts.Load<uint16_t>(3072 + i * 2)); b2[i] = asfloat16(gWts.Load<uint16_t>(5376 + i * 2)); b3[i] = asfloat16(gWts.Load<uint16_t>(7680 + i * 2)); }
    using M1 = Matrix<ComponentType::F16, 32, 48, MatrixUse::A, MatrixScope::Thread>;
    using M2 = Matrix<ComponentType::F16, 32, 32, MatrixUse::A, MatrixScope::Thread>;
    vector<float16_t, 32> hv;
    [unroll] for (int rep = 0; rep < REPS; rep++) {
    M1 m1 = LDW(M1, 0, 0, 48 * 2);
    vector<float16_t, 32> h1 = MultiplyAdd<float16_t>(m1, x, b1); h1 = max(h1, (float16_t)0);
    M2 m2 = LDW(M2, 3328, 4096, 32 * 2);
    vector<float16_t, 32> h2 = MultiplyAdd<float16_t>(m2, h1, b2); h2 = max(h2, (float16_t)0);
    M2 m3 = LDW(M2, 5632, 8192, 32 * 2);
    hv = MultiplyAdd<float16_t>(m3, h2, b3);
    [unroll] for (int kk = 0; kk < 48; kk++) x[kk] = x[kk] + (float16_t)0.01 * hv[kk & 31];
    }
    float o[32]; [unroll] for (int a = 0; a < 32; a++) o[a] = (float)hv[a];
    WriteOut(p, NNClamp(Blend(o, cand), cand));
}
#elif defined(WBUF)
groupshared float16_t GX[48 * 128];
groupshared float16_t GY[32 * 128];
typedef Matrix<ComponentType::F16, 8, 16, MatrixUse::A, MatrixScope::Wave> MatA;
typedef Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave> MatB;
typedef Matrix<ComponentType::F16, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave> MatC;
#define MMA_LAYER(SRC, DST, WB, NO, NI) { \
    uint lanes = WaveGetLaneCount(); uint wv = WaveReadLaneFirst(gi / lanes), nw = 128 / lanes; \
    for (uint t = wv; t < (NO / 8) * 8; t += nw) { uint ob = t / 8, pc = t % 8; MatC acc = MatC::Splat((float16_t)0); \
        [unroll] for (uint kc = 0; kc < NI / 16; kc++) { MatA a = MatA::Load(gWts, WB + (ob * 8 * NI + kc * 16) * 2, NI * 2, MatrixLayout::RowMajor); \
            MatB b = MatB::Load(SRC, kc * 16 * 128 + pc * 16, 128, MatrixLayout::RowMajor); acc.MultiplyAccumulate(a, b); } \
        acc.Store(DST, ob * 8 * 128 + pc * 16, 128, MatrixLayout::RowMajor); } \
    GroupMemoryBarrierWithGroupSync(); }
[numthreads(128, 1, 1)]
void CSMain(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)
{
    int2 p = int2(gid.x * 16 + (gi & 15), gid.y * 8 + (gi >> 4)); bool ok = all(p < int2(gDim));
    float f[48]; float3 cand[17];
    if (ok) Feats(p, int2(gDim) - 1, f, cand);
    else { [unroll] for (int k = 0; k < 48; k++) f[k] = 0; [unroll] for (int j = 0; j < 17; j++) cand[j] = 0; }
    [unroll] for (int k2 = 0; k2 < 48; k2++) GX[k2 * 128 + gi] = (float16_t)f[k2];
    GroupMemoryBarrierWithGroupSync();
    MMA_LAYER(GX, GY, 0, 32, 48)
    [unroll] for (int a1 = 0; a1 < 32; a1++) GY[a1 * 128 + gi] = (float16_t)max(float(GY[a1 * 128 + gi]) + B1[a1], 0.0);
    GroupMemoryBarrierWithGroupSync();
    MMA_LAYER(GY, GX, 3328, 32, 32)
    [unroll] for (int a2 = 0; a2 < 32; a2++) GX[a2 * 128 + gi] = (float16_t)max(float(GX[a2 * 128 + gi]) + B2[a2], 0.0);
    GroupMemoryBarrierWithGroupSync();
    MMA_LAYER(GX, GY, 5632, 32, 32)
    float o[32]; [unroll] for (int a3 = 0; a3 < 32; a3++) o[a3] = float(GY[a3 * 128 + gi]) + B3[a3];
    if (!ok) return;
    WriteOut(p, NNClamp(Blend(o, cand), cand));
}
#else
groupshared float16_t GX[48 * 128];
groupshared float16_t GY[32 * 128];
groupshared float16_t GW[3584];
typedef Matrix<ComponentType::F16, 8, 16, MatrixUse::A, MatrixScope::Wave> MatA;
typedef Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave> MatB;
typedef Matrix<ComponentType::F16, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave> MatC;
#define MMA_LAYER(SRC, DST, WOFF, NO, NI) { \
    uint lanes = WaveGetLaneCount(); uint wv = WaveReadLaneFirst(gi / lanes), nw = 128 / lanes; \
    for (uint t = wv; t < (NO / 8) * 8; t += nw) { uint ob = t / 8, pc = t % 8; MatC acc = MatC::Splat((float16_t)0); \
        [unroll] for (uint kc = 0; kc < NI / 16; kc++) { MatA a = MatA::Load(GW, WOFF + ob * 8 * NI + kc * 16, NI, MatrixLayout::RowMajor); \
            MatB b = MatB::Load(SRC, kc * 16 * 128 + pc * 16, 128, MatrixLayout::RowMajor); acc.MultiplyAccumulate(a, b); } \
        acc.Store(DST, ob * 8 * 128 + pc * 16, 128, MatrixLayout::RowMajor); } \
    GroupMemoryBarrierWithGroupSync(); }
[numthreads(128, 1, 1)]
void CSMain(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)
{
    int2 p = int2(gid.x * 16 + (gi & 15), gid.y * 8 + (gi >> 4)); bool ok = all(p < int2(gDim));
    for (uint i = gi; i < 1536; i += 128) GW[i] = (float16_t)W1[i];
    for (uint i2 = gi; i2 < 1024; i2 += 128) { GW[1536 + i2] = (float16_t)W2[i2]; GW[2560 + i2] = (float16_t)W3[i2]; }
    float f[48]; float3 cand[17];
    if (ok) Feats(p, int2(gDim) - 1, f, cand);
    else { [unroll] for (int k = 0; k < 48; k++) f[k] = 0; [unroll] for (int j = 0; j < 17; j++) cand[j] = 0; }
    [unroll] for (int k2 = 0; k2 < 48; k2++) GX[k2 * 128 + gi] = (float16_t)f[k2];
    GroupMemoryBarrierWithGroupSync();
    MMA_LAYER(GX, GY, 0, 32, 48)
    [unroll] for (int a1 = 0; a1 < 32; a1++) GY[a1 * 128 + gi] = (float16_t)max(float(GY[a1 * 128 + gi]) + B1[a1], 0.0);
    GroupMemoryBarrierWithGroupSync();
    MMA_LAYER(GY, GX, 1536, 32, 32)
    [unroll] for (int a2 = 0; a2 < 32; a2++) GX[a2 * 128 + gi] = (float16_t)max(float(GX[a2 * 128 + gi]) + B2[a2], 0.0);
    GroupMemoryBarrierWithGroupSync();
    MMA_LAYER(GX, GY, 2560, 32, 32)
    float o[32]; [unroll] for (int a3 = 0; a3 < 32; a3++) o[a3] = float(GY[a3 * 128 + gi]) + B3[a3];
    if (!ok) return;
    WriteOut(p, NNClamp(Blend(o, cand), cand));
}
#endif
#endif
