// [hybrid 2026-12-13] NN final pass: features -> MLP 32-32-32-16 (ReLU) -> softmax over 9 fine taps + 3 guided pyramid levels, bounded gain, remod.
// default: HLSL compute fallback (FP32 ALU). -DSM610: SM 6.10 LinAlg Wave MMA (F16 8x16x16), 128 px per group.
// gMode: 0 normal | 1 dump (trunk demod rgb, hist len) | 2 dump (z, roughness, albedo luma) | 3 trunk only (remod)
#include "nn_common.hlsli"
bool Special(int2 p)
{
    if (gMode == 1) { uOut[p] = float4(tD[p].rgb, tHist[p].w); return true; }
    if (gMode == 2) { uOut[p] = float4(min(tZ[p], 60000.0), tNrm[p].w, Luma(tAlb[p].rgb), 0); return true; }
    if (gMode == 3) { WriteOut(p, tD[p].rgb); return true; }
    return false;
}
#ifndef SM610
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int2 p = int2(id.xy);
    if (Special(p)) return;
    float f[32]; float3 cand[12]; Feats(p, int2(gDim) - 1, f, cand);
    float h1[32], h2[32], o[16];
    [unroll] for (int i = 0; i < 32; i++) { float s = B1[i]; [unroll] for (int k = 0; k < 32; k++) s += W1[i * 32 + k] * f[k]; h1[i] = max(s, 0.0); }
    [unroll] for (int i2 = 0; i2 < 32; i2++) { float s = B2[i2]; [unroll] for (int k = 0; k < 32; k++) s += W2[i2 * 32 + k] * h1[k]; h2[i2] = max(s, 0.0); }
    [unroll] for (int i3 = 0; i3 < 16; i3++) { float s = B3[i3]; [unroll] for (int k = 0; k < 32; k++) s += W3[i3 * 32 + k] * h2[k]; o[i3] = s; }
    WriteOut(p, Blend(o, cand));
}
#else
#include <dx/linalg.h>
using namespace dx::linalg;
groupshared float16_t GX[32 * 128];
groupshared float16_t GY[32 * 128];
groupshared float16_t GW[2560];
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
    for (uint i = gi; i < 1024; i += 128) { GW[i] = (float16_t)W1[i]; GW[1024 + i] = (float16_t)W2[i]; }
    for (uint i2 = gi; i2 < 512; i2 += 128) GW[2048 + i2] = (float16_t)W3[i2];
    float f[32]; float3 cand[12];
    if (ok) Feats(p, int2(gDim) - 1, f, cand);
    else { [unroll] for (int k = 0; k < 32; k++) f[k] = 0; [unroll] for (int j = 0; j < 12; j++) cand[j] = 0; }
    [unroll] for (int k2 = 0; k2 < 32; k2++) GX[k2 * 128 + gi] = (float16_t)f[k2];
    GroupMemoryBarrierWithGroupSync();
    MMA_LAYER(GX, GY, 0, 32, 32)
    [unroll] for (int a1 = 0; a1 < 32; a1++) GY[a1 * 128 + gi] = (float16_t)max(float(GY[a1 * 128 + gi]) + B1[a1], 0.0);
    GroupMemoryBarrierWithGroupSync();
    MMA_LAYER(GY, GX, 1024, 32, 32)
    [unroll] for (int a2 = 0; a2 < 32; a2++) GX[a2 * 128 + gi] = (float16_t)max(float(GX[a2 * 128 + gi]) + B2[a2], 0.0);
    GroupMemoryBarrierWithGroupSync();
    MMA_LAYER(GX, GY, 2048, 16, 32)
    float o[16]; [unroll] for (int a3 = 0; a3 < 16; a3++) o[a3] = float(GY[a3 * 128 + gi]) + B3[a3];
    if (!ok) return;
    WriteOut(p, Blend(o, cand));
}
#endif
