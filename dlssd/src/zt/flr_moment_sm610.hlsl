// FLR moment pass, SM 6.10 LinAlg Wave MMA (F16 x F16 -> F16, 8x16x16), chunk-16: per 16-px chunk C = G^T[G|Y] (8 feature rows x 16 cols) with a fresh
// FP16 accumulator, chunks of one cell summed in FP32 on ALU. Explicit TGSM transpose (GT) because Xe2 driver exposes no TRANSPOSE flag. -DFUSED: + solve.
#include <dx/linalg.h>
#include "flr_common.hlsli"
#include "flr_moment_io.hlsli"
using namespace dx::linalg;
// B pre-scale 1/16: each 16-px F16 chunk result becomes a chunk MEAN instead of a SUM -> no F16 overflow on bright HDR (runB), same relative precision. -DMMA_BSCALE=1.0 = raw sums.
#ifndef MMA_BSCALE
#define MMA_BSCALE 0.0625
#endif
groupshared float16_t GT[16 * 8 * 16];    // per chunk: 8 features x 16 px (A, row-major)
groupshared float16_t Xs[16 * 16 * 16];   // per chunk: 16 px x 16 cols [G | Y | 0] (B, row-major)
groupshared float16_t P[16 * 8 * 16];     // per chunk: 8 x 16 result
typedef Matrix<ComponentType::F16, 8, 16, MatrixUse::A, MatrixScope::Wave> MatA;
typedef Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave> MatB;
typedef Matrix<ComponentType::F16, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave> MatC;
#ifdef WAVESIZE
[WaveSize(WAVESIZE)]
#endif
[numthreads(256, 1, 1)]
void CSMain(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)
{
    uint2 pix; bool valid; PixelOf(gi, gid.xy, pix, valid);
    float x[NCOL]; LoadPix(pix, valid, x);
    uint ch = gi >> 4, pl = gi & 15;
    [unroll] for (uint f = 0; f < 8; ++f) GT[ch * 128 + f * 16 + pl] = (float16_t)(f < NK ? x[min(f, NK - 1)] : 0.0);
    [unroll] for (uint c = 0; c < 16; ++c) Xs[ch * 256 + pl * 16 + c] = (float16_t)(c < NCOL ? x[min(c, NCOL - 1)] * MMA_BSCALE : 0.0);
    GroupMemoryBarrierWithGroupSync();
    uint lanes = WaveGetLaneCount();
    uint w = WaveReadLaneFirst(gi / lanes), nw = 256 / lanes;
    [loop] for (uint k = w; k < 16; k += nw)
    {
        MatA a = MatA::Load(GT, k * 128, 16, MatrixLayout::RowMajor);
        MatB b = MatB::Load(Xs, k * 256, 16, MatrixLayout::RowMajor);
        MatC acc = MatC::Splat((float16_t)0);
        acc.MultiplyAccumulate(a, b);
        acc.Store(P, k * 128, 16, MatrixLayout::RowMajor);
    }
    for (uint z = gi; z < NC * NMS * 4; z += 256) Msum[z] = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint t = gi; t < NC * NMOM; t += 256)
    {
        uint cc = t / NMOM, m = t % NMOM, ra, cb; Decode(m, ra, cb);
        float s = 0;
        [unroll] for (uint q = 0; q < CPC; ++q) s += float(P[(cc * CPC + q) * 128 + ra * 16 + cb]);
        Msum[cc * NMS * 4 + m] = s * (1.0 / (MMA_BSCALE * SS * SS));
    }
    WriteCells(gi, gid.xy);
}

