// OpenNR Klein Diffuser: SM 6.10 LinAlg Matrix W8A8 GEMM - Variant 3
// Direct Global/L1 Matrix::Load (ZERO SLM & ZERO barriers in K-loop!) + 32x64 wave tile + 2x K-unroll (BK=64)
// [numthreads(128,1,1)] = 8 Wave16 waves (4x2) per 128x128 TG tile. SLM = 9.5 KB (epilogue only).
#include <dx/linalg.h>
#include "gpu_presets.hlsli"
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint M, N, K;
    uint srcBuf, dstBuf, wBuf;
    uint srcOff, dstOff, wOff, sOff;
    uint mode, gateOff;
    uint srcStride, dstStride;
    uint aScaleOff, pad1;
};

ByteAddressBuffer W0 : register(t0);
ByteAddressBuffer W1 : register(t1);
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint4 LoadDst4(uint o) { return dstBuf==0?B0.Load4(o):dstBuf==1?B1.Load4(o):dstBuf==2?B2.Load4(o):dstBuf==3?B3.Load4(o):B4.Load4(o); }
void StoreDst4(uint o, uint4 v) { if(dstBuf==0)B0.Store4(o,v); else if(dstBuf==1)B1.Store4(o,v); else if(dstBuf==2)B2.Store4(o,v); else if(dstBuf==3)B3.Store4(o,v); else B4.Store4(o,v); }

groupshared int   gsC[16 * 128];
groupshared float gsS[128];
groupshared float gsG[128];
groupshared float gsAS[128];

using MatA = Matrix<ComponentType::I8,  8, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8, 32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

MatA LoadMatA(uint byteOff, uint stride) {
    if (srcBuf == 0u) return MatA::Load(B0, byteOff, stride, MatrixLayout::RowMajor);
    if (srcBuf == 1u) return MatA::Load(B1, byteOff, stride, MatrixLayout::RowMajor);
    if (srcBuf == 2u) return MatA::Load(B2, byteOff, stride, MatrixLayout::RowMajor);
    if (srcBuf == 3u) return MatA::Load(B3, byteOff, stride, MatrixLayout::RowMajor);
    return MatA::Load(B4, byteOff, stride, MatrixLayout::RowMajor);
}

MatB LoadMatB(uint byteOff) {
    if (wBuf == 0u) return MatB::Load(W0, byteOff, 128u, MatrixLayout::RowMajor);
    return MatB::Load(W1, byteOff, 128u, MatrixLayout::RowMajor);
}

void WriteBand16(uint tid, uint m0, uint n0, uint bandRowOff) {
    uint colBlk = tid & 7u;
    uint r = tid >> 3;
    uint row = m0 + bandRowOff + r;
    if (row >= M) return;
    float aSc = gsAS[bandRowOff + r];
    [unroll] for (uint half = 0u; half < 2u; half++) {
        uint c0 = n0 + colBlk * 16u + half * 8u;
        if (c0 >= N) continue;
        uint addr = dstOff + (row * dstStride + c0) * 2u;
        uint cBase = r * 128u + colBlk * 16u + half * 8u;
        uint colOff = colBlk * 16u + half * 8u;
        uint4 out4;
        if (mode == 1u) {
            uint4 prev = LoadDst4(addr);
            [unroll] for (uint j = 0u; j < 4u; j++) {
                float y0 = f16tof32(prev[j] & 0xFFFFu) + gsG[colOff + j * 2u]      * ((float)gsC[cBase + j * 2u]      * aSc * gsS[colOff + j * 2u]);
                float y1 = f16tof32(prev[j] >> 16u)    + gsG[colOff + j * 2u + 1u] * ((float)gsC[cBase + j * 2u + 1u] * aSc * gsS[colOff + j * 2u + 1u]);
                out4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
            }
        } else {
            [unroll] for (uint j = 0u; j < 4u; j++) {
                float y0 = (float)gsC[cBase + j * 2u]      * aSc * gsS[colOff + j * 2u];
                float y1 = (float)gsC[cBase + j * 2u + 1u] * aSc * gsS[colOff + j * 2u + 1u];
                out4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
            }
        }
        StoreDst4(addr, out4);
    }
}

[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;

    uint gridN = (N + 127u) >> 7;
    uint gridM = (M + 127u) >> 7;
    uint linearId = gid.y * gridN + gid.x;
    uint groupW = LIN_L2_SWIZZLE;
    uint tilesPerSuper = groupW * gridM;
    uint superIdx = linearId / tilesPerSuper;
    uint inSuper = linearId - superIdx * tilesPerSuper;
    uint firstN = superIdx * groupW;
    uint curGroupW = min(groupW, gridN - firstN);
    uint tileM = inSuper / curGroupW;
    uint tileN = firstN + (inSuper - tileM * curGroupW);

    uint m0 = tileM * 128u;
    uint n0 = tileN * 128u;

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint wm = wid >> 1;          // 0..3 (32 rows per wave)
    uint wnW = wid & 1u;         // 0..1 (64 cols per wave)
    uint nOff = wnW * 64u;

    uint row0 = m0 + wm * 32u;
    uint row1 = row0 + 8u;
    uint row2 = row0 + 16u;
    uint row3 = row0 + 24u;
    bool v0 = (row0 < M);
    bool v1 = (row1 < M);
    bool v2 = (row2 < M);
    bool v3 = (row3 < M);

    uint aBase0 = srcOff + min(row0, M - 8u) * srcStride;
    uint aBase1 = srcOff + min(row1, M - 8u) * srcStride;
    uint aBase2 = srcOff + min(row2, M - 8u) * srcStride;
    uint aBase3 = srcOff + min(row3, M - 8u) * srcStride;
    uint wTileBase = wOff + (tileN * K) * 128u + nOff;

    MatC c00 = MatC::Splat(0), c01 = MatC::Splat(0), c02 = MatC::Splat(0), c03 = MatC::Splat(0);
    MatC c10 = MatC::Splat(0), c11 = MatC::Splat(0), c12 = MatC::Splat(0), c13 = MatC::Splat(0);
    MatC c20 = MatC::Splat(0), c21 = MatC::Splat(0), c22 = MatC::Splat(0), c23 = MatC::Splat(0);
    MatC c30 = MatC::Splat(0), c31 = MatC::Splat(0), c32 = MatC::Splat(0), c33 = MatC::Splat(0);

    // Zero barriers in K-loop; 2x unrolled (BK=64)
    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        [unroll] for (uint sub = 0u; sub < 64u; sub += 32u) {
            uint k = k0 + sub;
            if (k < K) {
                uint wb = wTileBase + k * 128u;
                MatB b0 = LoadMatB(wb +  0u);
                MatB b1 = LoadMatB(wb + 16u);
                MatB b2 = LoadMatB(wb + 32u);
                MatB b3 = LoadMatB(wb + 48u);

                if (v0) {
                    MatA a0 = LoadMatA(aBase0 + k, srcStride);
                    c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1);
                    c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
                }
                if (v1) {
                    MatA a1 = LoadMatA(aBase1 + k, srcStride);
                    c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1);
                    c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);
                }
                if (v2) {
                    MatA a2 = LoadMatA(aBase2 + k, srcStride);
                    c20.MultiplyAccumulate(a2, b0); c21.MultiplyAccumulate(a2, b1);
                    c22.MultiplyAccumulate(a2, b2); c23.MultiplyAccumulate(a2, b3);
                }
                if (v3) {
                    MatA a3 = LoadMatA(aBase3 + k, srcStride);
                    c30.MultiplyAccumulate(a3, b0); c31.MultiplyAccumulate(a3, b1);
                    c32.MultiplyAccumulate(a3, b2); c33.MultiplyAccumulate(a3, b3);
                }
            }
        }
    }

    // Load scales for epilogue
    {
        uint gn0 = n0 + tid;
        uint gm0 = m0 + tid;
        gsS[tid]  = (gn0 < N) ? asfloat(WA.Load(sOff + gn0 * 4u)) : 0.0f;
        gsG[tid]  = (mode == 1u && gn0 < N) ? asfloat(WA.Load(gateOff + gn0 * 4u)) : 1.0f;
        gsAS[tid] = (gm0 < M) ? asfloat(B3.Load(aScaleOff + gm0 * 4u)) : 0.0f;
    }

    [unroll] for (uint w = 0u; w < 4u; w++) {
        if (wm == w) {
            c00.Store(gsC, 0u * 128u + nOff +  0u, 128u, MatrixLayout::RowMajor);
            c01.Store(gsC, 0u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
            c02.Store(gsC, 0u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
            c03.Store(gsC, 0u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
            c10.Store(gsC, 8u * 128u + nOff +  0u, 128u, MatrixLayout::RowMajor);
            c11.Store(gsC, 8u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
            c12.Store(gsC, 8u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
            c13.Store(gsC, 8u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand16(tid, m0, n0, w * 32u);
        GroupMemoryBarrierWithGroupSync();

        if (wm == w) {
            c20.Store(gsC, 0u * 128u + nOff +  0u, 128u, MatrixLayout::RowMajor);
            c21.Store(gsC, 0u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
            c22.Store(gsC, 0u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
            c23.Store(gsC, 0u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
            c30.Store(gsC, 8u * 128u + nOff +  0u, 128u, MatrixLayout::RowMajor);
            c31.Store(gsC, 8u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
            c32.Store(gsC, 8u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
            c33.Store(gsC, 8u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand16(tid, m0, n0, w * 32u + 16u);
        GroupMemoryBarrierWithGroupSync();
    }
}
