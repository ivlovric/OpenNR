// OpenNR Klein Diffuser: SM 6.10 LinAlg Matrix W8A8 GEMM - Variant 4
// Wide 128x256 TG tile (171 ops/byte AI, 2x A reuse) + Double-buffered SLM (BK=32) + 32x64 wave tile
// [numthreads(256,1,1)] = 16 Wave16 waves (4x4). Dispatch: ((N+255)/256, (M+127)/128, 1).
// Uses existing [N/128][K][128] weight layout (reads two adjacent 128-wide blocks). SLM = 32.0 KB.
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

uint4 LoadSrc4(uint o) { return srcBuf==0?B0.Load4(o):srcBuf==1?B1.Load4(o):srcBuf==2?B2.Load4(o):srcBuf==3?B3.Load4(o):B4.Load4(o); }
uint4 LoadDst4(uint o) { return dstBuf==0?B0.Load4(o):dstBuf==1?B1.Load4(o):dstBuf==2?B2.Load4(o):dstBuf==3?B3.Load4(o):B4.Load4(o); }
void StoreDst4(uint o, uint4 v) { if(dstBuf==0)B0.Store4(o,v); else if(dstBuf==1)B1.Store4(o,v); else if(dstBuf==2)B2.Store4(o,v); else if(dstBuf==3)B3.Store4(o,v); else B4.Store4(o,v); }
uint4 LoadW4(uint o) { return (wBuf == 0) ? W0.Load4(o) : W1.Load4(o); }

// SLM: gsA (8 KB) + gsB (16 KB) + gsC (8 KB) = 32.0 KB exact (scales read from L1 in epilogue)
groupshared uint gsA[2 * 128 * 8];
groupshared uint gsB[2 * 32 * 64];
groupshared int  gsC[8 * 256];

using MatA = Matrix<ComponentType::I8,  8, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8, 32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

void WriteBand8(uint tid, uint m0, uint n0, uint bandRowOff) {
    // 256 threads write 8 rows x 256 cols -> 32 threads/row, each writes 8 cols (1x uint4)
    uint colBlk = tid & 31u;      // 0..31 -> 8 cols each
    uint r = tid >> 5;            // 0..7
    uint row = m0 + bandRowOff + r;
    uint c0 = n0 + colBlk * 8u;
    if (row >= M || c0 >= N) return;

    float aSc = asfloat(B3.Load(aScaleOff + row * 4u));
    uint addr = dstOff + (row * dstStride + c0) * 2u;
    uint cBase = r * 256u + colBlk * 8u;
    uint4 out4;
    if (mode == 1u) {
        uint4 prev = LoadDst4(addr);
        [unroll] for (uint j = 0u; j < 4u; j++) {
            uint gn0 = c0 + j * 2u;
            uint gn1 = gn0 + 1u;
            float s0 = asfloat(WA.Load(sOff + gn0 * 4u));
            float s1 = asfloat(WA.Load(sOff + gn1 * 4u));
            float g0 = asfloat(WA.Load(gateOff + gn0 * 4u));
            float g1 = asfloat(WA.Load(gateOff + gn1 * 4u));
            float y0 = f16tof32(prev[j] & 0xFFFFu) + g0 * ((float)gsC[cBase + j * 2u]      * aSc * s0);
            float y1 = f16tof32(prev[j] >> 16u)    + g1 * ((float)gsC[cBase + j * 2u + 1u] * aSc * s1);
            out4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
        }
    } else {
        [unroll] for (uint j = 0u; j < 4u; j++) {
            uint gn0 = c0 + j * 2u;
            uint gn1 = gn0 + 1u;
            float s0 = asfloat(WA.Load(sOff + gn0 * 4u));
            float s1 = asfloat(WA.Load(sOff + gn1 * 4u));
            float y0 = (float)gsC[cBase + j * 2u]      * aSc * s0;
            float y1 = (float)gsC[cBase + j * 2u + 1u] * aSc * s1;
            out4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
        }
    }
    StoreDst4(addr, out4);
}

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;

    uint gridN = (N + 255u) >> 8;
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
    uint n0 = tileN * 256u;
    uint tileN128_0 = tileN * 2u;
    uint tileN128_1 = tileN128_0 + 1u;
    uint gridN128 = (N + 127u) >> 7;
    bool hasRight = (tileN128_1 < gridN128);

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint wm = wid >> 2;          // 0..3 (32 rows per wave)
    uint wnW = wid & 3u;         // 0..3 (64 cols per wave -> 256 cols total)
    uint nOff = wnW * 64u;

    // 256 threads load 128x32 A (1x uint4/thread) and 32x256 B (2x uint4/thread: left 128 + right 128)
    uint a_row = tid >> 1;
    uint a_col = (tid & 1u) * 16u;
    uint gm = m0 + a_row;
    uint aU = a_row * 8u + (a_col >> 2);

    uint wk = tid >> 3;           // 0..31
    uint wn = (tid & 7u) * 16u;   // 0..112
    uint wBaseL = wOff + (tileN128_0 * K) * 128u + wk * 128u + wn;
    uint wBaseR = wOff + (tileN128_1 * K) * 128u + wk * 128u + wn;
    uint bUL = wk * 64u + (wn >> 2);
    uint bUR = bUL + 32u;

    // Prefetch k0 = 0 into buffer 0
    {
        uint4 av  = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + a_col) : uint4(0,0,0,0);
        uint4 wLv = LoadW4(wBaseL);
        uint4 wRv = hasRight ? LoadW4(wBaseR) : uint4(0,0,0,0);
        gsA[aU+0]=av.x;   gsA[aU+1]=av.y;   gsA[aU+2]=av.z;   gsA[aU+3]=av.w;
        gsB[bUL+0]=wLv.x; gsB[bUL+1]=wLv.y; gsB[bUL+2]=wLv.z; gsB[bUL+3]=wLv.w;
        gsB[bUR+0]=wRv.x; gsB[bUR+1]=wRv.y; gsB[bUR+2]=wRv.z; gsB[bUR+3]=wRv.w;
    }
    GroupMemoryBarrierWithGroupSync();

    MatC c00 = MatC::Splat(0), c01 = MatC::Splat(0), c02 = MatC::Splat(0), c03 = MatC::Splat(0);
    MatC c10 = MatC::Splat(0), c11 = MatC::Splat(0), c12 = MatC::Splat(0), c13 = MatC::Splat(0);
    MatC c20 = MatC::Splat(0), c21 = MatC::Splat(0), c22 = MatC::Splat(0), c23 = MatC::Splat(0);
    MatC c30 = MatC::Splat(0), c31 = MatC::Splat(0), c32 = MatC::Splat(0), c33 = MatC::Splat(0);

    uint buf = 0u;
    uint aOff0 = (wm * 32u +  0u) * 32u;
    uint aOff1 = (wm * 32u +  8u) * 32u;
    uint aOff2 = (wm * 32u + 16u) * 32u;
    uint aOff3 = (wm * 32u + 24u) * 32u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        uint kNext = k0 + 32u;
        uint nxt = buf ^ 1u;

        uint4 an = uint4(0,0,0,0), wLn = uint4(0,0,0,0), wRn = uint4(0,0,0,0);
        if (kNext < K) {
            an  = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + kNext + a_col) : uint4(0,0,0,0);
            wLn = LoadW4(wBaseL + kNext * 128u);
            wRn = hasRight ? LoadW4(wBaseR + kNext * 128u) : uint4(0,0,0,0);
        }

        uint aBufOff = buf * 4096u;
        uint bBufOff = buf * 8192u;
        MatA a0 = MatA::Load(gsA, aBufOff + aOff0, 32u, MatrixLayout::RowMajor);
        MatA a1 = MatA::Load(gsA, aBufOff + aOff1, 32u, MatrixLayout::RowMajor);
        MatA a2 = MatA::Load(gsA, aBufOff + aOff2, 32u, MatrixLayout::RowMajor);
        MatA a3 = MatA::Load(gsA, aBufOff + aOff3, 32u, MatrixLayout::RowMajor);
        MatB b0 = MatB::Load(gsB, bBufOff + nOff +  0u, 256u, MatrixLayout::RowMajor);
        MatB b1 = MatB::Load(gsB, bBufOff + nOff + 16u, 256u, MatrixLayout::RowMajor);
        MatB b2 = MatB::Load(gsB, bBufOff + nOff + 32u, 256u, MatrixLayout::RowMajor);
        MatB b3 = MatB::Load(gsB, bBufOff + nOff + 48u, 256u, MatrixLayout::RowMajor);

        c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1);
        c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
        c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1);
        c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);
        c20.MultiplyAccumulate(a2, b0); c21.MultiplyAccumulate(a2, b1);
        c22.MultiplyAccumulate(a2, b2); c23.MultiplyAccumulate(a2, b3);
        c30.MultiplyAccumulate(a3, b0); c31.MultiplyAccumulate(a3, b1);
        c32.MultiplyAccumulate(a3, b2); c33.MultiplyAccumulate(a3, b3);

        if (kNext < K) {
            gsA[nxt * 1024u + aU+0]=an.x;   gsA[nxt * 1024u + aU+1]=an.y;   gsA[nxt * 1024u + aU+2]=an.z;   gsA[nxt * 1024u + aU+3]=an.w;
            gsB[nxt * 2048u + bUL+0]=wLn.x; gsB[nxt * 2048u + bUL+1]=wLn.y; gsB[nxt * 2048u + bUL+2]=wLn.z; gsB[nxt * 2048u + bUL+3]=wLn.w;
            gsB[nxt * 2048u + bUR+0]=wRn.x; gsB[nxt * 2048u + bUR+1]=wRn.y; gsB[nxt * 2048u + bUR+2]=wRn.z; gsB[nxt * 2048u + bUR+3]=wRn.w;
            GroupMemoryBarrierWithGroupSync();
        }
        buf = nxt;
    }

    // Epilogue: 16 passes of 8 rows (4 wm x 4 strips of 8 rows)
    [unroll] for (uint w = 0u; w < 4u; w++) {
        if (wm == w) {
            c00.Store(gsC, nOff +  0u, 256u, MatrixLayout::RowMajor);
            c01.Store(gsC, nOff + 16u, 256u, MatrixLayout::RowMajor);
            c02.Store(gsC, nOff + 32u, 256u, MatrixLayout::RowMajor);
            c03.Store(gsC, nOff + 48u, 256u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand8(tid, m0, n0, w * 32u + 0u);
        GroupMemoryBarrierWithGroupSync();

        if (wm == w) {
            c10.Store(gsC, nOff +  0u, 256u, MatrixLayout::RowMajor);
            c11.Store(gsC, nOff + 16u, 256u, MatrixLayout::RowMajor);
            c12.Store(gsC, nOff + 32u, 256u, MatrixLayout::RowMajor);
            c13.Store(gsC, nOff + 48u, 256u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand8(tid, m0, n0, w * 32u + 8u);
        GroupMemoryBarrierWithGroupSync();

        if (wm == w) {
            c20.Store(gsC, nOff +  0u, 256u, MatrixLayout::RowMajor);
            c21.Store(gsC, nOff + 16u, 256u, MatrixLayout::RowMajor);
            c22.Store(gsC, nOff + 32u, 256u, MatrixLayout::RowMajor);
            c23.Store(gsC, nOff + 48u, 256u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand8(tid, m0, n0, w * 32u + 16u);
        GroupMemoryBarrierWithGroupSync();

        if (wm == w) {
            c30.Store(gsC, nOff +  0u, 256u, MatrixLayout::RowMajor);
            c31.Store(gsC, nOff + 16u, 256u, MatrixLayout::RowMajor);
            c32.Store(gsC, nOff + 32u, 256u, MatrixLayout::RowMajor);
            c33.Store(gsC, nOff + 48u, 256u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand8(tid, m0, n0, w * 32u + 24u);
        GroupMemoryBarrierWithGroupSync();
    }
}
