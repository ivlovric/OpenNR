// OpenNR Klein Diffuser: SM 6.10 LinAlg Matrix W8A8 GEMM - Variant 2
// Double-buffered SLM (BK=32, ping-pong) + 32x64 per-wave register blocking (4x4 = 16 MatC)
// [numthreads(128,1,1)] = 8 Wave16 waves (4x2) per 128x128 TG tile. SLM = 25.5 KB (<= 32 KB).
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

// SLM: gsA (8 KB) + gsB (8 KB) + gsC (8 KB) + scales (1.5 KB) = 25.5 KB
groupshared uint  gsA[2 * 128 * 8];
groupshared uint  gsB[2 * 32 * 32];
groupshared int   gsC[16 * 128];
groupshared float gsS[128];
groupshared float gsG[128];
groupshared float gsAS[128];

using MatA = Matrix<ComponentType::I8,  8, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8, 32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

void WriteBand16(uint tid, uint m0, uint n0, uint bandRowOff) {
    // 128 threads write 16 rows x 128 cols -> 8 threads/row, each writes 16 cols (2x uint4)
    uint colBlk = tid & 7u;       // 0..7 -> 16 cols each
    uint r = tid >> 3;            // 0..15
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

    {
        uint gn0 = n0 + tid;
        uint gm0 = m0 + tid;
        gsS[tid]  = (gn0 < N) ? asfloat(WA.Load(sOff + gn0 * 4u)) : 0.0f;
        gsG[tid]  = (mode == 1u && gn0 < N) ? asfloat(WA.Load(gateOff + gn0 * 4u)) : 1.0f;
        gsAS[tid] = (gm0 < M) ? asfloat(B3.Load(aScaleOff + gm0 * 4u)) : 0.0f;
    }

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint wm = wid >> 1;          // 0..3 (32 rows per wave)
    uint wnW = wid & 1u;         // 0..1 (64 cols per wave)
    uint nOff = wnW * 64u;

    // 128 threads load 128x32 A (2 rows x 16B = 2x uint4 per thread) and 32x128 B (2x uint4 per thread)
    uint a_row0 = tid >> 1;             // 0..63
    uint a_row1 = a_row0 + 64u;         // 64..127
    uint a_col  = (tid & 1u) * 16u;     // 0 or 16
    uint gm0_a  = m0 + a_row0;
    uint gm1_a  = m0 + a_row1;
    uint aU0    = a_row0 * 8u + (a_col >> 2);
    uint aU1    = a_row1 * 8u + (a_col >> 2);

    uint wk0    = tid >> 3;             // 0..15
    uint wk1    = wk0 + 16u;            // 16..31
    uint wn     = (tid & 7u) * 16u;     // 0..112 (coalesced 128B per 8 threads)
    uint wBase0 = wOff + (tileN * K) * 128u + wk0 * 128u + wn;
    uint wBase1 = wBase0 + 16u * 128u;
    uint bU0    = wk0 * 32u + (wn >> 2);
    uint bU1    = wk1 * 32u + (wn >> 2);

    // Prefetch k0 = 0 into buffer 0
    {
        uint4 a0v = (gm0_a < M) ? LoadSrc4(srcOff + gm0_a * srcStride + a_col) : uint4(0,0,0,0);
        uint4 a1v = (gm1_a < M) ? LoadSrc4(srcOff + gm1_a * srcStride + a_col) : uint4(0,0,0,0);
        uint4 w0v = LoadW4(wBase0);
        uint4 w1v = LoadW4(wBase1);
        gsA[aU0+0]=a0v.x; gsA[aU0+1]=a0v.y; gsA[aU0+2]=a0v.z; gsA[aU0+3]=a0v.w;
        gsA[aU1+0]=a1v.x; gsA[aU1+1]=a1v.y; gsA[aU1+2]=a1v.z; gsA[aU1+3]=a1v.w;
        gsB[bU0+0]=w0v.x; gsB[bU0+1]=w0v.y; gsB[bU0+2]=w0v.z; gsB[bU0+3]=w0v.w;
        gsB[bU1+0]=w1v.x; gsB[bU1+1]=w1v.y; gsB[bU1+2]=w1v.z; gsB[bU1+3]=w1v.w;
    }
    GroupMemoryBarrierWithGroupSync();

    // 4x4 = 16 MatC accumulators (32x64 per wave)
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

        // Issue global loads for kNext into registers while XMX computes current buf
        uint4 a0n = uint4(0,0,0,0), a1n = uint4(0,0,0,0), w0n = uint4(0,0,0,0), w1n = uint4(0,0,0,0);
        if (kNext < K) {
            a0n = (gm0_a < M) ? LoadSrc4(srcOff + gm0_a * srcStride + kNext + a_col) : uint4(0,0,0,0);
            a1n = (gm1_a < M) ? LoadSrc4(srcOff + gm1_a * srcStride + kNext + a_col) : uint4(0,0,0,0);
            w0n = LoadW4(wBase0 + kNext * 128u);
            w1n = LoadW4(wBase1 + kNext * 128u);
        }

        // Compute 4x4 = 16 DPAS from gsA[buf] / gsB[buf]
        uint aBufOff = buf * 4096u;
        uint bBufOff = buf * 4096u;
        MatA a0 = MatA::Load(gsA, aBufOff + aOff0, 32u, MatrixLayout::RowMajor);
        MatA a1 = MatA::Load(gsA, aBufOff + aOff1, 32u, MatrixLayout::RowMajor);
        MatA a2 = MatA::Load(gsA, aBufOff + aOff2, 32u, MatrixLayout::RowMajor);
        MatA a3 = MatA::Load(gsA, aBufOff + aOff3, 32u, MatrixLayout::RowMajor);
        MatB b0 = MatB::Load(gsB, bBufOff + nOff +  0u, 128u, MatrixLayout::RowMajor);
        MatB b1 = MatB::Load(gsB, bBufOff + nOff + 16u, 128u, MatrixLayout::RowMajor);
        MatB b2 = MatB::Load(gsB, bBufOff + nOff + 32u, 128u, MatrixLayout::RowMajor);
        MatB b3 = MatB::Load(gsB, bBufOff + nOff + 48u, 128u, MatrixLayout::RowMajor);

        c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1);
        c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
        c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1);
        c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);
        c20.MultiplyAccumulate(a2, b0); c21.MultiplyAccumulate(a2, b1);
        c22.MultiplyAccumulate(a2, b2); c23.MultiplyAccumulate(a2, b3);
        c30.MultiplyAccumulate(a3, b0); c31.MultiplyAccumulate(a3, b1);
        c32.MultiplyAccumulate(a3, b2); c33.MultiplyAccumulate(a3, b3);

        if (kNext < K) {
            gsA[nxt * 1024u + aU0+0]=a0n.x; gsA[nxt * 1024u + aU0+1]=a0n.y; gsA[nxt * 1024u + aU0+2]=a0n.z; gsA[nxt * 1024u + aU0+3]=a0n.w;
            gsA[nxt * 1024u + aU1+0]=a1n.x; gsA[nxt * 1024u + aU1+1]=a1n.y; gsA[nxt * 1024u + aU1+2]=a1n.z; gsA[nxt * 1024u + aU1+3]=a1n.w;
            gsB[nxt * 1024u + bU0+0]=w0n.x; gsB[nxt * 1024u + bU0+1]=w0n.y; gsB[nxt * 1024u + bU0+2]=w0n.z; gsB[nxt * 1024u + bU0+3]=w0n.w;
            gsB[nxt * 1024u + bU1+0]=w1n.x; gsB[nxt * 1024u + bU1+1]=w1n.y; gsB[nxt * 1024u + bU1+2]=w1n.z; gsB[nxt * 1024u + bU1+3]=w1n.w;
            GroupMemoryBarrierWithGroupSync();
        }
        buf = nxt;
    }

    // Epilogue: 8 passes of 16 rows (4 wm x 2 halves)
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
