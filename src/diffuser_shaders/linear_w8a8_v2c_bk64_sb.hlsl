// Variant v2c_bk64_sb: 16 Wave16 waves (8x2), 16x64 wave tile (8 MatC), BK=64 single-buffered (25.5 KB), coalesced 64B A-loads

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

using MatA = Matrix<ComponentType::I8,  8, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8, 32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

groupshared uint  gsA[128 * 16]; // 8 KB (128 rows x 64 B)
groupshared uint  gsB[64 * 32];  // 8 KB (64 rows x 128 B)
groupshared int   gsC[16 * 128]; // 8 KB
groupshared float gsS[128];
groupshared float gsG[128];
groupshared float gsAS[128];

void WriteBand16(uint tid, uint m0, uint n0, uint bandRowOff) {
    uint colBlk = tid & 15u;
    uint r = tid >> 4;
    uint row = m0 + bandRowOff + r;
    uint c0 = n0 + colBlk * 8u;
    if (row >= M || c0 >= N) return;

    float aSc = gsAS[bandRowOff + r];
    uint addr = dstOff + (row * dstStride + c0) * 2u;
    uint cBase = r * 128u + colBlk * 8u;
    uint4 out4;
    if (mode == 1u) {
        uint4 prev = LoadDst4(addr);
        [unroll] for (uint j = 0; j < 4u; j++) {
            float y0 = f16tof32(prev[j] & 0xFFFFu) + gsG[colBlk * 8u + j * 2u]      * ((float)gsC[cBase + j * 2u]      * aSc * gsS[colBlk * 8u + j * 2u]);
            float y1 = f16tof32(prev[j] >> 16u)    + gsG[colBlk * 8u + j * 2u + 1u] * ((float)gsC[cBase + j * 2u + 1u] * aSc * gsS[colBlk * 8u + j * 2u + 1u]);
            out4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
        }
    } else {
        [unroll] for (uint j = 0; j < 4u; j++) {
            float y0 = (float)gsC[cBase + j * 2u]      * aSc * gsS[colBlk * 8u + j * 2u];
            float y1 = (float)gsC[cBase + j * 2u + 1u] * aSc * gsS[colBlk * 8u + j * 2u + 1u];
            out4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
        }
    }
    StoreDst4(addr, out4);
}

[numthreads(256, 1, 1)]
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

    if (tid < 128u) {
        uint gn0 = n0 + tid;
        uint gm0 = m0 + tid;
        gsS[tid]  = (gn0 < N) ? asfloat(WA.Load(sOff + gn0 * 4u)) : 0.0f;
        gsG[tid]  = (mode == 1u && gn0 < N) ? asfloat(WA.Load(gateOff + gn0 * 4u)) : 1.0f;
        gsAS[tid] = (gm0 < M) ? asfloat(B3.Load(aScaleOff + gm0 * 4u)) : 0.0f;
    }

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint wm = wid >> 1;
    uint wnW = wid & 1u;
    uint nOff = wnW * 64u;

    // 256 threads load 128x64 A: 4 threads/row x 16B = FULL 64B cache line per 4 threads! (2 rows/thread)
    uint a_row0 = tid >> 2;             // 0..63
    uint a_row1 = a_row0 + 64u;         // 64..127
    uint a_col  = (tid & 3u) * 16u;     // 0, 16, 32, 48
    uint gm0_a  = m0 + a_row0;
    uint gm1_a  = m0 + a_row1;
    uint aU0    = a_row0 * 16u + (a_col >> 2);
    uint aU1    = a_row1 * 16u + (a_col >> 2);

    // 256 threads load 64x128 B: 8 threads/row x 16B = 128B (2 k-rows/thread)
    uint wk0    = tid >> 3;             // 0..31
    uint wk1    = wk0 + 32u;            // 32..63
    uint wn     = (tid & 7u) * 16u;
    uint wBase0 = wOff + (tileN * K) * 128u + wk0 * 128u + wn;
    uint wBase1 = wBase0 + 32u * 128u;
    uint bU0    = wk0 * 32u + (wn >> 2);
    uint bU1    = wk1 * 32u + (wn >> 2);

    MatC c00 = MatC::Splat(0), c01 = MatC::Splat(0), c02 = MatC::Splat(0), c03 = MatC::Splat(0);
    MatC c10 = MatC::Splat(0), c11 = MatC::Splat(0), c12 = MatC::Splat(0), c13 = MatC::Splat(0);

    uint aOff0 = (wm * 16u + 0u) * 64u;
    uint aOff1 = (wm * 16u + 8u) * 64u;

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        uint4 a0v = (gm0_a < M) ? LoadSrc4(srcOff + gm0_a * srcStride + k0 + a_col) : uint4(0,0,0,0);
        uint4 a1v = (gm1_a < M) ? LoadSrc4(srcOff + gm1_a * srcStride + k0 + a_col) : uint4(0,0,0,0);
        uint4 w0v = LoadW4(wBase0 + k0 * 128u);
        uint4 w1v = LoadW4(wBase1 + k0 * 128u);
        gsA[aU0+0]=a0v.x; gsA[aU0+1]=a0v.y; gsA[aU0+2]=a0v.z; gsA[aU0+3]=a0v.w;
        gsA[aU1+0]=a1v.x; gsA[aU1+1]=a1v.y; gsA[aU1+2]=a1v.z; gsA[aU1+3]=a1v.w;
        gsB[bU0+0]=w0v.x; gsB[bU0+1]=w0v.y; gsB[bU0+2]=w0v.z; gsB[bU0+3]=w0v.w;
        gsB[bU1+0]=w1v.x; gsB[bU1+1]=w1v.y; gsB[bU1+2]=w1v.z; gsB[bU1+3]=w1v.w;
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint sub = 0u; sub < 64u; sub += 32u) {
            MatA a0 = MatA::Load(gsA, aOff0 + sub, 64u, MatrixLayout::RowMajor);
            MatA a1 = MatA::Load(gsA, aOff1 + sub, 64u, MatrixLayout::RowMajor);
            MatB b0 = MatB::Load(gsB, sub * 128u + nOff +  0u, 128u, MatrixLayout::RowMajor);
            MatB b1 = MatB::Load(gsB, sub * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
            MatB b2 = MatB::Load(gsB, sub * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
            MatB b3 = MatB::Load(gsB, sub * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
            c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1);
            c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
            c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1);
            c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint pass = 0u; pass < 8u; pass++) {
        if (wm == pass) {
            c00.Store(gsC, 0u * 128u + nOff + 0u,  128u, MatrixLayout::RowMajor);
            c01.Store(gsC, 0u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
            c02.Store(gsC, 0u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
            c03.Store(gsC, 0u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
            c10.Store(gsC, 8u * 128u + nOff + 0u,  128u, MatrixLayout::RowMajor);
            c11.Store(gsC, 8u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
            c12.Store(gsC, 8u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
            c13.Store(gsC, 8u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand16(tid, m0, n0, pass * 16u);
        GroupMemoryBarrierWithGroupSync();
    }
}
