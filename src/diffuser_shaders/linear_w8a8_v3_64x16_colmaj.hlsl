// Variant v3_64x16_colmaj: 64x16 wave tile (8x1), 16 waves, 17.5 KB SLM, ColMajor B ([N/128][K/32][128][32])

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

groupshared uint  gsA[128 * 8];
groupshared uint  gsB[128 * 8]; // 128 N-cols x 32 K-bytes (ColMajor for MatB<32,16>)
groupshared int   gsC[16 * 128];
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
    GroupMemoryBarrierWithGroupSync();

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint wm = wid >> 3;
    uint wnW = wid & 7u;
    uint nOff = wnW * 16u;

    uint a_row = tid >> 1;
    uint a_col = (tid & 1u) * 16u;
    uint gm = m0 + a_row;
    uint aU = a_row * 8u + (a_col >> 2);

    // 256 threads load 128x32 B tile contiguously (4096 B = 16 B/thread, 100% coalesced!)
    uint wTileBase = wOff + (tileN * (K >> 5)) * 4096u + tid * 16u;
    uint bU = tid * 4u;

    MatC c0 = MatC::Splat(0), c1 = MatC::Splat(0), c2 = MatC::Splat(0), c3 = MatC::Splat(0);
    MatC c4 = MatC::Splat(0), c5 = MatC::Splat(0), c6 = MatC::Splat(0), c7 = MatC::Splat(0);

    uint aBase = wm * 64u * 32u;
    uint bColOff = nOff * 32u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        uint4 a0v = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + k0 + a_col) : uint4(0,0,0,0);
        uint4 w0v = LoadW4(wTileBase + (k0 >> 5) * 4096u);
        gsA[aU+0]=a0v.x; gsA[aU+1]=a0v.y; gsA[aU+2]=a0v.z; gsA[aU+3]=a0v.w;
        gsB[bU+0]=w0v.x; gsB[bU+1]=w0v.y; gsB[bU+2]=w0v.z; gsB[bU+3]=w0v.w;
        GroupMemoryBarrierWithGroupSync();

        MatB b0 = MatB::Load(gsB, bColOff, 32u, MatrixLayout::ColMajor);
        c0.MultiplyAccumulate(MatA::Load(gsA, aBase +  0u * 32u, 32u, MatrixLayout::RowMajor), b0);
        c1.MultiplyAccumulate(MatA::Load(gsA, aBase +  8u * 32u, 32u, MatrixLayout::RowMajor), b0);
        c2.MultiplyAccumulate(MatA::Load(gsA, aBase + 16u * 32u, 32u, MatrixLayout::RowMajor), b0);
        c3.MultiplyAccumulate(MatA::Load(gsA, aBase + 24u * 32u, 32u, MatrixLayout::RowMajor), b0);
        c4.MultiplyAccumulate(MatA::Load(gsA, aBase + 32u * 32u, 32u, MatrixLayout::RowMajor), b0);
        c5.MultiplyAccumulate(MatA::Load(gsA, aBase + 40u * 32u, 32u, MatrixLayout::RowMajor), b0);
        c6.MultiplyAccumulate(MatA::Load(gsA, aBase + 48u * 32u, 32u, MatrixLayout::RowMajor), b0);
        c7.MultiplyAccumulate(MatA::Load(gsA, aBase + 56u * 32u, 32u, MatrixLayout::RowMajor), b0);
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint w = 0u; w < 2u; w++) {
        if (wm == w) { c0.Store(gsC, nOff, 128u, MatrixLayout::RowMajor); c1.Store(gsC, 8u*128u+nOff, 128u, MatrixLayout::RowMajor); }
        GroupMemoryBarrierWithGroupSync(); WriteBand16(tid, m0, n0, w * 64u + 0u);  GroupMemoryBarrierWithGroupSync();
        if (wm == w) { c2.Store(gsC, nOff, 128u, MatrixLayout::RowMajor); c3.Store(gsC, 8u*128u+nOff, 128u, MatrixLayout::RowMajor); }
        GroupMemoryBarrierWithGroupSync(); WriteBand16(tid, m0, n0, w * 64u + 16u); GroupMemoryBarrierWithGroupSync();
        if (wm == w) { c4.Store(gsC, nOff, 128u, MatrixLayout::RowMajor); c5.Store(gsC, 8u*128u+nOff, 128u, MatrixLayout::RowMajor); }
        GroupMemoryBarrierWithGroupSync(); WriteBand16(tid, m0, n0, w * 64u + 32u); GroupMemoryBarrierWithGroupSync();
        if (wm == w) { c6.Store(gsC, nOff, 128u, MatrixLayout::RowMajor); c7.Store(gsC, 8u*128u+nOff, 128u, MatrixLayout::RowMajor); }
        GroupMemoryBarrierWithGroupSync(); WriteBand16(tid, m0, n0, w * 64u + 48u); GroupMemoryBarrierWithGroupSync();
    }
}
