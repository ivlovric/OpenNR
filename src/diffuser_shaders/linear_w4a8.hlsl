// OpenNR Klein Diffuser: SM 6.10 LinAlg Matrix (dx::linalg) W4A8 GEMM
// Symmetric INT4 weights (2 weights/byte) + per-group UINT8 integer scale (G=64, s_int in [0,18] -> int8 in [-126,126])
// Single-buffered 17.5 KB SLM (4 TGs/Xe2-core) + pure INT32 MatC K-accumulation + L2 swizzle
// Per-GPU #ifdef presets via gpu_presets.hlsli: Intel (Wave16), NVIDIA (Wave32), AMD (Wave32)
#include <dx/linalg.h>
#include "gpu_presets.hlsli"
using namespace dx::linalg;

#ifndef W4_GROUP_SIZE
#define W4_GROUP_SIZE 64u
#endif

cbuffer CB : register(b0) {
    uint M, N, K;
    uint srcBuf, dstBuf, wBuf;
    uint srcOff, dstOff, wOff, sOff;
    uint mode, gateOff;
    uint srcStride, dstStride;
    uint aScaleOff, gsOff; // aScale in B3[aScaleOff], UINT8 group scales in W0/W1[gsOff]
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
uint2 LoadW2(uint o) { return (wBuf == 0) ? W0.Load2(o) : W1.Load2(o); }
uint4 LoadW4(uint o) { return (wBuf == 0) ? W0.Load4(o) : W1.Load4(o); }

#if (GPU_WAVE_SIZE != 16u) && LIN_DOUBLE_BUF
groupshared uint  gsA[2 * 128 * 8];
groupshared uint  gsB[2 * 32 * 32];
#else
groupshared uint  gsA[128 * 8];
groupshared uint  gsB[32 * 32];
#endif
groupshared int   gsC[16 * 128];
groupshared float gsS[128];
groupshared float gsG[128];
groupshared float gsAS[128];

using MatA = Matrix<ComponentType::I8,  8, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8, 32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

void UnpackScale8I4(uint p, uint sLo, uint sHi, out uint outLo, out uint outHi) {
    int w0 = (((int)(p << 28)) >> 28) * (int)(sLo & 0xFFu);
    int w1 = (((int)(p << 20)) >> 28) * (int)((sLo >> 8u)  & 0xFFu);
    int w2 = (((int)(p << 12)) >> 28) * (int)((sLo >> 16u) & 0xFFu);
    int w3 = (((int)(p << 4))  >> 28) * (int)(sLo >> 24u);
    outLo = ((uint)(w0 & 0xFF)) | (((uint)(w1 & 0xFF)) << 8u) | (((uint)(w2 & 0xFF)) << 16u) | (((uint)(w3 & 0xFF)) << 24u);

    int w4 = (((int)(p << 24)) >> 28) * (int)(sHi & 0xFFu);
    int w5 = (((int)(p << 16)) >> 28) * (int)((sHi >> 8u)  & 0xFFu);
    int w6 = (((int)(p << 8))  >> 28) * (int)((sHi >> 16u) & 0xFFu);
    int w7 = (((int)p)         >> 28) * (int)(sHi >> 24u);
    outHi = ((uint)(w4 & 0xFF)) | (((uint)(w5 & 0xFF)) << 8u) | (((uint)(w6 & 0xFF)) << 16u) | (((uint)(w7 & 0xFF)) << 24u);
}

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

#if GPU_WAVE_SIZE == 32u
[WaveSize(32)]
#endif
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

    uint a_row = tid >> 1;
    uint a_col = (tid & 1u) * 16u;
    uint gm = m0 + a_row;
    uint wk = tid >> 3;
    uint wn = (tid & 7u) * 16u;
    uint wBase = wOff + (tileN * K) * 64u + wk * 64u + (wn >> 1);
    uint aU = a_row * 8u + (a_col >> 2);
    uint bU0 = wk * 32u + (wn >> 2);
    uint nGroups = K / W4_GROUP_SIZE;
    uint gsBase = gsOff + (tileN * nGroups) * 128u + wn;
    uint4 sReg = uint4(0, 0, 0, 0);

#if GPU_WAVE_SIZE == 16u
    uint wm = wid >> 1;
    uint wnW = wid & 1u;
    uint nOff = wnW * 64u;

    MatC c00 = MatC::Splat(0), c01 = MatC::Splat(0), c02 = MatC::Splat(0), c03 = MatC::Splat(0);
    MatC c10 = MatC::Splat(0), c11 = MatC::Splat(0), c12 = MatC::Splat(0), c13 = MatC::Splat(0);

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        if ((k0 & (W4_GROUP_SIZE - 1u)) == 0u) {
            sReg = LoadW4(gsBase + (k0 / W4_GROUP_SIZE) * 128u);
        }
        uint4 a0v = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + k0 + a_col) : uint4(0,0,0,0);
        uint2 w2v = LoadW2(wBase + k0 * 64u);
        uint b0u, b1u, b2u, b3u;
        UnpackScale8I4(w2v.x, sReg.x, sReg.y, b0u, b1u);
        UnpackScale8I4(w2v.y, sReg.z, sReg.w, b2u, b3u);
        gsA[aU+0]=a0v.x; gsA[aU+1]=a0v.y; gsA[aU+2]=a0v.z; gsA[aU+3]=a0v.w;
        gsB[bU0+0]=b0u;  gsB[bU0+1]=b1u;  gsB[bU0+2]=b2u;  gsB[bU0+3]=b3u;
        GroupMemoryBarrierWithGroupSync();

        MatA a0 = MatA::Load(gsA, (wm * 16u + 0u) * 32u, 32u, MatrixLayout::RowMajor);
        MatA a1 = MatA::Load(gsA, (wm * 16u + 8u) * 32u, 32u, MatrixLayout::RowMajor);
        MatB b0 = MatB::Load(gsB, nOff +  0u, 128u, MatrixLayout::RowMajor);
        MatB b1 = MatB::Load(gsB, nOff + 16u, 128u, MatrixLayout::RowMajor);
        MatB b2 = MatB::Load(gsB, nOff + 32u, 128u, MatrixLayout::RowMajor);
        MatB b3 = MatB::Load(gsB, nOff + 48u, 128u, MatrixLayout::RowMajor);
        c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1);
        c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
        c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1);
        c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint pass = 0; pass < 8u; pass++) {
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
#else
    uint wm = wid >> 1;
    uint wnW = wid & 1u;
    uint nOff = wnW * 64u;

    MatC c00 = MatC::Splat(0), c01 = MatC::Splat(0), c02 = MatC::Splat(0), c03 = MatC::Splat(0);
    MatC c10 = MatC::Splat(0), c11 = MatC::Splat(0), c12 = MatC::Splat(0), c13 = MatC::Splat(0);
    MatC c20 = MatC::Splat(0), c21 = MatC::Splat(0), c22 = MatC::Splat(0), c23 = MatC::Splat(0);
    MatC c30 = MatC::Splat(0), c31 = MatC::Splat(0), c32 = MatC::Splat(0), c33 = MatC::Splat(0);

#if (GPU_WAVE_SIZE != 16u) && LIN_DOUBLE_BUF
    if (K > 0u) {
        sReg = LoadW4(gsBase);
        uint4 a0v = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + a_col) : uint4(0,0,0,0);
        uint2 w2v = LoadW2(wBase);
        uint b0u, b1u, b2u, b3u;
        UnpackScale8I4(w2v.x, sReg.x, sReg.y, b0u, b1u);
        UnpackScale8I4(w2v.y, sReg.z, sReg.w, b2u, b3u);
        gsA[aU+0]=a0v.x; gsA[aU+1]=a0v.y; gsA[aU+2]=a0v.z; gsA[aU+3]=a0v.w;
        gsB[bU0+0]=b0u;  gsB[bU0+1]=b1u;  gsB[bU0+2]=b2u;  gsB[bU0+3]=b3u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint buf = 0u;
    for (uint k0 = 0; k0 < K; k0 += 32u) {
        uint kNext = k0 + 32u;
        uint nxt = buf ^ 1u;
        uint4 aN = uint4(0,0,0,0);
        uint2 w2N = uint2(0,0);
        if (kNext < K) {
            if ((kNext & (W4_GROUP_SIZE - 1u)) == 0u) {
                sReg = LoadW4(gsBase + (kNext / W4_GROUP_SIZE) * 128u);
            }
            aN = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + kNext + a_col) : uint4(0,0,0,0);
            w2N = LoadW2(wBase + kNext * 64u);
        }

        uint abOff = buf * 4096u;
        MatA a0 = MatA::Load(gsA, abOff + (wm * 32u +  0u) * 32u, 32u, MatrixLayout::RowMajor);
        MatA a1 = MatA::Load(gsA, abOff + (wm * 32u +  8u) * 32u, 32u, MatrixLayout::RowMajor);
        MatA a2 = MatA::Load(gsA, abOff + (wm * 32u + 16u) * 32u, 32u, MatrixLayout::RowMajor);
        MatA a3 = MatA::Load(gsA, abOff + (wm * 32u + 24u) * 32u, 32u, MatrixLayout::RowMajor);
        MatB b0 = MatB::Load(gsB, abOff + nOff +  0u, 128u, MatrixLayout::RowMajor);
        MatB b1 = MatB::Load(gsB, abOff + nOff + 16u, 128u, MatrixLayout::RowMajor);
        MatB b2 = MatB::Load(gsB, abOff + nOff + 32u, 128u, MatrixLayout::RowMajor);
        MatB b3 = MatB::Load(gsB, abOff + nOff + 48u, 128u, MatrixLayout::RowMajor);
        c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1); c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
        c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1); c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);
        c20.MultiplyAccumulate(a2, b0); c21.MultiplyAccumulate(a2, b1); c22.MultiplyAccumulate(a2, b2); c23.MultiplyAccumulate(a2, b3);
        c30.MultiplyAccumulate(a3, b0); c31.MultiplyAccumulate(a3, b1); c32.MultiplyAccumulate(a3, b2); c33.MultiplyAccumulate(a3, b3);

        if (kNext < K) {
            uint b0u, b1u, b2u, b3u;
            UnpackScale8I4(w2N.x, sReg.x, sReg.y, b0u, b1u);
            UnpackScale8I4(w2N.y, sReg.z, sReg.w, b2u, b3u);
            uint nxtU = nxt * 1024u;
            gsA[nxtU+aU+0]=aN.x; gsA[nxtU+aU+1]=aN.y; gsA[nxtU+aU+2]=aN.z; gsA[nxtU+aU+3]=aN.w;
            gsB[nxtU+bU0+0]=b0u; gsB[nxtU+bU0+1]=b1u; gsB[nxtU+bU0+2]=b2u; gsB[nxtU+bU0+3]=b3u;
        }
        GroupMemoryBarrierWithGroupSync();
        buf = nxt;
    }
#else
    for (uint k0 = 0; k0 < K; k0 += 32u) {
        if ((k0 & (W4_GROUP_SIZE - 1u)) == 0u) {
            sReg = LoadW4(gsBase + (k0 / W4_GROUP_SIZE) * 128u);
        }
        uint4 a0v = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + k0 + a_col) : uint4(0,0,0,0);
        uint2 w2v = LoadW2(wBase + k0 * 64u);
        uint b0u, b1u, b2u, b3u;
        UnpackScale8I4(w2v.x, sReg.x, sReg.y, b0u, b1u);
        UnpackScale8I4(w2v.y, sReg.z, sReg.w, b2u, b3u);
        gsA[aU+0]=a0v.x; gsA[aU+1]=a0v.y; gsA[aU+2]=a0v.z; gsA[aU+3]=a0v.w;
        gsB[bU0+0]=b0u;  gsB[bU0+1]=b1u;  gsB[bU0+2]=b2u;  gsB[bU0+3]=b3u;
        GroupMemoryBarrierWithGroupSync();

        MatA a0 = MatA::Load(gsA, (wm * 32u +  0u) * 32u, 32u, MatrixLayout::RowMajor);
        MatA a1 = MatA::Load(gsA, (wm * 32u +  8u) * 32u, 32u, MatrixLayout::RowMajor);
        MatA a2 = MatA::Load(gsA, (wm * 32u + 16u) * 32u, 32u, MatrixLayout::RowMajor);
        MatA a3 = MatA::Load(gsA, (wm * 32u + 24u) * 32u, 32u, MatrixLayout::RowMajor);
        MatB b0 = MatB::Load(gsB, nOff +  0u, 128u, MatrixLayout::RowMajor);
        MatB b1 = MatB::Load(gsB, nOff + 16u, 128u, MatrixLayout::RowMajor);
        MatB b2 = MatB::Load(gsB, nOff + 32u, 128u, MatrixLayout::RowMajor);
        MatB b3 = MatB::Load(gsB, nOff + 48u, 128u, MatrixLayout::RowMajor);
        c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1); c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
        c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1); c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);
        c20.MultiplyAccumulate(a2, b0); c21.MultiplyAccumulate(a2, b1); c22.MultiplyAccumulate(a2, b2); c23.MultiplyAccumulate(a2, b3);
        c30.MultiplyAccumulate(a3, b0); c31.MultiplyAccumulate(a3, b1); c32.MultiplyAccumulate(a3, b2); c33.MultiplyAccumulate(a3, b3);
        GroupMemoryBarrierWithGroupSync();
    }
#endif
    [unroll] for (uint pass = 0; pass < 4u; pass++) {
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
        WriteBand16(tid, m0, n0, pass * 32u);
        GroupMemoryBarrierWithGroupSync();
        if (wm == pass) {
            c20.Store(gsC, 0u * 128u + nOff + 0u,  128u, MatrixLayout::RowMajor);
            c21.Store(gsC, 0u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
            c22.Store(gsC, 0u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
            c23.Store(gsC, 0u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
            c30.Store(gsC, 8u * 128u + nOff + 0u,  128u, MatrixLayout::RowMajor);
            c31.Store(gsC, 8u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
            c32.Store(gsC, 8u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
            c33.Store(gsC, 8u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand16(tid, m0, n0, pass * 32u + 16u);
        GroupMemoryBarrierWithGroupSync();
    }
#endif
}
