// OpenNR NVIDIA Opt W8A8 Variant B: Native 16x32x16 I8->I32, 128x128 tile, Double-Buffered SLM (25.5 KB)
#include <dx/linalg.h>
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint M, N, K;
    uint srcBuf, dstBuf, wBuf;
    uint srcOff, dstOff, wOff, sOff;
    uint mode, gateOff;
    uint srcStride, dstStride;
    uint aScaleOff, gScaleOff;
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
uint4 LoadW4(uint o) { return wBuf==0?W0.Load4(o):wBuf==1?W1.Load4(o):WA.Load4(o); }
uint2 LoadW2(uint o) { return wBuf==0?W0.Load2(o):wBuf==1?W1.Load2(o):WA.Load2(o); }

#define W4_GROUP_SIZE 64u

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

static const uint A_STRIDE_U = 1024u;
static const uint A_STRIDE_B = 4096u;
groupshared uint  gsA[2 * 128 * 8];
groupshared uint  gsB[2 * 32 * 32];
groupshared int   gsC[16 * 128];
groupshared float gsS[128];
groupshared float gsG[128];
groupshared float gsAS[128];

using MatA = Matrix<ComponentType::I8,  16, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8,  32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

void WriteBand16(uint tid, uint m0, uint n0, uint bandOff) {
    uint r = tid >> 4;
    uint c0 = (tid & 15u) * 8u;
    uint gm = m0 + bandOff + r;
    if (gm >= M) return;
    float aS = gsAS[bandOff + r];
    uint dstAddr = dstOff + (gm * dstStride + n0 + c0) * 2u;
    uint4 prev = (mode != 0u) ? LoadDst4(dstAddr) : uint4(0, 0, 0, 0);
    uint4 out4;
    uint base = r * 128u + c0;
    [unroll] for (uint j = 0u; j < 4u; j++) {
        uint k0 = j * 2u, k1 = k0 + 1u;
        float v0 = (float)gsC[base + k0] * (aS * gsS[c0 + k0]);
        float v1 = (float)gsC[base + k1] * (aS * gsS[c0 + k1]);
        if (mode == 1u) {
            v0 = f16tof32(prev[j] & 0xFFFFu) + gsG[c0 + k0] * v0;
            v1 = f16tof32(prev[j] >> 16u)    + gsG[c0 + k1] * v1;
        } else if (mode == 2u) {
            v0 += f16tof32(prev[j] & 0xFFFFu);
            v1 += f16tof32(prev[j] >> 16u);
        }
        out4[j] = f32tof16(clamp(v0, -65504.0f, 65504.0f)) | (f32tof16(clamp(v1, -65504.0f, 65504.0f)) << 16u);
    }
    StoreDst4(dstAddr, out4);
}

[WaveSize(32)]
[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint gridN = (N + 127u) >> 7;
    uint gridM = (M + 127u) >> 7;
    uint linearId = gid.y * gridN + gid.x;
    uint groupW = 8u;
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

    uint wid = WaveReadLaneFirst(tid / WaveGetLaneCount());
    uint wm = wid >> 1;    // 0..3 -> 32 rows each
    uint wnW = wid & 1u;   // 0..1 -> 64 cols each
    uint nOff = wnW * 64u;

    uint a_row = tid >> 1;       // 0..127
    uint a_col = (tid & 1u) * 16u;
    uint gm = m0 + a_row;
    uint wk = tid >> 3;
    uint wn = (tid & 7u) * 16u;
    uint wBase = wOff + (tileN * K) * 64u + wk * 64u + (wn >> 1);
    uint numGroups = K / W4_GROUP_SIZE;
    uint gsBase = gScaleOff + (tileN * numGroups) * 128u + wn;
    uint4 sReg = LoadW4(gsBase);
    uint aU = a_row * 8u + (a_col >> 2);
    uint bU0 = wk * 32u + (wn >> 2);

    // Prologue k0 = 0 -> buf 0
    {
        uint4 a0v = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + a_col) : uint4(0,0,0,0);
        uint2 w2v = LoadW2(wBase);
        uint b0u, b1u, b2u, b3u;
        UnpackScale8I4(w2v.x, sReg.x, sReg.y, b0u, b1u);
        UnpackScale8I4(w2v.y, sReg.z, sReg.w, b2u, b3u);
        gsA[aU+0]=a0v.x; gsA[aU+1]=a0v.y; gsA[aU+2]=a0v.z; gsA[aU+3]=a0v.w;
        gsB[bU0+0]=b0u; gsB[bU0+1]=b1u; gsB[bU0+2]=b2u; gsB[bU0+3]=b3u;
    }
    GroupMemoryBarrierWithGroupSync();

    MatC c00 = MatC::Splat(0), c01 = MatC::Splat(0), c02 = MatC::Splat(0), c03 = MatC::Splat(0);
    MatC c10 = MatC::Splat(0), c11 = MatC::Splat(0), c12 = MatC::Splat(0), c13 = MatC::Splat(0);
    uint cur = 0u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        uint nxt = cur ^ 1u;
        uint kNext = k0 + 32u;
        uint4 aNext = uint4(0,0,0,0); uint2 w2Next = uint2(0,0);
        if (kNext < K) {
            aNext = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + kNext + a_col) : uint4(0,0,0,0);
            if ((kNext & (W4_GROUP_SIZE - 1u)) == 0u) sReg = LoadW4(gsBase + (kNext / W4_GROUP_SIZE) * 128u);
            w2Next = LoadW2(wBase + kNext * 64u);
        }

        MatA a0 = MatA::Load(gsA, cur * A_STRIDE_B + (wm * 32u +  0u) * 32u, 32u, MatrixLayout::RowMajor);
        MatA a1 = MatA::Load(gsA, cur * A_STRIDE_B + (wm * 32u + 16u) * 32u, 32u, MatrixLayout::RowMajor);
        MatB b0 = MatB::Load(gsB, cur * 4096u + nOff +  0u, 128u, MatrixLayout::RowMajor);
        MatB b1 = MatB::Load(gsB, cur * 4096u + nOff + 16u, 128u, MatrixLayout::RowMajor);
        MatB b2 = MatB::Load(gsB, cur * 4096u + nOff + 32u, 128u, MatrixLayout::RowMajor);
        MatB b3 = MatB::Load(gsB, cur * 4096u + nOff + 48u, 128u, MatrixLayout::RowMajor);
        c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1);
        c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
        c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1);
        c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);

        if (kNext < K) {
            gsA[nxt * A_STRIDE_U + aU+0]=aNext.x; gsA[nxt * A_STRIDE_U + aU+1]=aNext.y; gsA[nxt * A_STRIDE_U + aU+2]=aNext.z; gsA[nxt * A_STRIDE_U + aU+3]=aNext.w;
            uint b0u, b1u, b2u, b3u;
            UnpackScale8I4(w2Next.x, sReg.x, sReg.y, b0u, b1u);
            UnpackScale8I4(w2Next.y, sReg.z, sReg.w, b2u, b3u);
            gsB[nxt * 1024u + bU0+0]=b0u; gsB[nxt * 1024u + bU0+1]=b1u; gsB[nxt * 1024u + bU0+2]=b2u; gsB[nxt * 1024u + bU0+3]=b3u;
            GroupMemoryBarrierWithGroupSync();
            cur = nxt;
        }
    }

    [unroll] for (uint pass = 0u; pass < 4u; pass++) {
        if (wm == pass) {
            c00.Store(gsC, nOff +  0u, 128u, MatrixLayout::RowMajor);
            c01.Store(gsC, nOff + 16u, 128u, MatrixLayout::RowMajor);
            c02.Store(gsC, nOff + 32u, 128u, MatrixLayout::RowMajor);
            c03.Store(gsC, nOff + 48u, 128u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand16(tid, m0, n0, pass * 32u);
        GroupMemoryBarrierWithGroupSync();

        if (wm == pass) {
            c10.Store(gsC, nOff +  0u, 128u, MatrixLayout::RowMajor);
            c11.Store(gsC, nOff + 16u, 128u, MatrixLayout::RowMajor);
            c12.Store(gsC, nOff + 32u, 128u, MatrixLayout::RowMajor);
            c13.Store(gsC, nOff + 48u, 128u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand16(tid, m0, n0, pass * 32u + 16u);
        GroupMemoryBarrierWithGroupSync();
    }
}
