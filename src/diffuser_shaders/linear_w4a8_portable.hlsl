// OpenNR Klein Diffuser: Spec-Portable SM 6.10 LinAlg W4A8 GEMM (32x32x32 I8->I32, Wave32)
#include <dx/linalg.h>
using namespace dx::linalg;

#define W4_GROUP_SIZE 64u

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
uint2 LoadW2(uint o) { return wBuf==0?W0.Load2(o):wBuf==1?W1.Load2(o):WA.Load2(o); }
uint4 LoadW4(uint o) { return wBuf==0?W0.Load4(o):wBuf==1?W1.Load4(o):WA.Load4(o); }

groupshared uint  gsA[128 * 8];
groupshared uint  gsB[32 * 32];
groupshared int   gsC[32 * 128];
groupshared float gsS[128];
groupshared float gsG[128];
groupshared float gsAS[128];

using MatA = Matrix<ComponentType::I8,  32, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8,  32, 32, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 32, 32, MatrixUse::Accumulator, MatrixScope::Wave>;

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

void WriteBand32(uint tid, uint m0, uint n0, uint bandOff) {
    [unroll] for (uint it = 0u; it < 2u; it++) {
        uint u = tid + it * 256u;
        uint r = u >> 4;
        uint c0 = (u & 15u) * 8u;
        uint gm = m0 + bandOff + r;
        if (gm >= M) continue;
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
    GroupMemoryBarrierWithGroupSync();

    uint wid = WaveReadLaneFirst(tid / WaveGetLaneCount());
    uint wm = wid >> 1;
    uint wnW = wid & 1u;
    uint nOff = wnW * 64u;

    uint a_row = tid >> 1;
    uint a_col = (tid & 1u) * 16u;
    uint gm = m0 + a_row;
    uint wk = tid >> 3;
    uint wn = (tid & 7u) * 16u;
    uint wBase = wOff + (tileN * K) * 64u + wk * 64u + (wn >> 1);
    uint numGroups = K / W4_GROUP_SIZE;
    uint gsBase = gScaleOff + (tileN * numGroups) * 128u + wn;
    uint aU = a_row * 8u + (a_col >> 2);
    uint bU0 = wk * 32u + (wn >> 2);

    MatC c0 = MatC::Splat(0);
    MatC c1 = MatC::Splat(0);
    uint4 sReg = uint4(0, 0, 0, 0);

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        if ((k0 & (W4_GROUP_SIZE - 1u)) == 0u) sReg = LoadW4(gsBase + (k0 / W4_GROUP_SIZE) * 128u);
        uint4 a0v = (gm < M) ? LoadSrc4(srcOff + gm * srcStride + k0 + a_col) : uint4(0,0,0,0);
        uint2 w2v = LoadW2(wBase + k0 * 64u);
        uint b0u, b1u, b2u, b3u;
        UnpackScale8I4(w2v.x, sReg.x, sReg.y, b0u, b1u);
        UnpackScale8I4(w2v.y, sReg.z, sReg.w, b2u, b3u);
        gsA[aU+0]=a0v.x; gsA[aU+1]=a0v.y; gsA[aU+2]=a0v.z; gsA[aU+3]=a0v.w;
        gsB[bU0+0]=b0u; gsB[bU0+1]=b1u; gsB[bU0+2]=b2u; gsB[bU0+3]=b3u;
        GroupMemoryBarrierWithGroupSync();

        MatA a = MatA::Load(gsA, (wm * 32u) * 32u, 32u, MatrixLayout::RowMajor);
        MatB b0 = MatB::Load(gsB, nOff +  0u, 128u, MatrixLayout::RowMajor);
        MatB b1 = MatB::Load(gsB, nOff + 32u, 128u, MatrixLayout::RowMajor);
        c0.MultiplyAccumulate(a, b0);
        c1.MultiplyAccumulate(a, b1);
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint pass = 0u; pass < 4u; pass++) {
        if (wm == pass) {
            c0.Store(gsC, nOff +  0u, 128u, MatrixLayout::RowMajor);
            c1.Store(gsC, nOff + 32u, 128u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand32(tid, m0, n0, pass * 32u);
        GroupMemoryBarrierWithGroupSync();
    }
}
