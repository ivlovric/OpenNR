// OpenNR NVIDIA Opt W8A8 v3.2: 32x32x32 I8->I32, 128x128 tile, BK=64, SB SLM aliased w/ epilogue (17.5 KB)
#include <dx/linalg.h>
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
uint4 LoadW4(uint o) { return wBuf==0?W0.Load4(o):wBuf==1?W1.Load4(o):WA.Load4(o); }

static const uint B_BASE_U = 2048u;
static const uint B_BASE_B = 8192u;
groupshared int   gsShared[4096];
groupshared float gsS[128];
groupshared float gsG[128];
groupshared float gsAS[128];

using MatA = Matrix<ComponentType::I8,  32, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8,  32, 32, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 32, 32, MatrixUse::Accumulator, MatrixScope::Wave>;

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
            float v0 = (float)gsShared[base + k0] * (aS * gsS[c0 + k0]);
            float v1 = (float)gsShared[base + k1] * (aS * gsS[c0 + k1]);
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

    uint wid = WaveReadLaneFirst(tid / WaveGetLaneCount());
    uint wm = wid >> 2;
    uint wnW = wid & 3u;
    uint nOff = wnW * 32u;

    uint a_row = tid >> 2;
    uint a_col = (tid & 3u) * 16u;
    uint gm0 = m0 + a_row;
    uint gm1 = m0 + a_row + 64u;
    uint wk = tid >> 3;
    uint wn = (tid & 7u) * 16u;
    uint wBase = wOff + (tileN * K) * 128u + wk * 128u + wn;
    uint aU0 = a_row * 16u + (a_col >> 2);
    uint aU1 = (a_row + 64u) * 16u + (a_col >> 2);
    uint bU0 = B_BASE_U + wk * 32u + (wn >> 2);
    uint bU1 = B_BASE_U + (wk + 32u) * 32u + (wn >> 2);

    MatC c0 = MatC::Splat(0);
    MatC c1 = MatC::Splat(0);

    for (uint k0 = 0u; k0 < K; k0 += 64u) {
        uint4 a0v = (gm0 < M) ? LoadSrc4(srcOff + gm0 * srcStride + k0 + a_col) : uint4(0,0,0,0);
        uint4 a1v = (gm1 < M) ? LoadSrc4(srcOff + gm1 * srcStride + k0 + a_col) : uint4(0,0,0,0);
        uint4 w0v = LoadW4(wBase + k0 * 128u);
        uint4 w1v = LoadW4(wBase + (k0 + 32u) * 128u);
        gsShared[aU0+0]=(int)a0v.x; gsShared[aU0+1]=(int)a0v.y; gsShared[aU0+2]=(int)a0v.z; gsShared[aU0+3]=(int)a0v.w;
        gsShared[aU1+0]=(int)a1v.x; gsShared[aU1+1]=(int)a1v.y; gsShared[aU1+2]=(int)a1v.z; gsShared[aU1+3]=(int)a1v.w;
        gsShared[bU0+0]=(int)w0v.x; gsShared[bU0+1]=(int)w0v.y; gsShared[bU0+2]=(int)w0v.z; gsShared[bU0+3]=(int)w0v.w;
        gsShared[bU1+0]=(int)w1v.x; gsShared[bU1+1]=(int)w1v.y; gsShared[bU1+2]=(int)w1v.z; gsShared[bU1+3]=(int)w1v.w;
        GroupMemoryBarrierWithGroupSync();

        MatB b0  = MatB::Load(gsShared, B_BASE_B +  0u * 128u + nOff, 128u, MatrixLayout::RowMajor);
        MatA a00 = MatA::Load(gsShared, (wm * 64u) * 64u +  0u, 64u, MatrixLayout::RowMajor);
        MatA a10 = MatA::Load(gsShared, (wm * 64u + 32u) * 64u +  0u, 64u, MatrixLayout::RowMajor);
        c0.MultiplyAccumulate(a00, b0);
        c1.MultiplyAccumulate(a10, b0);

        MatB b1  = MatB::Load(gsShared, B_BASE_B + 32u * 128u + nOff, 128u, MatrixLayout::RowMajor);
        MatA a01 = MatA::Load(gsShared, (wm * 64u) * 64u + 32u, 64u, MatrixLayout::RowMajor);
        MatA a11 = MatA::Load(gsShared, (wm * 64u + 32u) * 64u + 32u, 64u, MatrixLayout::RowMajor);
        c0.MultiplyAccumulate(a01, b1);
        c1.MultiplyAccumulate(a11, b1);
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint pass = 0u; pass < 4u; pass++) {
        if (wm == (pass >> 1)) {
            if ((pass & 1u) == 0u) c0.Store(gsShared, nOff, 128u, MatrixLayout::RowMajor);
            else                   c1.Store(gsShared, nOff, 128u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrierWithGroupSync();
        WriteBand32(tid, m0, n0, pass * 32u);
        GroupMemoryBarrierWithGroupSync();
    }
}
