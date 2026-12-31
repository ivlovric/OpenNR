// SM 6.10 XMX FlashAttention: BQ=64, BK=32, D=128, 128 threads, 14 KB SLM (4 TGs = 32 waves/Xe-core!)
// Vendor-adaptive: Wave16 fast path (Intel Arc Xe2) + Wave32/64 path (NVIDIA/AMD).
#include <dx/linalg.h>
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint S, H;
    uint qBuf, kBuf, vBuf, oBuf;
    uint qOff, kOff, vOff, oOff;
    uint pad[6];
};
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

groupshared float16_t gsKV[32 * 128];  // 8 KB: reused for K[32,128] then V[32,128]
groupshared float16_t gsW[8 * 128];    // 2 KB: per-wave 8x16 scratch
groupshared float16_t gsP[64 * 32];    // 4 KB: P[64, 32]

using MatA = Matrix<ComponentType::F16, 8, 16, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::F16, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

MatA LoadQMat(uint b, uint byteOff, uint byteStride) {
    if (b == 0) return MatA::Load(B0, byteOff, byteStride, MatrixLayout::RowMajor);
    if (b == 1) return MatA::Load(B1, byteOff, byteStride, MatrixLayout::RowMajor);
    if (b == 2) return MatA::Load(B2, byteOff, byteStride, MatrixLayout::RowMajor);
    if (b == 3) return MatA::Load(B3, byteOff, byteStride, MatrixLayout::RowMajor);
    return MatA::Load(B4, byteOff, byteStride, MatrixLayout::RowMajor);
}

[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint h = gid.y;
    uint qBaseTok = gid.x * 64u;
    uint stride = H * 128u * 2u;
    uint hOff = h * 128u * 2u;
    const float scaleLog2 = 0.12751742848988276f;

    uint lanes = WaveGetLaneCount();
    uint nw = max(1u, 128u / lanes);
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint lane = WaveGetLaneIndex();

    uint kvRow = tid >> 2;
    uint kvCol = (tid & 3u) * 32u;

    float oReg[64];
    uint wmStart = wid;
    uint wmEnd = (nw == 8u) ? (wid + 1u) : 8u;

    for (uint wm = wmStart; wm < wmEnd; wm += nw) {
        uint wqBase = qBaseTok + wm * 8u;
        MatA qMat[8];
        if (wqBase + 8u <= S) {
            uint qAddr = qOff + wqBase * stride + hOff;
            [unroll] for (uint ks = 0; ks < 8u; ks++) qMat[ks] = LoadQMat(qBuf, qAddr + ks * 32u, stride);
        } else {
            [unroll] for (uint ks = 0; ks < 8u; ks++) qMat[ks] = MatA::Splat((float16_t)0.0h);
        }

        [unroll] for (uint i = 0; i < 64u; i++) oReg[i] = 0.0f;
        float m_i = -1e30f;
        float l_i = 0.0f;

        uint myRow = (nw == 8u) ? (lane >> 1) : (lane & 7u);
        uint myC0  = (nw == 8u) ? ((lane & 1u) * 8u) : (((lane >> 3) & 3u) * 4u);
        uint wBase = (wid & 7u) * 128u;
        uint pBase = wm * 256u;

        for (uint k0 = 0; k0 < S; k0 += 32u) {
            uint kTok = k0 + kvRow;
            if (kTok < S) {
                uint kAddr = kOff + kTok * stride + hOff + kvCol * 2u;
                uint dst = kvRow * 128u + kvCol;
                [unroll] for (uint blk = 0; blk < 4u; blk++) {
                    uint4 kp = LoadB4(kBuf, kAddr + blk * 16u);
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        gsKV[dst + blk * 8u + j * 2u]      = asfloat16((uint16_t)(kp[j] & 0xFFFFu));
                        gsKV[dst + blk * 8u + j * 2u + 1u] = asfloat16((uint16_t)(kp[j] >> 16u));
                    }
                }
            } else {
                uint dst = kvRow * 128u + kvCol;
                [unroll] for (uint j = 0; j < 32u; j++) gsKV[dst + j] = (float16_t)0.0h;
            }
            GroupMemoryBarrierWithGroupSync();

            MatC s0 = MatC::Splat((float16_t)0.0h);
            MatC s1 = MatC::Splat((float16_t)0.0h);
            [unroll] for (uint ks = 0; ks < 8u; ks++) {
                MatB b0 = MatB::Load(gsKV, 0u  * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
                MatB b1 = MatB::Load(gsKV, 16u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
                s0.MultiplyAccumulate(qMat[ks], b0);
                s1.MultiplyAccumulate(qMat[ks], b1);
            }
            GroupMemoryBarrierWithGroupSync();

            if (kTok < S) {
                uint vAddr = vOff + kTok * stride + hOff + kvCol * 2u;
                uint dst = kvRow * 128u + kvCol;
                [unroll] for (uint blk = 0; blk < 4u; blk++) {
                    uint4 vp = LoadB4(vBuf, vAddr + blk * 16u);
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        gsKV[dst + blk * 8u + j * 2u]      = asfloat16((uint16_t)(vp[j] & 0xFFFFu));
                        gsKV[dst + blk * 8u + j * 2u + 1u] = asfloat16((uint16_t)(vp[j] >> 16u));
                    }
                }
            } else {
                uint dst = kvRow * 128u + kvCol;
                [unroll] for (uint j = 0; j < 32u; j++) gsKV[dst + j] = (float16_t)0.0h;
            }

            float alpha = 1.0f;
            if (nw == 8u) {
                float sv[16];
                s0.Store(gsW, wBase, 16u, MatrixLayout::RowMajor); GroupMemoryBarrier();
                [unroll] for (uint j = 0; j < 8u; j++) sv[j] = (float)gsW[wBase + myRow * 16u + myC0 + j] * scaleLog2;
                s1.Store(gsW, wBase, 16u, MatrixLayout::RowMajor); GroupMemoryBarrier();
                [unroll] for (uint j = 0; j < 8u; j++) sv[8u + j] = (float)gsW[wBase + myRow * 16u + myC0 + j] * scaleLog2;

                uint kEnd = min(32u, S - k0);
                float mLoc = -1e30f;
                [unroll] for (uint j = 0; j < 8u; j++) {
                    if (myC0 + j < kEnd) mLoc = max(mLoc, sv[j]);
                    if (16u + myC0 + j < kEnd) mLoc = max(mLoc, sv[8u + j]);
                }
                float mTile = max(mLoc, WaveReadLaneAt(mLoc, lane ^ 1u));
                float mNew = max(m_i, mTile);
                alpha = exp2(m_i - mNew);
                float lLoc = 0.0f;
                [unroll] for (uint j = 0; j < 8u; j++) {
                    float p0v = (myC0 + j < kEnd)       ? exp2(sv[j] - mNew)      : 0.0f;
                    float p1v = (16u + myC0 + j < kEnd) ? exp2(sv[8u + j] - mNew) : 0.0f;
                    gsP[pBase + myRow * 32u + myC0 + j]       = (float16_t)p0v;
                    gsP[pBase + myRow * 32u + 16u + myC0 + j] = (float16_t)p1v;
                    lLoc += p0v + p1v;
                }
                float lTile = lLoc + WaveReadLaneAt(lLoc, lane ^ 1u);
                m_i = mNew;
                l_i = l_i * alpha + lTile;
            } else {
                s0.Store(gsW, wBase, 16u, MatrixLayout::RowMajor); GroupMemoryBarrier();
                if (lane < 8u) {
                    for (uint j = 0; j < 16u; j++) gsP[pBase + lane * 32u + j] = (float16_t)((float)gsW[wBase + lane * 16u + j] * scaleLog2);
                }
                s1.Store(gsW, wBase, 16u, MatrixLayout::RowMajor); GroupMemoryBarrier();
                if (lane < 8u) {
                    uint kEnd = min(32u, S - k0);
                    float mNew = m_i;
                    for (uint j = 0; j < 16u; j++) if (j < kEnd) mNew = max(mNew, (float)gsP[pBase + lane * 32u + j]);
                    for (uint j = 0; j < 16u; j++) if (16u + j < kEnd) mNew = max(mNew, (float)gsW[wBase + lane * 16u + j] * scaleLog2);
                    alpha = exp2(m_i - mNew);
                    float lSum = 0.0f;
                    for (uint j = 0; j < 16u; j++) {
                        float p0v = (j < kEnd)       ? exp2((float)gsP[pBase + lane * 32u + j] - mNew) : 0.0f;
                        float p1v = (16u + j < kEnd) ? exp2((float)gsW[wBase + lane * 16u + j] * scaleLog2 - mNew) : 0.0f;
                        gsP[pBase + lane * 32u + j] = (float16_t)p0v;
                        gsP[pBase + lane * 32u + 16u + j] = (float16_t)p1v;
                        lSum += p0v + p1v;
                    }
                    m_i = mNew; l_i = l_i * alpha + lSum;
                }
                alpha = WaveReadLaneAt(alpha, myRow);
            }

            GroupMemoryBarrierWithGroupSync();

            MatA p0 = MatA::Load(gsP, pBase + 0u,  32u, MatrixLayout::RowMajor);
            MatA p1 = MatA::Load(gsP, pBase + 16u, 32u, MatrixLayout::RowMajor);
            [unroll] for (uint cn = 0; cn < 8u; cn++) {
                MatC pv = MatC::Splat((float16_t)0.0h);
                MatB v0 = MatB::Load(gsKV, 0u  * 128u + cn * 16u, 128u, MatrixLayout::RowMajor);
                MatB v1 = MatB::Load(gsKV, 16u * 128u + cn * 16u, 128u, MatrixLayout::RowMajor);
                pv.MultiplyAccumulate(p0, v0);
                pv.MultiplyAccumulate(p1, v1);
                pv.Store(gsW, wBase, 16u, MatrixLayout::RowMajor); GroupMemoryBarrier();
                if (nw == 8u) {
                    [unroll] for (uint j = 0; j < 8u; j++)
                        oReg[cn * 8u + j] = oReg[cn * 8u + j] * alpha + (float)gsW[wBase + myRow * 16u + myC0 + j];
                } else if (lane < 32u) {
                    [unroll] for (uint j = 0; j < 4u; j++)
                        oReg[cn * 4u + j] = oReg[cn * 4u + j] * alpha + (float)gsW[wBase + myRow * 16u + myC0 + j];
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        uint qTok = wqBase + myRow;
        if (nw == 8u) {
            if (qTok < S) {
                float invL = 1.0f / max(l_i, 1e-12f);
                uint outBase = oOff + qTok * stride + hOff;
                [unroll] for (uint cn = 0; cn < 8u; cn++) {
                    uint4 o4;
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        float a0 = clamp(oReg[cn * 8u + j * 2u]      * invL, -65504.0f, 65504.0f);
                        float a1 = clamp(oReg[cn * 8u + j * 2u + 1u] * invL, -65504.0f, 65504.0f);
                        o4[j] = f32tof16(a0) | (f32tof16(a1) << 16u);
                    }
                    StoreB4(oBuf, outBase + (cn * 16u + myC0) * 2u, o4);
                }
            }
        } else {
            float rowL = WaveReadLaneAt(l_i, myRow);
            if (lane < 32u && qTok < S) {
                float invL = 1.0f / max(rowL, 1e-12f);
                uint outBase = oOff + qTok * stride + hOff;
                [unroll] for (uint cn = 0; cn < 8u; cn++) {
                    uint p0_ = f32tof16(clamp(oReg[cn*4u+0u]*invL, -65504.0f, 65504.0f)) | (f32tof16(clamp(oReg[cn*4u+1u]*invL, -65504.0f, 65504.0f)) << 16u);
                    uint p1_ = f32tof16(clamp(oReg[cn*4u+2u]*invL, -65504.0f, 65504.0f)) | (f32tof16(clamp(oReg[cn*4u+3u]*invL, -65504.0f, 65504.0f)) << 16u);
                    uint off = outBase + (cn * 16u + myC0) * 2u;
                    if (oBuf==0){B0.Store(off,p0_);B0.Store(off+4,p1_);} else if (oBuf==1){B1.Store(off,p0_);B1.Store(off+4,p1_);} else if (oBuf==2){B2.Store(off,p0_);B2.Store(off+4,p1_);} else if (oBuf==3){B3.Store(off,p0_);B3.Store(off+4,p1_);} else {B4.Store(off,p0_);B4.Store(off+4,p1_);}
                }
            }
        }
    }
}

