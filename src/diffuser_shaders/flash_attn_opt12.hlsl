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

groupshared uint      gsKV[64 * 64]; // 16 KB
groupshared float16_t gsP[128 * 64]; // 16 KB (8 rows x 64 cols per wave, reused for band 0 and band 1)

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

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint h = gid.y;
    uint qBaseTok = gid.x * 256u;
    uint stride = H * 128u * 2u;
    uint hOff = h * 128u * 2u;
    const float scaleLog2 = 0.12751742848988276f;

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes); // 0..15
    uint lane = WaveGetLaneIndex();

    uint kvRow = tid >> 2;
    uint kvColU = (tid & 3u) * 16u;

    uint wqBase0 = qBaseTok + wid * 16u;
    uint wqBase1 = wqBase0 + 8u;

    MatA q0[8], q1[8];
    if (wqBase0 + 8u <= S) {
        uint qAddr = qOff + wqBase0 * stride + hOff;
        [unroll] for (uint ks = 0; ks < 8u; ks++) q0[ks] = LoadQMat(qBuf, qAddr + ks * 32u, stride);
    } else {
        [unroll] for (uint ks = 0; ks < 8u; ks++) q0[ks] = MatA::Splat((float16_t)0.0h);
    }
    if (wqBase1 + 8u <= S) {
        uint qAddr = qOff + wqBase1 * stride + hOff;
        [unroll] for (uint ks = 0; ks < 8u; ks++) q1[ks] = LoadQMat(qBuf, qAddr + ks * 32u, stride);
    } else {
        [unroll] for (uint ks = 0; ks < 8u; ks++) q1[ks] = MatA::Splat((float16_t)0.0h);
    }

    float oReg0[64], oReg1[64];
    [unroll] for (uint i = 0; i < 64u; i++) { oReg0[i] = 0.0f; oReg1[i] = 0.0f; }
    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    uint myRow = lane >> 1;
    uint myC0  = (lane & 1u) * 8u;
    uint pBase = wid * (8u * 64u);
    uint rowOffP = pBase + myRow * 64u;

    for (uint k0 = 0; k0 < S; k0 += 64u) {
        uint kTok = k0 + kvRow;
        uint dstU = kvRow * 64u + kvColU;
        if (kTok < S) {
            uint kAddr = kOff + kTok * stride + hOff + kvColU * 4u;
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint4 kp = LoadB4(kBuf, kAddr + blk * 16u);
                gsKV[dstU + blk * 4u + 0u] = kp.x; gsKV[dstU + blk * 4u + 1u] = kp.y;
                gsKV[dstU + blk * 4u + 2u] = kp.z; gsKV[dstU + blk * 4u + 3u] = kp.w;
            }
        } else {
            [unroll] for (uint j = 0; j < 16u; j++) gsKV[dstU + j] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        // 2x4 Q*K^T: each MatB b0..b3 reused across BOTH q0 and q1!
        MatC s00 = MatC::Splat((float16_t)0.0h), s01 = MatC::Splat((float16_t)0.0h);
        MatC s02 = MatC::Splat((float16_t)0.0h), s03 = MatC::Splat((float16_t)0.0h);
        MatC s10 = MatC::Splat((float16_t)0.0h), s11 = MatC::Splat((float16_t)0.0h);
        MatC s12 = MatC::Splat((float16_t)0.0h), s13 = MatC::Splat((float16_t)0.0h);
        [unroll] for (uint ks = 0; ks < 8u; ks++) {
            MatB b0 = MatB::Load(gsKV, 0u  * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b1 = MatB::Load(gsKV, 16u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b2 = MatB::Load(gsKV, 32u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b3 = MatB::Load(gsKV, 48u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            s00.MultiplyAccumulate(q0[ks], b0); s01.MultiplyAccumulate(q0[ks], b1);
            s02.MultiplyAccumulate(q0[ks], b2); s03.MultiplyAccumulate(q0[ks], b3);
            s10.MultiplyAccumulate(q1[ks], b0); s11.MultiplyAccumulate(q1[ks], b1);
            s12.MultiplyAccumulate(q1[ks], b2); s13.MultiplyAccumulate(q1[ks], b3);
        }
        GroupMemoryBarrierWithGroupSync();

        // Load V into gsKV
        if (kTok < S) {
            uint vAddr = vOff + kTok * stride + hOff + kvColU * 4u;
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint4 vp = LoadB4(vBuf, vAddr + blk * 16u);
                gsKV[dstU + blk * 4u + 0u] = vp.x; gsKV[dstU + blk * 4u + 1u] = vp.y;
                gsKV[dstU + blk * 4u + 2u] = vp.z; gsKV[dstU + blk * 4u + 3u] = vp.w;
            }
        } else {
            [unroll] for (uint j = 0; j < 16u; j++) gsKV[dstU + j] = 0u;
        }

        // Softmax Band 0 -> p00..p03
        uint kEnd = min(64u, S - k0);
        s00.Store(gsP, pBase + 0u,  64u, MatrixLayout::RowMajor);
        s01.Store(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
        s02.Store(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
        s03.Store(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        float alpha0;
        {
            float sv[32]; float mLoc = -1e30f;
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint colBase = blk * 16u + myC0;
                [unroll] for (uint j = 0; j < 8u; j++) {
                    float v = (float)gsP[rowOffP + colBase + j] * scaleLog2;
                    sv[blk * 8u + j] = v;
                    if (colBase + j < kEnd) mLoc = max(mLoc, v);
                }
            }
            float mNew = max(m0, max(mLoc, WaveReadLaneAt(mLoc, lane ^ 1u)));
            alpha0 = exp2(m0 - mNew);
            float lLoc = 0.0f;
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint colBase = blk * 16u + myC0;
                [unroll] for (uint j = 0; j < 8u; j++) {
                    float pv = (colBase + j < kEnd) ? exp2(sv[blk * 8u + j] - mNew) : 0.0f;
                    gsP[rowOffP + colBase + j] = (float16_t)pv;
                    lLoc += pv;
                }
            }
            m0 = mNew;
            l0 = l0 * alpha0 + (lLoc + WaveReadLaneAt(lLoc, lane ^ 1u));
        }
        GroupMemoryBarrier();
        MatA p00 = MatA::Load(gsP, pBase + 0u,  64u, MatrixLayout::RowMajor);
        MatA p01 = MatA::Load(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
        MatA p02 = MatA::Load(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
        MatA p03 = MatA::Load(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();

        // Softmax Band 1 -> p10..p13
        s10.Store(gsP, pBase + 0u,  64u, MatrixLayout::RowMajor);
        s11.Store(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
        s12.Store(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
        s13.Store(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        float alpha1;
        {
            float sv[32]; float mLoc = -1e30f;
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint colBase = blk * 16u + myC0;
                [unroll] for (uint j = 0; j < 8u; j++) {
                    float v = (float)gsP[rowOffP + colBase + j] * scaleLog2;
                    sv[blk * 8u + j] = v;
                    if (colBase + j < kEnd) mLoc = max(mLoc, v);
                }
            }
            float mNew = max(m1, max(mLoc, WaveReadLaneAt(mLoc, lane ^ 1u)));
            alpha1 = exp2(m1 - mNew);
            float lLoc = 0.0f;
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint colBase = blk * 16u + myC0;
                [unroll] for (uint j = 0; j < 8u; j++) {
                    float pv = (colBase + j < kEnd) ? exp2(sv[blk * 8u + j] - mNew) : 0.0f;
                    gsP[rowOffP + colBase + j] = (float16_t)pv;
                    lLoc += pv;
                }
            }
            m1 = mNew;
            l1 = l1 * alpha1 + (lLoc + WaveReadLaneAt(lLoc, lane ^ 1u));
        }
        GroupMemoryBarrierWithGroupSync(); // ensures V load AND gsP band 1 are visible!

        MatA p10 = MatA::Load(gsP, pBase + 0u,  64u, MatrixLayout::RowMajor);
        MatA p11 = MatA::Load(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
        MatA p12 = MatA::Load(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
        MatA p13 = MatA::Load(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);

        // 2x4 P*V: each v0..v3 reused across BOTH band 0 and band 1!
        [unroll] for (uint halfD = 0; halfD < 2u; halfD++) {
            uint cnBase = halfD * 4u;
            MatC a0 = MatC::Splat((float16_t)0.0h), a1 = MatC::Splat((float16_t)0.0h);
            MatC a2 = MatC::Splat((float16_t)0.0h), a3 = MatC::Splat((float16_t)0.0h);
            MatC b0 = MatC::Splat((float16_t)0.0h), b1 = MatC::Splat((float16_t)0.0h);
            MatC b2 = MatC::Splat((float16_t)0.0h), b3 = MatC::Splat((float16_t)0.0h);
            #define PV2x4(PA, PB, VR) { \
                MatB v0 = MatB::Load(gsKV, (VR)*128u + (cnBase+0u)*16u, 128u, MatrixLayout::RowMajor); \
                MatB v1 = MatB::Load(gsKV, (VR)*128u + (cnBase+1u)*16u, 128u, MatrixLayout::RowMajor); \
                MatB v2 = MatB::Load(gsKV, (VR)*128u + (cnBase+2u)*16u, 128u, MatrixLayout::RowMajor); \
                MatB v3 = MatB::Load(gsKV, (VR)*128u + (cnBase+3u)*16u, 128u, MatrixLayout::RowMajor); \
                a0.MultiplyAccumulate(PA, v0); a1.MultiplyAccumulate(PA, v1); a2.MultiplyAccumulate(PA, v2); a3.MultiplyAccumulate(PA, v3); \
                b0.MultiplyAccumulate(PB, v0); b1.MultiplyAccumulate(PB, v1); b2.MultiplyAccumulate(PB, v2); b3.MultiplyAccumulate(PB, v3); \
            }
            PV2x4(p00, p10, 0u); PV2x4(p01, p11, 16u); PV2x4(p02, p12, 32u); PV2x4(p03, p13, 48u);

            a0.Store(gsP, pBase + 0u,  64u, MatrixLayout::RowMajor);
            a1.Store(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
            a2.Store(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
            a3.Store(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint c = 0; c < 4u; c++) {
                [unroll] for (uint j = 0; j < 8u; j++) {
                    oReg0[(cnBase + c) * 8u + j] = oReg0[(cnBase + c) * 8u + j] * alpha0 + (float)gsP[rowOffP + c * 16u + myC0 + j];
                }
            }
            GroupMemoryBarrier();
            b0.Store(gsP, pBase + 0u,  64u, MatrixLayout::RowMajor);
            b1.Store(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
            b2.Store(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
            b3.Store(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint c = 0; c < 4u; c++) {
                [unroll] for (uint j = 0; j < 8u; j++) {
                    oReg1[(cnBase + c) * 8u + j] = oReg1[(cnBase + c) * 8u + j] * alpha1 + (float)gsP[rowOffP + c * 16u + myC0 + j];
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Write Band 0 and Band 1
    {
        uint qTok = wqBase0 + myRow;
        if (qTok < S) {
            float invL = 1.0f / max(l0, 1e-12f);
            uint outBase = oOff + qTok * stride + hOff;
            [unroll] for (uint cn = 0; cn < 8u; cn++) {
                uint4 o4;
                [unroll] for (uint j = 0; j < 4u; j++) {
                    float a0 = clamp(oReg0[cn * 8u + j * 2u]      * invL, -65504.0f, 65504.0f);
                    float a1 = clamp(oReg0[cn * 8u + j * 2u + 1u] * invL, -65504.0f, 65504.0f);
                    o4[j] = f32tof16(a0) | (f32tof16(a1) << 16u);
                }
                StoreB4(oBuf, outBase + (cn * 16u + myC0) * 2u, o4);
            }
        }
    }
    {
        uint qTok = wqBase1 + myRow;
        if (qTok < S) {
            float invL = 1.0f / max(l1, 1e-12f);
            uint outBase = oOff + qTok * stride + hOff;
            [unroll] for (uint cn = 0; cn < 8u; cn++) {
                uint4 o4;
                [unroll] for (uint j = 0; j < 4u; j++) {
                    float a0 = clamp(oReg1[cn * 8u + j * 2u]      * invL, -65504.0f, 65504.0f);
                    float a1 = clamp(oReg1[cn * 8u + j * 2u + 1u] * invL, -65504.0f, 65504.0f);
                    o4[j] = f32tof16(a0) | (f32tof16(a1) << 16u);
                }
                StoreB4(oBuf, outBase + (cn * 16u + myC0) * 2u, o4);
            }
        }
    }
}

