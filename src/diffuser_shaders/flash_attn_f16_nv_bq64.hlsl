// OpenNR Klein Diffuser: Spec-Portable SM 6.10 FlashAttention-2 (16x16x16 F16->F16, Wave32, BQ=128, BK=64)
#include <dx/linalg.h>
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint S, H, qBuf, kBuf;
    uint vBuf, oBuf, qOff, kOff;
    uint vOff, oOff, pad[6];
};

RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

groupshared uint      gsKV[64 * 64]; // 16 KB
groupshared float16_t gsP[128 * 64]; // 16 KB (8 waves x 16 rows x 64 cols)

using MatA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::F16, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

MatA LoadQMat(uint b, uint byteOff, uint byteStride) {
    if (b == 0u) return MatA::Load(B0, byteOff, byteStride, MatrixLayout::RowMajor);
    if (b == 1u) return MatA::Load(B1, byteOff, byteStride, MatrixLayout::RowMajor);
    if (b == 2u) return MatA::Load(B2, byteOff, byteStride, MatrixLayout::RowMajor);
    if (b == 3u) return MatA::Load(B3, byteOff, byteStride, MatrixLayout::RowMajor);
    return MatA::Load(B4, byteOff, byteStride, MatrixLayout::RowMajor);
}

[WaveSize(32)]
[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint h = gid.y;
    uint qBaseTok = gid.x * 64u;
    uint stride = H * 128u * 2u;
    uint hOff = h * 128u * 2u;
    const float scaleLog2 = 0.12751742848988276f;

    uint wid = WaveReadLaneFirst(tid / WaveGetLaneCount());
    uint lane = WaveGetLaneIndex();

    uint kvRow = tid >> 2;
    uint kvColU = (tid & 3u) * 16u;

    uint wqBase = qBaseTok + wid * 16u;
    uint myRow = lane >> 1;          // 0..15 (2 lanes per Q row)
    uint myC0  = (lane & 1u) * 8u;   // 0 or 8 within each 16-col block
    uint pBase = wid * (16u * 64u);
    uint rowOffP = pBase + myRow * 64u;

    MatA q[8];
    if (wqBase + 16u <= S) {
        uint qAddr = qOff + wqBase * stride + hOff;
        [unroll] for (uint ks = 0u; ks < 8u; ks++) q[ks] = LoadQMat(qBuf, qAddr + ks * 32u, stride);
    } else {
        // Safe tail load via gsP scratch (2 chunks of 64 cols)
        [unroll] for (uint halfD = 0u; halfD < 2u; halfD++) {
            uint qt = wqBase + myRow;
            if (qt < S) {
                uint qa = qOff + qt * stride + hOff + (halfD * 64u + myC0 * 4u) * 2u;
                // Each lane loads 32 fp16 = 4 uint4
                [unroll] for (uint blk = 0u; blk < 4u; blk++) {
                    uint4 qp = LoadB4(qBuf, qOff + qt * stride + hOff + (halfD * 64u + (lane & 1u) * 32u + blk * 8u) * 2u);
                    uint dst = rowOffP + (lane & 1u) * 32u + blk * 8u;
                    [unroll] for (uint j = 0u; j < 4u; j++) {
                        gsP[dst + j * 2u]      = asfloat16((uint16_t)(qp[j] & 0xFFFFu));
                        gsP[dst + j * 2u + 1u] = asfloat16((uint16_t)(qp[j] >> 16u));
                    }
                }
            } else {
                uint dst = rowOffP + (lane & 1u) * 32u;
                [unroll] for (uint j = 0u; j < 32u; j++) gsP[dst + j] = (float16_t)0.0h;
            }
            GroupMemoryBarrier();
            [unroll] for (uint ks = 0u; ks < 4u; ks++) {
                q[halfD * 4u + ks] = MatA::Load(gsP, pBase + ks * 16u, 64u, MatrixLayout::RowMajor);
            }
            GroupMemoryBarrier();
        }
    }

    float oReg[64];
    [unroll] for (uint i = 0u; i < 64u; i++) oReg[i] = 0.0f;
    float m0 = -1e30f, l0 = 0.0f;

    for (uint k0 = 0u; k0 < S; k0 += 64u) {
        [unroll] for (uint rs = 0u; rs < 2u; rs++) {
            uint rK = kvRow + rs * 32u;
            uint kTok = k0 + rK;
            uint dstU = rK * 64u + kvColU;
            if (kTok < S) {
                uint kAddr = kOff + kTok * stride + hOff + kvColU * 4u;
                [unroll] for (uint blk = 0u; blk < 4u; blk++) {
                    uint4 kp = LoadB4(kBuf, kAddr + blk * 16u);
                    gsKV[dstU + blk * 4u + 0u] = kp.x; gsKV[dstU + blk * 4u + 1u] = kp.y;
                    gsKV[dstU + blk * 4u + 2u] = kp.z; gsKV[dstU + blk * 4u + 3u] = kp.w;
                }
            } else {
                [unroll] for (uint j = 0u; j < 16u; j++) gsKV[dstU + j] = 0u;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        MatC s0 = MatC::Splat((float16_t)0.0h), s1 = MatC::Splat((float16_t)0.0h);
        MatC s2 = MatC::Splat((float16_t)0.0h), s3 = MatC::Splat((float16_t)0.0h);
        [unroll] for (uint ks = 0u; ks < 8u; ks++) {
            MatB b0 = MatB::Load(gsKV, 0u  * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b1 = MatB::Load(gsKV, 16u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b2 = MatB::Load(gsKV, 32u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b3 = MatB::Load(gsKV, 48u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            s0.MultiplyAccumulate(q[ks], b0); s1.MultiplyAccumulate(q[ks], b1);
            s2.MultiplyAccumulate(q[ks], b2); s3.MultiplyAccumulate(q[ks], b3);
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint rs = 0u; rs < 2u; rs++) {
            uint rV = kvRow + rs * 32u;
            uint vTok = k0 + rV;
            uint dstU = rV * 64u + kvColU;
            if (vTok < S) {
                uint vAddr = vOff + vTok * stride + hOff + kvColU * 4u;
                [unroll] for (uint blk = 0u; blk < 4u; blk++) {
                    uint4 vp = LoadB4(vBuf, vAddr + blk * 16u);
                    gsKV[dstU + blk * 4u + 0u] = vp.x; gsKV[dstU + blk * 4u + 1u] = vp.y;
                    gsKV[dstU + blk * 4u + 2u] = vp.z; gsKV[dstU + blk * 4u + 3u] = vp.w;
                }
            } else {
                [unroll] for (uint j = 0u; j < 16u; j++) gsKV[dstU + j] = 0u;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        uint kEnd = min(64u, S - k0);
        s0.Store(gsP, pBase +  0u, 64u, MatrixLayout::RowMajor);
        s1.Store(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
        s2.Store(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
        s3.Store(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();

        float sv[32]; float mLoc = -1e30f;
        [unroll] for (uint blk = 0u; blk < 4u; blk++) {
            uint cb = blk * 16u + myC0;
            [unroll] for (uint j = 0u; j < 8u; j++) {
                float v = (float)gsP[rowOffP + cb + j] * scaleLog2;
                sv[blk * 8u + j] = v;
                if (cb + j < kEnd) mLoc = max(mLoc, v);
            }
        }
        float mNew = max(m0, max(mLoc, WaveReadLaneAt(mLoc, lane ^ 1u)));
        float alpha = exp2(m0 - mNew);
        float lLoc = 0.0f;
        [unroll] for (uint blk = 0u; blk < 4u; blk++) {
            uint cb = blk * 16u + myC0;
            [unroll] for (uint j = 0u; j < 8u; j++) {
                float pv = (cb + j < kEnd) ? exp2(sv[blk * 8u + j] - mNew) : 0.0f;
                gsP[rowOffP + cb + j] = (float16_t)pv;
                lLoc += pv;
            }
        }
        l0 = l0 * alpha + lLoc + WaveReadLaneAt(lLoc, lane ^ 1u);
        m0 = mNew;
        GroupMemoryBarrier();

        MatA pArr[4];
        pArr[0] = MatA::Load(gsP, pBase +  0u, 64u, MatrixLayout::RowMajor);
        pArr[1] = MatA::Load(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
        pArr[2] = MatA::Load(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
        pArr[3] = MatA::Load(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);

        [unroll] for (uint hd = 0u; hd < 2u; hd++) {
            MatC o0 = MatC::Splat((float16_t)0.0h), o1 = MatC::Splat((float16_t)0.0h);
            MatC o2 = MatC::Splat((float16_t)0.0h), o3 = MatC::Splat((float16_t)0.0h);
            [unroll] for (uint ks = 0u; ks < 4u; ks++) {
                uint vr = (ks * 16u) * 128u + hd * 64u;
                o0.MultiplyAccumulate(pArr[ks], MatB::Load(gsKV, vr +  0u, 128u, MatrixLayout::RowMajor));
                o1.MultiplyAccumulate(pArr[ks], MatB::Load(gsKV, vr + 16u, 128u, MatrixLayout::RowMajor));
                o2.MultiplyAccumulate(pArr[ks], MatB::Load(gsKV, vr + 32u, 128u, MatrixLayout::RowMajor));
                o3.MultiplyAccumulate(pArr[ks], MatB::Load(gsKV, vr + 48u, 128u, MatrixLayout::RowMajor));
            }
            o0.Store(gsP, pBase +  0u, 64u, MatrixLayout::RowMajor);
            o1.Store(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
            o2.Store(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
            o3.Store(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint c = 0u; c < 4u; c++) {
                [unroll] for (uint j = 0u; j < 8u; j++) {
                    oReg[(hd * 4u + c) * 8u + j] = oReg[(hd * 4u + c) * 8u + j] * alpha + (float)gsP[rowOffP + c * 16u + myC0 + j];
                }
            }
            GroupMemoryBarrier();
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint qTok = wqBase + myRow;
    if (qTok < S) {
        float invL = 1.0f / max(l0, 1e-12f);
        uint outBase = oOff + qTok * stride + hOff;
        [unroll] for (uint cn = 0u; cn < 8u; cn++) {
            uint4 o4;
            [unroll] for (uint j = 0u; j < 4u; j++) {
                float a0 = clamp(oReg[cn * 8u + j * 2u]      * invL, -65504.0f, 65504.0f);
                float a1 = clamp(oReg[cn * 8u + j * 2u + 1u] * invL, -65504.0f, 65504.0f);
                o4[j] = f32tof16(a0) | (f32tof16(a1) << 16u);
            }
            StoreB4(oBuf, outBase + (cn * 16u + myC0) * 2u, o4);
        }
    }
}
