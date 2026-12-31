// OpenNR Klein Diffuser: SM 6.10 LinAlg Matrix (dx::linalg) FlashAttention-2
// BQ=128, BK=64, D=128, 1 band per wave (half GRF -> 2x occupancy on Arc B580!), 32 KB SLM
// Per-GPU #ifdef presets via gpu_presets.hlsli (Intel Wave16 / NVIDIA Wave32 / AMD Wave32)
#include <dx/linalg.h>
#include "gpu_presets.hlsli"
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

groupshared uint      gsKV[64 * 64]; // 16 KB (64 tokens x 128 fp16 = 64 x 64 uint)
groupshared float16_t gsP[128 * 64]; // 16 KB (16 waves x 8 rows x 64 cols)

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

#if GPU_WAVE_SIZE == 32u
[WaveSize(32)]
#endif
[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint h = gid.y;
    uint qBaseTok = gid.x * 128u;
    uint stride = H * 128u * 2u;
    uint hOff = h * 128u * 2u;
    const float scaleLog2 = 0.12751742848988276f;

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint lane = WaveGetLaneIndex();

    uint kvRow = tid >> 2;
    uint kvColU = (tid & 3u) * 16u;

#if GPU_WAVE_SIZE == 16u
    // Intel Arc Wave16: 16 waves x 8 Q-tokens = 128 Q-tokens per threadgroup!
    uint wqBase = qBaseTok + wid * 8u;

    MatA q0[8];
    if (wqBase + 8u <= S) {
        uint qAddr = qOff + wqBase * stride + hOff;
        [unroll] for (uint ks = 0; ks < 8u; ks++) q0[ks] = LoadQMat(qBuf, qAddr + ks * 32u, stride);
    } else {
        [unroll] for (uint ks = 0; ks < 8u; ks++) q0[ks] = MatA::Splat((float16_t)0.0h);
    }

    float oReg[64];
    [unroll] for (uint i = 0; i < 64u; i++) oReg[i] = 0.0f;
    float m0 = -1e30f, l0 = 0.0f;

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

        MatC s0 = MatC::Splat((float16_t)0.0h), s1 = MatC::Splat((float16_t)0.0h);
        MatC s2 = MatC::Splat((float16_t)0.0h), s3 = MatC::Splat((float16_t)0.0h);
        [unroll] for (uint ks = 0; ks < 8u; ks++) {
            MatB b0 = MatB::Load(gsKV, 0u  * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b1 = MatB::Load(gsKV, 16u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b2 = MatB::Load(gsKV, 32u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b3 = MatB::Load(gsKV, 48u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            s0.MultiplyAccumulate(q0[ks], b0); s1.MultiplyAccumulate(q0[ks], b1);
            s2.MultiplyAccumulate(q0[ks], b2); s3.MultiplyAccumulate(q0[ks], b3);
        }
        GroupMemoryBarrierWithGroupSync();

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

        uint kEnd = min(64u, S - k0);
        s0.Store(gsP, pBase +  0u, 64u, MatrixLayout::RowMajor);
        s1.Store(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
        s2.Store(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
        s3.Store(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();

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
        float alpha0 = exp2(m0 - mNew);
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
        GroupMemoryBarrierWithGroupSync();

        MatA pArr[4];
        pArr[0] = MatA::Load(gsP, pBase +  0u, 64u, MatrixLayout::RowMajor);
        pArr[1] = MatA::Load(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
        pArr[2] = MatA::Load(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
        pArr[3] = MatA::Load(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);

        [unroll] for (uint halfD = 0; halfD < 2u; halfD++) {
            uint cnBase = halfD * 4u;
            uint dCol = halfD * 64u;
            MatC o0 = MatC::Splat((float16_t)0.0h), o1 = MatC::Splat((float16_t)0.0h);
            MatC o2 = MatC::Splat((float16_t)0.0h), o3 = MatC::Splat((float16_t)0.0h);
            [unroll] for (uint ks = 0; ks < 4u; ks++) {
                uint vRowOff = (ks * 16u) * 128u + dCol;
                MatB v0 = MatB::Load(gsKV, vRowOff +  0u, 128u, MatrixLayout::RowMajor);
                MatB v1 = MatB::Load(gsKV, vRowOff + 16u, 128u, MatrixLayout::RowMajor);
                MatB v2 = MatB::Load(gsKV, vRowOff + 32u, 128u, MatrixLayout::RowMajor);
                MatB v3 = MatB::Load(gsKV, vRowOff + 48u, 128u, MatrixLayout::RowMajor);
                o0.MultiplyAccumulate(pArr[ks], v0); o1.MultiplyAccumulate(pArr[ks], v1);
                o2.MultiplyAccumulate(pArr[ks], v2); o3.MultiplyAccumulate(pArr[ks], v3);
            }
            o0.Store(gsP, pBase +  0u, 64u, MatrixLayout::RowMajor);
            o1.Store(gsP, pBase + 16u, 64u, MatrixLayout::RowMajor);
            o2.Store(gsP, pBase + 32u, 64u, MatrixLayout::RowMajor);
            o3.Store(gsP, pBase + 48u, 64u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint c = 0; c < 4u; c++) {
                [unroll] for (uint j = 0; j < 8u; j++) {
                    oReg[(cnBase + c) * 8u + j] = oReg[(cnBase + c) * 8u + j] * alpha0 + (float)gsP[rowOffP + c * 16u + myC0 + j];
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
#else
    // NVIDIA / AMD Wave32: 8 waves x 16 Q-tokens = 128 Q-tokens per threadgroup!
    uint wqBase0 = qBaseTok + wid * 16u;
    uint wqBase1 = wqBase0 + 8u;
    uint myRow = lane >> 2;
    uint myC0  = (lane & 3u) * 4u;
    uint pBase = wid * (8u * 64u);
    uint rowOffP = pBase + myRow * 64u;

    MatA q0[8], q1[8];
    if (wqBase0 + 8u <= S) { [unroll] for (uint ks = 0; ks < 8u; ks++) q0[ks] = LoadQMat(qBuf, qOff + wqBase0 * stride + hOff + ks * 32u, stride); }
    else { [unroll] for (uint ks = 0; ks < 8u; ks++) q0[ks] = MatA::Splat((float16_t)0.0h); }
    if (wqBase1 + 8u <= S) { [unroll] for (uint ks = 0; ks < 8u; ks++) q1[ks] = LoadQMat(qBuf, qOff + wqBase1 * stride + hOff + ks * 32u, stride); }
    else { [unroll] for (uint ks = 0; ks < 8u; ks++) q1[ks] = MatA::Splat((float16_t)0.0h); }
    float oReg0[32], oReg1[32];
    [unroll] for (uint i = 0; i < 32u; i++) { oReg0[i] = 0.0f; oReg1[i] = 0.0f; }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;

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
        } else { [unroll] for (uint j = 0; j < 16u; j++) gsKV[dstU + j] = 0u; }
        GroupMemoryBarrierWithGroupSync();

        MatC s00=MatC::Splat((float16_t)0.0h), s01=MatC::Splat((float16_t)0.0h), s02=MatC::Splat((float16_t)0.0h), s03=MatC::Splat((float16_t)0.0h);
        MatC s10=MatC::Splat((float16_t)0.0h), s11=MatC::Splat((float16_t)0.0h), s12=MatC::Splat((float16_t)0.0h), s13=MatC::Splat((float16_t)0.0h);
        [unroll] for (uint ks = 0; ks < 8u; ks++) {
            MatB b0 = MatB::Load(gsKV, 0u  * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b1 = MatB::Load(gsKV, 16u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b2 = MatB::Load(gsKV, 32u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            MatB b3 = MatB::Load(gsKV, 48u * 128u + ks * 16u, 128u, MatrixLayout::ColMajor);
            s00.MultiplyAccumulate(q0[ks], b0); s01.MultiplyAccumulate(q0[ks], b1); s02.MultiplyAccumulate(q0[ks], b2); s03.MultiplyAccumulate(q0[ks], b3);
            s10.MultiplyAccumulate(q1[ks], b0); s11.MultiplyAccumulate(q1[ks], b1); s12.MultiplyAccumulate(q1[ks], b2); s13.MultiplyAccumulate(q1[ks], b3);
        }
        GroupMemoryBarrierWithGroupSync();

        if (kTok < S) {
            uint vAddr = vOff + kTok * stride + hOff + kvColU * 4u;
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint4 vp = LoadB4(vBuf, vAddr + blk * 16u);
                gsKV[dstU + blk * 4u + 0u] = vp.x; gsKV[dstU + blk * 4u + 1u] = vp.y;
                gsKV[dstU + blk * 4u + 2u] = vp.z; gsKV[dstU + blk * 4u + 3u] = vp.w;
            }
        } else { [unroll] for (uint j = 0; j < 16u; j++) gsKV[dstU + j] = 0u; }
        GroupMemoryBarrierWithGroupSync();

        uint kEnd = min(64u, S - k0);
        // Band 0 & Band 1
        [unroll] for (uint band = 0; band < 2u; band++) {
            if (band == 0u) {
                s00.Store(gsP, pBase+0u, 64u, MatrixLayout::RowMajor); s01.Store(gsP, pBase+16u, 64u, MatrixLayout::RowMajor);
                s02.Store(gsP, pBase+32u, 64u, MatrixLayout::RowMajor); s03.Store(gsP, pBase+48u, 64u, MatrixLayout::RowMajor);
            } else {
                s10.Store(gsP, pBase+0u, 64u, MatrixLayout::RowMajor); s11.Store(gsP, pBase+16u, 64u, MatrixLayout::RowMajor);
                s12.Store(gsP, pBase+32u, 64u, MatrixLayout::RowMajor); s13.Store(gsP, pBase+48u, 64u, MatrixLayout::RowMajor);
            }
            GroupMemoryBarrier();
            float sv[16]; float mLoc = -1e30f;
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint cb = blk * 16u + myC0;
                [unroll] for (uint j = 0; j < 4u; j++) { float v = (float)gsP[rowOffP + cb + j] * scaleLog2; sv[blk*4u+j] = v; if (cb + j < kEnd) mLoc = max(mLoc, v); }
            }
            mLoc = max(mLoc, WaveReadLaneAt(mLoc, lane ^ 1u));
            mLoc = max(mLoc, WaveReadLaneAt(mLoc, lane ^ 2u));
            float mPrev = (band == 0u) ? m0 : m1;
            float mNew = max(mPrev, mLoc); float alpha = exp2(mPrev - mNew); float lLoc = 0.0f;
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint cb = blk * 16u + myC0;
                [unroll] for (uint j = 0; j < 4u; j++) { float pv = (cb + j < kEnd) ? exp2(sv[blk*4u+j] - mNew) : 0.0f; gsP[rowOffP + cb + j] = (float16_t)pv; lLoc += pv; }
            }
            lLoc += WaveReadLaneAt(lLoc, lane ^ 1u); lLoc += WaveReadLaneAt(lLoc, lane ^ 2u);
            if (band == 0u) { m0 = mNew; l0 = l0 * alpha + lLoc; } else { m1 = mNew; l1 = l1 * alpha + lLoc; }
            GroupMemoryBarrier();
            MatA pArr[4];
            pArr[0] = MatA::Load(gsP, pBase+0u, 64u, MatrixLayout::RowMajor);
            pArr[1] = MatA::Load(gsP, pBase+16u, 64u, MatrixLayout::RowMajor);
            pArr[2] = MatA::Load(gsP, pBase+32u, 64u, MatrixLayout::RowMajor);
            pArr[3] = MatA::Load(gsP, pBase+48u, 64u, MatrixLayout::RowMajor);
            [unroll] for (uint hd = 0; hd < 2u; hd++) {
                MatC o0=MatC::Splat((float16_t)0.0h), o1=MatC::Splat((float16_t)0.0h), o2=MatC::Splat((float16_t)0.0h), o3=MatC::Splat((float16_t)0.0h);
                [unroll] for (uint ks = 0; ks < 4u; ks++) {
                    uint vr = (ks*16u)*128u + hd*64u;
                    o0.MultiplyAccumulate(pArr[ks], MatB::Load(gsKV, vr+0u, 128u, MatrixLayout::RowMajor));
                    o1.MultiplyAccumulate(pArr[ks], MatB::Load(gsKV, vr+16u, 128u, MatrixLayout::RowMajor));
                    o2.MultiplyAccumulate(pArr[ks], MatB::Load(gsKV, vr+32u, 128u, MatrixLayout::RowMajor));
                    o3.MultiplyAccumulate(pArr[ks], MatB::Load(gsKV, vr+48u, 128u, MatrixLayout::RowMajor));
                }
                o0.Store(gsP, pBase+0u, 64u, MatrixLayout::RowMajor); o1.Store(gsP, pBase+16u, 64u, MatrixLayout::RowMajor);
                o2.Store(gsP, pBase+32u, 64u, MatrixLayout::RowMajor); o3.Store(gsP, pBase+48u, 64u, MatrixLayout::RowMajor);
                GroupMemoryBarrier();
                if (band == 0u) {
                    [unroll] for (uint c = 0; c < 4u; c++) [unroll] for (uint j = 0; j < 4u; j++) oReg0[(hd*4u+c)*4u+j] = oReg0[(hd*4u+c)*4u+j]*alpha + (float)gsP[rowOffP+c*16u+myC0+j];
                } else {
                    [unroll] for (uint c = 0; c < 4u; c++) [unroll] for (uint j = 0; j < 4u; j++) oReg1[(hd*4u+c)*4u+j] = oReg1[(hd*4u+c)*4u+j]*alpha + (float)gsP[rowOffP+c*16u+myC0+j];
                }
                GroupMemoryBarrier();
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }
    [unroll] for (uint band = 0; band < 2u; band++) {
        uint qTok = ((band == 0u) ? wqBase0 : wqBase1) + myRow;
        if (qTok < S) {
            float invL = 1.0f / max((band == 0u) ? l0 : l1, 1e-12f);
            uint outBase = oOff + qTok * stride + hOff;
            [unroll] for (uint cn = 0; cn < 8u; cn++) {
                float r0 = (band==0u)?oReg0[cn*4u+0u]:oReg1[cn*4u+0u];
                float r1 = (band==0u)?oReg0[cn*4u+1u]:oReg1[cn*4u+1u];
                float r2 = (band==0u)?oReg0[cn*4u+2u]:oReg1[cn*4u+2u];
                float r3 = (band==0u)?oReg0[cn*4u+3u]:oReg1[cn*4u+3u];
                uint2 o2;
                o2.x = f32tof16(clamp(r0*invL, -65504.0f, 65504.0f)) | (f32tof16(clamp(r1*invL, -65504.0f, 65504.0f)) << 16u);
                o2.y = f32tof16(clamp(r2*invL, -65504.0f, 65504.0f)) | (f32tof16(clamp(r3*invL, -65504.0f, 65504.0f)) << 16u);
                uint addr = outBase + (cn * 16u + myC0) * 2u;
                if(oBuf==0)B0.Store2(addr,o2); else if(oBuf==1)B1.Store2(addr,o2); else if(oBuf==2)B2.Store2(addr,o2); else if(oBuf==3)B3.Store2(addr,o2); else B4.Store2(addr,o2);
            }
        }
    }
#endif
}
