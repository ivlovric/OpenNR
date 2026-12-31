// OpenNR Klein Diffuser: SM 6.10 LinAlg Matrix (dx::linalg) INT8 Q/K/V FlashAttention-2 (SageAttention-style)
// BQ=128, BK=64, D=128, head-major [H, S, 128] INT8 Q/K/V, 24.25 KB SLM (gsC reused for S/P/O, 2-tile batched store)
// Softmax & O accumulation in FP32 with vScale folded into P before INT8 P*V.
// Per-GPU #ifdef presets via gpu_presets.hlsli (Intel Wave16 / NVIDIA Wave32 / AMD Wave32)
#include <dx/linalg.h>
#include "gpu_presets.hlsli"
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint S, H;
    uint qOff, kOff, vOff, oBuf;
    uint oOff, qScOff, kScOff, vScOff;
    uint pad[6];
};

RWByteAddressBuffer B0 : register(u0); // INT8 Q/K/V + FP32 qSc/kSc/vSc
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4); // FP16 output O [S, H, 128]

void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }
void StoreB2(uint b, uint o, uint2 v) { if(b==0)B0.Store2(o,v); else if(b==1)B1.Store2(o,v); else if(b==2)B2.Store2(o,v); else if(b==3)B3.Store2(o,v); else B4.Store2(o,v); }

// SLM: gsKV (8 KB) + gsC (16 KB, reused for S_i32, P_i8, O_i32) + gsKSc (0.25 KB) = 24.25 KB!
groupshared uint  gsKV[64 * 32];     // 64 tokens x 128 int8
groupshared int   gsC[16 * 8 * 32];  // 16 waves x 8 rows x 32 cols int32 (also holds 128x64 int8 P in first 8 KB)
groupshared float gsKSc[64];

using MatA = Matrix<ComponentType::I8,  8, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8, 32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

#if GPU_WAVE_SIZE == 32u
[WaveSize(32)]
#endif
[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint h = gid.y;
    uint qBaseTok = gid.x * 128u;
    uint outStride = H * 128u * 2u;
    uint outHOff = h * 128u * 2u;
    const float scaleLog2 = 0.12751742848988276f;

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint lane = WaveGetLaneIndex();

    uint kvRow  = tid >> 2;         // 0..63
    uint kvColU = (tid & 3u) * 8u;  // 0, 8, 16, 24 uints
    uint hTokBase = h * S;

#if GPU_WAVE_SIZE == 16u
    // Intel Arc Wave16: 16 waves x 8 Q-tokens = 128 Q-tokens per threadgroup!
    uint wqBase = qBaseTok + wid * 8u;

    MatA q0[4];
    if (wqBase + 8u <= S) {
        uint qAddr = qOff + (hTokBase + wqBase) * 128u;
        [unroll] for (uint ks = 0; ks < 4u; ks++) {
            q0[ks] = MatA::Load(B0, qAddr + ks * 32u, 128u, MatrixLayout::RowMajor);
        }
    } else {
        [unroll] for (uint ks = 0; ks < 4u; ks++) q0[ks] = MatA::Splat(0);
    }

    float oReg[64];
    [unroll] for (uint i = 0; i < 64u; i++) oReg[i] = 0.0f;
    float m0 = -1e30f, l0 = 0.0f;

    uint myRow = lane >> 1;          // 0..7
    uint myC0  = (lane & 1u) * 8u;   // 0 or 8
    uint qTok = wqBase + myRow;
    float myQSc = (qTok < S) ? (asfloat(B0.Load(qScOff + (hTokBase + qTok) * 4u)) * scaleLog2) : 0.0f;
    uint cBase = wid * (8u * 32u);
    uint pBaseI = wid * (8u * 16u);  // 8 rows x 16 ints (64 int8) inside first 8 KB of gsC

    for (uint k0 = 0; k0 < S; k0 += 64u) {
        uint kTok = k0 + kvRow;
        uint dstU = kvRow * 32u + kvColU;
        if (kTok < S) {
            uint kAddr = kOff + (hTokBase + kTok) * 128u + kvColU * 4u;
            uint4 kp0 = B0.Load4(kAddr);
            uint4 kp1 = B0.Load4(kAddr + 16u);
            gsKV[dstU + 0u] = kp0.x; gsKV[dstU + 1u] = kp0.y; gsKV[dstU + 2u] = kp0.z; gsKV[dstU + 3u] = kp0.w;
            gsKV[dstU + 4u] = kp1.x; gsKV[dstU + 5u] = kp1.y; gsKV[dstU + 6u] = kp1.z; gsKV[dstU + 7u] = kp1.w;
        } else {
            [unroll] for (uint j = 0; j < 8u; j++) gsKV[dstU + j] = 0u;
        }
        if (tid < 64u) {
            uint kt = k0 + tid;
            gsKSc[tid] = (kt < S) ? asfloat(B0.Load(kScOff + (hTokBase + kt) * 4u)) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        MatC s0 = MatC::Splat(0), s1 = MatC::Splat(0), s2 = MatC::Splat(0), s3 = MatC::Splat(0);
        [unroll] for (uint ks = 0; ks < 4u; ks++) {
            MatB b0 = MatB::Load(gsKV, 0u  * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            MatB b1 = MatB::Load(gsKV, 16u * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            MatB b2 = MatB::Load(gsKV, 32u * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            MatB b3 = MatB::Load(gsKV, 48u * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            s0.MultiplyAccumulate(q0[ks], b0); s1.MultiplyAccumulate(q0[ks], b1);
            s2.MultiplyAccumulate(q0[ks], b2); s3.MultiplyAccumulate(q0[ks], b3);
        }

        uint kEnd = min(64u, S - k0);
        float sv[32];
        float mLoc = -1e30f;
        uint rOff = cBase + myRow * 32u + myC0;

        s0.Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
        s1.Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        [unroll] for (uint j = 0; j < 8u; j++) {
            float v0 = (float)gsC[rOff +  0u + j] * myQSc * gsKSc[ 0u + myC0 + j];
            float v1 = (float)gsC[rOff + 16u + j] * myQSc * gsKSc[16u + myC0 + j];
            sv[ 0u + j] = v0; sv[ 8u + j] = v1;
            if ( 0u + myC0 + j < kEnd) mLoc = max(mLoc, v0);
            if (16u + myC0 + j < kEnd) mLoc = max(mLoc, v1);
        }
        GroupMemoryBarrier();

        s2.Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
        s3.Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();
        [unroll] for (uint j = 0; j < 8u; j++) {
            float v2 = (float)gsC[rOff +  0u + j] * myQSc * gsKSc[32u + myC0 + j];
            float v3 = (float)gsC[rOff + 16u + j] * myQSc * gsKSc[48u + myC0 + j];
            sv[16u + j] = v2; sv[24u + j] = v3;
            if (32u + myC0 + j < kEnd) mLoc = max(mLoc, v2);
            if (48u + myC0 + j < kEnd) mLoc = max(mLoc, v3);
        }
        GroupMemoryBarrierWithGroupSync();

        if (kTok < S) {
            uint vAddr = vOff + (hTokBase + kTok) * 128u + kvColU * 4u;
            uint4 vp0 = B0.Load4(vAddr);
            uint4 vp1 = B0.Load4(vAddr + 16u);
            gsKV[dstU + 0u] = vp0.x; gsKV[dstU + 1u] = vp0.y; gsKV[dstU + 2u] = vp0.z; gsKV[dstU + 3u] = vp0.w;
            gsKV[dstU + 4u] = vp1.x; gsKV[dstU + 5u] = vp1.y; gsKV[dstU + 6u] = vp1.z; gsKV[dstU + 7u] = vp1.w;
        } else {
            [unroll] for (uint j = 0; j < 8u; j++) gsKV[dstU + j] = 0u;
        }
        if (tid < 64u) {
            uint kt = k0 + tid;
            gsKSc[tid] = (kt < S) ? asfloat(B0.Load(vScOff + (hTokBase + kt) * 4u)) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        float mNew = max(m0, max(mLoc, WaveReadLaneAt(mLoc, lane ^ 1u)));
        float alpha0 = exp2(m0 - mNew);
        float lLoc = 0.0f;
        float pvs[32];
        float pMaxLoc = 0.0f;
        [unroll] for (uint blk = 0; blk < 4u; blk++) {
            uint colBase = blk * 16u + myC0;
            [unroll] for (uint j = 0; j < 8u; j++) {
                float pv = (colBase + j < kEnd) ? exp2(sv[blk * 8u + j] - mNew) : 0.0f;
                lLoc += pv;
                float ps = pv * gsKSc[colBase + j];
                pvs[blk * 8u + j] = ps;
                pMaxLoc = max(pMaxLoc, ps);
            }
        }
        float pRowMax = max(pMaxLoc, WaveReadLaneAt(pMaxLoc, lane ^ 1u));
        float pSc = max(pRowMax / 127.0f, 1e-12f);
        float invPSc = 1.0f / pSc;
        uint pRowI = pBaseI + myRow * 16u + (lane & 1u) * 2u;
        [unroll] for (uint blk = 0; blk < 4u; blk++) {
            uint u0 = (uint)clamp((int)round(pvs[blk * 8u + 0u] * invPSc), 0, 127)
                   | ((uint)clamp((int)round(pvs[blk * 8u + 1u] * invPSc), 0, 127) << 8u)
                   | ((uint)clamp((int)round(pvs[blk * 8u + 2u] * invPSc), 0, 127) << 16u)
                   | ((uint)clamp((int)round(pvs[blk * 8u + 3u] * invPSc), 0, 127) << 24u);
            uint u1 = (uint)clamp((int)round(pvs[blk * 8u + 4u] * invPSc), 0, 127)
                   | ((uint)clamp((int)round(pvs[blk * 8u + 5u] * invPSc), 0, 127) << 8u)
                   | ((uint)clamp((int)round(pvs[blk * 8u + 6u] * invPSc), 0, 127) << 16u)
                   | ((uint)clamp((int)round(pvs[blk * 8u + 7u] * invPSc), 0, 127) << 24u);
            gsC[pRowI + blk * 4u + 0u] = (int)u0;
            gsC[pRowI + blk * 4u + 1u] = (int)u1;
        }
        m0 = mNew;
        l0 = l0 * alpha0 + (lLoc + WaveReadLaneAt(lLoc, lane ^ 1u));
        GroupMemoryBarrier();

        MatA p0 = MatA::Load(gsC, (pBaseI * 4u) +  0u, 64u, MatrixLayout::RowMajor);
        MatA p1 = MatA::Load(gsC, (pBaseI * 4u) + 32u, 64u, MatrixLayout::RowMajor);
        GroupMemoryBarrierWithGroupSync(); // wait for all waves to finish reading P from first 8 KB of gsC

        [unroll] for (uint halfD = 0; halfD < 2u; halfD++) {
            uint cnBase = halfD * 4u;
            uint dCol = halfD * 64u;
            MatC o0 = MatC::Splat(0), o1 = MatC::Splat(0), o2 = MatC::Splat(0), o3 = MatC::Splat(0);
            [unroll] for (uint ks = 0; ks < 2u; ks++) {
                uint vRowOff = (ks * 32u) * 128u + dCol;
                MatB v0 = MatB::Load(gsKV, vRowOff +  0u, 128u, MatrixLayout::RowMajor);
                MatB v1 = MatB::Load(gsKV, vRowOff + 16u, 128u, MatrixLayout::RowMajor);
                MatB v2 = MatB::Load(gsKV, vRowOff + 32u, 128u, MatrixLayout::RowMajor);
                MatB v3 = MatB::Load(gsKV, vRowOff + 48u, 128u, MatrixLayout::RowMajor);
                if (ks == 0u) {
                    o0.MultiplyAccumulate(p0, v0); o1.MultiplyAccumulate(p0, v1);
                    o2.MultiplyAccumulate(p0, v2); o3.MultiplyAccumulate(p0, v3);
                } else {
                    o0.MultiplyAccumulate(p1, v0); o1.MultiplyAccumulate(p1, v1);
                    o2.MultiplyAccumulate(p1, v2); o3.MultiplyAccumulate(p1, v3);
                }
            }
            o0.Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
            o1.Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0; j < 8u; j++) {
                oReg[(cnBase + 0u) * 8u + j] = oReg[(cnBase + 0u) * 8u + j] * alpha0 + (float)gsC[rOff +  0u + j] * pSc;
                oReg[(cnBase + 1u) * 8u + j] = oReg[(cnBase + 1u) * 8u + j] * alpha0 + (float)gsC[rOff + 16u + j] * pSc;
            }
            GroupMemoryBarrier();

            o2.Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
            o3.Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0; j < 8u; j++) {
                oReg[(cnBase + 2u) * 8u + j] = oReg[(cnBase + 2u) * 8u + j] * alpha0 + (float)gsC[rOff +  0u + j] * pSc;
                oReg[(cnBase + 3u) * 8u + j] = oReg[(cnBase + 3u) * 8u + j] * alpha0 + (float)gsC[rOff + 16u + j] * pSc;
            }
            GroupMemoryBarrier();
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (qTok < S) {
        float invL = 1.0f / max(l0, 1e-12f);
        uint outBase = oOff + qTok * outStride + outHOff;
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
    float myQSc0 = (wqBase0 + myRow < S) ? (asfloat(B0.Load(qScOff + (hTokBase + wqBase0 + myRow) * 4u)) * scaleLog2) : 0.0f;
    float myQSc1 = (wqBase1 + myRow < S) ? (asfloat(B0.Load(qScOff + (hTokBase + wqBase1 + myRow) * 4u)) * scaleLog2) : 0.0f;
    uint cBase = wid * (8u * 32u);
    uint pBaseI = wid * (16u * 16u);

    MatA q0[4], q1[4];
    if (wqBase0 + 8u <= S) { [unroll] for (uint ks = 0; ks < 4u; ks++) q0[ks] = MatA::Load(B0, qOff + (hTokBase + wqBase0) * 128u + ks * 32u, 128u, MatrixLayout::RowMajor); }
    else { [unroll] for (uint ks = 0; ks < 4u; ks++) q0[ks] = MatA::Splat(0); }
    if (wqBase1 + 8u <= S) { [unroll] for (uint ks = 0; ks < 4u; ks++) q1[ks] = MatA::Load(B0, qOff + (hTokBase + wqBase1) * 128u + ks * 32u, 128u, MatrixLayout::RowMajor); }
    else { [unroll] for (uint ks = 0; ks < 4u; ks++) q1[ks] = MatA::Splat(0); }

    float oReg0[32], oReg1[32];
    [unroll] for (uint i = 0; i < 32u; i++) { oReg0[i] = 0.0f; oReg1[i] = 0.0f; }
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;

    for (uint k0 = 0; k0 < S; k0 += 64u) {
        uint kTok = k0 + kvRow;
        uint dstU = kvRow * 32u + kvColU;
        if (kTok < S) {
            uint kAddr = kOff + (hTokBase + kTok) * 128u + kvColU * 4u;
            uint4 kp0 = B0.Load4(kAddr);
            uint4 kp1 = B0.Load4(kAddr + 16u);
            gsKV[dstU + 0u] = kp0.x; gsKV[dstU + 1u] = kp0.y; gsKV[dstU + 2u] = kp0.z; gsKV[dstU + 3u] = kp0.w;
            gsKV[dstU + 4u] = kp1.x; gsKV[dstU + 5u] = kp1.y; gsKV[dstU + 6u] = kp1.z; gsKV[dstU + 7u] = kp1.w;
        } else {
            [unroll] for (uint j = 0; j < 8u; j++) gsKV[dstU + j] = 0u;
        }
        if (tid < 64u) {
            uint kt = k0 + tid;
            gsKSc[tid] = (kt < S) ? asfloat(B0.Load(kScOff + (hTokBase + kt) * 4u)) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        MatC s0[4], s1[4];
        [unroll] for (uint b = 0; b < 4u; b++) { s0[b] = MatC::Splat(0); s1[b] = MatC::Splat(0); }
        [unroll] for (uint ks = 0; ks < 4u; ks++) {
            MatB b0 = MatB::Load(gsKV, 0u  * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            MatB b1 = MatB::Load(gsKV, 16u * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            MatB b2 = MatB::Load(gsKV, 32u * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            MatB b3 = MatB::Load(gsKV, 48u * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            s0[0].MultiplyAccumulate(q0[ks], b0); s0[1].MultiplyAccumulate(q0[ks], b1);
            s0[2].MultiplyAccumulate(q0[ks], b2); s0[3].MultiplyAccumulate(q0[ks], b3);
            s1[0].MultiplyAccumulate(q1[ks], b0); s1[1].MultiplyAccumulate(q1[ks], b1);
            s1[2].MultiplyAccumulate(q1[ks], b2); s1[3].MultiplyAccumulate(q1[ks], b3);
        }

        uint kEnd = min(64u, S - k0);
        float sv0[16], sv1[16];
        float mLoc0 = -1e30f, mLoc1 = -1e30f;
        uint rOff = cBase + myRow * 32u + myC0;
        [unroll] for (uint p = 0; p < 2u; p++) {
            s0[p*2u+0u].Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
            s0[p*2u+1u].Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0; j < 4u; j++) {
                float v0 = (float)gsC[rOff +  0u + j] * myQSc0 * gsKSc[(p*2u+0u)*16u + myC0 + j];
                float v1 = (float)gsC[rOff + 16u + j] * myQSc0 * gsKSc[(p*2u+1u)*16u + myC0 + j];
                sv0[(p*2u+0u)*4u+j] = v0; sv0[(p*2u+1u)*4u+j] = v1;
                if ((p*2u+0u)*16u + myC0 + j < kEnd) mLoc0 = max(mLoc0, v0);
                if ((p*2u+1u)*16u + myC0 + j < kEnd) mLoc0 = max(mLoc0, v1);
            }
            GroupMemoryBarrier();
            s1[p*2u+0u].Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
            s1[p*2u+1u].Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0; j < 4u; j++) {
                float v0 = (float)gsC[rOff +  0u + j] * myQSc1 * gsKSc[(p*2u+0u)*16u + myC0 + j];
                float v1 = (float)gsC[rOff + 16u + j] * myQSc1 * gsKSc[(p*2u+1u)*16u + myC0 + j];
                sv1[(p*2u+0u)*4u+j] = v0; sv1[(p*2u+1u)*4u+j] = v1;
                if ((p*2u+0u)*16u + myC0 + j < kEnd) mLoc1 = max(mLoc1, v0);
                if ((p*2u+1u)*16u + myC0 + j < kEnd) mLoc1 = max(mLoc1, v1);
            }
            GroupMemoryBarrier();
        }
        GroupMemoryBarrierWithGroupSync();

        if (kTok < S) {
            uint vAddr = vOff + (hTokBase + kTok) * 128u + kvColU * 4u;
            uint4 vp0 = B0.Load4(vAddr);
            uint4 vp1 = B0.Load4(vAddr + 16u);
            gsKV[dstU + 0u] = vp0.x; gsKV[dstU + 1u] = vp0.y; gsKV[dstU + 2u] = vp0.z; gsKV[dstU + 3u] = vp0.w;
            gsKV[dstU + 4u] = vp1.x; gsKV[dstU + 5u] = vp1.y; gsKV[dstU + 6u] = vp1.z; gsKV[dstU + 7u] = vp1.w;
        } else {
            [unroll] for (uint j = 0; j < 8u; j++) gsKV[dstU + j] = 0u;
        }
        if (tid < 64u) {
            uint kt = k0 + tid;
            gsKSc[tid] = (kt < S) ? asfloat(B0.Load(vScOff + (hTokBase + kt) * 4u)) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint band = 0; band < 2u; band++) {
            float ml = (band == 0u) ? mLoc0 : mLoc1;
            ml = max(ml, WaveReadLaneAt(ml, lane ^ 1u));
            ml = max(ml, WaveReadLaneAt(ml, lane ^ 2u));
            float mOld = (band == 0u) ? m0 : m1;
            float mNew = max(mOld, ml);
            float alpha = exp2(mOld - mNew);
            float lLoc = 0.0f, pMaxLoc = 0.0f;
            float pvs[16];
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint colBase = blk * 16u + myC0;
                [unroll] for (uint j = 0; j < 4u; j++) {
                    float sVal = (band == 0u) ? sv0[blk * 4u + j] : sv1[blk * 4u + j];
                    float pv = (colBase + j < kEnd) ? exp2(sVal - mNew) : 0.0f;
                    lLoc += pv;
                    float ps = pv * gsKSc[colBase + j];
                    pvs[blk * 4u + j] = ps;
                    pMaxLoc = max(pMaxLoc, ps);
                }
            }
            lLoc += WaveReadLaneAt(lLoc, lane ^ 1u);
            lLoc += WaveReadLaneAt(lLoc, lane ^ 2u);
            pMaxLoc = max(pMaxLoc, WaveReadLaneAt(pMaxLoc, lane ^ 1u));
            pMaxLoc = max(pMaxLoc, WaveReadLaneAt(pMaxLoc, lane ^ 2u));
            float pSc = max(pMaxLoc / 127.0f, 1e-12f);
            float invPSc = 1.0f / pSc;
            uint pRowI = cBase + myRow * 16u + (lane & 3u);
            [unroll] for (uint blk = 0; blk < 4u; blk++) {
                uint u0 = (uint)clamp((int)round(pvs[blk * 4u + 0u] * invPSc), 0, 127)
                       | ((uint)clamp((int)round(pvs[blk * 4u + 1u] * invPSc), 0, 127) << 8u)
                       | ((uint)clamp((int)round(pvs[blk * 4u + 2u] * invPSc), 0, 127) << 16u)
                       | ((uint)clamp((int)round(pvs[blk * 4u + 3u] * invPSc), 0, 127) << 24u);
                gsC[pRowI + blk * 4u] = (int)u0;
            }
            if (band == 0u) { m0 = mNew; l0 = l0 * alpha + lLoc; }
            else            { m1 = mNew; l1 = l1 * alpha + lLoc; }
            GroupMemoryBarrier();

            MatA p0 = MatA::Load(gsC, (cBase * 4u) +  0u, 64u, MatrixLayout::RowMajor);
            MatA p1 = MatA::Load(gsC, (cBase * 4u) + 32u, 64u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();

            [unroll] for (uint halfD = 0; halfD < 2u; halfD++) {
                uint dCol = halfD * 64u;
                MatC o0 = MatC::Splat(0), o1 = MatC::Splat(0), o2 = MatC::Splat(0), o3 = MatC::Splat(0);
                [unroll] for (uint ks = 0; ks < 2u; ks++) {
                    uint vRowOff = (ks * 32u) * 128u + dCol;
                    MatB v0 = MatB::Load(gsKV, vRowOff +  0u, 128u, MatrixLayout::RowMajor);
                    MatB v1 = MatB::Load(gsKV, vRowOff + 16u, 128u, MatrixLayout::RowMajor);
                    MatB v2 = MatB::Load(gsKV, vRowOff + 32u, 128u, MatrixLayout::RowMajor);
                    MatB v3 = MatB::Load(gsKV, vRowOff + 48u, 128u, MatrixLayout::RowMajor);
                    if (ks == 0u) { o0.MultiplyAccumulate(p0, v0); o1.MultiplyAccumulate(p0, v1); o2.MultiplyAccumulate(p0, v2); o3.MultiplyAccumulate(p0, v3); }
                    else          { o0.MultiplyAccumulate(p1, v0); o1.MultiplyAccumulate(p1, v1); o2.MultiplyAccumulate(p1, v2); o3.MultiplyAccumulate(p1, v3); }
                }
                o0.Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
                o1.Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
                GroupMemoryBarrier();
                if (band == 0u) {
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        oReg0[(halfD*4u+0u)*4u+j] = oReg0[(halfD*4u+0u)*4u+j] * alpha + (float)gsC[rOff +  0u + j] * pSc;
                        oReg0[(halfD*4u+1u)*4u+j] = oReg0[(halfD*4u+1u)*4u+j] * alpha + (float)gsC[rOff + 16u + j] * pSc;
                    }
                } else {
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        oReg1[(halfD*4u+0u)*4u+j] = oReg1[(halfD*4u+0u)*4u+j] * alpha + (float)gsC[rOff +  0u + j] * pSc;
                        oReg1[(halfD*4u+1u)*4u+j] = oReg1[(halfD*4u+1u)*4u+j] * alpha + (float)gsC[rOff + 16u + j] * pSc;
                    }
                }
                GroupMemoryBarrier();

                o2.Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
                o3.Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
                GroupMemoryBarrier();
                if (band == 0u) {
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        oReg0[(halfD*4u+2u)*4u+j] = oReg0[(halfD*4u+2u)*4u+j] * alpha + (float)gsC[rOff +  0u + j] * pSc;
                        oReg0[(halfD*4u+3u)*4u+j] = oReg0[(halfD*4u+3u)*4u+j] * alpha + (float)gsC[rOff + 16u + j] * pSc;
                    }
                } else {
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        oReg1[(halfD*4u+2u)*4u+j] = oReg1[(halfD*4u+2u)*4u+j] * alpha + (float)gsC[rOff +  0u + j] * pSc;
                        oReg1[(halfD*4u+3u)*4u+j] = oReg1[(halfD*4u+3u)*4u+j] * alpha + (float)gsC[rOff + 16u + j] * pSc;
                    }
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
            uint outBase = oOff + qTok * outStride + outHOff;
            [unroll] for (uint cn = 0; cn < 8u; cn++) {
                float r0 = (band==0u)?oReg0[cn*4u+0u]:oReg1[cn*4u+0u];
                float r1 = (band==0u)?oReg0[cn*4u+1u]:oReg1[cn*4u+1u];
                float r2 = (band==0u)?oReg0[cn*4u+2u]:oReg1[cn*4u+2u];
                float r3 = (band==0u)?oReg0[cn*4u+3u]:oReg1[cn*4u+3u];
                uint2 o2;
                o2.x = f32tof16(clamp(r0*invL, -65504.0f, 65504.0f)) | (f32tof16(clamp(r1*invL, -65504.0f, 65504.0f)) << 16u);
                o2.y = f32tof16(clamp(r2*invL, -65504.0f, 65504.0f)) | (f32tof16(clamp(r3*invL, -65504.0f, 65504.0f)) << 16u);
                StoreB2(oBuf, outBase + (cn * 16u + myC0) * 2u, o2);
            }
        }
    }
#endif
}
