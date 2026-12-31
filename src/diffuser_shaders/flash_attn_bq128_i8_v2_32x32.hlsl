// OpenNR Klein Diffuser: SM 6.10 LinAlg Matrix INT8 FlashAttention-2 - Variant 2 (32x16 QK^T, 32x32 PV)
// 16 Wave16 waves = 4 Q-groups (32 Q-rows each) x 4 N-quarters (16 K-cols / 32 D-cols each)
// Cuts MatB::Load per DPAS by 4x (1.00 -> 0.25) and SLM from 24.25 KB -> 18.25 KB. Exact same inputs/outputs.
#include <dx/linalg.h>
#include "gpu_presets.hlsli"
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint S, H;
    uint qOff, kOff, vOff, oBuf;
    uint oOff, qScOff, kScOff, vScOff;
    uint pad[6];
};

RWByteAddressBuffer B0 : register(u0); // INT8 Q/K/V [H, S, 128] + FP32 qSc/kSc/vSc [H, S]
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4); // FP16 output O [S, H, 128]

void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

// SLM: gsKV (8 KB) + gsC (8 KB, reused for S/P/O) + gsRed (2 KB) + gsKSc (0.25 KB) = 18.25 KB
groupshared uint  gsKV[64 * 32];    // 64 tokens x 128 int8
groupshared int   gsC[16 * 8 * 16]; // 16 waves x 8x16 int32 (8 KB) OR 128x64 int8 P (8 KB)
groupshared float gsRed[128 * 4];   // cross-wave reduction for 128 Q-rows x 4 wn waves
groupshared float gsKSc[64];

using MatA = Matrix<ComponentType::I8,  8, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8, 32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint h = gid.y;
    uint qBaseTok = gid.x * 128u;
    uint outStride = H * 128u * 2u;
    uint outHOff = h * 128u * 2u;
    const float scaleLog2 = 0.12751742848988276f;

    uint lanes = WaveGetLaneCount();
    uint wid   = WaveReadLaneFirst(tid / lanes); // 0..15
    uint lane  = WaveGetLaneIndex();             // 0..15
    uint wm    = wid >> 2;                       // 0..3 -> 32 Q-rows per Q-group
    uint wn    = wid & 3u;                       // 0..3 -> 16 K-cols / 32 D-cols

    uint kvRow  = tid >> 2;         // 0..63
    uint kvColU = (tid & 3u) * 8u;  // 0, 8, 16, 24 uints
    uint hTokBase = h * S;

    uint wqGroup = qBaseTok + wm * 32u;
    uint kColOff = wn * 16u;
    uint dColOff = wn * 32u;

    // Each lane handles 4 Q-rows (p*8 + myRow8) x 8 cols (myC0 = 0 or 8)
    uint myRow8 = lane >> 1;         // 0..7
    uint myC0   = (lane & 1u) * 8u;  // 0 or 8

    bool vRow[4];
    uint qAddr[4];
    float myQSc[4];
    float mState[4], lState[4];
    [unroll] for (uint p = 0u; p < 4u; p++) {
        uint rBase = wqGroup + p * 8u;
        vRow[p] = (rBase + 8u <= S);
        qAddr[p] = qOff + (hTokBase + min(rBase, S - 8u)) * 128u;
        uint qt = rBase + myRow8;
        myQSc[p] = (qt < S) ? (asfloat(B0.Load(qScOff + (hTokBase + qt) * 4u)) * scaleLog2) : 0.0f;
        mState[p] = -1e30f;
        lState[p] = 0.0f;
    }

    // 4 Q-row strips x 2 D-blocks (16 cols each) x 8 cols/lane = 64 floats/lane (same as baseline!)
    float oReg[64];
    [unroll] for (uint i = 0u; i < 64u; i++) oReg[i] = 0.0f;

    uint cBase = wid * 128u; // 8x16 int32 per wave in gsC

    for (uint k0 = 0u; k0 < S; k0 += 64u) {
        // 1. Load K tile [64, 128] into gsKV
        uint kTok = k0 + kvRow;
        uint dstU = kvRow * 32u + kvColU;
        if (kTok < S) {
            uint kAddr = kOff + (hTokBase + kTok) * 128u + kvColU * 4u;
            uint4 kp0 = B0.Load4(kAddr);
            uint4 kp1 = B0.Load4(kAddr + 16u);
            gsKV[dstU + 0u] = kp0.x; gsKV[dstU + 1u] = kp0.y; gsKV[dstU + 2u] = kp0.z; gsKV[dstU + 3u] = kp0.w;
            gsKV[dstU + 4u] = kp1.x; gsKV[dstU + 5u] = kp1.y; gsKV[dstU + 6u] = kp1.z; gsKV[dstU + 7u] = kp1.w;
        } else {
            [unroll] for (uint j = 0u; j < 8u; j++) gsKV[dstU + j] = 0u;
        }
        if (tid < 64u) {
            uint kt = k0 + tid;
            gsKSc[tid] = (kt < S) ? asfloat(B0.Load(kScOff + (hTokBase + kt) * 4u)) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        // 2. Q * K^T: 32x16 per wave -> 1 MatB::Load per 4 DPAS (0.25 MatB::Load/DPAS!)
        MatC s0 = MatC::Splat(0), s1 = MatC::Splat(0), s2 = MatC::Splat(0), s3 = MatC::Splat(0);
        [unroll] for (uint ks = 0u; ks < 4u; ks++) {
            MatB b0 = MatB::Load(gsKV, kColOff * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            if (vRow[0]) s0.MultiplyAccumulate(MatA::Load(B0, qAddr[0] + ks * 32u, 128u, MatrixLayout::RowMajor), b0);
            if (vRow[1]) s1.MultiplyAccumulate(MatA::Load(B0, qAddr[1] + ks * 32u, 128u, MatrixLayout::RowMajor), b0);
            if (vRow[2]) s2.MultiplyAccumulate(MatA::Load(B0, qAddr[2] + ks * 32u, 128u, MatrixLayout::RowMajor), b0);
            if (vRow[3]) s3.MultiplyAccumulate(MatA::Load(B0, qAddr[3] + ks * 32u, 128u, MatrixLayout::RowMajor), b0);
        }

        // 3. Extract S to sv[32] and compute per-wave local max mLoc[4]
        uint kEnd = min(64u, S - k0);
        float sv[32];
        float mLoc[4];
        uint rOff = cBase + myRow8 * 16u + myC0;

        [unroll] for (uint p = 0u; p < 4u; p++) {
            if (p == 0u) s0.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 1u) s1.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 2u) s2.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else s3.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            float ml = -1e30f;
            float qsc = myQSc[p];
            [unroll] for (uint j = 0u; j < 8u; j++) {
                uint kc = kColOff + myC0 + j;
                float val = (float)gsC[rOff + j] * qsc * gsKSc[kc];
                sv[p * 8u + j] = val;
                if (kc < kEnd) ml = max(ml, val);
            }
            ml = max(ml, WaveReadLaneAt(ml, lane ^ 1u));
            mLoc[p] = ml;
            if ((lane & 1u) == 0u) gsRed[(wm * 32u + p * 8u + myRow8) * 4u + wn] = ml;
            GroupMemoryBarrier();
        }

        // 4. Load V tile [64, 128] into gsKV + vSc into gsKSc (overlaps with gsRed sync!)
        GroupMemoryBarrierWithGroupSync();
        if (kTok < S) {
            uint vAddr = vOff + (hTokBase + kTok) * 128u + kvColU * 4u;
            uint4 vp0 = B0.Load4(vAddr);
            uint4 vp1 = B0.Load4(vAddr + 16u);
            gsKV[dstU + 0u] = vp0.x; gsKV[dstU + 1u] = vp0.y; gsKV[dstU + 2u] = vp0.z; gsKV[dstU + 3u] = vp0.w;
            gsKV[dstU + 4u] = vp1.x; gsKV[dstU + 5u] = vp1.y; gsKV[dstU + 6u] = vp1.z; gsKV[dstU + 7u] = vp1.w;
        } else {
            [unroll] for (uint j = 0u; j < 8u; j++) gsKV[dstU + j] = 0u;
        }
        if (tid < 64u) {
            uint kt = k0 + tid;
            gsKSc[tid] = (kt < S) ? asfloat(B0.Load(vScOff + (hTokBase + kt) * 4u)) : 0.0f;
        }
        // Compute global mNew across 4 wn waves BEFORE overwriting gsRed
        float alpha[4];
        float mNew[4];
        [unroll] for (uint p = 0u; p < 4u; p++) {
            uint rb = (wm * 32u + p * 8u + myRow8) * 4u;
            float mg = max(max(gsRed[rb + 0u], gsRed[rb + 1u]), max(gsRed[rb + 2u], gsRed[rb + 3u]));
            mNew[p] = max(mState[p], mg);
            alpha[p] = exp2(mState[p] - mNew[p]);
            mState[p] = mNew[p];
        }
        GroupMemoryBarrierWithGroupSync(); // gsKV (V), gsKSc (vSc), and gsRed read all done!

        // 5. Softmax exp2 + fold vSc into pvs[32], reduce pMax across 4 wn waves
        float pvs[32];
        float lLoc[4];
        [unroll] for (uint p = 0u; p < 4u; p++) {
            float ll = 0.0f;
            float pm = 0.0f;
            float mn = mNew[p];
            [unroll] for (uint j = 0u; j < 8u; j++) {
                uint kc = kColOff + myC0 + j;
                float pv = (kc < kEnd) ? exp2(sv[p * 8u + j] - mn) : 0.0f;
                ll += pv;
                float ps = pv * gsKSc[kc];
                pvs[p * 8u + j] = ps;
                pm = max(pm, ps);
            }
            lLoc[p] = ll + WaveReadLaneAt(ll, lane ^ 1u);
            pm = max(pm, WaveReadLaneAt(pm, lane ^ 1u));
            if ((lane & 1u) == 0u) gsRed[(wm * 32u + p * 8u + myRow8) * 4u + wn] = pm;
        }
        GroupMemoryBarrierWithGroupSync();

        // Read pRowMax -> quantize P [128, 64] int8 into gsC (8 KB), then write lLoc into gsRed
        float pSc[4];
        [unroll] for (uint p = 0u; p < 4u; p++) {
            uint rowInTG = wm * 32u + p * 8u + myRow8;
            uint rb = rowInTG * 4u;
            float pMax = max(max(gsRed[rb + 0u], gsRed[rb + 1u]), max(gsRed[rb + 2u], gsRed[rb + 3u]));
            float sc = max(pMax / 127.0f, 1e-12f);
            float invSc = 1.0f / sc;
            pSc[p] = sc;
            uint u0 = (uint)clamp((int)round(pvs[p * 8u + 0u] * invSc), 0, 127)
                   | ((uint)clamp((int)round(pvs[p * 8u + 1u] * invSc), 0, 127) << 8u)
                   | ((uint)clamp((int)round(pvs[p * 8u + 2u] * invSc), 0, 127) << 16u)
                   | ((uint)clamp((int)round(pvs[p * 8u + 3u] * invSc), 0, 127) << 24u);
            uint u1 = (uint)clamp((int)round(pvs[p * 8u + 4u] * invSc), 0, 127)
                   | ((uint)clamp((int)round(pvs[p * 8u + 5u] * invSc), 0, 127) << 8u)
                   | ((uint)clamp((int)round(pvs[p * 8u + 6u] * invSc), 0, 127) << 16u)
                   | ((uint)clamp((int)round(pvs[p * 8u + 7u] * invSc), 0, 127) << 24u);
            uint pDstI = rowInTG * 16u + wn * 4u + (lane & 1u) * 2u;
            gsC[pDstI + 0u] = (int)u0;
            gsC[pDstI + 1u] = (int)u1;
        }
        GroupMemoryBarrierWithGroupSync(); // P in gsC ready, gsRed safe to overwrite with lLoc

        // Update lState across 4 wn waves
        [unroll] for (uint p = 0u; p < 4u; p++) {
            if ((lane & 1u) == 0u) gsRed[(wm * 32u + p * 8u + myRow8) * 4u + wn] = lLoc[p];
        }

        // 6. P * V: 32x32 per wave = 4x2 = 8 MatC -> ONLY 2 MatB::Load per 8 DPAS (0.25 MatB::Load/DPAS!)
        MatC o00 = MatC::Splat(0), o01 = MatC::Splat(0);
        MatC o10 = MatC::Splat(0), o11 = MatC::Splat(0);
        MatC o20 = MatC::Splat(0), o21 = MatC::Splat(0);
        MatC o30 = MatC::Splat(0), o31 = MatC::Splat(0);

        uint pByteBase = wm * 32u * 64u;
        [unroll] for (uint ks = 0u; ks < 2u; ks++) {
            uint vRowOff = (ks * 32u) * 128u + dColOff;
            MatB v0 = MatB::Load(gsKV, vRowOff +  0u, 128u, MatrixLayout::RowMajor);
            MatB v1 = MatB::Load(gsKV, vRowOff + 16u, 128u, MatrixLayout::RowMajor);

            MatA pa0 = MatA::Load(gsC, pByteBase +  0u * 64u + ks * 32u, 64u, MatrixLayout::RowMajor);
            o00.MultiplyAccumulate(pa0, v0); o01.MultiplyAccumulate(pa0, v1);
            MatA pa1 = MatA::Load(gsC, pByteBase +  8u * 64u + ks * 32u, 64u, MatrixLayout::RowMajor);
            o10.MultiplyAccumulate(pa1, v0); o11.MultiplyAccumulate(pa1, v1);
            MatA pa2 = MatA::Load(gsC, pByteBase + 16u * 64u + ks * 32u, 64u, MatrixLayout::RowMajor);
            o20.MultiplyAccumulate(pa2, v0); o21.MultiplyAccumulate(pa2, v1);
            MatA pa3 = MatA::Load(gsC, pByteBase + 24u * 64u + ks * 32u, 64u, MatrixLayout::RowMajor);
            o30.MultiplyAccumulate(pa3, v0); o31.MultiplyAccumulate(pa3, v1);
        }
        GroupMemoryBarrierWithGroupSync(); // all waves finished reading P from gsC + lLoc in gsRed ready!

        // Finish lState reduction
        [unroll] for (uint p = 0u; p < 4u; p++) {
            uint rb = (wm * 32u + p * 8u + myRow8) * 4u;
            float lSum = gsRed[rb + 0u] + gsRed[rb + 1u] + gsRed[rb + 2u] + gsRed[rb + 3u];
            lState[p] = lState[p] * alpha[p] + lSum;
        }

        // 7. Accumulate O (8 stores of 8x16 into gsC[cBase])
        [unroll] for (uint p = 0u; p < 4u; p++) {
            float al = alpha[p];
            float sc = pSc[p];
            if (p == 0u) o00.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 1u) o10.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 2u) o20.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else o30.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0u; j < 8u; j++) {
                oReg[p * 16u + 0u + j] = oReg[p * 16u + 0u + j] * al + (float)gsC[rOff + j] * sc;
            }
            GroupMemoryBarrier();

            if (p == 0u) o01.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 1u) o11.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 2u) o21.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else o31.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0u; j < 8u; j++) {
                oReg[p * 16u + 8u + j] = oReg[p * 16u + 8u + j] * al + (float)gsC[rOff + j] * sc;
            }
            GroupMemoryBarrier();
        }
        GroupMemoryBarrierWithGroupSync();
    }

    // Epilogue: write FP16 O [S, H, 128]
    [unroll] for (uint p = 0u; p < 4u; p++) {
        uint qt = wqGroup + p * 8u + myRow8;
        if (qt < S) {
            float invL = 1.0f / max(lState[p], 1e-12f);
            uint outBase = oOff + qt * outStride + outHOff;
            [unroll] for (uint cn = 0u; cn < 2u; cn++) {
                uint4 o4;
                [unroll] for (uint j = 0u; j < 4u; j++) {
                    float a0 = clamp(oReg[p * 16u + cn * 8u + j * 2u]      * invL, -65504.0f, 65504.0f);
                    float a1 = clamp(oReg[p * 16u + cn * 8u + j * 2u + 1u] * invL, -65504.0f, 65504.0f);
                    o4[j] = f32tof16(a0) | (f32tof16(a1) << 16u);
                }
                StoreB4(oBuf, outBase + (dColOff + cn * 16u + myC0) * 2u, o4);
            }
        }
    }
}
