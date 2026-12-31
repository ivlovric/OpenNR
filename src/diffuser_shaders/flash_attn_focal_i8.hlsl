// OpenNR Klein Diffuser: SM 6.10 INT8 Focal FlashAttention-2 (BQ=64, BK=64, SLM-gathered K & V)
// Dispatch: (nTiles, H, 1), [numthreads(128, 1, 1)] = 8 Wave16 waves (2 Q-groups x 4 N-quarters)
// SLM: gsQ (8 KB) + gsKV (8 KB) + gsC (4 KB) + gsRed (1 KB) + gsKSc (0.25 KB) + gsQIdx/gsKIdx (0.5 KB) = 21.75 KB
#include <dx/linalg.h>
#include "gpu_presets.hlsli"
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint S, H, S_ext, nTiles;
    uint qOff, kOff, vOff, oBuf;
    uint oOff, qScOff, kScOff, vScOff;
    uint tileDescOff, qIdxOff, kIdxOff, pad0;
};

ByteAddressBuffer FP : register(t3);

RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

groupshared uint  gsQ[64 * 32];     // 64 Q-tokens x 128 int8 (8 KB)
groupshared uint  gsKV[64 * 32];    // 64 K- or V-tokens x 128 int8 (8 KB)
groupshared int   gsC[8 * 8 * 16];  // 8 waves x 8x16 int32 (4 KB) OR 64x64 int8 P (4 KB)
groupshared float gsRed[64 * 4];    // 64 Q-rows x 4 wn waves (1 KB)
groupshared float gsKSc[64];        // 64 K or V scales (0.25 KB)
groupshared uint  gsQIdx[64];       // 64 query token indices (0.25 KB)
groupshared uint  gsKIdx[64];       // 64 key/value token indices (0.25 KB)

using MatA = Matrix<ComponentType::I8,  8, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8, 32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tileId = gid.x;
    uint h      = gid.y;
    if (tileId >= nTiles || h >= H) return;
    uint tid = gtid.x;

    uint4 td = FP.Load4(tileDescOff + tileId * 16u);
    uint qBaseIdx = td.x; // offset in u32s into qIdxOff
    uint qCnt     = td.y; // 1..64
    uint kBaseIdx = td.z; // offset in u32s into kIdxOff, or 0xFFFFFFFFu for contiguous 0..kCnt-1
    uint kCnt     = td.w;

    if (tid < 64u) {
        gsQIdx[tid] = (tid < qCnt) ? FP.Load(qIdxOff + (qBaseIdx + tid) * 4u) : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint outStride = H * 128u * 2u;
    uint outHOff   = h * 128u * 2u;
    const float scaleLog2 = 0.12751742848988276f;

    uint lanes = WaveGetLaneCount();
    uint wid   = WaveReadLaneFirst(tid / lanes); // 0..7
    uint lane  = WaveGetLaneIndex();             // 0..15
    uint wm    = wid >> 2;                       // 0..1 -> 32 Q-rows per Q-group
    uint wn    = wid & 3u;                       // 0..3 -> 16 K-cols / 32 D-cols

    uint hQBase  = h * S;
    uint hKVBase = h * S_ext;

    // Load qCnt x 128 Q tile ONCE into gsQ (128 threads x 64 B = 8 KB)
    {
        uint qr = tid >> 1;            // 0..63
        uint qc = (tid & 1u) * 64u;    // 0 or 64 bytes
        uint dstU = qr * 32u + (qc >> 2);
        if (qr < qCnt) {
            uint qt = gsQIdx[qr];
            uint qa = qOff + (hQBase + qt) * 128u + qc;
            uint4 v0 = B0.Load4(qa +  0u);
            uint4 v1 = B0.Load4(qa + 16u);
            uint4 v2 = B0.Load4(qa + 32u);
            uint4 v3 = B0.Load4(qa + 48u);
            gsQ[dstU +  0u]=v0.x; gsQ[dstU +  1u]=v0.y; gsQ[dstU +  2u]=v0.z; gsQ[dstU +  3u]=v0.w;
            gsQ[dstU +  4u]=v1.x; gsQ[dstU +  5u]=v1.y; gsQ[dstU +  6u]=v1.z; gsQ[dstU +  7u]=v1.w;
            gsQ[dstU +  8u]=v2.x; gsQ[dstU +  9u]=v2.y; gsQ[dstU + 10u]=v2.z; gsQ[dstU + 11u]=v2.w;
            gsQ[dstU + 12u]=v3.x; gsQ[dstU + 13u]=v3.y; gsQ[dstU + 14u]=v3.z; gsQ[dstU + 15u]=v3.w;
        } else {
            [unroll] for (uint j = 0u; j < 16u; j++) gsQ[dstU + j] = 0u;
        }
    }

    uint kColOff = wn * 16u;
    uint dColOff = wn * 32u;
    uint myRow8  = lane >> 1;
    uint myC0    = (lane & 1u) * 8u;

    float myQSc[4], mState[4], lState[4];
    [unroll] for (uint p = 0u; p < 4u; p++) {
        uint qr = wm * 32u + p * 8u + myRow8;
        myQSc[p] = (qr < qCnt) ? (asfloat(B0.Load(qScOff + (hQBase + gsQIdx[qr]) * 4u)) * scaleLog2) : 0.0f;
        mState[p] = -1e30f;
        lState[p] = 0.0f;
    }

    float oReg[64];
    [unroll] for (uint i = 0u; i < 64u; i++) oReg[i] = 0.0f;

    uint cBase = wid * 128u;
    uint qSlmBase = wm * 32u * 128u;
    uint rOff = cBase + myRow8 * 16u + myC0;

    uint kr = tid >> 1;
    uint kc = (tid & 1u) * 64u;
    uint kvDstU = kr * 32u + (kc >> 2);

    for (uint k0 = 0u; k0 < kCnt; k0 += 64u) {
        uint kEnd = min(64u, kCnt - k0);

        if (tid < 64u) {
            uint kt = 0u;
            if (tid < kEnd) {
                kt = (kBaseIdx == 0xFFFFFFFFu) ? (k0 + tid) : FP.Load(kIdxOff + (kBaseIdx + k0 + tid) * 4u);
            }
            gsKIdx[tid] = kt;
            gsKSc[tid]  = (tid < kEnd) ? asfloat(B0.Load(kScOff + (hKVBase + kt) * 4u)) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        // Gather 64x128 K tile into gsKV
        if (kr < kEnd) {
            uint ka = kOff + (hKVBase + gsKIdx[kr]) * 128u + kc;
            uint4 v0 = B0.Load4(ka +  0u);
            uint4 v1 = B0.Load4(ka + 16u);
            uint4 v2 = B0.Load4(ka + 32u);
            uint4 v3 = B0.Load4(ka + 48u);
            gsKV[kvDstU +  0u]=v0.x; gsKV[kvDstU +  1u]=v0.y; gsKV[kvDstU +  2u]=v0.z; gsKV[kvDstU +  3u]=v0.w;
            gsKV[kvDstU +  4u]=v1.x; gsKV[kvDstU +  5u]=v1.y; gsKV[kvDstU +  6u]=v1.z; gsKV[kvDstU +  7u]=v1.w;
            gsKV[kvDstU +  8u]=v2.x; gsKV[kvDstU +  9u]=v2.y; gsKV[kvDstU + 10u]=v2.z; gsKV[kvDstU + 11u]=v2.w;
            gsKV[kvDstU + 12u]=v3.x; gsKV[kvDstU + 13u]=v3.y; gsKV[kvDstU + 14u]=v3.z; gsKV[kvDstU + 15u]=v3.w;
        } else {
            [unroll] for (uint j = 0u; j < 16u; j++) gsKV[kvDstU + j] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        // 1. Q * K^T from SLM gsQ and SLM gsKV
        MatC s0 = MatC::Splat(0), s1 = MatC::Splat(0), s2 = MatC::Splat(0), s3 = MatC::Splat(0);
        [unroll] for (uint ks = 0u; ks < 4u; ks++) {
            MatB b0 = MatB::Load(gsKV, kColOff * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            s0.MultiplyAccumulate(MatA::Load(gsQ, qSlmBase +  0u * 128u + ks * 32u, 128u, MatrixLayout::RowMajor), b0);
            s1.MultiplyAccumulate(MatA::Load(gsQ, qSlmBase +  8u * 128u + ks * 32u, 128u, MatrixLayout::RowMajor), b0);
            s2.MultiplyAccumulate(MatA::Load(gsQ, qSlmBase + 16u * 128u + ks * 32u, 128u, MatrixLayout::RowMajor), b0);
            s3.MultiplyAccumulate(MatA::Load(gsQ, qSlmBase + 24u * 128u + ks * 32u, 128u, MatrixLayout::RowMajor), b0);
        }

        float sv[32];
        [unroll] for (uint p = 0u; p < 4u; p++) {
            if (p == 0u) s0.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 1u) s1.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 2u) s2.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else s3.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            float ml = -1e30f;
            float qsc = myQSc[p];
            [unroll] for (uint j = 0u; j < 8u; j++) {
                uint kcIdx = kColOff + myC0 + j;
                float val = (float)gsC[rOff + j] * qsc * gsKSc[kcIdx];
                sv[p * 8u + j] = val;
                if (kcIdx < kEnd) ml = max(ml, val);
            }
            ml = max(ml, WaveReadLaneAt(ml, lane ^ 1u));
            if ((lane & 1u) == 0u) gsRed[(wm * 32u + p * 8u + myRow8) * 4u + wn] = ml;
            GroupMemoryBarrier();
        }

        GroupMemoryBarrierWithGroupSync();
        if (tid < 64u) {
            gsKSc[tid] = (tid < kEnd) ? asfloat(B0.Load(vScOff + (hKVBase + gsKIdx[tid]) * 4u)) : 0.0f;
        }
        // Gather 64x128 V tile into gsKV while computing softmax
        if (kr < kEnd) {
            uint va = vOff + (hKVBase + gsKIdx[kr]) * 128u + kc;
            uint4 v0 = B0.Load4(va +  0u);
            uint4 v1 = B0.Load4(va + 16u);
            uint4 v2 = B0.Load4(va + 32u);
            uint4 v3 = B0.Load4(va + 48u);
            gsKV[kvDstU +  0u]=v0.x; gsKV[kvDstU +  1u]=v0.y; gsKV[kvDstU +  2u]=v0.z; gsKV[kvDstU +  3u]=v0.w;
            gsKV[kvDstU +  4u]=v1.x; gsKV[kvDstU +  5u]=v1.y; gsKV[kvDstU +  6u]=v1.z; gsKV[kvDstU +  7u]=v1.w;
            gsKV[kvDstU +  8u]=v2.x; gsKV[kvDstU +  9u]=v2.y; gsKV[kvDstU + 10u]=v2.z; gsKV[kvDstU + 11u]=v2.w;
            gsKV[kvDstU + 12u]=v3.x; gsKV[kvDstU + 13u]=v3.y; gsKV[kvDstU + 14u]=v3.z; gsKV[kvDstU + 15u]=v3.w;
        } else {
            [unroll] for (uint j = 0u; j < 16u; j++) gsKV[kvDstU + j] = 0u;
        }

        float alpha[4], mNew[4];
        [unroll] for (uint p = 0u; p < 4u; p++) {
            uint rb = (wm * 32u + p * 8u + myRow8) * 4u;
            float mg = max(max(gsRed[rb + 0u], gsRed[rb + 1u]), max(gsRed[rb + 2u], gsRed[rb + 3u]));
            mNew[p] = max(mState[p], mg);
            alpha[p] = exp2(mState[p] - mNew[p]);
            mState[p] = mNew[p];
        }
        GroupMemoryBarrierWithGroupSync();

        float pvs[32], lLoc[4];
        [unroll] for (uint p = 0u; p < 4u; p++) {
            float ll = 0.0f, pm = 0.0f, mn = mNew[p];
            [unroll] for (uint j = 0u; j < 8u; j++) {
                uint kcIdx = kColOff + myC0 + j;
                float pv = (kcIdx < kEnd) ? exp2(sv[p * 8u + j] - mn) : 0.0f;
                ll += pv;
                float ps = pv * gsKSc[kcIdx];
                pvs[p * 8u + j] = ps;
                pm = max(pm, ps);
            }
            lLoc[p] = ll + WaveReadLaneAt(ll, lane ^ 1u);
            pm = max(pm, WaveReadLaneAt(pm, lane ^ 1u));
            if ((lane & 1u) == 0u) gsRed[(wm * 32u + p * 8u + myRow8) * 4u + wn] = pm;
        }
        GroupMemoryBarrierWithGroupSync();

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
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint p = 0u; p < 4u; p++) {
            if ((lane & 1u) == 0u) gsRed[(wm * 32u + p * 8u + myRow8) * 4u + wn] = lLoc[p];
        }

        // 2. P * V from SLM gsC and SLM gsKV (RowMajor)
        MatC o00 = MatC::Splat(0), o01 = MatC::Splat(0);
        MatC o10 = MatC::Splat(0), o11 = MatC::Splat(0);
        MatC o20 = MatC::Splat(0), o21 = MatC::Splat(0);
        MatC o30 = MatC::Splat(0), o31 = MatC::Splat(0);

        uint pByteBase = wm * 32u * 64u;
        [unroll] for (uint ks = 0u; ks < 2u; ks++) {
            uint vRowOff = ks * 32u * 128u + dColOff;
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
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint p = 0u; p < 4u; p++) {
            uint rb = (wm * 32u + p * 8u + myRow8) * 4u;
            float lSum = gsRed[rb + 0u] + gsRed[rb + 1u] + gsRed[rb + 2u] + gsRed[rb + 3u];
            lState[p] = lState[p] * alpha[p] + lSum;
        }

        [unroll] for (uint p = 0u; p < 4u; p++) {
            float al = alpha[p], sc = pSc[p];
            if (p == 0u) o00.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 1u) o10.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 2u) o20.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else o30.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0u; j < 8u; j++) oReg[p * 16u + 0u + j] = oReg[p * 16u + 0u + j] * al + (float)gsC[rOff + j] * sc;
            GroupMemoryBarrier();

            if (p == 0u) o01.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 1u) o11.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else if (p == 2u) o21.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            else o31.Store(gsC, cBase, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0u; j < 8u; j++) oReg[p * 16u + 8u + j] = oReg[p * 16u + 8u + j] * al + (float)gsC[rOff + j] * sc;
            GroupMemoryBarrier();
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll] for (uint p = 0u; p < 4u; p++) {
        uint qr = wm * 32u + p * 8u + myRow8;
        if (qr < qCnt) {
            uint qt = gsQIdx[qr];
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
