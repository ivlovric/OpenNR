// OpenNR Klein Diffuser: Spec-Portable SM 6.10 INT8 Focal FlashAttention
// Derived from flash_attn_bq128_i8_portable: I8 16x32x16 -> I32, Wave32, BQ=64, BK=64.
// Dispatch: (nTiles, H, 1), 4 Wave32 waves (16 Q-rows/wave).
#include <dx/linalg.h>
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

groupshared uint  gsKV[64 * 32];     // 8 KB
groupshared int   gsC[4 * 16 * 32];  // 8 KB
groupshared float gsKSc[64];
groupshared uint  gsQIdx[64];
groupshared uint  gsKIdx[64];

using MatA = Matrix<ComponentType::I8,  16, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8,  32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

[WaveSize(32)]
[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tileId = gid.x;
    uint h = gid.y;
    if (tileId >= nTiles || h >= H) return;
    uint tid = gtid.x;

    uint4 td = FP.Load4(tileDescOff + tileId * 16u);
    uint qBaseIdx = td.x;
    uint qCnt     = td.y;
    uint kBaseIdx = td.z;
    uint kCnt     = td.w;
    if (tid < 64u) {
        gsQIdx[tid] = (tid < qCnt) ? FP.Load(qIdxOff + (qBaseIdx + tid) * 4u) : 0u;
    }
    GroupMemoryBarrierWithGroupSync();

    uint hTokBase = h * S;
    uint hKVBase = h * S_ext;
    uint outStride = H * 128u * 2u;
    uint outHOff = h * 128u * 2u;
    const float scaleLog2 = 0.12751742848988276f;

    uint wid = WaveReadLaneFirst(tid / WaveGetLaneCount());
    uint lane = WaveGetLaneIndex();
    uint kvColU = (tid & 3u) * 8u;

    uint wqBase = wid * 16u;
    uint myRow = lane >> 1;
    uint myC0  = (lane & 1u) * 8u;
    uint myQr = wqBase + myRow;
    float myQSc = (myQr < qCnt) ? (asfloat(B0.Load(qScOff + (hTokBase + gsQIdx[myQr]) * 4u)) * scaleLog2) : 0.0f;
    uint cBase = wid * (16u * 32u);
    MatA q[4];
    if (false) {
        [unroll] for (uint ks = 0u; ks < 4u; ks++) {
            q[ks] = MatA::Load(B0, qOff + (hTokBase + wqBase) * 128u + ks * 32u, 128u, MatrixLayout::RowMajor);
        }
    } else {
        // Safe tail load via gsC (16 rows x 32 uints = 512 ints per wave)
        uint qt = gsQIdx[min(myQr, 63u)];
        uint dst = cBase + myRow * 32u + (lane & 1u) * 16u;
        if (myQr < qCnt) {
            uint qa = qOff + (hTokBase + qt) * 128u + (lane & 1u) * 64u;
            [unroll] for (uint blk = 0u; blk < 4u; blk++) {
                uint4 qp = B0.Load4(qa + blk * 16u);
                gsC[dst + blk * 4u + 0u] = (int)qp.x; gsC[dst + blk * 4u + 1u] = (int)qp.y;
                gsC[dst + blk * 4u + 2u] = (int)qp.z; gsC[dst + blk * 4u + 3u] = (int)qp.w;
            }
        } else {
            [unroll] for (uint j = 0u; j < 16u; j++) gsC[dst + j] = 0;
        }
        GroupMemoryBarrier();
        [unroll] for (uint ks = 0u; ks < 4u; ks++) {
            q[ks] = MatA::Load(gsC, (cBase * 4u) + ks * 32u, 128u, MatrixLayout::RowMajor);
        }
        GroupMemoryBarrier();
    }

    float oReg[64];
    [unroll] for (uint i = 0u; i < 64u; i++) oReg[i] = 0.0f;
    float m0 = -1e30f, l0 = 0.0f;

    for (uint k0 = 0u; k0 < kCnt; k0 += 64u) {
        if (tid < 64u) {
            uint ki = k0 + tid;
            gsKIdx[tid] = 0u;
            if (ki < kCnt) gsKIdx[tid] = (kBaseIdx == 0xFFFFFFFFu) ? ki : FP.Load(kIdxOff + (kBaseIdx + ki) * 4u);
        }
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint halfKVK = 0u; halfKVK < 2u; halfKVK++) {
            uint kvRow = (tid >> 2) + halfKVK * 32u;
            uint dstU = kvRow * 32u + kvColU;
            if (k0 + kvRow < kCnt) {
                uint addr = kOff + (hKVBase + gsKIdx[kvRow]) * 128u + kvColU * 4u;
                uint4 p0 = B0.Load4(addr);
                uint4 p1 = B0.Load4(addr + 16u);
                gsKV[dstU + 0u] = p0.x; gsKV[dstU + 1u] = p0.y; gsKV[dstU + 2u] = p0.z; gsKV[dstU + 3u] = p0.w;
                gsKV[dstU + 4u] = p1.x; gsKV[dstU + 5u] = p1.y; gsKV[dstU + 6u] = p1.z; gsKV[dstU + 7u] = p1.w;
            } else {
                [unroll] for (uint j = 0u; j < 8u; j++) gsKV[dstU + j] = 0u;
            }
        }
        if (tid < 64u) {
            gsKSc[tid] = (k0 + tid < kCnt) ? asfloat(B0.Load(kScOff + (hKVBase + gsKIdx[tid]) * 4u)) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();
        MatC s[4];
        [unroll] for (uint b = 0u; b < 4u; b++) s[b] = MatC::Splat(0);
        [unroll] for (uint ks = 0u; ks < 4u; ks++) {
            MatB b0 = MatB::Load(gsKV, 0u  * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            MatB b1 = MatB::Load(gsKV, 16u * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            MatB b2 = MatB::Load(gsKV, 32u * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            MatB b3 = MatB::Load(gsKV, 48u * 128u + ks * 32u, 128u, MatrixLayout::ColMajor);
            s[0].MultiplyAccumulate(q[ks], b0); s[1].MultiplyAccumulate(q[ks], b1);
            s[2].MultiplyAccumulate(q[ks], b2); s[3].MultiplyAccumulate(q[ks], b3);
        }

        uint kEnd = min(64u, kCnt - k0);
        float sv[32];
        float mLoc = -1e30f;
        uint rOff = cBase + myRow * 32u + myC0;
        [unroll] for (uint p = 0u; p < 2u; p++) {
            s[p * 2u + 0u].Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
            s[p * 2u + 1u].Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0u; j < 8u; j++) {
                float v0 = (float)gsC[rOff +  0u + j] * myQSc * gsKSc[(p * 2u + 0u) * 16u + myC0 + j];
                float v1 = (float)gsC[rOff + 16u + j] * myQSc * gsKSc[(p * 2u + 1u) * 16u + myC0 + j];
                sv[(p * 2u + 0u) * 8u + j] = v0; sv[(p * 2u + 1u) * 8u + j] = v1;
                if ((p * 2u + 0u) * 16u + myC0 + j < kEnd) mLoc = max(mLoc, v0);
                if ((p * 2u + 1u) * 16u + myC0 + j < kEnd) mLoc = max(mLoc, v1);
            }
            GroupMemoryBarrier();
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll] for (uint halfKVV = 0u; halfKVV < 2u; halfKVV++) {
            uint kvRow = (tid >> 2) + halfKVV * 32u;
            uint dstU = kvRow * 32u + kvColU;
            if (k0 + kvRow < kCnt) {
                uint addr = vOff + (hKVBase + gsKIdx[kvRow]) * 128u + kvColU * 4u;
                uint4 p0 = B0.Load4(addr);
                uint4 p1 = B0.Load4(addr + 16u);
                gsKV[dstU + 0u] = p0.x; gsKV[dstU + 1u] = p0.y; gsKV[dstU + 2u] = p0.z; gsKV[dstU + 3u] = p0.w;
                gsKV[dstU + 4u] = p1.x; gsKV[dstU + 5u] = p1.y; gsKV[dstU + 6u] = p1.z; gsKV[dstU + 7u] = p1.w;
            } else {
                [unroll] for (uint j = 0u; j < 8u; j++) gsKV[dstU + j] = 0u;
            }
        }
        if (tid < 64u) {
            gsKSc[tid] = (k0 + tid < kCnt) ? asfloat(B0.Load(vScOff + (hKVBase + gsKIdx[tid]) * 4u)) : 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();

        float mNew = max(m0, max(mLoc, WaveReadLaneAt(mLoc, lane ^ 1u)));
        float alpha = exp2(m0 - mNew);
        float lLoc = 0.0f, pMaxLoc = 0.0f;
        float pvs[32];
        [unroll] for (uint blk = 0u; blk < 4u; blk++) {
            uint colBase = blk * 16u + myC0;
            [unroll] for (uint j = 0u; j < 8u; j++) {
                float pv = (colBase + j < kEnd) ? exp2(sv[blk * 8u + j] - mNew) : 0.0f;
                lLoc += pv;
                float ps = pv * gsKSc[colBase + j];
                pvs[blk * 8u + j] = ps;
                pMaxLoc = max(pMaxLoc, ps);
            }
        }
        l0 = l0 * alpha + lLoc + WaveReadLaneAt(lLoc, lane ^ 1u);
        m0 = mNew;
        pMaxLoc = max(pMaxLoc, WaveReadLaneAt(pMaxLoc, lane ^ 1u));
        float pSc = max(pMaxLoc / 127.0f, 1e-12f);
        float invPSc = 1.0f / pSc;

        // Pack 16 rows x 64 int8 P (= 16 rows x 16 ints = 256 ints) into gsC[cBase .. cBase + 256]
        uint pRowI = cBase + myRow * 16u + (lane & 1u) * 2u;
        [unroll] for (uint blk = 0u; blk < 4u; blk++) {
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
        GroupMemoryBarrier();

        MatA p0 = MatA::Load(gsC, (cBase * 4u) +  0u, 64u, MatrixLayout::RowMajor);
        MatA p1 = MatA::Load(gsC, (cBase * 4u) + 32u, 64u, MatrixLayout::RowMajor);
        GroupMemoryBarrier();

        [unroll] for (uint halfD = 0u; halfD < 2u; halfD++) {
            uint dCol = halfD * 64u;
            MatC o0 = MatC::Splat(0), o1 = MatC::Splat(0), o2 = MatC::Splat(0), o3 = MatC::Splat(0);
            [unroll] for (uint ks = 0u; ks < 2u; ks++) {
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
            [unroll] for (uint j = 0u; j < 8u; j++) {
                oReg[(halfD * 4u + 0u) * 8u + j] = oReg[(halfD * 4u + 0u) * 8u + j] * alpha + (float)gsC[rOff +  0u + j] * pSc;
                oReg[(halfD * 4u + 1u) * 8u + j] = oReg[(halfD * 4u + 1u) * 8u + j] * alpha + (float)gsC[rOff + 16u + j] * pSc;
            }
            GroupMemoryBarrier();

            o2.Store(gsC, cBase +  0u, 32u, MatrixLayout::RowMajor);
            o3.Store(gsC, cBase + 16u, 32u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0u; j < 8u; j++) {
                oReg[(halfD * 4u + 2u) * 8u + j] = oReg[(halfD * 4u + 2u) * 8u + j] * alpha + (float)gsC[rOff +  0u + j] * pSc;
                oReg[(halfD * 4u + 3u) * 8u + j] = oReg[(halfD * 4u + 3u) * 8u + j] * alpha + (float)gsC[rOff + 16u + j] * pSc;
            }
            GroupMemoryBarrier();
        }
        GroupMemoryBarrierWithGroupSync();
    }

    uint qTok = gsQIdx[min(myQr, 63u)];
    if (myQr < qCnt) {
        float invL = 1.0f / max(l0, 1e-12f);
        uint outBase = oOff + qTok * outStride + outHOff;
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
