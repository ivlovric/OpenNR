// OpenNR VAE MidBlock SM 6.10 LinAlg Matrix (dx::linalg) FlashAttention (D=512 or D=256, N=H/8*W/8)
// Intel Wave16: BQ=64 (512 threads = 32 waves = 8 Q-bands x 4 D-quarters), BK=16.
//   - 2x fewer threadgroups -> 2x less global K/V traffic (128 vs 255 TGs at 540p)
//   - 2x faster K/V load (512 threads -> 2 uint4 iters instead of 4)
//   - Identical 4-way D-quarter reduction -> BIT-IDENTICAL (PSNR = INF) vs 0830f3c baseline!
//   - Unconditional MatA::Load via 4x [64, 128] Q-load rounds into gsKV (16 KB).
// NVIDIA/AMD Wave32: BQ=32 (256 threads = 8 waves = 2 Q-bands x 4 D-quarters), BK=16.
#ifndef VAE_ATTN_D
#define VAE_ATTN_D 512u
#endif

#include <dx/linalg.h>
#include "gpu_presets.hlsli"
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint N, D, qBuf, kBuf;
    uint vBuf, oBuf, r6, r7;
    uint r8, r9, r10, r11;
    uint r12, r13, r14, r15;
};
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint  LoadB1(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void  StoreB1(uint b, uint o, uint v) { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }
void  StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

groupshared float16_t gsKV[16 * 512];    // 16 KB: [16 tok, 512 ch] or [64 tok, 128 ch] during Q load
groupshared float16_t gsPartS[32 * 128]; // 8 KB: 32 waves x (8x16) FP16 scratch (Wave32 uses 8x256 = 4 KB)
groupshared float16_t gsP[64 * 16];      // 2 KB: softmax weights [64 queries, 16 keys]

using MatA = Matrix<ComponentType::F16, 8, 16, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::F16, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

#define VAE_DQ_CH    (VAE_ATTN_D / 4u)
#define VAE_DQ_TILES (VAE_DQ_CH / 16u)
#define VAE_OREG     (VAE_DQ_TILES * 8u)

#if GPU_WAVE_SIZE == 16u
// Load 64 Q-tokens x 128 ch (32 ch from each of 4 D-quarters, round r=0..3) into gsKV[64, 128]
void LoadQ64Quarter(uint tid, uint buf, uint tokBase, uint r, float sc) {
    // 128 ch x 8 chunks of 8 tok = 1024 tasks -> 2 iters for 512 threads
    [unroll] for (uint iter = 0u; iter < 2u; iter++) {
        uint id = tid + iter * 512u;
        uint c128 = id >> 3;        // 0..127
        uint chunk = id & 7u;       // 0..7 (8 tokens per chunk -> 64 tokens)
        uint qtr = c128 >> 5;       // 0..3
        uint sub = c128 & 31u;      // 0..31
        uint d = qtr * VAE_DQ_CH + r * 32u + sub;
        uint tOff = chunk * 8u;
        uint gTok = tokBase + tOff;
        uint baseIdx = d * N + gTok;
        if (gTok + 8u <= N && (baseIdx & 1u) == 0u) {
            uint4 v4 = LoadB4(buf, baseIdx * 2u);
            [unroll] for (uint j = 0u; j < 4u; j++) {
                gsKV[(tOff + j * 2u)      * 128u + c128] = (float16_t)(f16tof32(v4[j] & 0xFFFFu) * sc);
                gsKV[(tOff + j * 2u + 1u) * 128u + c128] = (float16_t)(f16tof32(v4[j] >> 16u) * sc);
            }
        } else {
            [unroll] for (uint j = 0u; j < 8u; j++) {
                float16_t v = (float16_t)0.0h;
                if (gTok + j < N) {
                    uint addr = (baseIdx + j) * 2u;
                    uint w = LoadB1(buf, addr & ~3u);
                    v = (float16_t)(f16tof32((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu)) * sc);
                }
                gsKV[(tOff + j) * 128u + c128] = v;
            }
        }
    }
}

void LoadTile16Raw_512(uint tid, uint buf, uint tokBase) {
    uint total = VAE_ATTN_D * 2u; // 1024 for D=512 (2 iters), 512 for D=256 (1 iter)
    for (uint id = tid; id < total; id += 512u) {
        uint d = id >> 1;
        uint halfT = (id & 1u) * 8u;
        uint gTok = tokBase + halfT;
        uint baseIdx = d * N + gTok;
        if (gTok + 8u <= N && (baseIdx & 1u) == 0u) {
            uint4 v4 = LoadB4(buf, baseIdx * 2u);
            [unroll] for (uint j = 0u; j < 4u; j++) {
                gsKV[(halfT + j * 2u)      * VAE_ATTN_D + d] = asfloat16((uint16_t)(v4[j] & 0xFFFFu));
                gsKV[(halfT + j * 2u + 1u) * VAE_ATTN_D + d] = asfloat16((uint16_t)(v4[j] >> 16u));
            }
        } else {
            [unroll] for (uint j = 0u; j < 8u; j++) {
                float16_t v = (float16_t)0.0h;
                if (gTok + j < N) {
                    uint addr = (baseIdx + j) * 2u;
                    uint w = LoadB1(buf, addr & ~3u);
                    v = asfloat16((uint16_t)((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu)));
                }
                gsKV[(halfT + j) * VAE_ATTN_D + d] = v;
            }
        }
    }
}

void StoreTile16_512(uint tid, uint buf, uint tokBase) {
    uint total = VAE_ATTN_D * 2u;
    for (uint id = tid; id < total; id += 512u) {
        uint d = id >> 1;
        uint halfT = (id & 1u) * 8u;
        uint gTok = tokBase + halfT;
        uint baseIdx = d * N + gTok;
        if (gTok + 8u <= N && (baseIdx & 1u) == 0u) {
            uint4 v4;
            [unroll] for (uint j = 0u; j < 4u; j++) {
                uint lo = (uint)asuint16(gsKV[(halfT + j * 2u)      * VAE_ATTN_D + d]);
                uint hi = (uint)asuint16(gsKV[(halfT + j * 2u + 1u) * VAE_ATTN_D + d]);
                v4[j] = lo | (hi << 16u);
            }
            StoreB4(buf, baseIdx * 2u, v4);
        } else {
            for (uint j = 0u; j < 8u; j++) {
                if (gTok + j < N) {
                    uint idx = baseIdx + j;
                    if ((idx & 1u) == 0u && gTok + j + 1u < N) {
                        uint lo = (uint)asuint16(gsKV[(halfT + j)      * VAE_ATTN_D + d]);
                        uint hi = (uint)asuint16(gsKV[(halfT + j + 1u) * VAE_ATTN_D + d]);
                        StoreB1(buf, idx * 2u, lo | (hi << 16u));
                        j++;
                    } else if ((idx & 1u) == 0u) {
                        uint lo = (uint)asuint16(gsKV[(halfT + j) * VAE_ATTN_D + d]);
                        uint old = LoadB1(buf, idx * 2u);
                        StoreB1(buf, idx * 2u, (old & 0xFFFF0000u) | lo);
                    } else {
                        uint hi = (uint)asuint16(gsKV[(halfT + j) * VAE_ATTN_D + d]);
                        uint old = LoadB1(buf, (idx - 1u) * 2u);
                        StoreB1(buf, (idx - 1u) * 2u, (old & 0x0000FFFFu) | (hi << 16u));
                    }
                }
            }
        }
    }
}

[numthreads(512, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint qBase = gid.x * 64u;
    const float invSqrtD = rsqrt((float)VAE_ATTN_D);
    const float log2e = 1.4426950408889634f;

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes); // 0..31
    uint lane = WaveGetLaneIndex();            // 0..15

    uint qB = wid >> 2;          // 0..7 (8 Q-bands of 8 rows -> BQ=64)
    uint dQ = wid & 3u;          // 0..3 (4 D-quarters of 128 ch for D=512, 64 ch for D=256)
    uint myRow = lane >> 1;      // 0..7
    uint myC0  = (lane & 1u) * 8u;
    uint dOff  = dQ * VAE_DQ_CH;

    // Load Q[qBase..qBase+63] into q0[0..VAE_DQ_TILES-1] unconditionally (4 rounds for D=512, 2 for D=256)
    MatA q0[VAE_DQ_TILES];
    uint qLoadOff = (qB * 8u) * 128u + dQ * 32u;
    [unroll] for (uint r = 0u; r < (VAE_DQ_TILES / 2u); r++) {
        LoadQ64Quarter(tid, qBuf, qBase, r, invSqrtD);
        GroupMemoryBarrierWithGroupSync();
        q0[r * 2u + 0u] = MatA::Load(gsKV, qLoadOff +  0u, 128u, MatrixLayout::RowMajor);
        q0[r * 2u + 1u] = MatA::Load(gsKV, qLoadOff + 16u, 128u, MatrixLayout::RowMajor);
        GroupMemoryBarrierWithGroupSync();
    }

    float oReg[VAE_OREG];
    [unroll] for (uint i = 0u; i < VAE_OREG; i++) oReg[i] = 0.0f;
    float m0 = -1e30f, l0 = 0.0f;
    uint wSlot = wid * 128u;
    uint rOff = wSlot + myRow * 16u + myC0;

    for (uint k0 = 0u; k0 < N; k0 += 16u) {
        LoadTile16Raw_512(tid, kBuf, k0);
        GroupMemoryBarrierWithGroupSync();

        MatC s0 = MatC::Splat((float16_t)0.0h);
        [unroll] for (uint ks = 0u; ks < VAE_DQ_TILES; ks++) {
            MatB bK = MatB::Load(gsKV, dOff + ks * 16u, VAE_ATTN_D, MatrixLayout::ColMajor);
            s0.MultiplyAccumulate(q0[ks], bK);
        }
        s0.Store(gsPartS, wSlot, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrierWithGroupSync();

        // Overlap V load with softmax reduction (reads gsPartS, writes gsKV)
        LoadTile16Raw_512(tid, vBuf, k0);

        uint kEnd = min(16u, N - k0);
        float sv[8]; float mLoc = -1e30f;
        uint sB0 = (qB * 4u + 0u) * 128u + myRow * 16u + myC0;
        uint sB1 = (qB * 4u + 1u) * 128u + myRow * 16u + myC0;
        uint sB2 = (qB * 4u + 2u) * 128u + myRow * 16u + myC0;
        uint sB3 = (qB * 4u + 3u) * 128u + myRow * 16u + myC0;
        [unroll] for (uint j = 0u; j < 8u; j++) {
            float s = ((float)gsPartS[sB0 + j] + (float)gsPartS[sB1 + j]
                     + (float)gsPartS[sB2 + j] + (float)gsPartS[sB3 + j]) * log2e;
            sv[j] = s;
            if (myC0 + j < kEnd) mLoc = max(mLoc, s);
        }
        float mNew = max(m0, max(mLoc, WaveReadLaneAt(mLoc, lane ^ 1u)));
        float alpha0 = exp2(m0 - mNew);
        float lLoc = 0.0f;
        uint pOff = (qB * 8u + myRow) * 16u + myC0;
        [unroll] for (uint j = 0u; j < 8u; j++) {
            float pv = (myC0 + j < kEnd) ? exp2(sv[j] - mNew) : 0.0f;
            if (dQ == 0u) gsP[pOff + j] = (float16_t)pv;
            lLoc += pv;
        }
        m0 = mNew;
        l0 = l0 * alpha0 + (lLoc + WaveReadLaneAt(lLoc, lane ^ 1u));
        GroupMemoryBarrierWithGroupSync();

        MatA pMat = MatA::Load(gsP, (qB * 8u) * 16u, 16u, MatrixLayout::RowMajor);
        [unroll] for (uint c = 0u; c < VAE_DQ_TILES; c++) {
            MatB vMat = MatB::Load(gsKV, dOff + c * 16u, VAE_ATTN_D, MatrixLayout::RowMajor);
            MatC oC = MatC::Splat((float16_t)0.0h);
            oC.MultiplyAccumulate(pMat, vMat);
            oC.Store(gsPartS, wSlot, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0u; j < 8u; j++) oReg[c * 8u + j] = oReg[c * 8u + j] * alpha0 + (float)gsPartS[rOff + j];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float invL = 1.0f / max(l0, 1e-12f);
    [unroll] for (uint g = 0u; g < 4u; g++) {
        if ((qB >> 1) == g) {
            uint rowBase = ((qB & 1u) * 8u + myRow) * VAE_ATTN_D + dOff;
            [unroll] for (uint c = 0u; c < VAE_DQ_TILES; c++) {
                [unroll] for (uint j = 0u; j < 8u; j++) {
                    gsKV[rowBase + c * 16u + myC0 + j] = (float16_t)clamp(oReg[c * 8u + j] * invL, -65504.0f, 65504.0f);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        StoreTile16_512(tid, oBuf, qBase + g * 16u);
        GroupMemoryBarrierWithGroupSync();
    }
}
#else
#define VAE_TILE16_ITERS (VAE_ATTN_D / 128u)
void LoadQ32Half(uint tid, uint buf, uint tokBase, uint halfQ, float sc) {
    [unroll] for (uint iter = 0u; iter < 4u; iter++) {
        uint id = tid + iter * 256u; uint c256 = id >> 2; uint chunk = id & 3u;
        uint qtr = c256 >> 6; uint sub = c256 & 63u; uint d = qtr * VAE_DQ_CH + halfQ * 64u + sub;
        uint tOff = chunk * 8u; uint gTok = tokBase + tOff; uint baseIdx = d * N + gTok;
        if (gTok + 8u <= N && (baseIdx & 1u) == 0u) {
            uint4 v4 = LoadB4(buf, baseIdx * 2u);
            [unroll] for (uint j = 0u; j < 4u; j++) {
                gsKV[(tOff + j * 2u)      * 256u + c256] = (float16_t)(f16tof32(v4[j] & 0xFFFFu) * sc);
                gsKV[(tOff + j * 2u + 1u) * 256u + c256] = (float16_t)(f16tof32(v4[j] >> 16u) * sc);
            }
        } else {
            [unroll] for (uint j = 0u; j < 8u; j++) {
                float16_t v = (float16_t)0.0h;
                if (gTok + j < N) { uint addr = (baseIdx + j) * 2u; uint w = LoadB1(buf, addr & ~3u); v = (float16_t)(f16tof32((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu)) * sc); }
                gsKV[(tOff + j) * 256u + c256] = v;
            }
        }
    }
}
void LoadTile16Raw(uint tid, uint buf, uint tokBase) {
    [unroll] for (uint iter = 0u; iter < VAE_TILE16_ITERS; iter++) {
        uint id = tid + iter * 256u; uint d = id >> 1; uint halfT = (id & 1u) * 8u;
        uint gTok = tokBase + halfT; uint baseIdx = d * N + gTok;
        if (gTok + 8u <= N && (baseIdx & 1u) == 0u) {
            uint4 v4 = LoadB4(buf, baseIdx * 2u);
            [unroll] for (uint j = 0u; j < 4u; j++) {
                gsKV[(halfT + j * 2u)      * VAE_ATTN_D + d] = asfloat16((uint16_t)(v4[j] & 0xFFFFu));
                gsKV[(halfT + j * 2u + 1u) * VAE_ATTN_D + d] = asfloat16((uint16_t)(v4[j] >> 16u));
            }
        } else {
            [unroll] for (uint j = 0u; j < 8u; j++) {
                float16_t v = (float16_t)0.0h;
                if (gTok + j < N) { uint addr = (baseIdx + j) * 2u; uint w = LoadB1(buf, addr & ~3u); v = asfloat16((uint16_t)((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu))); }
                gsKV[(halfT + j) * VAE_ATTN_D + d] = v;
            }
        }
    }
}
void StoreTile16(uint tid, uint buf, uint tokBase) {
    [unroll] for (uint iter = 0u; iter < VAE_TILE16_ITERS; iter++) {
        uint id = tid + iter * 256u; uint d = id >> 1; uint halfT = (id & 1u) * 8u;
        uint gTok = tokBase + halfT; uint baseIdx = d * N + gTok;
        if (gTok + 8u <= N && (baseIdx & 1u) == 0u) {
            uint4 v4;
            [unroll] for (uint j = 0u; j < 4u; j++) v4[j] = (uint)asuint16(gsKV[(halfT + j * 2u) * VAE_ATTN_D + d]) | ((uint)asuint16(gsKV[(halfT + j * 2u + 1u) * VAE_ATTN_D + d]) << 16u);
            StoreB4(buf, baseIdx * 2u, v4);
        } else {
            for (uint j = 0u; j < 8u; j++) {
                if (gTok + j < N) {
                    uint idx = baseIdx + j;
                    if ((idx & 1u) == 0u && gTok + j + 1u < N) { StoreB1(buf, idx * 2u, (uint)asuint16(gsKV[(halfT + j) * VAE_ATTN_D + d]) | ((uint)asuint16(gsKV[(halfT + j + 1u) * VAE_ATTN_D + d]) << 16u)); j++; }
                    else if ((idx & 1u) == 0u) { uint old = LoadB1(buf, idx * 2u); StoreB1(buf, idx * 2u, (old & 0xFFFF0000u) | (uint)asuint16(gsKV[(halfT + j) * VAE_ATTN_D + d])); }
                    else { uint old = LoadB1(buf, (idx - 1u) * 2u); StoreB1(buf, (idx - 1u) * 2u, (old & 0x0000FFFFu) | ((uint)asuint16(gsKV[(halfT + j) * VAE_ATTN_D + d]) << 16u)); }
                }
            }
        }
    }
}
#if GPU_WAVE_SIZE == 32u
[WaveSize(32)]
#endif
[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x; uint qBase = gid.x * 32u;
    const float invSqrtD = rsqrt((float)VAE_ATTN_D); const float log2e = 1.4426950408889634f;
    uint lanes = WaveGetLaneCount(); uint wid = WaveReadLaneFirst(tid / lanes); uint lane = WaveGetLaneIndex();
    uint qB = wid >> 2; uint dQ = wid & 3u; uint myRow = lane >> 1; uint myC0 = (lane & 1u) * 8u; uint dOff = dQ * VAE_DQ_CH;
    MatA qLo[VAE_DQ_TILES], qHi[VAE_DQ_TILES];
    uint qLoOff = (qB * 16u + 0u) * 256u + dQ * 64u, qHiOff = (qB * 16u + 8u) * 256u + dQ * 64u;
    LoadQ32Half(tid, qBuf, qBase, 0u, invSqrtD); GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint ks = 0u; ks < 4u; ks++) { qLo[ks] = MatA::Load(gsKV, qLoOff + ks * 16u, 256u, MatrixLayout::RowMajor); qHi[ks] = MatA::Load(gsKV, qHiOff + ks * 16u, 256u, MatrixLayout::RowMajor); }
    GroupMemoryBarrierWithGroupSync();
#if VAE_ATTN_D == 512u
    LoadQ32Half(tid, qBuf, qBase, 1u, invSqrtD); GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint ks = 0u; ks < 4u; ks++) { qLo[4u + ks] = MatA::Load(gsKV, qLoOff + ks * 16u, 256u, MatrixLayout::RowMajor); qHi[4u + ks] = MatA::Load(gsKV, qHiOff + ks * 16u, 256u, MatrixLayout::RowMajor); }
    GroupMemoryBarrierWithGroupSync();
#endif
    float oReg[VAE_OREG]; [unroll] for (uint i = 0u; i < VAE_OREG; i++) oReg[i] = 0.0f;
    float m0 = -1e30f, l0 = 0.0f;
    for (uint k0 = 0u; k0 < N; k0 += 16u) {
        LoadTile16Raw(tid, kBuf, k0); GroupMemoryBarrierWithGroupSync();
        MatC sLo = MatC::Splat((float16_t)0.0h), sHi = MatC::Splat((float16_t)0.0h);
        [unroll] for (uint ks = 0u; ks < VAE_DQ_TILES; ks++) { MatB bK = MatB::Load(gsKV, dOff + ks * 16u, VAE_ATTN_D, MatrixLayout::ColMajor); sLo.MultiplyAccumulate(qLo[ks], bK); sHi.MultiplyAccumulate(qHi[ks], bK); }
        sLo.Store(gsPartS, (qB * 4u + dQ) * 256u + 0u, 16u, MatrixLayout::RowMajor);
        sHi.Store(gsPartS, (qB * 4u + dQ) * 256u + 128u, 16u, MatrixLayout::RowMajor);
        GroupMemoryBarrierWithGroupSync(); LoadTile16Raw(tid, vBuf, k0);
        uint kEnd = min(16u, N - k0); float sv[8]; float mLoc = -1e30f;
        uint sB0 = (qB * 4u + 0u) * 256u + myRow * 16u + myC0, sB1 = (qB * 4u + 1u) * 256u + myRow * 16u + myC0;
        uint sB2 = (qB * 4u + 2u) * 256u + myRow * 16u + myC0, sB3 = (qB * 4u + 3u) * 256u + myRow * 16u + myC0;
        [unroll] for (uint j = 0u; j < 8u; j++) { float s = ((float)gsPartS[sB0+j]+(float)gsPartS[sB1+j]+(float)gsPartS[sB2+j]+(float)gsPartS[sB3+j])*log2e; sv[j]=s; if (myC0+j<kEnd) mLoc=max(mLoc,s); }
        float mNew = max(m0, max(mLoc, WaveReadLaneAt(mLoc, lane ^ 1u))); float alpha0 = exp2(m0 - mNew); float lLoc = 0.0f;
        uint pOff = (qB * 16u + myRow) * 16u + myC0;
        [unroll] for (uint j = 0u; j < 8u; j++) { float pv = (myC0+j<kEnd)?exp2(sv[j]-mNew):0.0f; if (dQ==0u) gsP[pOff+j]=(float16_t)pv; lLoc+=pv; }
        m0 = mNew; l0 = l0 * alpha0 + (lLoc + WaveReadLaneAt(lLoc, lane ^ 1u));
        GroupMemoryBarrierWithGroupSync();
        MatA pLo = MatA::Load(gsP, (qB*16u+0u)*16u, 16u, MatrixLayout::RowMajor), pHi = MatA::Load(gsP, (qB*16u+8u)*16u, 16u, MatrixLayout::RowMajor);
        uint wSlot = wid * 256u; uint rOff = wSlot + myRow * 16u + myC0;
        [unroll] for (uint c = 0u; c < VAE_DQ_TILES; c++) {
            MatB vMat = MatB::Load(gsKV, dOff + c * 16u, VAE_ATTN_D, MatrixLayout::RowMajor);
            MatC oLo = MatC::Splat((float16_t)0.0h), oHi = MatC::Splat((float16_t)0.0h);
            oLo.MultiplyAccumulate(pLo, vMat); oHi.MultiplyAccumulate(pHi, vMat);
            oLo.Store(gsPartS, wSlot + 0u, 16u, MatrixLayout::RowMajor); oHi.Store(gsPartS, wSlot + 128u, 16u, MatrixLayout::RowMajor);
            GroupMemoryBarrier();
            [unroll] for (uint j = 0u; j < 8u; j++) oReg[c*8u+j] = oReg[c*8u+j]*alpha0 + (float)gsPartS[rOff+j];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float invL = 1.0f / max(l0, 1e-12f);
    if (qB == 0u) { uint rowBase = myRow * VAE_ATTN_D + dOff; [unroll] for (uint c = 0u; c < VAE_DQ_TILES; c++) [unroll] for (uint j = 0u; j < 8u; j++) gsKV[rowBase+c*16u+myC0+j] = (float16_t)clamp(oReg[c*8u+j]*invL, -65504.0f, 65504.0f); }
    GroupMemoryBarrierWithGroupSync(); StoreTile16(tid, oBuf, qBase); GroupMemoryBarrierWithGroupSync();
    if (qB == 1u) { uint rowBase = myRow * VAE_ATTN_D + dOff; [unroll] for (uint c = 0u; c < VAE_DQ_TILES; c++) [unroll] for (uint j = 0u; j < 8u; j++) gsKV[rowBase+c*16u+myC0+j] = (float16_t)clamp(oReg[c*8u+j]*invL, -65504.0f, 65504.0f); }
    GroupMemoryBarrierWithGroupSync(); StoreTile16(tid, oBuf, qBase + 16u);
}
#endif
