// OpenNR 1-Step Diffuser: SM 6.10 XMX W8A16 GEMM v3 (BM=128, BN=128, BK=32, 256 threads = 16 waves!)
// Cuts weight VRAM reloads in half vs v2 (131x vs 263x) and cuts INT8 unpack/thread in half (1x uint4/thread)!
#include <dx/linalg.h>
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint M, N, K;
    uint srcBuf, dstBuf, wBuf;
    uint srcOff, dstOff, wOff, sOff;
    uint mode, gateOff; // mode 0: store; mode 1: dst += gate * y
    uint srcStride, dstStride;
    uint pad0, pad1;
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
uint4 LoadW4(uint o) { return (wBuf == 0) ? W0.Load4(o) : W1.Load4(o); }

// Tile: BM=128, BN=128, BK=32 -> SLM = 8 + 8 + 8 + 1 = 25 KB (2 TGs x 16 waves = 32 waves/Xe-core!)
groupshared float16_t gsA[128 * 32];  // 8 KB
groupshared float16_t gsB[32 * 128];  // 8 KB: [k][n]
groupshared float16_t gsC[32 * 128];  // 8 KB: 4-pass writeback (32 rows per pass)
groupshared float     gsS[128];       // 0.5 KB
groupshared float     gsG[128];       // 0.5 KB

using MatA = Matrix<ComponentType::F16, 8, 16, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::F16, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

void WriteBand(uint tid, uint m0, uint n0, uint bandRowOff) {
    // 32 rows x 128 cols = 512 uint4 -> 256 threads x 2 uint4/thread!
    uint colBlk = tid & 15u;          // 0..15 -> cols colBlk*8 .. colBlk*8+7
    uint rStart = (tid >> 4) * 2u;    // 0, 2, 4, ..., 30
    uint c0 = n0 + colBlk * 8u;
    if (c0 >= N) return;

    float g[8];
    if (mode == 1u) {
        [unroll] for (uint j = 0; j < 8u; j++) g[j] = gsG[colBlk * 8u + j];
    }
    [unroll] for (uint dr = 0; dr < 2u; dr++) {
        uint row = m0 + bandRowOff + rStart + dr;
        if (row >= M) break;
        uint addr = dstOff + (row * dstStride + c0) * 2u;
        uint cBase = (rStart + dr) * 128u + colBlk * 8u;
        uint4 out4;
        if (mode == 1u) {
            uint4 prev = LoadDst4(addr);
            [unroll] for (uint j = 0; j < 4u; j++) {
                float y0 = f16tof32(prev[j] & 0xFFFFu) + g[j * 2u]      * (float)gsC[cBase + j * 2u];
                float y1 = f16tof32(prev[j] >> 16u)    + g[j * 2u + 1u] * (float)gsC[cBase + j * 2u + 1u];
                out4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
            }
        } else {
            [unroll] for (uint j = 0; j < 4u; j++) {
                uint h0 = asuint16(gsC[cBase + j * 2u]);
                uint h1 = asuint16(gsC[cBase + j * 2u + 1u]);
                out4[j] = h0 | (h1 << 16u);
            }
        }
        StoreDst4(addr, out4);
    }
}

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint m0 = gid.y * 128u;
    uint n0 = gid.x * 128u;

    if (tid < 128u) {
        uint gn0 = n0 + tid;
        gsS[tid] = (gn0 < N) ? asfloat(WA.Load(sOff + gn0 * 4u)) : 0.0f;
        gsG[tid] = (mode == 1u && gn0 < N) ? asfloat(WA.Load(gateOff + gn0 * 4u)) : 1.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    uint lanes = WaveGetLaneCount();
    uint nw = max(1u, 256u / lanes);
    uint wid = WaveReadLaneFirst(tid / lanes);

    // A load: 256 threads load 128 rows x 32 fp16 = 16 fp16/thread = 2 x uint4
    uint a_row = tid >> 1;          // 0..127
    uint a_col = (tid & 1u) * 16u;  // 0 or 16
    uint gm = m0 + a_row;

    // W load: 256 threads load 128 cols x 32 bytes = 16 bytes/thread = ONLY 1 x uint4!
    uint wn_ld = tid & 127u;        // 0..127
    uint wk_ld = (tid >> 7) * 16u;  // 0 or 16
    uint gn = n0 + wn_ld;
    float sc = gsS[wn_ld];

    if (nw == 16u) {
        // Wave16 fast path (Intel Arc B580): 16 waves = 8x2 grid, each wave owns 16x64 = 8 MatC!
        uint wm = wid >> 1;         // 0..7 -> rows wm*16 .. wm*16+15
        uint wn = wid & 1u;         // 0..1 -> cols wn*64 .. wn*64+63

        MatC c00 = MatC::Splat((float16_t)0.0h), c01 = MatC::Splat((float16_t)0.0h);
        MatC c02 = MatC::Splat((float16_t)0.0h), c03 = MatC::Splat((float16_t)0.0h);
        MatC c10 = MatC::Splat((float16_t)0.0h), c11 = MatC::Splat((float16_t)0.0h);
        MatC c12 = MatC::Splat((float16_t)0.0h), c13 = MatC::Splat((float16_t)0.0h);

        for (uint k0 = 0; k0 < K; k0 += 32u) {
            uint4 v0 = (gm < M) ? LoadSrc4(srcOff + (gm * srcStride + k0 + a_col) * 2u)      : uint4(0,0,0,0);
            uint4 v1 = (gm < M) ? LoadSrc4(srcOff + (gm * srcStride + k0 + a_col + 8u) * 2u) : uint4(0,0,0,0);
            uint aidx = a_row * 32u + a_col;
            [unroll] for (uint p = 0; p < 4u; p++) {
                gsA[aidx + p * 2u]           = asfloat16((uint16_t)(v0[p] & 0xFFFFu));
                gsA[aidx + p * 2u + 1u]      = asfloat16((uint16_t)(v0[p] >> 16u));
                gsA[aidx + 8u + p * 2u]      = asfloat16((uint16_t)(v1[p] & 0xFFFFu));
                gsA[aidx + 8u + p * 2u + 1u] = asfloat16((uint16_t)(v1[p] >> 16u));
            }

            uint4 wv = (gn < N) ? LoadW4(wOff + gn * K + k0 + wk_ld) : uint4(0,0,0,0);
            [unroll] for (uint p = 0; p < 4u; p++) {
                uint word = wv[p];
                [unroll] for (uint b = 0; b < 4u; b++) {
                    int q = (int)(word << (24u - b * 8u)) >> 24;
                    gsB[(wk_ld + p * 4u + b) * 128u + wn_ld] = (float16_t)((float)q * sc);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            uint nOff = wn * 64u;
            [unroll] for (uint ks = 0; ks < 2u; ks++) {
                MatA a0 = MatA::Load(gsA, (wm * 16u + 0u) * 32u + ks * 16u, 32u, MatrixLayout::RowMajor);
                MatA a1 = MatA::Load(gsA, (wm * 16u + 8u) * 32u + ks * 16u, 32u, MatrixLayout::RowMajor);
                MatB b0 = MatB::Load(gsB, ks * 16u * 128u + nOff + 0u,  128u, MatrixLayout::RowMajor);
                MatB b1 = MatB::Load(gsB, ks * 16u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
                MatB b2 = MatB::Load(gsB, ks * 16u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
                MatB b3 = MatB::Load(gsB, ks * 16u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
                c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1);
                c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
                c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1);
                c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // 4-pass writeback (32 rows per pass -> only 8 KB gsC!)
        uint nOff = wn * 64u;
        [unroll] for (uint pass = 0; pass < 4u; pass++) {
            if ((wm >> 1) == pass) {
                uint lr = (wm & 1u) * 16u;
                c00.Store(gsC, (lr + 0u) * 128u + nOff + 0u,  128u, MatrixLayout::RowMajor);
                c01.Store(gsC, (lr + 0u) * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
                c02.Store(gsC, (lr + 0u) * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
                c03.Store(gsC, (lr + 0u) * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
                c10.Store(gsC, (lr + 8u) * 128u + nOff + 0u,  128u, MatrixLayout::RowMajor);
                c11.Store(gsC, (lr + 8u) * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
                c12.Store(gsC, (lr + 8u) * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
                c13.Store(gsC, (lr + 8u) * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
            }
            GroupMemoryBarrierWithGroupSync();
            WriteBand(tid, m0, n0, pass * 32u);
            GroupMemoryBarrierWithGroupSync();
        }
    } else {
        // Vendor-adaptive Wave32/64 path (NVIDIA / AMD RDNA): 4 bands of 32 rows
        for (uint band = 0; band < 4u; band++) {
            for (uint i = tid; i < 32u * 128u; i += 256u) gsC[i] = (float16_t)0.0h;
            GroupMemoryBarrierWithGroupSync();
            for (uint wt = wid; wt < 8u; wt += nw) {
                uint lr = (wt >> 1) * 8u;
                uint nOff = (wt & 1u) * 64u;
                MatC c0 = MatC::Splat((float16_t)0.0h), c1 = MatC::Splat((float16_t)0.0h);
                MatC c2 = MatC::Splat((float16_t)0.0h), c3 = MatC::Splat((float16_t)0.0h);
                for (uint k0 = 0; k0 < K; k0 += 32u) {
                    uint4 v0 = (gm < M) ? LoadSrc4(srcOff + (gm * srcStride + k0 + a_col) * 2u)      : uint4(0,0,0,0);
                    uint4 v1 = (gm < M) ? LoadSrc4(srcOff + (gm * srcStride + k0 + a_col + 8u) * 2u) : uint4(0,0,0,0);
                    uint aidx = a_row * 32u + a_col;
                    [unroll] for (uint p = 0; p < 4u; p++) {
                        gsA[aidx + p * 2u]           = asfloat16((uint16_t)(v0[p] & 0xFFFFu));
                        gsA[aidx + p * 2u + 1u]      = asfloat16((uint16_t)(v0[p] >> 16u));
                        gsA[aidx + 8u + p * 2u]      = asfloat16((uint16_t)(v1[p] & 0xFFFFu));
                        gsA[aidx + 8u + p * 2u + 1u] = asfloat16((uint16_t)(v1[p] >> 16u));
                    }
                    uint4 wv = (gn < N) ? LoadW4(wOff + gn * K + k0 + wk_ld) : uint4(0,0,0,0);
                    [unroll] for (uint p = 0; p < 4u; p++) {
                        uint word = wv[p];
                        [unroll] for (uint b = 0; b < 4u; b++) {
                            int q = (int)(word << (24u - b * 8u)) >> 24;
                            gsB[(wk_ld + p * 4u + b) * 128u + wn_ld] = (float16_t)((float)q * sc);
                        }
                    }
                    GroupMemoryBarrierWithGroupSync();
                    [unroll] for (uint ks = 0; ks < 2u; ks++) {
                        MatA a  = MatA::Load(gsA, (band * 32u + lr) * 32u + ks * 16u, 32u, MatrixLayout::RowMajor);
                        MatB b0 = MatB::Load(gsB, ks * 16u * 128u + nOff + 0u,  128u, MatrixLayout::RowMajor);
                        MatB b1 = MatB::Load(gsB, ks * 16u * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
                        MatB b2 = MatB::Load(gsB, ks * 16u * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
                        MatB b3 = MatB::Load(gsB, ks * 16u * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
                        c0.MultiplyAccumulate(a, b0); c1.MultiplyAccumulate(a, b1);
                        c2.MultiplyAccumulate(a, b2); c3.MultiplyAccumulate(a, b3);
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
                c0.Store(gsC, lr * 128u + nOff + 0u,  128u, MatrixLayout::RowMajor);
                c1.Store(gsC, lr * 128u + nOff + 16u, 128u, MatrixLayout::RowMajor);
                c2.Store(gsC, lr * 128u + nOff + 32u, 128u, MatrixLayout::RowMajor);
                c3.Store(gsC, lr * 128u + nOff + 48u, 128u, MatrixLayout::RowMajor);
                GroupMemoryBarrierWithGroupSync();
            }
            WriteBand(tid, m0, n0, band * 32u);
            GroupMemoryBarrierWithGroupSync();
        }
    }
}

