// OpenNR Klein Diffuser: Optimized Standard HLSL cs_6_2 W8A16 Tiled GEMM Fallback
// BM=64, BN=64, BK=16, 16x16 threads (4x4 register blocking), float16_t4 vectorized math + Load4 + L2 swizzle
#include "gpu_presets.hlsli"

cbuffer CB : register(b0) {
    uint M, N, K;
    uint srcBuf, dstBuf, wBuf;
    uint srcOff, dstOff, wOff, sOff;
    uint mode, gateOff;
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

uint2 LoadSrc2(uint o) { return srcBuf==0?B0.Load2(o):srcBuf==1?B1.Load2(o):srcBuf==2?B2.Load2(o):srcBuf==3?B3.Load2(o):B4.Load2(o); }
uint2 LoadDst2(uint o) { return dstBuf==0?B0.Load2(o):dstBuf==1?B1.Load2(o):dstBuf==2?B2.Load2(o):dstBuf==3?B3.Load2(o):B4.Load2(o); }
void StoreDst2(uint o, uint2 v) { if(dstBuf==0)B0.Store2(o,v); else if(dstBuf==1)B1.Store2(o,v); else if(dstBuf==2)B2.Store2(o,v); else if(dstBuf==3)B3.Store2(o,v); else B4.Store2(o,v); }
uint LoadW1(uint o) { return (wBuf == 0) ? W0.Load(o) : W1.Load(o); }

// SLM: 64*16*2 (2 KB) + 16*64*2 (2 KB) + 0.5 KB = 4.5 KB -> max occupancy!
groupshared float16_t4 gsA[64][4];   // [m][k/4]
groupshared float16_t4 gsB[16][16];  // [k][n/4]
groupshared float gsS[64];
groupshared float gsG[64];

[numthreads(16, 16, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tx = gtid.x, ty = gtid.y;
    uint tid = ty * 16u + tx;

    uint gridN = (N + 63u) >> 6;
    uint gridM = (M + 63u) >> 6;
    uint linearId = gid.y * gridN + gid.x;
    uint groupW = LIN_L2_SWIZZLE;
    uint tilesPerSuper = groupW * gridM;
    uint superIdx = linearId / tilesPerSuper;
    uint inSuper = linearId - superIdx * tilesPerSuper;
    uint firstN = superIdx * groupW;
    uint curGroupW = min(groupW, gridN - firstN);
    uint tileM = inSuper / curGroupW;
    uint tileN = firstN + (inSuper - tileM * curGroupW);

    uint m0 = tileM * 64u;
    uint n0 = tileN * 64u;

    if (tid < 64u) {
        uint gn = n0 + tid;
        gsS[tid] = (gn < N) ? asfloat(WA.Load(sOff + gn * 4u)) : 0.0f;
        gsG[tid] = (mode == 1u && gn < N) ? asfloat(WA.Load(gateOff + gn * 4u)) : 1.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    // Accumulate in float4 (16 floats = 4 rows x 4 cols)
    float4 acc0 = float4(0,0,0,0);
    float4 acc1 = float4(0,0,0,0);
    float4 acc2 = float4(0,0,0,0);
    float4 acc3 = float4(0,0,0,0);

    // 256 threads load A [64 x 16] = 64 rows x 4 float16_t4 (1 uint2 per thread)
    uint a_row = tid >> 2;         // 0..63
    uint a_k4  = tid & 3u;         // 0..3
    uint gm = m0 + a_row;

    // 256 threads load W [64 x 16] = 16 n-groups x 4 k-groups? Easier: 64 n x 4 k4 (1 uint = 4 int8 per thread)
    uint w_n  = tid >> 2;          // 0..63
    uint w_k4 = tid & 3u;          // 0..3
    uint gn = n0 + w_n;

    uint mr = ty * 4u;

    for (uint k0 = 0; k0 < K; k0 += 16u) {
        if (gm < M) {
            uint2 av = LoadSrc2(srcOff + (gm * srcStride + k0 + a_k4 * 4u) * 2u);
            gsA[a_row][a_k4] = float16_t4(
                asfloat16((uint16_t)(av.x & 0xFFFFu)),
                asfloat16((uint16_t)(av.x >> 16u)),
                asfloat16((uint16_t)(av.y & 0xFFFFu)),
                asfloat16((uint16_t)(av.y >> 16u))
            );
        } else {
            gsA[a_row][a_k4] = (float16_t4)0.0h;
        }

        // Load 4 int8 for (gn, k0 + w_k4*4 .. +3), store into gsB[k][n/4] lane (n&3)
        // Wait: to avoid RMW on float16_t4, use 16 threads per 4-col group? Simpler: load 4 cols x 1 k per thread!
        // Let's map: k = tid >> 4 (0..15), n4 = tid & 15 (0..15) -> loads 4 adjacent n? No, W is [N][K] row-major!
        // Better: keep groupshared float16_t gsB_s[16][65] for bank-conflict-free scalar store, then read 4 floats!
        uint wv = (gn < N) ? LoadW1(wOff + gn * K + k0 + w_k4 * 4u) : 0u;
        uint nb = w_n >> 2;
        uint nl = w_n & 3u;
        // Write to scalar-indexed gsB via component
        float16_t s0 = (float16_t)((int)(wv << 24) >> 24);
        float16_t s1 = (float16_t)((int)(wv << 16) >> 24);
        float16_t s2 = (float16_t)((int)(wv <<  8) >> 24);
        float16_t s3 = (float16_t)((int)(wv)       >> 24);
        gsB[w_k4 * 4u + 0u][nb][nl] = s0;
        gsB[w_k4 * 4u + 1u][nb][nl] = s1;
        gsB[w_k4 * 4u + 2u][nb][nl] = s2;
        gsB[w_k4 * 4u + 3u][nb][nl] = s3;
        GroupMemoryBarrierWithGroupSync();

        float16_t4 t0 = (float16_t4)0.0h, t1 = (float16_t4)0.0h, t2 = (float16_t4)0.0h, t3 = (float16_t4)0.0h;
        [unroll] for (uint k4 = 0; k4 < 4u; k4++) {
            float16_t4 a0v = gsA[mr + 0u][k4];
            float16_t4 a1v = gsA[mr + 1u][k4];
            float16_t4 a2v = gsA[mr + 2u][k4];
            float16_t4 a3v = gsA[mr + 3u][k4];
            float16_t4 b0 = gsB[k4 * 4u + 0u][tx];
            float16_t4 b1 = gsB[k4 * 4u + 1u][tx];
            float16_t4 b2 = gsB[k4 * 4u + 2u][tx];
            float16_t4 b3 = gsB[k4 * 4u + 3u][tx];
            t0 += a0v.x * b0 + a0v.y * b1 + a0v.z * b2 + a0v.w * b3;
            t1 += a1v.x * b0 + a1v.y * b1 + a1v.z * b2 + a1v.w * b3;
            t2 += a2v.x * b0 + a2v.y * b1 + a2v.z * b2 + a2v.w * b3;
            t3 += a3v.x * b0 + a3v.y * b1 + a3v.z * b2 + a3v.w * b3;
        }
        acc0 += (float4)t0; acc1 += (float4)t1; acc2 += (float4)t2; acc3 += (float4)t3;
        GroupMemoryBarrierWithGroupSync();
    }

    uint nc = tx * 4u;
    uint gc = n0 + nc;
    if (gc >= N) return;
    float4 sc = float4(gsS[nc], gsS[nc+1u], gsS[nc+2u], gsS[nc+3u]);
    float4 gv = float4(gsG[nc], gsG[nc+1u], gsG[nc+2u], gsG[nc+3u]);
    float4 rows[4] = { acc0 * sc, acc1 * sc, acc2 * sc, acc3 * sc };

    [unroll] for (uint i = 0; i < 4u; i++) {
        uint row = m0 + mr + i;
        if (row >= M) break;
        uint addr = dstOff + (row * dstStride + gc) * 2u;
        float4 y = rows[i];
        if (mode == 1u) {
            uint2 prev = LoadDst2(addr);
            y.x = f16tof32(prev.x & 0xFFFFu) + gv.x * y.x;
            y.y = f16tof32(prev.x >> 16u)    + gv.y * y.y;
            y.z = f16tof32(prev.y & 0xFFFFu) + gv.z * y.z;
            y.w = f16tof32(prev.y >> 16u)    + gv.w * y.w;
        }
        y = clamp(y, -65504.0f, 65504.0f);
        uint2 out2;
        out2.x = f32tof16(y.x) | (f32tof16(y.y) << 16u);
        out2.y = f32tof16(y.z) | (f32tof16(y.w) << 16u);
        StoreDst2(addr, out2);
    }
}
