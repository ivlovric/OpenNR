// OpenNR Klein Diffuser: cs_6_2 Fallback W4A8 GEMM (64x64 tile, symmetric INT4 + UINT8 group scales + INT8 A)
#include "gpu_presets.hlsli"
#ifndef W4_GROUP_SIZE
#define W4_GROUP_SIZE 64u
#endif

cbuffer CB : register(b0) {
    uint M, N, K;
    uint srcBuf, dstBuf, wBuf;
    uint srcOff, dstOff, wOff, sOff;
    uint mode, gateOff;
    uint srcStride, dstStride;
    uint aScaleOff, gsOff;
};

ByteAddressBuffer W0 : register(t0);
ByteAddressBuffer W1 : register(t1);
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint LoadSrc1(uint o) { return srcBuf==0?B0.Load(o):srcBuf==1?B1.Load(o):srcBuf==2?B2.Load(o):srcBuf==3?B3.Load(o):B4.Load(o); }
uint2 LoadDst2(uint o) { return dstBuf==0?B0.Load2(o):dstBuf==1?B1.Load2(o):dstBuf==2?B2.Load2(o):dstBuf==3?B3.Load2(o):B4.Load2(o); }
void StoreDst2(uint o, uint2 v) { if(dstBuf==0)B0.Store2(o,v); else if(dstBuf==1)B1.Store2(o,v); else if(dstBuf==2)B2.Store2(o,v); else if(dstBuf==3)B3.Store2(o,v); else B4.Store2(o,v); }
uint LoadW1(uint o) { return (wBuf == 0) ? W0.Load(o) : W1.Load(o); }

groupshared float16_t4 gsA[64][4];
groupshared float16_t4 gsB[16][16];
groupshared float gsS[64];
groupshared float gsG[64];
groupshared float gsAS[64];
groupshared float gsGS[64];

float4 Unpack4I8ToF4(uint w) {
    int b0 = ((int)(w << 24)) >> 24;
    int b1 = ((int)(w << 16)) >> 24;
    int b2 = ((int)(w << 8))  >> 24;
    int b3 = ((int)w)         >> 24;
    return float4((float)b0, (float)b1, (float)b2, (float)b3);
}

[numthreads(16, 16, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tx = gtid.x, ty = gtid.y;
    uint tid = ty * 16u + tx;
    uint n0 = gid.x * 64u;
    uint m0 = gid.y * 64u;
    uint tileN = n0 >> 7;
    uint subN  = (n0 >> 6) & 1u;
    uint nGroups = K / W4_GROUP_SIZE;

    if (tid < 64u) {
        uint gn = n0 + tid, gm = m0 + tid;
        gsS[tid]  = (gn < N) ? asfloat(WA.Load(sOff + gn * 4u)) : 0.0f;
        gsG[tid]  = (mode == 1u && gn < N) ? asfloat(WA.Load(gateOff + gn * 4u)) : 1.0f;
        gsAS[tid] = (gm < M) ? asfloat(B3.Load(aScaleOff + gm * 4u)) : 0.0f;
    }
    GroupMemoryBarrierWithGroupSync();

    float4 acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0;
    uint mr = ty * 4u;

    for (uint g = 0; g < nGroups; g++) {
        if (tid < 16u) {
            uint sp = LoadW1(gsOff + (tileN * nGroups + g) * 128u + subN * 64u + tid * 4u);
            gsGS[tid * 4u + 0u] = (float)(sp & 0xFFu);
            gsGS[tid * 4u + 1u] = (float)((sp >> 8u)  & 0xFFu);
            gsGS[tid * 4u + 2u] = (float)((sp >> 16u) & 0xFFu);
            gsGS[tid * 4u + 3u] = (float)(sp >> 24u);
        }
        GroupMemoryBarrierWithGroupSync();

        for (uint kSub = 0; kSub < W4_GROUP_SIZE; kSub += 16u) {
            uint k0 = g * W4_GROUP_SIZE + kSub;
            uint ar = tid >> 2, ak4 = tid & 3u;
            uint gm = m0 + ar;
            uint aw = (gm < M) ? LoadSrc1(srcOff + gm * srcStride + k0 + ak4 * 4u) : 0u;
            gsA[ar][ak4] = (float16_t4)Unpack4I8ToF4(aw);

            if (tid < 128u) {
                uint bk = tid >> 3;
                uint bu = tid & 7u;
                uint p = LoadW1(wOff + (tileN * K + (k0 + bk)) * 64u + (subN * 8u + bu) * 4u);
                float4 q0 = float4((float)(((int)(p << 28)) >> 28), (float)(((int)(p << 20)) >> 28),
                                   (float)(((int)(p << 12)) >> 28), (float)(((int)(p << 4))  >> 28));
                float4 q1 = float4((float)(((int)(p << 24)) >> 28), (float)(((int)(p << 16)) >> 28),
                                   (float)(((int)(p << 8))  >> 28), (float)(((int)p)         >> 28));
                uint c0 = bu * 8u;
                float4 s0 = float4(gsGS[c0+0], gsGS[c0+1], gsGS[c0+2], gsGS[c0+3]);
                float4 s1 = float4(gsGS[c0+4], gsGS[c0+5], gsGS[c0+6], gsGS[c0+7]);
                gsB[bk][bu * 2u + 0u] = (float16_t4)(q0 * s0);
                gsB[bk][bu * 2u + 1u] = (float16_t4)(q1 * s1);
            }
            GroupMemoryBarrierWithGroupSync();

            float16_t4 t0 = 0, t1 = 0, t2 = 0, t3 = 0;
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
    }

    uint nc = tx * 4u;
    uint gc = n0 + nc;
    if (gc >= N) return;
    float4 sc = float4(gsS[nc], gsS[nc+1u], gsS[nc+2u], gsS[nc+3u]);
    float4 gv = float4(gsG[nc], gsG[nc+1u], gsG[nc+2u], gsG[nc+3u]);

    [unroll] for (uint i = 0; i < 4u; i++) {
        uint row = m0 + mr + i;
        if (row >= M) break;
        float aSc = gsAS[mr + i];
        float4 y = ((i==0u)?acc0:(i==1u)?acc1:(i==2u)?acc2:acc3) * (aSc * sc);
        uint addr = dstOff + (row * dstStride + gc) * 2u;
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
