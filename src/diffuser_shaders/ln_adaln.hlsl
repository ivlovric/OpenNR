// LayerNorm(eps=1e-6, no affine) + AdaLN: out = (1 + scale) * ln(x) + shift
// Wave-reduced (WaveActiveSum / WaveActiveMax) + optional fused W8A8 INT8 quantization (qMode=1)
cbuffer CB : register(b0) {
    uint M, D;
    uint srcBuf, dstBuf;
    uint srcOff, dstOff;
    uint shiftOff, scaleOff;
    uint qMode, qDstBuf, qDstOff, qScaleOff;
    uint pad[4];
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint  LoadB (uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void  StoreB (uint b, uint o, uint  v) { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }
void  StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

groupshared float gsSum[32];
groupshared float gsSq[32];
groupshared float gsMax[32];

uint PackI8x4(float a, float b, float c, float d, float invS) {
    int i0 = clamp((int)round(a * invS), -127, 127);
    int i1 = clamp((int)round(b * invS), -127, 127);
    int i2 = clamp((int)round(c * invS), -127, 127);
    int i3 = clamp((int)round(d * invS), -127, 127);
    return (uint(i0) & 0xFFu) | ((uint(i1) & 0xFFu) << 8u) | ((uint(i2) & 0xFFu) << 16u) | ((uint(i3) & 0xFFu) << 24u);
}

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint m = gid.x;
    if (m >= M) return;
    uint tid = gtid.x;
    uint lanes = WaveGetLaneCount();
    uint wid = tid / lanes;
    uint nWaves = 256u / lanes;

    uint rowSrc = srcOff + m * D * 2u;

    // Pass 1: mean & variance via vectorized Load4 + WaveActiveSum
    float s = 0.0f, sq = 0.0f;
    for (uint d = tid * 8u; d < D; d += 256u * 8u) {
        uint4 p = LoadB4(srcBuf, rowSrc + d * 2u);
        [unroll] for (uint j = 0; j < 4u; j++) {
            float v0 = f16tof32(p[j] & 0xFFFFu);
            float v1 = f16tof32(p[j] >> 16u);
            s += v0 + v1;
            sq += v0 * v0 + v1 * v1;
        }
    }
    float ws = WaveActiveSum(s);
    float wq = WaveActiveSum(sq);
    if (WaveIsFirstLane()) { gsSum[wid] = ws; gsSq[wid] = wq; }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        float ts = 0.0f, tq = 0.0f;
        for (uint w = 0u; w < nWaves; w++) { ts += gsSum[w]; tq += gsSq[w]; }
        gsSum[0] = ts / (float)D;
        float var = max(tq / (float)D - gsSum[0] * gsSum[0], 0.0f);
        gsSq[0] = rsqrt(var + 1e-6f);
    }
    GroupMemoryBarrierWithGroupSync();

    float mean   = gsSum[0];
    float invStd = gsSq[0];

    if (qMode == 0u) {
        uint rowDst = dstOff + m * D * 2u;
        for (uint d = tid * 8u; d < D; d += 256u * 8u) {
            uint4 p = LoadB4(srcBuf, rowSrc + d * 2u);
            uint4 sc0 = WA.Load4(scaleOff + d * 4u);
            uint4 sc1 = WA.Load4(scaleOff + (d + 4u) * 4u);
            uint4 sh0 = WA.Load4(shiftOff + d * 4u);
            uint4 sh1 = WA.Load4(shiftOff + (d + 4u) * 4u);
            uint4 out4;
            [unroll] for (uint j = 0; j < 2u; j++) {
                float v0 = (f16tof32(p[j] & 0xFFFFu) - mean) * invStd;
                float v1 = (f16tof32(p[j] >> 16u)    - mean) * invStd;
                float y0 = (1.0f + asfloat(sc0[j * 2u]))      * v0 + asfloat(sh0[j * 2u]);
                float y1 = (1.0f + asfloat(sc0[j * 2u + 1u])) * v1 + asfloat(sh0[j * 2u + 1u]);
                out4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
            }
            [unroll] for (uint j = 0; j < 2u; j++) {
                float v0 = (f16tof32(p[j + 2u] & 0xFFFFu) - mean) * invStd;
                float v1 = (f16tof32(p[j + 2u] >> 16u)    - mean) * invStd;
                float y0 = (1.0f + asfloat(sc1[j * 2u]))      * v0 + asfloat(sh1[j * 2u]);
                float y1 = (1.0f + asfloat(sc1[j * 2u + 1u])) * v1 + asfloat(sh1[j * 2u + 1u]);
                out4[j + 2u] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
            }
            StoreB4(dstBuf, rowDst + d * 2u, out4);
        }
    } else {
        // Fused AdaLN + per-row INT8 quantization (D=3072 -> each thread handles at most 2 iterations of 8 = 16 vals in registers!)
        float yBuf[16];
        float lmax = 0.0f;
        uint cnt = 0u;
        [unroll] for (uint it = 0u; it < 2u; it++) {
            uint d = tid * 8u + it * (256u * 8u);
            if (d < D) {
                uint4 p = LoadB4(srcBuf, rowSrc + d * 2u);
                uint4 sc0 = WA.Load4(scaleOff + d * 4u);
                uint4 sc1 = WA.Load4(scaleOff + (d + 4u) * 4u);
                uint4 sh0 = WA.Load4(shiftOff + d * 4u);
                uint4 sh1 = WA.Load4(shiftOff + (d + 4u) * 4u);
                [unroll] for (uint j = 0; j < 2u; j++) {
                    float v0 = (f16tof32(p[j] & 0xFFFFu) - mean) * invStd;
                    float v1 = (f16tof32(p[j] >> 16u)    - mean) * invStd;
                    float y0 = clamp((1.0f + asfloat(sc0[j * 2u]))      * v0 + asfloat(sh0[j * 2u]),      -65504.0f, 65504.0f);
                    float y1 = clamp((1.0f + asfloat(sc0[j * 2u + 1u])) * v1 + asfloat(sh0[j * 2u + 1u]), -65504.0f, 65504.0f);
                    yBuf[it * 8u + j * 2u]      = y0;
                    yBuf[it * 8u + j * 2u + 1u] = y1;
                    lmax = max(lmax, max(abs(y0), abs(y1)));
                }
                [unroll] for (uint j = 0; j < 2u; j++) {
                    float v0 = (f16tof32(p[j + 2u] & 0xFFFFu) - mean) * invStd;
                    float v1 = (f16tof32(p[j + 2u] >> 16u)    - mean) * invStd;
                    float y0 = clamp((1.0f + asfloat(sc1[j * 2u]))      * v0 + asfloat(sh1[j * 2u]),      -65504.0f, 65504.0f);
                    float y1 = clamp((1.0f + asfloat(sc1[j * 2u + 1u])) * v1 + asfloat(sh1[j * 2u + 1u]), -65504.0f, 65504.0f);
                    yBuf[it * 8u + 4u + j * 2u]      = y0;
                    yBuf[it * 8u + 4u + j * 2u + 1u] = y1;
                    lmax = max(lmax, max(abs(y0), abs(y1)));
                }
                cnt++;
            }
        }
        float wm = WaveActiveMax(lmax);
        if (WaveIsFirstLane()) gsMax[wid] = wm;
        GroupMemoryBarrierWithGroupSync();
        if (tid == 0u) {
            float gm = 0.0f;
            for (uint w = 0u; w < nWaves; w++) gm = max(gm, gsMax[w]);
            float aSc = max(gm, 1e-8f) / 127.0f;
            gsMax[0] = 1.0f / aSc;
            B3.Store(qScaleOff + m * 4u, asuint(aSc));
        }
        GroupMemoryBarrierWithGroupSync();
        float invS = gsMax[0];
        uint rowQ = qDstOff + m * D;
        [unroll] for (uint it = 0u; it < 2u; it++) {
            uint d = tid * 8u + it * (256u * 8u);
            if (d < D) {
                uint q0 = PackI8x4(yBuf[it*8u+0], yBuf[it*8u+1], yBuf[it*8u+2], yBuf[it*8u+3], invS);
                uint q1 = PackI8x4(yBuf[it*8u+4], yBuf[it*8u+5], yBuf[it*8u+6], yBuf[it*8u+7], invS);
                StoreB(qDstBuf, rowQ + d,      q0);
                StoreB(qDstBuf, rowQ + d + 4u, q1);
            }
        }
    }
}
