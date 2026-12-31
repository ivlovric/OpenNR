// OpenNR NVIDIA Opt SwiGLU Variant B: 2x Load4/Store4 (16 fp16/thread) + 2D grid + fast exp2/rcp
cbuffer CB : register(b0) {
    uint mode, M, tokOff, srcBuf;
    uint dstBuf, srcOff, dstOff, auxBuf;
    uint auxOff, p9, p10, p11;
    uint p12, p13, p14, p15;
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }
float silu_fast(float x) { return x * rcp(1.0f + exp2(-x * 1.4426950408889634f)); }

[numthreads(256, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint mlpH = (p9 != 0u) ? p9 : 9216u;
    uint m = dtid.y;
    if (m >= M) return;
    uint cBase = dtid.x * 16u;
    uint inStride = mlpH * 2u;
    [unroll] for (uint u = 0u; u < 2u; u++) {
        uint c8 = cBase + u * 8u;
        if (c8 >= mlpH) return;
        uint baseA = srcOff + (m * inStride + c8) * 2u;
        uint4 pA = LoadB4(srcBuf, baseA);
        uint4 pB = LoadB4(srcBuf, baseA + mlpH * 2u);
        uint4 o4;
        [unroll] for (uint j = 0u; j < 4u; j++) {
            float y0 = silu_fast(f16tof32(pA[j] & 0xFFFFu)) * f16tof32(pB[j] & 0xFFFFu);
            float y1 = silu_fast(f16tof32(pA[j] >> 16u))    * f16tof32(pB[j] >> 16u);
            o4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
        }
        StoreB4(dstBuf, dstOff + (m * mlpH + c8) * 2u, o4);
    }
}
