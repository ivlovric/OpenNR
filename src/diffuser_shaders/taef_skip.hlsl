// [taef-skip] Gated encoder->decoder skip blend (cs_6_2, shared by the SM 6.10 and standard HLSL paths).
// dec = dec + alpha[c] * sigmoid(gate) * proj, in place on decBuf. NCHW FP16, hw must be even.
cbuffer CB : register(b0) {
    uint decBuf, gateBuf, projBuf, hw;
    uint alphaOff, p5, p6, p7;
    uint p8, p9, p10, p11;
    uint p12, p13, p14, p15;
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint LoadB1(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
void StoreB1(uint b, uint o, uint v) { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }
float2 Unpack(uint w) { return float2(f16tof32(w & 0xFFFFu), f16tof32(w >> 16u)); }

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 dtid : SV_DispatchThreadID) {
    uint c = gid.y;
    uint px = dtid.x * 2u;
    if (px >= hw) return;
    uint o = (c * hw + px) * 2u;
    float a = asfloat(WA.Load(alphaOff + c * 4u));
    float2 d = Unpack(LoadB1(decBuf, o));
    float2 g = Unpack(LoadB1(gateBuf, o));
    float2 p = Unpack(LoadB1(projBuf, o));
    float2 s = 1.0f / (1.0f + exp(-g));
    float2 r = clamp(d + a * s * p, -65504.0f, 65504.0f);
    StoreB1(decBuf, o, f32tof16(r.x) | (f32tof16(r.y) << 16u));
}
