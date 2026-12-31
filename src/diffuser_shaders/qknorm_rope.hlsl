// In-place QK-RMSNorm (head_dim=128, eps=1e-6) + baked RoPE (cos, sin)
cbuffer CB : register(b0) {
    uint S, H, tokOff; // tokOff = starting token index in rope_cos/rope_sin
    uint bufIdx, bufOff;
    uint normOff, cosOff, sinOff;
    uint pad[8];
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint LoadB(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
void StoreB(uint b, uint o, uint v) { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }

groupshared float gsSq[64];
groupshared float gsX[128];

[numthreads(64, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint s = gid.x;
    uint h = gid.y;
    if (s >= S || h >= H) return;
    uint tid = gtid.x; // 0..63 -> handles pair (2*tid, 2*tid+1)
    uint d0 = tid * 2u;
    uint base = bufOff + ((s * H + h) * 128u + d0) * 2u;
    uint p = LoadB(bufIdx, base);
    float x0 = f16tof32(p & 0xFFFFu);
    float x1 = f16tof32(p >> 16u);
    gsSq[tid] = x0 * x0 + x1 * x1;
    GroupMemoryBarrierWithGroupSync();
    for (uint st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) gsSq[tid] += gsSq[tid + st];
        GroupMemoryBarrierWithGroupSync();
    }
    float invRms = rsqrt(gsSq[0] / 128.0f + 1e-6f);
    float w0 = asfloat(WA.Load(normOff + d0 * 4u));
    float w1 = asfloat(WA.Load(normOff + (d0 + 1u) * 4u));
    x0 = x0 * invRms * w0;
    x1 = x1 * invRms * w1;

    uint rBase = (tokOff + s) * 128u + d0;
    float c0 = asfloat(WA.Load(cosOff + rBase * 4u));
    float c1 = asfloat(WA.Load(cosOff + (rBase + 1u) * 4u));
    float s0 = asfloat(WA.Load(sinOff + rBase * 4u));
    float s1 = asfloat(WA.Load(sinOff + (rBase + 1u) * 4u));
    // Interleaved pair rotation: [-x_imag, x_real]
    float y0 = x0 * c0 - x1 * s0;
    float y1 = x1 * c1 + x0 * s1;
    StoreB(bufIdx, base, f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u));
}
