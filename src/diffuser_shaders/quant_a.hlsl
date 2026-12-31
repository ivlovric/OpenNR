// OpenNR Klein Diffuser: Wave-reduced per-row FP16 -> INT8 activation quantizer (1 barrier)
cbuffer CB : register(b0) {
    uint M, K, srcBuf, dstBuf;
    uint srcOff, dstOff, scaleBuf, scaleOff;
    uint pad[8];
};
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void StoreB2(uint b, uint o, uint2 v) { if(b==0)B0.Store2(o,v); else if(b==1)B1.Store2(o,v); else if(b==2)B2.Store2(o,v); else if(b==3)B3.Store2(o,v); else B4.Store2(o,v); }
void StoreB1(uint b, uint o, uint v) { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }

groupshared float gsWaveMax[16];

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint row = gid.x;
    if (row >= M) return;
    uint tid = gtid.x;
    uint rowSrc = srcOff + row * K * 2u;
    uint rowDst = dstOff + row * K;

    float mx = 0.0f;
    for (uint k = tid * 8u; k < K; k += 256u * 8u) {
        uint4 v = LoadB4(srcBuf, rowSrc + k * 2u);
        [unroll] for (uint j = 0; j < 4u; j++) {
            mx = max(mx, max(abs(f16tof32(v[j] & 0xFFFFu)), abs(f16tof32(v[j] >> 16u))));
        }
    }
    float wMax = WaveActiveMax(mx);
    uint lanes = WaveGetLaneCount();
    uint wid = tid / lanes;
    uint nw = 256u / lanes;
    if (WaveIsFirstLane()) gsWaveMax[wid] = wMax;
    GroupMemoryBarrierWithGroupSync();

    float rowMax = 0.0f;
    [unroll] for (uint w = 0; w < 16u; w++) {
        if (w < nw) rowMax = max(rowMax, gsWaveMax[w]);
    }
    float sc = max(rowMax / 127.0f, 1e-8f);
    float invSc = 1.0f / sc;
    if (tid == 0u) StoreB1(scaleBuf, scaleOff + row * 4u, asuint(sc));

    for (uint k = tid * 8u; k < K; k += 256u * 8u) {
        uint4 v = LoadB4(srcBuf, rowSrc + k * 2u);
        uint2 packed = uint2(0, 0);
        [unroll] for (uint j = 0; j < 4u; j++) {
            int q0 = clamp((int)round(f16tof32(v[j] & 0xFFFFu) * invSc), -127, 127);
            int q1 = clamp((int)round(f16tof32(v[j] >> 16u)    * invSc), -127, 127);
            uint pair = ((uint)(q0 & 0xFF)) | (((uint)(q1 & 0xFF)) << 8u);
            if (j < 2u) packed.x |= (pair << (j * 16u));
            else        packed.y |= (pair << ((j - 2u) * 16u));
        }
        StoreB2(dstBuf, rowDst + k, packed);
    }
}
