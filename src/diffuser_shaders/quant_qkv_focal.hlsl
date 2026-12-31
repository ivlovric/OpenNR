// OpenNR Klein Diffuser: Focal-attention QKV INT8 quantizer
// Quantizes Q [S, H, 128] -> B0[qDstOff] as [H, S, 128] INT8 + scales [H, S]
// Quantizes K [S, H, 128] -> B0[kDstOff] as [H, S_ext, 128] INT8 + scales [H, S_ext] (slots 0..S-1)
// Quantizes V [S, H, 128] -> B0[vDstOff] as [H, S_ext, 128] INT8 + scales [H, S_ext] (slots 0..S-1)
// Pooled K/V tokens are written directly into slots S..S_ext-1 by focal_pool_kv.hlsl.
cbuffer CB : register(b0) {
    uint S, H, S_ext;
    uint qDstOff, kDstOff, vDstOff;
    uint qScOff, kScOff, vScOff;
    uint pad[7];
};

RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2); // src Q (FP16 [S, H, 128])
RWByteAddressBuffer B3 : register(u3); // src K (FP16 [S, H, 128])
RWByteAddressBuffer B4 : register(u4); // src V (FP16 [S, H, 128])

groupshared float gsWMax[4];

[numthreads(32, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint s = gid.x;
    uint h = gid.y;
    uint kind = gid.z; // 0=Q, 1=K, 2=V
    if (s >= S || h >= H) return;
    uint tid = gtid.x; // 0..31 -> 4 elements per thread

    uint srcAddr = ((s * H + h) * 128u + tid * 4u) * 2u;
    uint2 v = (kind == 0u) ? B2.Load2(srcAddr) : (kind == 1u) ? B3.Load2(srcAddr) : B4.Load2(srcAddr);

    float f0 = f16tof32(v.x & 0xFFFFu);
    float f1 = f16tof32(v.x >> 16u);
    float f2 = f16tof32(v.y & 0xFFFFu);
    float f3 = f16tof32(v.y >> 16u);

    float mx = max(max(abs(f0), abs(f1)), max(abs(f2), abs(f3)));
    float wMax = WaveActiveMax(mx);
    uint lanes = WaveGetLaneCount();
    float tMax = wMax;
    if (lanes < 32u) {
        uint wid = tid / lanes;
        if (WaveIsFirstLane()) gsWMax[wid] = wMax;
        GroupMemoryBarrierWithGroupSync();
        uint nw = 32u / lanes;
        tMax = gsWMax[0];
        [unroll] for (uint w = 1u; w < 4u; w++) {
            if (w < nw) tMax = max(tMax, gsWMax[w]);
        }
    }

    float sc = max(tMax / 127.0f, 1e-8f);
    float invSc = 1.0f / sc;

    uint dstOff = (kind == 0u) ? qDstOff : (kind == 1u) ? kDstOff : vDstOff;
    uint scOff  = (kind == 0u) ? qScOff  : (kind == 1u) ? kScOff  : vScOff;
    uint stride = (kind == 0u) ? S : S_ext;
    uint hsIdx  = h * stride + s;

    if (tid == 0u) B0.Store(scOff + hsIdx * 4u, asuint(sc));

    int q0 = clamp((int)round(f0 * invSc), -127, 127);
    int q1 = clamp((int)round(f1 * invSc), -127, 127);
    int q2 = clamp((int)round(f2 * invSc), -127, 127);
    int q3 = clamp((int)round(f3 * invSc), -127, 127);
    uint packed = ((uint)(q0 & 0xFF)) | (((uint)(q1 & 0xFF)) << 8u) |
                  (((uint)(q2 & 0xFF)) << 16u) | (((uint)(q3 & 0xFF)) << 24u);
    B0.Store(dstOff + hsIdx * 128u + tid * 4u, packed);
}
