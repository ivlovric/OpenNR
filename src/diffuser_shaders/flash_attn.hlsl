// Zero-spill cs_6_2 Tiled Online-Softmax FlashAttention: BQ=16, BK=16, D=128 (asfloat16 + exp2)
cbuffer CB : register(b0) {
    uint S, H;
    uint qBuf, kBuf, vBuf, oBuf;
    uint qOff, kOff, vOff, oOff;
    uint pad[6];
};
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

groupshared float16_t gsK[16][128];
groupshared float16_t gsV[16][128];

[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint qi = tid >> 3;
    uint ti = tid & 7u;
    uint d0 = ti * 16u;
    uint h = gid.y;
    uint qTok = gid.x * 16u + qi;
    uint stride = H * 128u * 2u;
    uint hOff = h * 128u * 2u;
    uint lane = WaveGetLaneIndex();

    float qv[16];
    float acc[16];
    [unroll] for (uint j = 0; j < 16u; j++) acc[j] = 0.0f;
    if (qTok < S) {
        uint base = qOff + qTok * stride + hOff + d0 * 2u;
        uint4 p0 = LoadB4(qBuf, base);
        uint4 p1 = LoadB4(qBuf, base + 16u);
        [unroll] for (uint j = 0; j < 4u; j++) {
            qv[j * 2u]           = f16tof32(p0[j] & 0xFFFFu);
            qv[j * 2u + 1u]      = f16tof32(p0[j] >> 16u);
            qv[8u + j * 2u]      = f16tof32(p1[j] & 0xFFFFu);
            qv[8u + j * 2u + 1u] = f16tof32(p1[j] >> 16u);
        }
    } else {
        [unroll] for (uint j = 0; j < 16u; j++) qv[j] = 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    const float scaleLog2 = 0.12751742848988276f;

    for (uint k0 = 0; k0 < S; k0 += 16u) {
        uint kTok = k0 + qi;
        if (kTok < S) {
            uint kBase = kOff + kTok * stride + hOff + d0 * 2u;
            uint vBase = vOff + kTok * stride + hOff + d0 * 2u;
            uint4 kp0 = LoadB4(kBuf, kBase); uint4 kp1 = LoadB4(kBuf, kBase + 16u);
            uint4 vp0 = LoadB4(vBuf, vBase); uint4 vp1 = LoadB4(vBuf, vBase + 16u);
            [unroll] for (uint j = 0; j < 4u; j++) {
                gsK[qi][d0 + j * 2u]           = asfloat16((uint16_t)(kp0[j] & 0xFFFFu));
                gsK[qi][d0 + j * 2u + 1u]      = asfloat16((uint16_t)(kp0[j] >> 16u));
                gsK[qi][d0 + 8u + j * 2u]      = asfloat16((uint16_t)(kp1[j] & 0xFFFFu));
                gsK[qi][d0 + 8u + j * 2u + 1u] = asfloat16((uint16_t)(kp1[j] >> 16u));
                gsV[qi][d0 + j * 2u]           = asfloat16((uint16_t)(vp0[j] & 0xFFFFu));
                gsV[qi][d0 + j * 2u + 1u]      = asfloat16((uint16_t)(vp0[j] >> 16u));
                gsV[qi][d0 + 8u + j * 2u]      = asfloat16((uint16_t)(vp1[j] & 0xFFFFu));
                gsV[qi][d0 + 8u + j * 2u + 1u] = asfloat16((uint16_t)(vp1[j] >> 16u));
            }
        } else {
            [unroll] for (uint j = 0; j < 16u; j++) { gsK[qi][d0 + j] = (float16_t)0.0h; gsV[qi][d0 + j] = (float16_t)0.0h; }
        }
        GroupMemoryBarrierWithGroupSync();

        uint kEnd = min(16u, S - k0);
        for (uint k = 0; k < kEnd; k++) {
            float score = 0.0f;
            [unroll] for (uint j = 0; j < 16u; j++) score += qv[j] * (float)gsK[k][d0 + j];
            score += WaveReadLaneAt(score, lane ^ 1u);
            score += WaveReadLaneAt(score, lane ^ 2u);
            score += WaveReadLaneAt(score, lane ^ 4u);
            score *= scaleLog2;

            float m_new = max(m_i, score);
            float alpha = exp2(m_i - m_new);
            float p = exp2(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;
            [unroll] for (uint j = 0; j < 16u; j++) acc[j] = acc[j] * alpha + p * (float)gsV[k][d0 + j];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (qTok < S) {
        float invL = 1.0f / max(l_i, 1e-12f);
        uint4 o0, o1;
        [unroll] for (uint j = 0; j < 4u; j++) {
            float a0 = clamp(acc[j * 2u]           * invL, -65504.0f, 65504.0f);
            float a1 = clamp(acc[j * 2u + 1u]      * invL, -65504.0f, 65504.0f);
            float a2 = clamp(acc[8u + j * 2u]      * invL, -65504.0f, 65504.0f);
            float a3 = clamp(acc[8u + j * 2u + 1u] * invL, -65504.0f, 65504.0f);
            o0[j] = f32tof16(a0) | (f32tof16(a1) << 16u);
            o1[j] = f32tof16(a2) | (f32tof16(a3) << 16u);
        }
        uint outBase = oOff + qTok * stride + hOff + d0 * 2u;
        StoreB4(oBuf, outBase, o0);
        StoreB4(oBuf, outBase + 16u, o1);
    }
}

