// Pure cs_6_2 Tiled Single-Head FlashAttention for AutoencoderKLFlux2 MidBlock (D=512 or D=256, N=H/8*W/8)
// Q in B1, K in B2, V in B3, O in B4 (all NCHW FP16: [D, N]).
// BQ=16 queries/workgroup, BK=8 keys/tile, 256 threads (16 queries x 16 threads/query, D/16 ch/thread in regs).
// Total SLM: D=512 -> 25.5 KB, D=256 -> 13.5 KB (< 32 KB DX12 limit).
#ifndef VAE_ATTN_D
#define VAE_ATTN_D 512u
#endif
#define VAE_CH_PER_THR (VAE_ATTN_D / 16u)

cbuffer CB : register(b0) {
    uint N, D, qBuf, kBuf;
    uint vBuf, oBuf, r6, r7;
    uint r8, r9, r10, r11;
    uint r12, r13, r14, r15;
};
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint LoadB1(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
void StoreB1(uint b, uint o, uint v) { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }

float LoadF16(uint b, uint idx) {
    uint addr = idx * 2u;
    uint w = LoadB1(b, addr & ~3u);
    return f16tof32((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu));
}

groupshared float16_t gsQ[16 * VAE_ATTN_D];
groupshared float16_t gsKV[8 * VAE_ATTN_D];
groupshared float     gsRed[16 * 16]; // 1 KB: partial dot reductions across 16 threads per query
groupshared float     gsS[16 * 8];    // 0.5 KB: attention scores [16][8]

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint qBase = gid.x * 16u;
    uint qL = tid >> 4;     // 0..15 (which query in tile)
    uint tL = tid & 15u;    // 0..15 (which slice of D)
    uint dBase = tL * VAE_CH_PER_THR;

    // Load Q[qBase..qBase+15, 0..D-1] from NCHW [D, N] -> gsQ[qL, d]
    for (uint e = tid; e < 16u * VAE_ATTN_D; e += 256u) {
        uint q_ = e / VAE_ATTN_D;
        uint d_ = e & (VAE_ATTN_D - 1u);
        uint qG = qBase + q_;
        gsQ[e] = (qG < N) ? (float16_t)LoadF16(qBuf, d_ * N + qG) : (float16_t)0.0h;
    }
    GroupMemoryBarrierWithGroupSync();

    float oReg[VAE_CH_PER_THR];
    [unroll] for (uint j = 0u; j < VAE_CH_PER_THR; j++) oReg[j] = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;
    const float scale = rsqrt((float)VAE_ATTN_D);

    for (uint kBase = 0u; kBase < N; kBase += 8u) {
        // 1. Load K[kBase..kBase+7, 0..D-1] -> gsKV
        for (uint e = tid; e < 8u * VAE_ATTN_D; e += 256u) {
            uint k_ = e / VAE_ATTN_D;
            uint d_ = e & (VAE_ATTN_D - 1u);
            uint kG = kBase + k_;
            gsKV[e] = (kG < N) ? (float16_t)LoadF16(kBuf, d_ * N + kG) : (float16_t)0.0h;
        }
        GroupMemoryBarrierWithGroupSync();

        // 2. Compute 8 dot products for this query qL across 16 threads (tL=0..15)
        for (uint k_ = 0u; k_ < 8u; k_++) {
            float p = 0.0f;
            uint qOff = qL * VAE_ATTN_D + dBase;
            uint kOff = k_ * VAE_ATTN_D + dBase;
            [unroll] for (uint j = 0u; j < VAE_CH_PER_THR; j++) {
                p += (float)gsQ[qOff + j] * (float)gsKV[kOff + j];
            }
            gsRed[qL * 16u + tL] = p;
            GroupMemoryBarrierWithGroupSync();
            if (tL == 0u) {
                float s = 0.0f;
                [unroll] for (uint r = 0u; r < 16u; r++) s += gsRed[qL * 16u + r];
                gsS[qL * 8u + k_] = (kBase + k_ < N) ? (s * scale) : -1e30f;
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // 3. Load V[kBase..kBase+7, 0..D-1] -> gsKV
        for (uint e = tid; e < 8u * VAE_ATTN_D; e += 256u) {
            uint k_ = e / VAE_ATTN_D;
            uint d_ = e & (VAE_ATTN_D - 1u);
            uint kG = kBase + k_;
            gsKV[e] = (kG < N) ? (float16_t)LoadF16(vBuf, d_ * N + kG) : (float16_t)0.0h;
        }
        GroupMemoryBarrierWithGroupSync();

        // 4. Online softmax update + O += P * V
        float m_tile = -1e30f;
        [unroll] for (uint k_ = 0u; k_ < 8u; k_++) m_tile = max(m_tile, gsS[qL * 8u + k_]);
        float m_new = max(m_i, m_tile);
        float alpha = exp(m_i - m_new);
        [unroll] for (uint j = 0u; j < VAE_CH_PER_THR; j++) oReg[j] *= alpha;
        l_i *= alpha;

        [unroll] for (uint k_ = 0u; k_ < 8u; k_++) {
            float w = (kBase + k_ < N) ? exp(gsS[qL * 8u + k_] - m_new) : 0.0f;
            l_i += w;
            uint vOff = k_ * VAE_ATTN_D + dBase;
            [unroll] for (uint j = 0u; j < VAE_CH_PER_THR; j++) oReg[j] += w * (float)gsKV[vOff + j];
        }
        m_i = m_new;
        GroupMemoryBarrierWithGroupSync();
    }

    // 5. Normalize and store O to gsQ (reused as scratch for coalesced pair-writes) -> NCHW [D, N]
    float invL = 1.0f / max(l_i, 1e-12f);
    uint qOff = qL * VAE_ATTN_D + dBase;
    [unroll] for (uint j = 0u; j < VAE_CH_PER_THR; j++) {
        gsQ[qOff + j] = (float16_t)clamp(oReg[j] * invL, -65504.0f, 65504.0f);
    }
    GroupMemoryBarrierWithGroupSync();

    // Coalesced NCHW FP16 pair writes (qBase is a multiple of 16 -> even!)
    for (uint e = tid; e < VAE_ATTN_D * 8u; e += 256u) {
        uint d_ = e >> 3;        // 0..D-1
        uint qPair = (e & 7u) * 2u; // 0,2,4..14
        uint qG = qBase + qPair;
        if (qG >= N) continue;
        float v0 = (float)gsQ[qPair * VAE_ATTN_D + d_];
        float v1 = (qG + 1u < N) ? (float)gsQ[(qPair + 1u) * VAE_ATTN_D + d_] : 0.0f;
        uint p = f32tof16(v0) | (f32tof16(v1) << 16u);
        StoreB1(oBuf, (d_ * N + qG) * 2u, p);
    }
}
