// OpenNR Klein Diffuser: Load-time GPU INT8 [N][K] -> Packed INT4 [N/128][K][64B] + UINT8 group scales [N/128][K/G][128B]
// Group scale s_int in [0, 18] so q4 * s_int fits directly in int8 [-126, 126] on the existing per-channel scale!
#ifndef W4_GROUP_SIZE
#define W4_GROUP_SIZE 64u
#endif

cbuffer CB : register(b0) {
    uint N, K, gsDstOff, groupSize;
    uint pad[12];
};

RWByteAddressBuffer B0 : register(u0); // dst: packed INT4 weights at 0, UINT8 group scales at gsDstOff
RWByteAddressBuffer B1 : register(u1); // src: raw INT8 [N][K] at 0

groupshared uint gsS8[128];
groupshared uint gsQ[16][128];

[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint g = gid.x;
    uint tileN = gid.y;
    uint tid = gtid.x;
    uint n = tileN * 128u + tid;
    uint G = W4_GROUP_SIZE;
    uint nGroups = K / G;
    uint k0 = g * G;

    int mx = 0;
    uint srcBase = n * K + k0;
    if (n < N) {
        for (uint i = 0; i < (G >> 2); i++) {
            uint w4 = B1.Load(srcBase + i * 4u);
            int b0 = ((int)(w4 << 24)) >> 24;
            int b1 = ((int)(w4 << 16)) >> 24;
            int b2 = ((int)(w4 << 8))  >> 24;
            int b3 = ((int)w4)         >> 24;
            mx = max(mx, max(max(abs(b0), abs(b1)), max(abs(b2), abs(b3))));
        }
    }
    uint sInt = (n < N && mx > 0) ? clamp((uint)((mx + 5) / 7), 1u, 18u) : 0u;
    float invScale = (sInt > 0u) ? (1.0f / (float)sInt) : 0.0f;
    gsS8[tid] = sInt;
    GroupMemoryBarrierWithGroupSync();

    if (tid < 32u) {
        uint packedS =  gsS8[tid * 4u + 0u]        | (gsS8[tid * 4u + 1u] << 8u) |
                       (gsS8[tid * 4u + 2u] << 16u) | (gsS8[tid * 4u + 3u] << 24u);
        B0.Store(gsDstOff + (tileN * nGroups + g) * 128u + tid * 4u, packedS);
    }

    for (uint kSub = 0; kSub < G; kSub += 16u) {
        if (n < N && sInt > 0u) {
            [unroll] for (uint q = 0; q < 4u; q++) {
                uint w4 = B1.Load(srcBase + kSub + q * 4u);
                int b0 = ((int)(w4 << 24)) >> 24;
                int b1 = ((int)(w4 << 16)) >> 24;
                int b2 = ((int)(w4 << 8))  >> 24;
                int b3 = ((int)w4)         >> 24;
                gsQ[q * 4u + 0u][tid] = ((uint)clamp((int)round((float)b0 * invScale), -7, 7)) & 0xFu;
                gsQ[q * 4u + 1u][tid] = ((uint)clamp((int)round((float)b1 * invScale), -7, 7)) & 0xFu;
                gsQ[q * 4u + 2u][tid] = ((uint)clamp((int)round((float)b2 * invScale), -7, 7)) & 0xFu;
                gsQ[q * 4u + 3u][tid] = ((uint)clamp((int)round((float)b3 * invScale), -7, 7)) & 0xFu;
            }
        } else {
            [unroll] for (uint kk = 0; kk < 16u; kk++) gsQ[kk][tid] = 0u;
        }
        GroupMemoryBarrierWithGroupSync();

        uint kk = tid >> 3;
        uint uBase = (tid & 7u) * 2u;
        [unroll] for (uint d = 0; d < 2u; d++) {
            uint ui = uBase + d;
            uint nb = ui * 8u;
            uint lo =  gsQ[kk][nb + 0u]        | (gsQ[kk][nb + 1u] << 8u)  |
                      (gsQ[kk][nb + 2u] << 16u) | (gsQ[kk][nb + 3u] << 24u);
            uint hi = (gsQ[kk][nb + 4u] << 4u)  | (gsQ[kk][nb + 5u] << 12u) |
                      (gsQ[kk][nb + 6u] << 20u) | (gsQ[kk][nb + 7u] << 28u);
            uint dstOff = ((tileN * K + (k0 + kSub + kk)) * 16u + ui) * 4u;
            B0.Store(dstOff, lo | hi);
        }
        GroupMemoryBarrierWithGroupSync();
    }
}
