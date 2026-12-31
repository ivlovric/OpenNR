// Quantize Q/K as [H, S, 128] and V as [H, (S+31)/32, 128, 32] (ColMajor for SM 6.10 MatB<32,16>!)
// Dispatch: ((S+31)/32, H, 3), [numthreads(256, 1, 1)]
cbuffer CB : register(b0) {
    uint S, H;
    uint qDstOff, kDstOff, vDstOff;
    uint qScOff, kScOff, vScOff;
    uint pad[8];
};

RWByteAddressBuffer B0 : register(u0); // dst: Q_i8, K_i8, V_i8_colmajor, qSc, kSc, vSc
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2); // src Q FP16 [S, H, 128]
RWByteAddressBuffer B3 : register(u3); // src K FP16 [S, H, 128]
RWByteAddressBuffer B4 : register(u4); // src V FP16 [S, H, 128]

groupshared uint gsBuf[32 * 32]; // 32 tokens x 128 int8 = 4 KB (for V transpose)

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint sBlk = gid.x; // 0 .. (S+31)/32 - 1
    uint h    = gid.y;
    uint kind = gid.z; // 0=Q, 1=K, 2=V
    if (h >= H) return;
    uint tid = gtid.x; // 0..255 -> 8 threads/token x 32 tokens (each thread handles 16 dims!)

    uint tIn = tid >> 3;        // 0..31 (token within block)
    uint dBlk = (tid & 7u) * 16u; // 0, 16, .., 112
    uint s = sBlk * 32u + tIn;

    float vals[16];
    float mx = 0.0f;
    if (s < S) {
        uint srcBase = ((s * H + h) * 128u + dBlk) * 2u;
        uint4 v0 = (kind == 0u) ? B2.Load4(srcBase)      : (kind == 1u) ? B3.Load4(srcBase)      : B4.Load4(srcBase);
        uint4 v1 = (kind == 0u) ? B2.Load4(srcBase + 16u): (kind == 1u) ? B3.Load4(srcBase + 16u): B4.Load4(srcBase + 16u);
        [unroll] for (uint j = 0u; j < 4u; j++) {
            float a = f16tof32(v0[j] & 0xFFFFu), b = f16tof32(v0[j] >> 16u);
            float c = f16tof32(v1[j] & 0xFFFFu), d = f16tof32(v1[j] >> 16u);
            vals[j*2u+0u] = a; vals[j*2u+1u] = b; vals[8u+j*2u+0u] = c; vals[8u+j*2u+1u] = d;
            mx = max(mx, max(max(abs(a), abs(b)), max(abs(c), abs(d))));
        }
    } else {
        [unroll] for (uint j = 0u; j < 16u; j++) vals[j] = 0.0f;
    }

    // Reduce max across 8 consecutive lanes (within same Wave16!)
    uint lane = WaveGetLaneIndex();
    mx = max(mx, WaveReadLaneAt(mx, lane ^ 1u));
    mx = max(mx, WaveReadLaneAt(mx, lane ^ 2u));
    mx = max(mx, WaveReadLaneAt(mx, lane ^ 4u));

    float sc = max(mx / 127.0f, 1e-8f);
    float invSc = 1.0f / sc;

    uint scOff = (kind == 0u) ? qScOff : (kind == 1u) ? kScOff : vScOff;
    if (s < S && (tid & 7u) == 0u) {
        B0.Store(scOff + (h * S + s) * 4u, asuint(sc));
    }

    uint4 pk;
    [unroll] for (uint w = 0u; w < 4u; w++) {
        int q0 = clamp((int)round(vals[w*4u+0u] * invSc), -127, 127);
        int q1 = clamp((int)round(vals[w*4u+1u] * invSc), -127, 127);
        int q2 = clamp((int)round(vals[w*4u+2u] * invSc), -127, 127);
        int q3 = clamp((int)round(vals[w*4u+3u] * invSc), -127, 127);
        pk[w] = ((uint)(q0 & 0xFF)) | (((uint)(q1 & 0xFF)) << 8u) | (((uint)(q2 & 0xFF)) << 16u) | (((uint)(q3 & 0xFF)) << 24u);
    }

    if (kind < 2u) {
        if (s < S) {
            uint dstOff = (kind == 0u) ? qDstOff : kDstOff;
            B0.Store4(dstOff + (h * S + s) * 128u + dBlk, pk);
        }
    } else {
        // Store into gsBuf[tIn][d], then transpose to [128][32] ColMajor!
        uint gsIdx = tIn * 32u + (dBlk >> 2);
        gsBuf[gsIdx + 0u] = pk.x; gsBuf[gsIdx + 1u] = pk.y; gsBuf[gsIdx + 2u] = pk.z; gsBuf[gsIdx + 3u] = pk.w;
        GroupMemoryBarrierWithGroupSync();

        // 256 threads write 128 dims x 32 tokens = 1024 uints -> 4 uints (16 tokens) per thread!
        uint dOut  = tid >> 1;         // 0..127
        uint tHalf = (tid & 1u) * 16u; // 0 or 16
        uint dWord = dOut >> 2;
        uint dShift = (dOut & 3u) * 8u;
        uint4 out4;
        [unroll] for (uint w = 0u; w < 4u; w++) {
            uint t0 = tHalf + w * 4u;
            uint b0 = (gsBuf[(t0 + 0u) * 32u + dWord] >> dShift) & 0xFFu;
            uint b1 = (gsBuf[(t0 + 1u) * 32u + dWord] >> dShift) & 0xFFu;
            uint b2 = (gsBuf[(t0 + 2u) * 32u + dWord] >> dShift) & 0xFFu;
            uint b3 = (gsBuf[(t0 + 3u) * 32u + dWord] >> dShift) & 0xFFu;
            out4[w] = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
        }
        uint sBlks = (S + 31u) >> 5;
        uint vDst = vDstOff + ((h * sBlks + sBlk) * 128u + dOut) * 32u + tHalf;
        B0.Store4(vDst, out4);
    }
}
