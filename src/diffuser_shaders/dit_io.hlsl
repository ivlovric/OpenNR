// DiT Input/Output Pack, x_embedder, norm_out + proj_out, Patchify & Unpatchify (Tiled Multi-Token)
// mode 0: PackAndEmbed: 16 tokens/WG (16x weight reuse for x_embedder [3072,128])
// mode 1: NormProjUnpatch: 8 tokens/WG, K_TILE=256 (8x weight reuse for proj_out [128,3072])
// mode 2: PatchNormRef: unchanged
cbuffer CB : register(b0) {
    uint mode, latH, latW, p3;
    uint p4, p5, p6, p7;
    uint p8, p9, p10, p11;
    uint p12, p13, p14, p15;
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

// Shared memory: 16*128*4 = 8 KB (mode 0) OR 8*256*4 = 8 KB (mode 1) + small stats = ~10 KB total
groupshared float gsX[16 * 128];     // 8 KB: [16 tokens, 128 ch] in mode 0; [8 tokens, 128 ch] in mode 1
groupshared float gsH[8 * 256];      // 8 KB: [8 tokens, 256 k-tile] in mode 1
groupshared float gsMean[8];
groupshared float gsInvStd[8];
groupshared float gsSum[256];
groupshared float gsSq[256];

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint nImg = latH * latW;
    if (mode == 0u) {
        // 16 tokens per threadgroup: tBase..tBase+15
        uint tBase = gid.x * 16u;
        uint nTot = nImg * 2u;
        // Load 16 * 128 = 2048 floats (8 per thread)
        [unroll] for (uint it = 0u; it < 8u; it++) {
            uint idx = tid + it * 256u;
            uint lt = idx >> 7;        // 0..15
            uint c  = idx & 127u;      // 0..127
            uint t  = tBase + lt;
            float val = 0.0f;
            if (t < nTot) {
                bool isRef = (t >= nImg);
                uint pix = isRef ? (t - nImg) : t;
                uint nchwIdx = c * nImg + pix;
                if (isRef) {
                    val = asfloat(B2.Load(p4 + nchwIdx * 4u));
                } else {
                    float nz = asfloat(WA.Load(p6 + nchwIdx * 4u));
                    if (p7 != 0u) {
                        val = nz;
                    } else {
                        uint halfAddr = p3 + nchwIdx * 2u;
                        uint w = B4.Load(halfAddr & ~3u);
                        float ar = f16tof32((halfAddr & 2u) ? (w >> 16u) : (w & 0xFFFFu));
                        val = nz + ar;
                    }
                }
            }
            gsX[lt * 128u + c] = val;
        }
        // [klein-hist] When p8 != 0 (x_embedder_hist byte offset in WA) and this WG has image tokens,
        // load hist_tok [128, nImg] into gsH[16*128] and has_tok [4, nImg] into gsSum[16*4] from B3.
        if (p8 != 0u && tBase < nImg) {
            [unroll] for (uint it = 0u; it < 8u; it++) {
                uint idx = tid + it * 256u;
                uint lt = idx >> 7;
                uint c  = idx & 127u;
                uint t  = tBase + lt;
                gsH[lt * 128u + c] = (t < nImg) ? asfloat(B3.Load((c * nImg + t) * 4u)) : 0.0f;
            }
            if (tid < 64u) {
                uint lt = tid >> 2;
                uint sc = tid & 3u;
                uint t  = tBase + lt;
                gsSum[lt * 4u + sc] = (t < nImg) ? asfloat(B3.Load(((128u + sc) * nImg + t) * 4u)) : 0.0f;
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // 3072 output cols -> 256 threads x 12 cols (6 pairs of 2 cols per thread, 16x weight reuse!)
        for (uint d = tid * 2u; d < 3072u; d += 512u) {
            float s0[16], s1[16];
            [unroll] for (uint lt = 0u; lt < 16u; lt++) { s0[lt] = 0.0f; s1[lt] = 0.0f; }
            uint w0 = p5 + d * 128u * 4u;
            uint w1 = p5 + (d + 1u) * 128u * 4u;
            for (uint c = 0u; c < 128u; c += 4u) {
                float4 wa0 = asfloat(WA.Load4(w0 + c * 4u));
                float4 wa1 = asfloat(WA.Load4(w1 + c * 4u));
                [unroll] for (uint lt = 0u; lt < 16u; lt++) {
                    uint xb = lt * 128u + c;
                    float4 xv = float4(gsX[xb], gsX[xb + 1u], gsX[xb + 2u], gsX[xb + 3u]);
                    s0[lt] += dot(xv, wa0);
                    s1[lt] += dot(xv, wa1);
                }
            }
            if (p8 != 0u && tBase < nImg) {
                uint wh0 = p8 + d * 132u * 4u;
                uint wh1 = p8 + (d + 1u) * 132u * 4u;
                for (uint c = 0u; c < 128u; c += 4u) {
                    float4 wha0 = asfloat(WA.Load4(wh0 + c * 4u));
                    float4 wha1 = asfloat(WA.Load4(wh1 + c * 4u));
                    [unroll] for (uint lt = 0u; lt < 16u; lt++) {
                        if (tBase + lt < nImg) {
                            uint hb = lt * 128u + c;
                            float4 hv = float4(gsH[hb], gsH[hb + 1u], gsH[hb + 2u], gsH[hb + 3u]);
                            s0[lt] += dot(hv, wha0);
                            s1[lt] += dot(hv, wha1);
                        }
                    }
                }
                float4 wha0 = asfloat(WA.Load4(wh0 + 128u * 4u));
                float4 wha1 = asfloat(WA.Load4(wh1 + 128u * 4u));
                [unroll] for (uint lt = 0u; lt < 16u; lt++) {
                    if (tBase + lt < nImg) {
                        uint sb = lt * 4u;
                        float4 sv = float4(gsSum[sb], gsSum[sb + 1u], gsSum[sb + 2u], gsSum[sb + 3u]);
                        s0[lt] += dot(sv, wha0);
                        s1[lt] += dot(sv, wha1);
                    }
                }
            }
            [unroll] for (uint lt = 0u; lt < 16u; lt++) {
                uint t = tBase + lt;
                if (t < nTot) {
                    uint dstTok = 512u + t;
                    B0.Store((dstTok * 3072u + d) * 2u,
                        f32tof16(clamp(s0[lt], -65504.0f, 65504.0f)) |
                        (f32tof16(clamp(s1[lt], -65504.0f, 65504.0f)) << 16u));
                }
            }
        }
    } else if (mode == 1u) {
        // 8 tokens per threadgroup: tBase..tBase+7
        uint tBase = gid.x * 8u;
        // Pass 1: compute mean and invStd for all 8 tokens (32 threads per token, 96 elems/thread)
        {
            uint lt = tid >> 5;        // 0..7
            uint lane32 = tid & 31u;   // 0..31
            uint t = tBase + lt;
            float s = 0.0f, sq = 0.0f;
            if (t < nImg) {
                uint rowOff = (512u + t) * 3072u * 2u;
                // 3072 fp16 = 384 uint4 -> 12 uint4 per thread across 32 threads
                for (uint blk = lane32; blk < 384u; blk += 32u) {
                    uint4 v4 = B0.Load4(rowOff + blk * 16u);
                    [unroll] for (uint j = 0u; j < 4u; j++) {
                        float a = f16tof32(v4[j] & 0xFFFFu);
                        float b = f16tof32(v4[j] >> 16u);
                        s += a + b;
                        sq += a * a + b * b;
                    }
                }
            }
            gsSum[tid] = s; gsSq[tid] = sq;
            GroupMemoryBarrierWithGroupSync();
            // Reduce 32 -> 1 per token
            for (uint st = 16u; st > 0u; st >>= 1u) {
                if (lane32 < st) {
                    gsSum[tid] += gsSum[tid + st];
                    gsSq[tid]  += gsSq[tid + st];
                }
                GroupMemoryBarrierWithGroupSync();
            }
            if (lane32 == 0u) {
                float mean = gsSum[lt * 32u] / 3072.0f;
                float invStd = rsqrt(max(gsSq[lt * 32u] / 3072.0f - mean * mean, 0.0f) + 1e-6f);
                gsMean[lt] = mean;
                gsInvStd[lt] = invStd;
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // Pass 2: tiled K=256 matmul with 256 threads (c = tid >> 1 [0..127], half = tid & 1 [0..1])
        float acc[8];
        [unroll] for (uint lt = 0u; lt < 8u; lt++) acc[lt] = 0.0f;
        uint cMy = tid >> 1;
        uint kHalf = (tid & 1u) * 128u;
        uint wRowBase = p5 + cMy * 3072u * 4u;

        for (uint k0 = 0u; k0 < 3072u; k0 += 256u) {
            // Load 8 tokens x 256 fp16 = 256 uint4 -> 1 uint4/thread exact!
            uint ltL = tid >> 5;           // 0..7
            uint blkL = tid & 31u;         // 0..31 (each blk = 8 fp16 = 1 uint4)
            uint tL = tBase + ltL;
            uint dBase = k0 + blkL * 8u;
            if (tL < nImg) {
                uint4 h4 = B0.Load4(((512u + tL) * 3072u + dBase) * 2u);
                float4 sc0 = asfloat(WA.Load4(p3 + dBase * 4u));
                float4 sc1 = asfloat(WA.Load4(p3 + (dBase + 4u) * 4u));
                float4 sh0 = asfloat(WA.Load4(p4 + dBase * 4u));
                float4 sh1 = asfloat(WA.Load4(p4 + (dBase + 4u) * 4u));
                float m = gsMean[ltL], istd = gsInvStd[ltL];
                uint dst = ltL * 256u + blkL * 8u;
                gsH[dst + 0u] = (1.0f + sc0.x) * ((f16tof32(h4.x & 0xFFFFu) - m) * istd) + sh0.x;
                gsH[dst + 1u] = (1.0f + sc0.y) * ((f16tof32(h4.x >> 16u)    - m) * istd) + sh0.y;
                gsH[dst + 2u] = (1.0f + sc0.z) * ((f16tof32(h4.y & 0xFFFFu) - m) * istd) + sh0.z;
                gsH[dst + 3u] = (1.0f + sc0.w) * ((f16tof32(h4.y >> 16u)    - m) * istd) + sh0.w;
                gsH[dst + 4u] = (1.0f + sc1.x) * ((f16tof32(h4.z & 0xFFFFu) - m) * istd) + sh1.x;
                gsH[dst + 5u] = (1.0f + sc1.y) * ((f16tof32(h4.z >> 16u)    - m) * istd) + sh1.y;
                gsH[dst + 6u] = (1.0f + sc1.z) * ((f16tof32(h4.w & 0xFFFFu) - m) * istd) + sh1.z;
                gsH[dst + 7u] = (1.0f + sc1.w) * ((f16tof32(h4.w >> 16u)    - m) * istd) + sh1.w;
            }
            GroupMemoryBarrierWithGroupSync();

            // Accumulate 128 elements (32 float4 loads of W, reused across all 8 tokens!)
            uint wOff = wRowBase + (k0 + kHalf) * 4u;
            for (uint k = 0u; k < 128u; k += 4u) {
                float4 wv = asfloat(WA.Load4(wOff + k * 4u));
                [unroll] for (uint lt = 0u; lt < 8u; lt++) {
                    uint hb = lt * 256u + kHalf + k;
                    float4 hv = float4(gsH[hb], gsH[hb + 1u], gsH[hb + 2u], gsH[hb + 3u]);
                    acc[lt] += dot(hv, wv);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }

        // Combine two halves per channel via gsH[8 * 128] (half 1 writes to gsH, half 0 adds)
        if ((tid & 1u) == 1u) {
            [unroll] for (uint lt = 0u; lt < 8u; lt++) gsH[lt * 128u + cMy] = acc[lt];
        }
        GroupMemoryBarrierWithGroupSync();
        if ((tid & 1u) == 0u) {
            float bnS = asfloat(WA.Load(p8 + cMy * 4u));
            float bnM = asfloat(WA.Load(p7 + cMy * 4u));
            [unroll] for (uint lt = 0u; lt < 8u; lt++) {
                uint t = tBase + lt;
                if (t < nImg) {
                    float v = acc[lt] + gsH[lt * 128u + cMy];
                    float nz = asfloat(WA.Load(p6 + (cMy * nImg + t) * 4u));
                    float x0 = nz - v;
                    gsX[lt * 128u + cMy] = (p9 != 0u) ? x0 : (x0 * bnS + bnM);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();

        // Unpatchify all 8 tokens: 8 * 64 = 512 pairs -> 2 pairs per thread!
        uint outW = latW * 2u;
        uint outH = latH * 2u;
        [unroll] for (uint it = 0u; it < 2u; it++) {
            uint u = tid + it * 256u;
            uint lt = u >> 6;          // 0..7
            uint sub = u & 63u;        // 0..63
            uint t = tBase + lt;
            if (t < nImg) {
                uint c = sub >> 1;
                uint py = sub & 1u;
                uint ty = t / latW;
                uint tx = t % latW;
                uint xb = lt * 128u + (c * 2u + py) * 2u;
                float v0 = gsX[xb + 0u];
                float v1 = gsX[xb + 1u];
                uint dstIdx = (c * outH + (ty * 2u + py)) * outW + tx * 2u;
                B1.Store(dstIdx * 2u,
                    f32tof16(clamp(v0, -65504.0f, 65504.0f)) |
                    (f32tof16(clamp(v1, -65504.0f, 65504.0f)) << 16u));
            }
        }
    } else if (mode == 2u) {
        // PatchNormRef: unchanged
        uint idx = gid.x * 256u + tid;
        uint total = 128u * nImg;
        if (idx >= total) return;
        uint cPatch = idx / nImg;
        uint pix = idx % nImg;
        uint ty = pix / latW;
        uint tx = pix % latW;
        uint c = cPatch >> 2;
        uint py = (cPatch >> 1) & 1u;
        uint px = cPatch & 1u;
        uint inW = latW * 2u, inH = latH * 2u;
        uint srcIdx = (c * inH + (ty * 2u + py)) * inW + (tx * 2u + px);
        uint addr = srcIdx * 2u;
        uint w = B0.Load(addr & ~3u);
        float z = f16tof32((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu));
        if (p6 != 0u) {
            float bnM = asfloat(WA.Load(p4 + cPatch * 4u));
            float bnS = asfloat(WA.Load(p5 + cPatch * 4u));
            z = (z - bnM) / bnS;
        }
        B2.Store(p3 + idx * 4u, asuint(z));
    }
}
