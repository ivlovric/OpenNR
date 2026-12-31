// OpenNR Klein Diffuser: Focal attention K/V ring pooling + center RoPE + INT8 quantization
// Dispatch: (2 * P, H, 1), [numthreads(64, 1, 1)]
// For each pooled cell pIdx in [0, 2*P):
//   0..P-1   : target stream (tokBase = S_TXT, t_coord = 0)
//   P..2P-1  : ref stream    (tokBase = S_TXT + N, t_coord = 10)
// Computes mean(rope_inverse(K)) -> rope_apply(center_cos, center_sin) -> INT8 into B0[kDstOff + (h*S_ext + S + pIdx)*128]
// Computes mean(V) -> INT8 into B0[vDstOff + (h*S_ext + S + pIdx)*128]
cbuffer CB : register(b0) {
    uint S, H, S_ext, P;
    uint S_TXT, N;
    uint kDstOff, vDstOff, kScOff, vScOff;
    uint ropeCosOff, ropeSinOff;        // in WA (t2)
    uint poolDescOff, poolSrcOff;       // in FP (t3)
    uint poolRopeCosOff, poolRopeSinOff;// in FP (t3)
};

ByteAddressBuffer WA : register(t2);
ByteAddressBuffer FP : register(t3);

RWByteAddressBuffer B0 : register(u0); // dst INT8 K/V + scales
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3); // src K (FP16 [S, H, 128], post-RoPE)
RWByteAddressBuffer B4 : register(u4); // src V (FP16 [S, H, 128])

groupshared float gsMaxK[64];
groupshared float gsMaxV[64];
groupshared uint  gsHalfK[64];
groupshared uint  gsHalfV[64];

[numthreads(64, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint pIdx = gid.x;
    uint h    = gid.y;
    if (pIdx >= 2u * P || h >= H) return;
    uint tid = gtid.x; // 0..63 -> handles interleaved pair (2*tid, 2*tid+1)
    uint d0  = tid * 2u;

    uint isRef = (pIdx >= P) ? 1u : 0u;
    uint p     = isRef ? (pIdx - P) : pIdx;
    uint streamBase = isRef ? (S_TXT + N) : S_TXT;

    uint2 desc = FP.Load2(poolDescOff + p * 8u);
    uint srcOff = desc.x;
    uint cnt    = desc.y;

    float sumK0 = 0.0f, sumK1 = 0.0f;
    float sumV0 = 0.0f, sumV1 = 0.0f;

    for (uint j = 0u; j < cnt; j++) {
        uint imgIdx = FP.Load(poolSrcOff + (srcOff + j) * 4u);
        uint tok = streamBase + imgIdx;
        uint kvAddr = ((tok * H + h) * 128u + d0) * 2u;

        uint pk = B3.Load(kvAddr);
        float y0 = f16tof32(pk & 0xFFFFu);
        float y1 = f16tof32(pk >> 16u);

        uint rBase = (tok * 128u + d0) * 4u;
        float c0 = asfloat(WA.Load(ropeCosOff + rBase));
        float c1 = asfloat(WA.Load(ropeCosOff + rBase + 4u));
        float s0 = asfloat(WA.Load(ropeSinOff + rBase));
        float s1 = asfloat(WA.Load(ropeSinOff + rBase + 4u));

        // Inverse RoPE: rotation by -angle
        sumK0 += y0 * c0 + y1 * s0;
        sumK1 += y1 * c1 - y0 * s1;

        uint pv = B4.Load(kvAddr);
        sumV0 += f16tof32(pv & 0xFFFFu);
        sumV1 += f16tof32(pv >> 16u);
    }

    float invCnt = (cnt > 0u) ? (1.0f / (float)cnt) : 0.0f;
    float mk0 = sumK0 * invCnt;
    float mk1 = sumK1 * invCnt;
    float mv0 = sumV0 * invCnt;
    float mv1 = sumV1 * invCnt;

    // Apply forward RoPE at pooled cell center
    uint prBase = (pIdx * 128u + d0) * 4u;
    float cp0 = asfloat(FP.Load(poolRopeCosOff + prBase));
    float cp1 = asfloat(FP.Load(poolRopeCosOff + prBase + 4u));
    float sp0 = asfloat(FP.Load(poolRopeSinOff + prBase));
    float sp1 = asfloat(FP.Load(poolRopeSinOff + prBase + 4u));

    float rk0 = mk0 * cp0 - mk1 * sp0;
    float rk1 = mk1 * cp1 + mk0 * sp1;

    // Clamp to FP16 range to match reference
    rk0 = clamp(rk0, -65504.0f, 65504.0f);
    rk1 = clamp(rk1, -65504.0f, 65504.0f);
    mv0 = clamp(mv0, -65504.0f, 65504.0f);
    mv1 = clamp(mv1, -65504.0f, 65504.0f);

    gsMaxK[tid] = max(abs(rk0), abs(rk1));
    gsMaxV[tid] = max(abs(mv0), abs(mv1));
    GroupMemoryBarrierWithGroupSync();
    for (uint st = 32u; st > 0u; st >>= 1u) {
        if (tid < st) {
            gsMaxK[tid] = max(gsMaxK[tid], gsMaxK[tid + st]);
            gsMaxV[tid] = max(gsMaxV[tid], gsMaxV[tid + st]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    float scK = max(gsMaxK[0] / 127.0f, 1e-8f);
    float scV = max(gsMaxV[0] / 127.0f, 1e-8f);
    float invScK = 1.0f / scK;
    float invScV = 1.0f / scV;

    int qk0 = clamp((int)round(rk0 * invScK), -127, 127);
    int qk1 = clamp((int)round(rk1 * invScK), -127, 127);
    int qv0 = clamp((int)round(mv0 * invScV), -127, 127);
    int qv1 = clamp((int)round(mv1 * invScV), -127, 127);

    gsHalfK[tid] = ((uint)(qk0 & 0xFF)) | (((uint)(qk1 & 0xFF)) << 8u);
    gsHalfV[tid] = ((uint)(qv0 & 0xFF)) | (((uint)(qv1 & 0xFF)) << 8u);
    GroupMemoryBarrierWithGroupSync();

    uint hsIdx = h * S_ext + (S + pIdx);
    if (tid == 0u) {
        B0.Store(kScOff + hsIdx * 4u, asuint(scK));
        B0.Store(vScOff + hsIdx * 4u, asuint(scV));
    }
    if (tid < 32u) {
        uint pk4 = gsHalfK[tid * 2u] | (gsHalfK[tid * 2u + 1u] << 16u);
        uint pv4 = gsHalfV[tid * 2u] | (gsHalfV[tid * 2u + 1u] << 16u);
        B0.Store(kDstOff + hsIdx * 128u + tid * 4u, pk4);
        B0.Store(vDstOff + hsIdx * 128u + tid * 4u, pv4);
    }
}
