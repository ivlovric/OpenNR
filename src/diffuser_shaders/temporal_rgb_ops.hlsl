// OpenNR TemporalRGBAdapter: Vectorized Resolution-Independent NHWC ops (cs_6_2, all GPUs)
// Entry points: PackUnshuffleCS, GnStatsCS, GnApplyCS, UpConcatCS, ShuffleBlendCS
cbuffer CB : register(b0) {
    uint p0, p1, p2, p3;
    uint p4, p5, p6, p7;
    uint p8, p9, p10, p11;
    uint p12, p13, p14, p15;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4); // Input/Output FP32 NCHW

uint  LoadB1(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
uint2 LoadB2(uint b, uint o) { return b==0?B0.Load2(o):b==1?B1.Load2(o):b==2?B2.Load2(o):b==3?B3.Load2(o):B4.Load2(o); }
uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void StoreB1(uint b, uint o, uint v)  { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }
void StoreB2(uint b, uint o, uint2 v) { if(b==0)B0.Store2(o,v); else if(b==1)B1.Store2(o,v); else if(b==2)B2.Store2(o,v); else if(b==3)B3.Store2(o,v); else B4.Store2(o,v); }
void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

float LoadF32In(uint ch, uint y, uint x, uint H, uint W_) {
    return asfloat(B4.Load(((ch * H + y) * W_ + x) * 4u));
}

// 1. PackUnshuffleCS: 15-ch FP32 NCHW -> 80-ch NHWC FP16 at (H/2, W/2)
[numthreads(16, 16, 1)]
void PackUnshuffleCS(uint3 dtid : SV_DispatchThreadID) {
    uint H = p0, W_ = p1, dstBuf = p2;
    uint H2 = H >> 1, W2 = W_ >> 1;
    uint ox = dtid.x, oy = dtid.y;
    if (ox >= W2 || oy >= H2) return;

    uint pixIdx = oy * W2 + ox;
    uint baseOff = pixIdx * 80u * 2u;

    [unroll] for (uint c = 0; c < 20u; c++) {
        float v[4];
        [unroll] for (uint dy = 0; dy < 2u; dy++) {
            [unroll] for (uint dx = 0; dx < 2u; dx++) {
                uint y = oy * 2u + dy;
                uint x = ox * 2u + dx;
                float val = 0.0f;
                if (c < 3u)       val = LoadF32In(c, y, x, H, W_);
                else if (c < 6u)  val = LoadF32In(c, y, x, H, W_);
                else if (c < 9u)  val = LoadF32In(c - 6u, y, x, H, W_) - LoadF32In(c - 3u, y, x, H, W_);
                else if (c < 12u) val = LoadF32In(c - 3u, y, x, H, W_);
                else if (c < 15u) val = LoadF32In(c - 3u, y, x, H, W_);
                else if (c < 18u) val = LoadF32In(c - 9u, y, x, H, W_) - LoadF32In(c - 6u, y, x, H, W_);
                else if (c == 18u) val = LoadF32In(12u, y, x, H, W_);
                else               val = LoadF32In(13u, y, x, H, W_);
                v[dy * 2u + dx] = val;
            }
        }
        uint2 pk;
        pk.x = f32tof16(v[0]) | (f32tof16(v[1]) << 16u);
        pk.y = f32tof16(v[2]) | (f32tof16(v[3]) << 16u);
        StoreB2(dstBuf, baseOff + c * 8u, pk);
    }
}


groupshared float gsSum[16];
groupshared float gsSq[16];

// Dispatch(8, 16, 1): 128 threadgroups saturate all 20 Xe2 cores!
[numthreads(256, 1, 1)]
void GnStatsCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint g = gid.x;
    uint blk = gid.y;
    uint tid = gtid.x;
    uint NPix = p0, C = p1, srcBuf = p2, statsBuf = p3, statsOff = p4;
    uint gC = C >> 3;
    uint c0 = g * gC;

    uint stride = 16u * 256u;
    uint start = blk * 256u + tid;
    float s = 0.0f, sq = 0.0f;
    if (gC == 8u) {
        for (uint i = start; i < NPix; i += stride) {
            uint4 pk = LoadB4(srcBuf, (i * C + c0) * 2u);
            [unroll] for (uint j = 0; j < 4u; j++) {
                float v0 = f16tof32(pk[j] & 0xFFFFu), v1 = f16tof32(pk[j] >> 16u);
                s += v0 + v1; sq += v0 * v0 + v1 * v1;
            }
        }
    } else {
        for (uint i = start; i < NPix; i += stride) {
            uint base = (i * C + c0) * 2u;
            uint4 p0_ = LoadB4(srcBuf, base);
            uint2 p1_ = LoadB2(srcBuf, base + 16u);
            uint  p2_ = LoadB1(srcBuf, base + 24u);
            [unroll] for (uint j = 0; j < 4u; j++) {
                float v0 = f16tof32(p0_[j] & 0xFFFFu), v1 = f16tof32(p0_[j] >> 16u);
                s += v0 + v1; sq += v0 * v0 + v1 * v1;
            }
            [unroll] for (uint j = 0; j < 2u; j++) {
                float v0 = f16tof32(p1_[j] & 0xFFFFu), v1 = f16tof32(p1_[j] >> 16u);
                s += v0 + v1; sq += v0 * v0 + v1 * v1;
            }
            float v0 = f16tof32(p2_ & 0xFFFFu), v1 = f16tof32(p2_ >> 16u);
            s += v0 + v1; sq += v0 * v0 + v1 * v1;
        }
    }

    float ws = WaveActiveSum(s);
    float wsq = WaveActiveSum(sq);
    uint lanes = WaveGetLaneCount();
    uint wid = tid / lanes;
    uint nw = 256u / lanes;
    if (WaveIsFirstLane()) { gsSum[wid] = ws; gsSq[wid] = wsq; }
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0u) {
        float totS = 0.0f, totSq = 0.0f;
        for (uint w = 0; w < nw; w++) { totS += gsSum[w]; totSq += gsSq[w]; }
        uint pOff = statsOff + 64u + (g * 16u + blk) * 8u;
        StoreB1(statsBuf, pOff + 0u, asuint(totS));
        StoreB1(statsBuf, pOff + 4u, asuint(totSq));
    }
}


groupshared float gsGnW[128];
groupshared float gsGnB[128];
groupshared float gsMean[8];
groupshared float gsInvStd[8];

[numthreads(256, 1, 1)]
void GnApplyCS(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    uint tid = gtid.x;
    uint NPix = p0, C = p1, srcBuf = p2, dstBuf = p3, statsBuf = p4, statsOff = p5, gnWOff = p6, gnBOff = p7;
    uint gC = C >> 3;

    if (tid < C) {
        gsGnW[tid] = asfloat(W.Load(gnWOff + tid * 4u));
        gsGnB[tid] = asfloat(W.Load(gnBOff + tid * 4u));
    }
    if (tid < 8u) {
        float totS = 0.0f, totSq = 0.0f;
        [unroll] for (uint blk = 0; blk < 16u; blk++) {
            uint pOff = statsOff + 64u + (tid * 16u + blk) * 8u;
            totS  += asfloat(LoadB1(statsBuf, pOff + 0u));
            totSq += asfloat(LoadB1(statsBuf, pOff + 4u));
        }
        float cnt = (float)(NPix * gC);
        float mean = totS / cnt;
        float var = max(totSq / cnt - mean * mean, 0.0f);
        gsMean[tid]   = mean;
        gsInvStd[tid] = rsqrt(var + 1e-5f);
    }
    GroupMemoryBarrierWithGroupSync();

    uint i = dtid.x;
    if (i >= NPix) return;
    uint baseOff = i * C * 2u;

    for (uint c = 0; c < C; c += 8u) {
        uint4 pk = LoadB4(srcBuf, baseOff + c * 2u);
        uint4 out4;
        [unroll] for (uint j = 0; j < 4u; j++) {
            uint ch0 = c + j * 2u;
            uint ch1 = ch0 + 1u;
            uint g0 = ch0 / gC;
            uint g1 = ch1 / gC;
            float v0 = (f16tof32(pk[j] & 0xFFFFu) - gsMean[g0]) * gsInvStd[g0] * gsGnW[ch0] + gsGnB[ch0];
            float v1 = (f16tof32(pk[j] >> 16u)    - gsMean[g1]) * gsInvStd[g1] * gsGnW[ch1] + gsGnB[ch1];
            v0 = v0 / (1.0f + exp(-v0));
            v1 = v1 / (1.0f + exp(-v1));
            out4[j] = f32tof16(clamp(v0, -65504.0f, 65504.0f)) | (f32tof16(clamp(v1, -65504.0f, 65504.0f)) << 16u);
        }
        StoreB4(dstBuf, baseOff + c * 2u, out4);
    }
}

// 3. UpConcatCS: Vectorized LoadB4/StoreB4 Bilinear interpolate + concat(e1) -> 128ch NHWC FP16
[numthreads(16, 16, 1)]
void UpConcatCS(uint3 dtid : SV_DispatchThreadID) {
    uint Hin = p0, Win = p1, Hout = p2, Wout = p3, upSrcBuf = p4, e1Buf = p5, dstBuf = p6, C = (p7 > 0u) ? p7 : 64u;
    uint ox = dtid.x, oy = dtid.y;
    if (ox >= Wout || oy >= Hout) return;

    float fy = ((float)oy + 0.5f) * ((float)Hin / (float)Hout) - 0.5f;
    float fx = ((float)ox + 0.5f) * ((float)Win / (float)Wout) - 0.5f;
    int y0 = (int)floor(fy), x0 = (int)floor(fx);
    float wy = fy - (float)y0, wx = fx - (float)x0;
    uint iy0 = (uint)clamp(y0, 0, (int)Hin - 1);
    uint iy1 = (uint)clamp(y0 + 1, 0, (int)Hin - 1);
    uint ix0 = (uint)clamp(x0, 0, (int)Win - 1);
    uint ix1 = (uint)clamp(x0 + 1, 0, (int)Win - 1);

    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    uint b00 = (iy0 * Win + ix0) * C * 2u;
    uint b01 = (iy0 * Win + ix1) * C * 2u;
    uint b10 = (iy1 * Win + ix0) * C * 2u;
    uint b11 = (iy1 * Win + ix1) * C * 2u;
    uint dstOff = (oy * Wout + ox) * (C * 2u) * 2u;
    uint e1Off  = (oy * Wout + ox) * C * 2u;

    for (uint c = 0; c < C; c += 8u) {
        uint4 p00 = LoadB4(upSrcBuf, b00 + c * 2u);
        uint4 p01 = LoadB4(upSrcBuf, b01 + c * 2u);
        uint4 p10 = LoadB4(upSrcBuf, b10 + c * 2u);
        uint4 p11 = LoadB4(upSrcBuf, b11 + c * 2u);
        uint4 out4;
        [unroll] for (uint j = 0; j < 4u; j++) {
            float a0 = w00*f16tof32(p00[j]&0xFFFFu) + w01*f16tof32(p01[j]&0xFFFFu) + w10*f16tof32(p10[j]&0xFFFFu) + w11*f16tof32(p11[j]&0xFFFFu);
            float a1 = w00*f16tof32(p00[j]>>16u)    + w01*f16tof32(p01[j]>>16u)    + w10*f16tof32(p10[j]>>16u)    + w11*f16tof32(p11[j]>>16u);
            out4[j] = f32tof16(a0) | (f32tof16(a1) << 16u);
        }
        StoreB4(dstBuf, dstOff + c * 2u, out4);
        StoreB4(dstBuf, dstOff + (C + c) * 2u, LoadB4(e1Buf, e1Off + c * 2u));
    }
}

// 4. ShuffleBlendCS: PixelShuffle(2) + residual blend -> B4[outOffBytes] FP32 NCHW
[numthreads(16, 16, 1)]
void ShuffleBlendCS(uint3 dtid : SV_DispatchThreadID) {
    uint H = p0, W_ = p1, headBuf = p2, outOffBytes = p3;
    uint x = dtid.x, y = dtid.y;
    if (x >= W_ || y >= H) return;

    uint oy = y >> 1, ox = x >> 1;
    uint dy = y & 1u, dx = x & 1u;
    uint sub = dy * 2u + dx;
    uint W2 = W_ >> 1;
    uint pixBase = (oy * W2 + ox) * 16u * 2u;

    float val[4];
    [unroll] for (uint c = 0; c < 4u; c++) {
        uint ch = c * 4u + sub;
        uint pk = LoadB1(headBuf, pixBase + (ch & ~1u) * 2u);
        val[c] = ((ch & 1u) == 0u) ? f16tof32(pk & 0xFFFFu) : f16tof32(pk >> 16u);
    }

    float m_hard = LoadF32In(14u, y, x, H, W_);
    float alpha = m_hard * (1.0f / (1.0f + exp(-(val[3] - 2.5f))));

    [unroll] for (uint c = 0; c < 3u; c++) {
        float rgb_t  = LoadF32In(c, y, x, H, W_);
        float w_prev = LoadF32In(3u + c, y, x, H, W_);
        float rgb_hat = clamp((1.0f - alpha) * rgb_t + alpha * w_prev + val[c], 0.0f, 1.0f);
        B4.Store(outOffBytes + ((c * H + y) * W_ + x) * 4u, asuint(rgb_hat));
    }
}
