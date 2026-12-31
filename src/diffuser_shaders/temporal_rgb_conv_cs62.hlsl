// OpenNR TemporalRGBAdapter: Standard HLSL cs_6_2 Tiled NHWC FP16 Conv2d Fallback
// BM=32 output pixels x BN=32 output channels, BK=16, 16x16 threads (2x2 per thread)
cbuffer CB : register(b0) {
    uint Cin, Cout, Hin, Win;
    uint Hout, Wout, stride, kSize;
    uint srcBuf, dstBuf, skipBuf, flags;
    uint wOff, bOff, pad0, pad1;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint LoadB1(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
void StoreB1(uint b, uint o, uint v) { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }

groupshared float16_t gsA[32][17];
groupshared float16_t gsB[16][33];
groupshared float     gsBias[32];

[numthreads(16, 16, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tx = gtid.x, ty = gtid.y;
    uint tid = ty * 16u + tx;
    uint p0 = gid.x * 32u;
    uint oc0 = gid.y * 32u;
    uint NPix = Hout * Wout;

    bool hasBias = (flags & 1u) != 0u;
    bool hasSkip = (flags & 2u) != 0u;
    bool doSilu  = (flags & 4u) != 0u;

    if (tid < 32u) {
        uint oc = oc0 + tid;
        gsBias[tid] = (hasBias && oc < Cout) ? asfloat(W.Load(bOff + oc * 4u)) : 0.0f;
    }

    // 256 threads load 32x16 A (each loads 2 fp16 = 1 uint) and 16x32 B (each loads 2 fp16 = 1 uint)
    uint aPix = tid >> 3;          // 0..31
    uint aCh  = (tid & 7u) * 2u;   // 0, 2, ..., 14
    uint gPix = p0 + aPix;
    uint oy = gPix / Wout;
    uint ox = gPix - oy * Wout;
    int iyBase = (int)(oy * stride) - (int)(kSize >> 1);
    int ixBase = (int)(ox * stride) - (int)(kSize >> 1);

    uint bIc = tid >> 4;           // 0..15
    uint bOc = (tid & 15u) * 2u;   // 0, 2, ..., 30
    uint gOc = oc0 + bOc;

    float acc00 = 0.0f, acc01 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;

    for (uint ky = 0; ky < kSize; ky++) {
        int iy = iyBase + (int)ky;
        bool yOk = (gPix < NPix) && (iy >= 0) && (iy < (int)Hin);
        for (uint kx = 0; kx < kSize; kx++) {
            int ix = ixBase + (int)kx;
            bool inOk = yOk && (ix >= 0) && (ix < (int)Win);
            uint inPixOff = inOk ? (((uint)iy * Win + (uint)ix) * Cin) : 0u;
            uint wKernelOff = wOff + ((ky * kSize + kx) * Cin * Cout) * 2u;

            for (uint ic0 = 0; ic0 < Cin; ic0 += 16u) {
                if (inOk) {
                    uint av = LoadB1(srcBuf, (inPixOff + ic0 + aCh) * 2u);
                    gsA[aPix][aCh]      = asfloat16((uint16_t)(av & 0xFFFFu));
                    gsA[aPix][aCh + 1u] = asfloat16((uint16_t)(av >> 16u));
                } else {
                    gsA[aPix][aCh] = (float16_t)0.0h; gsA[aPix][aCh + 1u] = (float16_t)0.0h;
                }
                if (gOc < Cout) {
                    uint wv = W.Load(wKernelOff + ((ic0 + bIc) * Cout + gOc) * 2u);
                    gsB[bIc][bOc]      = asfloat16((uint16_t)(wv & 0xFFFFu));
                    gsB[bIc][bOc + 1u] = asfloat16((uint16_t)(wv >> 16u));
                } else {
                    gsB[bIc][bOc] = (float16_t)0.0h; gsB[bIc][bOc + 1u] = (float16_t)0.0h;
                }
                GroupMemoryBarrierWithGroupSync();

                uint r = ty * 2u, c = tx * 2u;
                [unroll] for (uint k = 0; k < 16u; k++) {
                    float a0 = (float)gsA[r][k], a1 = (float)gsA[r + 1u][k];
                    float b0 = (float)gsB[k][c], b1 = (float)gsB[k][c + 1u];
                    acc00 += a0 * b0; acc01 += a0 * b1;
                    acc10 += a1 * b0; acc11 += a1 * b1;
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }

    uint r = ty * 2u, c = tx * 2u;
    uint outOc = oc0 + c;
    if (outOc >= Cout) return;

    float b0 = gsBias[c], b1 = gsBias[c + 1u];
    [unroll] for (uint ri = 0; ri < 2u; ri++) {
        uint gp = p0 + r + ri;
        if (gp >= NPix) break;
        float y0 = ((ri == 0u) ? acc00 : acc10) + b0;
        float y1 = ((ri == 0u) ? acc01 : acc11) + b1;
        if (doSilu) { y0 = y0 / (1.0f + exp(-y0)); y1 = y1 / (1.0f + exp(-y1)); }
        uint outAddr = (gp * Cout + outOc) * 2u;
        if (hasSkip) {
            uint sk = LoadB1(skipBuf, outAddr);
            y0 += f16tof32(sk & 0xFFFFu);
            y1 += f16tof32(sk >> 16u);
        }
        uint pk = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
        StoreB1(dstBuf, outAddr, pk);
    }
}
