// Optimized General NCHW FP16 Conv2d + TAEF2/Full-VAE/DepthAdapter ops (cs_6_2 fallback + GroupNorm32)
// op=0: Conv2d 3x3 (stride 1 or 2, pad 1 or asym (0,1,0,1)) + bias + act(0=none,1=ReLU,2=SiLU) + resAdd
// op=1: Conv2d 1x1 + bias + act + resAdd
// op=2: Clamp tanh(x/3)*3
// op=3: Upsample2x nearest (H,W -> 2H,2W)
// op=4: GroupNorm(4 groups, eps=1e-5) + ReLU (TAEF2 pool)
// op=5: GroupNorm(32 groups, eps=1e-6) + optional act (Full Klein VAE encoder)
cbuffer CB : register(b0) {
    uint op, Cin, Cout, Hin;
    uint Win, Hout, Wout, stride;
    uint srcBuf, dstBuf, skipBuf, flags; // bit0=bias, bit1=skip, bits2..3=act(0=none,1=ReLU,2=SiLU), bit4=fp16W, bit5=asymPad
    uint wOff, bOff, gnWOff, gnBOff;
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }
uint LoadB1(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
float LoadF16(uint b, uint idx) {
    uint addr = idx * 2u;
    uint w = LoadB1(b, addr & ~3u);
    return f16tof32((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu));
}
float2 LoadF16Pair(uint b, uint idxEven) {
    uint w = LoadB1(b, idxEven * 2u);
    return float2(f16tof32(w & 0xFFFFu), f16tof32(w >> 16u));
}
void StoreF16Pair(uint b, uint idxEven, float v0, float v1) {
    uint p = f32tof16(clamp(v0, -65504.0f, 65504.0f)) | (f32tof16(clamp(v1, -65504.0f, 65504.0f)) << 16u);
    uint addr = idxEven * 2u;
    if (b==0) B0.Store(addr, p); else if (b==1) B1.Store(addr, p); else if (b==2) B2.Store(addr, p); else if (b==3) B3.Store(addr, p); else B4.Store(addr, p);
}
float LoadW(uint baseOff, uint idx, bool wFp16) {
    if (wFp16) {
        uint addr = baseOff + idx * 2u;
        uint w = WA.Load(addr & ~3u);
        return f16tof32((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu));
    }
    return asfloat(WA.Load(baseOff + idx * 4u));
}
float ApplyAct(float x, uint act) {
    if (act == 1u) return max(x, 0.0f);
    if (act == 2u) return x / (1.0f + exp(-x));
    return x;
}

float16_t InGnXform(uint raw16, float sc, float sh, bool inSilu) {
    float y = f16tof32(raw16) * sc + sh;
    if (inSilu) y = y / (1.0f + exp(-y));
    return asfloat16((uint16_t)f32tof16(clamp(y, -65504.0f, 65504.0f)));
}

groupshared float gsSum[256];
groupshared float gsSq[256];
groupshared float gsW[128 * 9];      // 4.6 KB: chunk of up to 128 input channels x 9 weights
groupshared float16_t gsIn[18 * 34]; // 1.2 KB: 16x32 + 1px halo for stride=1 3x3 conv

[numthreads(16, 16, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    uint tid = gtid.y * 16u + gtid.x;
    if (op == 6u) {
        // Parallel GroupNorm Pass 1 (Reduce): Dispatch(P, nGroups, 1), stride=nGroups, wOff=P, bOff=statsOff in B3
        uint p = gid.x;
        uint g = gid.y;
        uint nGroups = stride;
        uint P = wOff;
        uint cPerG = Cin / nGroups;
        uint hw = Hin * Win;
        uint total = cPerG * hw;
        uint nVec = total >> 3; // total / 8
        uint vStart = (nVec * p) / P;
        uint vEnd   = (nVec * (p + 1u)) / P;
        uint gBase = g * total;
        float s = 0.0f, sq = 0.0f;
        for (uint v = vStart + tid; v < vEnd; v += 256u) {
            uint4 d = LoadB4(srcBuf, (gBase + (v << 3)) * 2u);
            [unroll] for (uint j = 0u; j < 4u; j++) {
                float a = f16tof32(d[j] & 0xFFFFu);
                float b = f16tof32(d[j] >> 16u);
                s  += a + b;
                sq += a * a + b * b;
            }
        }
        gsSum[tid] = s; gsSq[tid] = sq;
        GroupMemoryBarrierWithGroupSync();
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (tid < st) { gsSum[tid] += gsSum[tid + st]; gsSq[tid] += gsSq[tid + st]; }
            GroupMemoryBarrierWithGroupSync();
        }
        if (tid == 0u) {
            B3.Store2(bOff + (g * P + p) * 8u, uint2(asuint(gsSum[0]), asuint(gsSq[0])));
        }
        return;
    }
    if (op == 7u) {
        // Parallel GroupNorm Pass 2 (Normalize + Act): Dispatch((hw/8 + 255)/256, Cin, 1), stride=nGroups, wOff=P, bOff=statsOff in B3
        uint c = gid.y;
        uint nGroups = stride;
        uint P = wOff;
        uint cPerG = Cin / nGroups;
        uint g = c / cPerG;
        uint hw = Hin * Win;
        uint total = cPerG * hw;
        float eps = (nGroups == 4u) ? 1e-5f : 1e-6f;
        uint gnAct = (nGroups == 4u) ? 1u : ((flags >> 2u) & 3u);
        if (tid < P) {
            uint2 st2 = B3.Load2(bOff + (g * P + tid) * 8u);
            gsSum[tid] = asfloat(st2.x);
            gsSq[tid]  = asfloat(st2.y);
        } else if (tid < 32u) {
            gsSum[tid] = 0.0f; gsSq[tid] = 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint st = 16u; st > 0u; st >>= 1u) {
            if (tid < st) { gsSum[tid] += gsSum[tid + st]; gsSq[tid] += gsSq[tid + st]; }
            GroupMemoryBarrierWithGroupSync();
        }
        float mean = gsSum[0] / (float)total;
        float invStd = rsqrt(max(gsSq[0] / (float)total - mean * mean, 0.0f) + eps);
        float gw = asfloat(WA.Load(gnWOff + c * 4u));
        float gb = asfloat(WA.Load(gnBOff + c * 4u));
        float sc = invStd * gw;
        float sh = gb - mean * sc;
        uint v = gid.x * 256u + tid;
        uint hwVec = hw >> 3;
        if (v < hwVec) {
            uint addr = (c * hw + (v << 3)) * 2u;
            uint4 d = LoadB4(srcBuf, addr);
            uint4 o4;
            [unroll] for (uint j = 0u; j < 4u; j++) {
                float y0 = ApplyAct(f16tof32(d[j] & 0xFFFFu) * sc + sh, gnAct);
                float y1 = ApplyAct(f16tof32(d[j] >> 16u)    * sc + sh, gnAct);
                o4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
            }
            StoreB4(dstBuf, addr, o4);
        }
        return;
    }
    if (op == 8u) {
        // Finalize GroupNorm Pass 1 partials into per-channel affine (sc, sh) at B3[bOff + 4096u + c*8u]
        // Dispatch(nGroups, 1, 1), stride=nGroups, wOff=P, bOff=OFF_ASCALE
        uint g = gid.x;
        uint nGroups = stride;
        uint P = wOff;
        uint cPerG = Cin / nGroups;
        uint total = cPerG * Hin * Win;
        float eps = (nGroups == 4u) ? 1e-5f : 1e-6f;
        if (tid < P) {
            uint2 st2 = B3.Load2(bOff + (g * P + tid) * 8u);
            gsSum[tid] = asfloat(st2.x);
            gsSq[tid]  = asfloat(st2.y);
        } else if (tid < 32u) {
            gsSum[tid] = 0.0f; gsSq[tid] = 0.0f;
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint st = 16u; st > 0u; st >>= 1u) {
            if (tid < st) { gsSum[tid] += gsSum[tid + st]; gsSq[tid] += gsSq[tid + st]; }
            GroupMemoryBarrierWithGroupSync();
        }
        float mean = gsSum[0] / (float)total;
        float invStd = rsqrt(max(gsSq[0] / (float)total - mean * mean, 0.0f) + eps);
        for (uint lc = tid; lc < cPerG; lc += 256u) {
            uint c = g * cPerG + lc;
            float gw = asfloat(WA.Load(gnWOff + c * 4u));
            float gb = asfloat(WA.Load(gnBOff + c * 4u));
            float sc = invStd * gw;
            float sh = gb - mean * sc;
            B3.Store2(bOff + 4096u + c * 8u, uint2(asuint(sc), asuint(sh)));
        }
        return;
    }
    if (op == 4u || op == 5u) {
        uint nGroups = (op == 4u) ? 4u : 32u;
        float eps = (op == 4u) ? 1e-5f : 1e-6f;
        uint gnAct = (op == 4u) ? 1u : ((flags >> 2u) & 3u);
        uint g = gid.x;
        uint cPerG = Cin / nGroups;
        uint hw = Hin * Win;
        uint total = cPerG * hw;
        uint pairs = total / 2u;
        float s = 0.0f, sq = 0.0f;
        for (uint i = tid; i < pairs; i += 256u) {
            uint e0 = i * 2u;
            uint c = g * cPerG + (e0 / hw);
            uint rem = e0 % hw;
            float2 v = LoadF16Pair(srcBuf, c * hw + rem);
            s += v.x + v.y;
            sq += v.x * v.x + v.y * v.y;
        }
        gsSum[tid] = s; gsSq[tid] = sq;
        GroupMemoryBarrierWithGroupSync();
        for (uint st = 128u; st > 0u; st >>= 1u) {
            if (tid < st) { gsSum[tid] += gsSum[tid + st]; gsSq[tid] += gsSq[tid + st]; }
            GroupMemoryBarrierWithGroupSync();
        }
        float mean = gsSum[0] / (float)total;
        float invStd = rsqrt(max(gsSq[0] / (float)total - mean * mean, 0.0f) + eps);
        for (uint i = tid; i < pairs; i += 256u) {
            uint e0 = i * 2u;
            uint c = g * cPerG + (e0 / hw);
            uint rem = e0 % hw;
            float gw = asfloat(WA.Load(gnWOff + c * 4u));
            float gb = asfloat(WA.Load(gnBOff + c * 4u));
            float2 v = LoadF16Pair(srcBuf, c * hw + rem);
            float v0 = ApplyAct(((v.x - mean) * invStd) * gw + gb, gnAct);
            float v1 = ApplyAct(((v.y - mean) * invStd) * gw + gb, gnAct);
            StoreF16Pair(dstBuf, c * hw + rem, v0, v1);
        }
        return;
    }

    uint x0 = dtid.x * 2u;
    uint y = dtid.y;
    uint oc = gid.z;
    bool live = (x0 < Wout && y < Hout && oc < Cout);
    uint outHW = Hout * Wout;
    uint inHW = Hin * Win;
    uint outIdx = oc * outHW + y * Wout + x0;

    if (op == 2u) {
        if (!live) return;
        float2 v = LoadF16Pair(srcBuf, outIdx);
        StoreF16Pair(dstBuf, outIdx, tanh(v.x / 3.0f) * 3.0f, tanh(v.y / 3.0f) * 3.0f);
        return;
    }
    if (op == 3u) {
        if (!live) return;
        uint iy = y >> 1;
        uint ix0 = x0 >> 1;
        uint ix1 = (x0 + 1u) >> 1;
        float v0 = LoadF16(srcBuf, oc * inHW + iy * Win + ix0);
        float v1 = LoadF16(srcBuf, oc * inHW + iy * Win + ix1);
        StoreF16Pair(dstBuf, outIdx, v0, v1);
        return;
    }

    bool hasBias = (flags & 1u) != 0u;
    bool hasSkip = (flags & 2u) != 0u;
    uint act = (flags >> 2u) & 3u;
    bool wFp16 = (flags & 16u) != 0u;
    bool asymPad = (flags & 32u) != 0u;
    bool inGn = (flags & 64u) != 0u;
    bool inSilu = (flags & 128u) != 0u;
    float acc0 = hasBias ? asfloat(WA.Load(bOff + oc * 4u)) : 0.0f;
    float acc1 = acc0;

    if (op == 0u) {
        int padShift = asymPad ? 0 : -1;
        for (uint icBase = 0u; icBase < Cin; icBase += 128u) {
            uint cCnt = min(128u, Cin - icBase);
            uint nW = cCnt * 9u;
            uint ocWIdxBase = (oc * Cin + icBase) * 9u;
            for (uint i = tid; i < nW; i += 256u) {
                gsW[i] = LoadW(wOff, ocWIdxBase + i, wFp16);
            }
            GroupMemoryBarrierWithGroupSync();

            if (stride == 1u) {
                int bx = (int)(gid.x * 32u);
                int by = (int)(gid.y * 16u);
                uint lx = gtid.x * 2u + 1u;
                uint ly = gtid.y + 1u;
                for (uint icL = 0u; icL < cCnt; icL++) {
                    uint icOff = (icBase + icL) * inHW;
                    float sc = 1.0f, sh = 0.0f;
                    if (inGn) { uint2 gn2 = B3.Load2(gnWOff + (icBase + icL) * 8u); sc = asfloat(gn2.x); sh = asfloat(gn2.y); }
                    for (uint e = tid; e < 18u * 34u; e += 256u) {
                        uint hy = e / 34u;
                        uint hx = e - hy * 34u;
                        int iy = by - 1 + (int)hy;
                        int ix = bx - 1 + (int)hx;
                        float16_t v = (float16_t)0.0h;
                        if (iy >= 0 && iy < (int)Hin && ix >= 0 && ix < (int)Win) {
                            uint addr = (icOff + (uint)iy * Win + (uint)ix) * 2u;
                            uint w = LoadB1(srcBuf, addr & ~3u);
                            uint raw = (addr & 2u) ? (w >> 16u) : (w & 0xFFFFu);
                            v = inGn ? InGnXform(raw, sc, sh, inSilu) : asfloat16((uint16_t)raw);
                        }
                        gsIn[e] = v;
                    }
                    GroupMemoryBarrierWithGroupSync();

                    if (live) {
                        uint wb = icL * 9u;
                        [unroll] for (uint ky = 0u; ky < 3u; ky++) {
                            uint row = (ly + ky - 1u) * 34u + lx;
                            float p0 = (float)gsIn[row - 1u];
                            float p1 = (float)gsIn[row + 0u];
                            float p2 = (float)gsIn[row + 1u];
                            float p3 = (float)gsIn[row + 2u];
                            float w0 = gsW[wb + ky * 3u + 0u];
                            float w1 = gsW[wb + ky * 3u + 1u];
                            float w2 = gsW[wb + ky * 3u + 2u];
                            acc0 += p0 * w0 + p1 * w1 + p2 * w2;
                            acc1 += p1 * w0 + p2 * w1 + p3 * w2;
                        }
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
            } else {
                if (live) {
                    int iy0 = (int)(y * 2u) + padShift;
                    int ixA0 = (int)(x0 * 2u) + padShift;
                    int ixB0 = (int)((x0 + 1u) * 2u) + padShift;
                    for (uint icL = 0u; icL < cCnt; icL++) {
                        uint icOff = (icBase + icL) * inHW;
                        float sc = 1.0f, sh = 0.0f;
                        if (inGn) { uint2 gn2 = B3.Load2(gnWOff + (icBase + icL) * 8u); sc = asfloat(gn2.x); sh = asfloat(gn2.y); }
                        uint wb = icL * 9u;
                        [unroll] for (int ky = 0; ky < 3; ky++) {
                            int iy = iy0 + ky;
                            if (iy < 0 || iy >= (int)Hin) continue;
                            uint rowOff = icOff + (uint)iy * Win;
                            [unroll] for (int kx = 0; kx < 3; kx++) {
                                float wv = gsW[wb + (uint)(ky * 3 + kx)];
                                int ixA = ixA0 + kx;
                                int ixB = ixB0 + kx;
                                if (ixA >= 0 && ixA < (int)Win) {
                                    float vA = LoadF16(srcBuf, rowOff + (uint)ixA);
                                    if (inGn) { vA = vA * sc + sh; if (inSilu) vA = vA / (1.0f + exp(-vA)); vA = f16tof32(f32tof16(clamp(vA, -65504.0f, 65504.0f))); }
                                    acc0 += vA * wv;
                                }
                                if (ixB >= 0 && ixB < (int)Win) {
                                    float vB = LoadF16(srcBuf, rowOff + (uint)ixB);
                                    if (inGn) { vB = vB * sc + sh; if (inSilu) vB = vB / (1.0f + exp(-vB)); vB = f16tof32(f32tof16(clamp(vB, -65504.0f, 65504.0f))); }
                                    acc1 += vB * wv;
                                }
                            }
                        }
                    }
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }
    } else {
        for (uint icBase = 0u; icBase < Cin; icBase += 128u) {
            uint cCnt = min(128u, Cin - icBase);
            uint ocWIdxBase = oc * Cin + icBase;
            for (uint i = tid; i < cCnt; i += 256u) {
                gsW[i] = LoadW(wOff, ocWIdxBase + i, wFp16);
            }
            GroupMemoryBarrierWithGroupSync();
            if (live) {
                uint pIdx = y * Win + x0;
                for (uint icL = 0u; icL < cCnt; icL++) {
                    float wv = gsW[icL];
                    float2 v = LoadF16Pair(srcBuf, (icBase + icL) * inHW + pIdx);
                    if (inGn) {
                        uint2 gn2 = B3.Load2(gnWOff + (icBase + icL) * 8u);
                        float sc = asfloat(gn2.x), sh = asfloat(gn2.y);
                        float v0 = v.x * sc + sh; if (inSilu) v0 = v0 / (1.0f + exp(-v0)); v.x = f16tof32(f32tof16(clamp(v0, -65504.0f, 65504.0f)));
                        float v1 = v.y * sc + sh; if (inSilu) v1 = v1 / (1.0f + exp(-v1)); v.y = f16tof32(f32tof16(clamp(v1, -65504.0f, 65504.0f)));
                    }
                    acc0 += v.x * wv;
                    acc1 += v.y * wv;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (!live) return;
    if (hasSkip) {
        float2 sk = LoadF16Pair(skipBuf, outIdx);
        acc0 += sk.x;
        acc1 += sk.y;
    }
    StoreF16Pair(dstBuf, outIdx, ApplyAct(acc0, act), ApplyAct(acc1, act));
}

