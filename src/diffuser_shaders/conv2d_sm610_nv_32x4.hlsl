// OpenNR General SM 6.10 LinAlg Matrix (dx::linalg) Tiled Conv2d (Phase 3: 32x8, 256-thread, Coalesced)
// - 3x3 stride 1 & 1x1 stride 1: 32x8 spatial tile x 64 output channels, 256 threads (2x occupancy, 2x weight reuse, coalesced 64B loads/stores)
// - 3x3 stride 2: 8x8 spatial tile x 64 output channels, 256 threads, vectorized LoadB4 input halo
// - SLM: gsIn(10.625 KB) + gsW(18 KB, aliased as 16 KB half-tile epilogue) + gsBias(0.25 KB) = 28.875 KB (< 32 KB)
#include "gpu_presets.hlsli"
#include <dx/linalg.h>
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint op, Cin, Cout, Hin;
    uint Win, Hout, Wout, stride;
    uint srcBuf, dstBuf, skipBuf, flags; // bit0=bias, bit1=skip, bits2..3=act(0=none,1=ReLU,2=SiLU), bit4=fp16W, bit5=asymPad(0,1,0,1)
    uint wOff, bOff, gnWOff, gnBOff;
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint  LoadB1(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void  StoreB1(uint b, uint o, uint v) { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }
void  StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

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

// Total SLM: gsIn(10.625 KB) + gsW(18 KB, aliased as 16 KB epilogue) + gsBias(0.25 KB) = 28.875 KB
groupshared float16_t gsIn[34 * 10 * 16]; // 5440 fp16 (fits 34*10*16 for 32x8 s=1 AND 17*17*16=4624 for 8x8 s=2)
groupshared float16_t gsW[9 * 16 * 64];   // 9216 fp16 = 18 KB (aliased as gsOut[4 rows * 32 px * 64 ch = 8192 fp16])
groupshared float     gsBias[64];

using MatA = Matrix<ComponentType::F16, 16, 16, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::F16, 16, 16, MatrixUse::Accumulator, MatrixScope::Wave>;
groupshared float16_t gsTap[64 * 16];

// Coalesced load of 64 out-ch x 16 in-ch x 9 taps = 9216 weights into gsW[tap * 1024 + icL * 64 + ocL]
// 256 threads: 1152 uint4 (FP16) -> 4 or 5 loads/thread; 2304 uint4 (FP32) -> 9 loads/thread
void LoadWeights3x3(uint tid, uint ocBase, uint ic0, bool wFp16) {
    if (wFp16) {
        // 1152 = 256 * 4 + 128
        [unroll] for (uint it = 0u; it < 5u; it++) {
            uint u = tid + it * 256u;
            if (u < 1152u) {
                uint ocL = (u * 3641u) >> 16;
                uint blk = u - ocL * 18u;
                uint ocG = ocBase + ocL;
                uint4 v4 = (ocG < Cout) ? WA.Load4(wOff + ((ocG * Cin + ic0) * 9u + blk * 8u) * 2u) : uint4(0, 0, 0, 0);
                uint baseE = blk * 8u;
                [unroll] for (uint j = 0u; j < 4u; j++) {
                    uint e0 = baseE + j * 2u;
                    uint e1 = e0 + 1u;
                    uint ic0_ = (e0 * 57u) >> 9, tap0 = e0 - ic0_ * 9u;
                    uint ic1_ = (e1 * 57u) >> 9, tap1 = e1 - ic1_ * 9u;
                    gsW[(tap0 * 16u + ic0_) * 64u + ocL] = asfloat16((uint16_t)(v4[j] & 0xFFFFu));
                    gsW[(tap1 * 16u + ic1_) * 64u + ocL] = asfloat16((uint16_t)(v4[j] >> 16u));
                }
            }
        }
    } else {
        // 2304 = 256 * 9 exact
        [unroll] for (uint it = 0u; it < 9u; it++) {
            uint u = tid + it * 256u;
            uint ocL = (u * 3641u) >> 17;
            uint blk = u - ocL * 36u;
            uint ocG = ocBase + ocL;
            uint4 v4 = (ocG < Cout) ? WA.Load4(wOff + ((ocG * Cin + ic0) * 9u + blk * 4u) * 4u) : uint4(0, 0, 0, 0);
            uint baseE = blk * 4u;
            [unroll] for (uint j = 0u; j < 4u; j++) {
                uint e = baseE + j;
                uint ic_ = (e * 57u) >> 9, tap = e - ic_ * 9u;
                gsW[(tap * 16u + ic_) * 64u + ocL] = (float16_t)asfloat(v4[j]);
            }
        }
    }
}

void LoadWeights1x1(uint tid, uint ocBase, uint ic0, bool wFp16) {
    if (wFp16) {
        // 128 uint4 total -> first 128 threads load 1 uint4 each
        if (tid < 128u) {
            uint ocL = tid >> 1;
            uint halfIc = (tid & 1u) * 8u;
            uint ocG = ocBase + ocL;
            uint4 v4 = (ocG < Cout) ? WA.Load4(wOff + (ocG * Cin + ic0 + halfIc) * 2u) : uint4(0, 0, 0, 0);
            [unroll] for (uint j = 0u; j < 4u; j++) {
                gsW[(halfIc + j * 2u)      * 64u + ocL] = asfloat16((uint16_t)(v4[j] & 0xFFFFu));
                gsW[(halfIc + j * 2u + 1u) * 64u + ocL] = asfloat16((uint16_t)(v4[j] >> 16u));
            }
        }
    } else {
        // 256 uint4 total -> 1 uint4/thread exact
        uint ocL = tid >> 2;
        uint icB = (tid & 3u) * 4u;
        uint ocG = ocBase + ocL;
        uint4 v4 = (ocG < Cout) ? WA.Load4(wOff + (ocG * Cin + ic0 + icB) * 4u) : uint4(0, 0, 0, 0);
        [unroll] for (uint j = 0u; j < 4u; j++) gsW[(icB + j) * 64u + ocL] = (float16_t)asfloat(v4[j]);
    }
}

void AccumRow1x1_16P(uint oy, uint xOff, inout MatC c0, inout MatC c1, inout MatC c2, inout MatC c3) {
    MatA a = MatA::Load(gsIn, (oy * 32u + xOff) * 16u, 16u, MatrixLayout::RowMajor);
    c0.MultiplyAccumulate(a, MatB::Load(gsW,  0u, 64u, MatrixLayout::RowMajor));
    c1.MultiplyAccumulate(a, MatB::Load(gsW, 16u, 64u, MatrixLayout::RowMajor));
    c2.MultiplyAccumulate(a, MatB::Load(gsW, 32u, 64u, MatrixLayout::RowMajor));
    c3.MultiplyAccumulate(a, MatB::Load(gsW, 48u, 64u, MatrixLayout::RowMajor));
}

void AccumRow3x3S1_16P(uint oy, uint xOff, inout MatC c0, inout MatC c1, inout MatC c2, inout MatC c3) {
    [unroll] for (uint ky = 0u; ky < 3u; ky++) {
        uint rowOff = (oy + ky) * 34u + xOff;
        [unroll] for (uint kx = 0u; kx < 3u; kx++) {
            MatA a = MatA::Load(gsIn, (rowOff + kx) * 16u, 16u, MatrixLayout::RowMajor);
            uint wBase = (ky * 3u + kx) * 1024u;
            c0.MultiplyAccumulate(a, MatB::Load(gsW, wBase +  0u, 64u, MatrixLayout::RowMajor));
            c1.MultiplyAccumulate(a, MatB::Load(gsW, wBase + 16u, 64u, MatrixLayout::RowMajor));
            c2.MultiplyAccumulate(a, MatB::Load(gsW, wBase + 32u, 64u, MatrixLayout::RowMajor));
            c3.MultiplyAccumulate(a, MatB::Load(gsW, wBase + 48u, 64u, MatrixLayout::RowMajor));
        }
    }
}

void StoreRow16(uint slot16, MatC c0, MatC c1, MatC c2, MatC c3) {
    uint base = slot16 * 16u * 64u;
    c0.Store(gsW, base +  0u, 64u, MatrixLayout::RowMajor);
    c1.Store(gsW, base + 16u, 64u, MatrixLayout::RowMajor);
    c2.Store(gsW, base + 32u, 64u, MatrixLayout::RowMajor);
    c3.Store(gsW, base + 48u, 64u, MatrixLayout::RowMajor);
}

// Flush 4 output rows (oyBase..oyBase+3) x 32 pixels x 64 channels from gsW -> VRAM (coalesced 4 lanes/row = 64B!)
void FlushHalf32x4(uint tid, int bx, int by, uint oyBase, uint ocBase, uint outHW, bool hasSkip, uint act) {
    // 64 ocL * 4 rows * 4 chunks (8 px each) = 1024 uint4 -> 4 per thread exact!
    [unroll] for (uint it = 0u; it < 4u; it++) {
        uint u = tid + it * 256u;
        uint chunk = u & 3u;           // 0..3 -> 8 px each (4 consecutive lanes hit same 64B cache line!)
        uint rowIn4 = (u >> 2) & 3u;   // 0..3
        uint ocL = u >> 4;             // 0..63
        uint ocG = ocBase + ocL;
        uint gy = (uint)by + oyBase + rowIn4;
        if (gy >= Hout || ocG >= Cout) continue;
        float bias = gsBias[ocL];
        uint xStart = (uint)bx + chunk * 8u;
        uint dstBase = ocG * outHW + gy * Wout + xStart;
        uint sBase = (rowIn4 * 4u + chunk) * 8u * 64u + ocL;
        if (xStart + 8u <= Wout && (xStart & 1u) == 0u) {
            uint4 sk = hasSkip ? LoadB4(skipBuf, dstBase * 2u) : uint4(0, 0, 0, 0);
            uint4 o4;
            [unroll] for (uint j = 0u; j < 4u; j++) {
                float v0 = (float)gsW[sBase + (j * 2u)      * 64u] + bias;
                float v1 = (float)gsW[sBase + (j * 2u + 1u) * 64u] + bias;
                if (hasSkip) { v0 += f16tof32(sk[j] & 0xFFFFu); v1 += f16tof32(sk[j] >> 16u); }
                o4[j] = f32tof16(clamp(ApplyAct(v0, act), -65504.0f, 65504.0f)) | (f32tof16(clamp(ApplyAct(v1, act), -65504.0f, 65504.0f)) << 16u);
            }
            StoreB4(dstBuf, dstBase * 2u, o4);
        } else {
            for (uint j = 0u; j < 8u; j += 2u) {
                if (xStart + j >= Wout) break;
                float v0 = (float)gsW[sBase + j * 64u] + bias;
                float v1 = (float)gsW[sBase + (j + 1u) * 64u] + bias;
                if (hasSkip) {
                    uint sk = LoadB1(skipBuf, (dstBase + j) * 2u);
                    v0 += f16tof32(sk & 0xFFFFu); v1 += f16tof32(sk >> 16u);
                }
                StoreB1(dstBuf, (dstBase + j) * 2u, f32tof16(clamp(ApplyAct(v0, act), -65504.0f, 65504.0f)) | (f32tof16(clamp(ApplyAct(v1, act), -65504.0f, 65504.0f)) << 16u));
            }
        }
    }
}


[WaveSize(32)]
[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    int bx = (int)(gid.x * 32u);
    int by = (int)(gid.y * 4u);
    uint ocBase = gid.z * 64u;
    uint inHW = Hin * Win;

    bool hasBias = (flags & 1u) != 0u;
    bool hasSkip = (flags & 2u) != 0u;
    uint act     = (flags >> 2u) & 3u;
    bool wFp16   = (flags & 16u) != 0u;
    bool inGn    = (flags & 64u) != 0u;
    bool inSilu  = (flags & 128u) != 0u;

    if (tid < 64u) {
        uint oc = ocBase + tid;
        gsBias[tid] = (hasBias && oc < Cout) ? asfloat(WA.Load(bOff + oc * 4u)) : 0.0f;
    }

    uint wid = WaveReadLaneFirst(tid / WaveGetLaneCount());
    uint wy = wid >> 1;          // 0..3 -> 1 output row each
    uint wx = (wid & 1u) * 16u;  // 0 or 16 -> 16 pixels each

    // ONLY 4 MatC accumulators per wave (vs 8-16 in 32x8)!
    MatC c0 = MatC::Splat((float16_t)0.0h), c1 = MatC::Splat((float16_t)0.0h);
    MatC c2 = MatC::Splat((float16_t)0.0h), c3 = MatC::Splat((float16_t)0.0h);

    // 3x3 stride=1: 6 halo rows x 16 ic x 4 chunks (8 px each) = 384 uint4
    for (uint ic0 = 0u; ic0 < Cin; ic0 += 16u) {
        [unroll] for (uint it = 0u; it < 2u; it++) {
            uint u = tid + it * 256u;
            if (u < 384u) {
                uint chunk = u & 3u;         // 0..3 (8 px each)
                uint rowIc = u >> 2;         // 0..95
                uint ic = rowIc / 6u;        // 0..15
                uint hy = rowIc - ic * 6u;   // 0..5
                int iy = by - 1 + (int)hy;
                int ix0 = bx + (int)(chunk * 8u);
                uint gOff = (hy * 34u + 1u + chunk * 8u) * 16u + ic;
                float sc = 1.0f, sh = 0.0f;
                if (inGn) { uint2 gn2 = B3.Load2(gnWOff + (ic0 + ic) * 8u); sc = asfloat(gn2.x); sh = asfloat(gn2.y); }
                if (iy >= 0 && iy < (int)Hin && ix0 >= 0 && (ix0 + 8) <= (int)Win && (ix0 & 1) == 0) {
                    uint4 m = LoadB4(srcBuf, ((ic0 + ic) * inHW + (uint)iy * Win + (uint)ix0) * 2u);
                    if (inGn) {
                        [unroll] for (uint j = 0u; j < 4u; j++) {
                            gsIn[gOff + (j * 2u)      * 16u] = InGnXform(m[j] & 0xFFFFu, sc, sh, inSilu);
                            gsIn[gOff + (j * 2u + 1u) * 16u] = InGnXform(m[j] >> 16u,    sc, sh, inSilu);
                        }
                    } else {
                        [unroll] for (uint j = 0u; j < 4u; j++) {
                            gsIn[gOff + (j * 2u)      * 16u] = asfloat16((uint16_t)(m[j] & 0xFFFFu));
                            gsIn[gOff + (j * 2u + 1u) * 16u] = asfloat16((uint16_t)(m[j] >> 16u));
                        }
                    }
                } else if (iy >= 0 && iy < (int)Hin) {
                    uint rowBase = (ic0 + ic) * inHW + (uint)iy * Win;
                    [unroll] for (uint j = 0u; j < 8u; j++) {
                        int ix = ix0 + (int)j;
                        float16_t v = (float16_t)0.0h;
                        if (ix >= 0 && ix < (int)Win) {
                            uint addr = (rowBase + (uint)ix) * 2u;
                            uint w = LoadB1(srcBuf, addr & ~3u);
                            uint raw = (addr & 2u) ? (w >> 16u) : (w & 0xFFFFu);
                            v = inGn ? InGnXform(raw, sc, sh, inSilu) : asfloat16((uint16_t)raw);
                        }
                        gsIn[gOff + j * 16u] = v;
                    }
                } else {
                    [unroll] for (uint j = 0u; j < 8u; j++) gsIn[gOff + j * 16u] = (float16_t)0.0h;
                }
            }
        }
        // Left & right 1-pixel halo (96 rows)
        if (tid < 96u) {
            uint ic = tid / 6u;
            uint hy = tid - ic * 6u;
            int iy = by - 1 + (int)hy;
            float16_t vL = (float16_t)0.0h, vR = (float16_t)0.0h;
            if (iy >= 0 && iy < (int)Hin) {
                uint rowBase = (ic0 + ic) * inHW + (uint)iy * Win;
                float sc = 1.0f, sh = 0.0f;
                if (inGn) { uint2 gn2 = B3.Load2(gnWOff + (ic0 + ic) * 8u); sc = asfloat(gn2.x); sh = asfloat(gn2.y); }
                if (bx > 0) {
                    uint aL = (rowBase + (uint)(bx - 1)) * 2u;
                    uint wL = LoadB1(srcBuf, aL & ~3u);
                    uint rL = (aL & 2u) ? (wL >> 16u) : (wL & 0xFFFFu);
                    vL = inGn ? InGnXform(rL, sc, sh, inSilu) : asfloat16((uint16_t)rL);
                }
                if (bx + 32 < (int)Win) {
                    uint aR = (rowBase + (uint)(bx + 32)) * 2u;
                    uint wR = LoadB1(srcBuf, aR & ~3u);
                    uint rR = (aR & 2u) ? (wR >> 16u) : (wR & 0xFFFFu);
                    vR = inGn ? InGnXform(rR, sc, sh, inSilu) : asfloat16((uint16_t)rR);
                }
            }
            gsIn[(hy * 34u +  0u) * 16u + ic] = vL;
            gsIn[(hy * 34u + 33u) * 16u + ic] = vR;
        }
        LoadWeights3x3(tid, ocBase, ic0, wFp16);
        GroupMemoryBarrierWithGroupSync();

        AccumRow3x3S1_16P(wy, wx, c0, c1, c2, c3);
        GroupMemoryBarrierWithGroupSync();
    }

    // Single-pass epilogue: all 8 waves store into gsW[0..8*16*64] (16 KB <= 18 KB gsW!) and FlushHalf32x4 writes all 4 rows!
    StoreRow16(wid, c0, c1, c2, c3);
    GroupMemoryBarrierWithGroupSync();
    FlushHalf32x4(tid, bx, by, 0u, ocBase, Hout * Wout, hasSkip, act);
}
