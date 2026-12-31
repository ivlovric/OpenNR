// OpenNR conv2d SM 6.10 FP16 variant: 64x16 wave tile + ColMajor direct-B (lessons from W8A8 GEMM v3).
// Wave16, 256 threads = 16 waves. Each wave owns 64 pixels x 16 output channels:
//   one MatB (16 K x 16 oc) loaded directly from the ColMajor packed weight buffer feeds 8 DPAS
//   (8 rows x 8 px), vs 2 DPAS per MatB in conv2d_sm610 (16 px x 64 oc per wave, B from SLM).
// Stride 1 (3x3 and 1x1): TG tile 32x8 px x 64 oc, same grid as conv2d_sm610:
//   gid = (ceil(Wout/32), ceil(Hout/8), ceil(Cout/64)). wave: xChunk = wid>>2 (8 px), ocGroup = wid&3.
// Stride 2 (3x3): TG tile 16x8 output px x 64 oc:
//   gid = (ceil(Wout/16), ceil(Hout/8), ceil(Cout/64)). wave: 4 rows x 8 px, ocGroup = wid&3.
// Packed FP16 weights at wOff: [ocTile][kTile][ocL 0..63][k 0..15], k contiguous (ColMajor B).
//   3x3: kTile = (ic0/16)*9 + ky*3 + kx ; 1x1: kTile = ic0/16. Source [Cout][Cin][kh][kw].
// Same K order and FP16 accumulator as conv2d_sm610 -> bit-identical.
// SLM: gsIn 10.9 KB + gsOut 16 KB + gsBias 0.25 KB = ~27 KB (fits 4 TG / 128 KB Xe-core SLM).
#include "gpu_presets.hlsli"
#include <dx/linalg.h>
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint op, Cin, Cout, Hin;
    uint Win, Hout, Wout, stride;
    uint srcBuf, dstBuf, skipBuf, flags; // bit0=bias, bit1=skip, bits2..3=act, bit4=fp16W, bit5=asymPad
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

groupshared float16_t gsIn[17 * 33 * 16];  // stride 2 needs 17x33x16 (was 34*10*16, too small); reused as the epilogue staging [row][x][oc] stride 64 (4*32*64) after the K loop  // 3x3 s1: 10x34 halo. 1x1: 8x32 at pitch 32. s2: 17x33 at pitch 33.
groupshared float     gsBias[64];

using MatA = Matrix<ComponentType::F16, 8, 16, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::F16, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

MatB LoadBDir(uint ocTile, uint kTiles, uint kTile, uint ocL) {
    uint elem = ((ocTile * kTiles + kTile) * 64u + ocL) * 16u;
    return MatB::Load(WA, wOff + elem * 2u, 32u, MatrixLayout::ColMajor);
}

float16_t InGnXform(uint raw16, float sc, float sh, bool inSilu) {
    float y = f16tof32(raw16) * sc + sh;
    if (inSilu) y = y / (1.0f + exp(-y));
    return asfloat16((uint16_t)f32tof16(clamp(y, -65504.0f, 65504.0f)));
}

float16_t LoadPix(uint ic, int iy, int ix, uint inHW, bool inGn, bool inSilu) {
    if (iy < 0 || iy >= (int)Hin || ix < 0 || ix >= (int)Win) return (float16_t)0.0h;
    uint addr = (ic * inHW + (uint)iy * Win + (uint)ix) * 2u;
    uint w = LoadB1(srcBuf, addr & ~3u);
    uint raw = (addr & 2u) ? (w >> 16u) : (w & 0xFFFFu);
    if (inGn) {
        uint2 gn2 = B3.Load2(gnWOff + ic * 8u);
        return InGnXform(raw, asfloat(gn2.x), asfloat(gn2.y), inSilu);
    }
    return asfloat16((uint16_t)raw);
}

// Load 8 consecutive x of one (ic, iy) into gsIn[gOff + j*pitchElems], pitchElems = 16 (ic contiguous).
void Load8(uint ic, int iy, int ix0, uint gOff, uint inHW, bool inGn, bool inSilu) {
    if (iy >= 0 && iy < (int)Hin && ix0 >= 0 && (ix0 + 8) <= (int)Win && (ix0 & 1) == 0) {
        uint4 m = LoadB4(srcBuf, (ic * inHW + (uint)iy * Win + (uint)ix0) * 2u);
        if (inGn) {
            uint2 gn2 = B3.Load2(gnWOff + ic * 8u);
            float sc = asfloat(gn2.x), sh = asfloat(gn2.y);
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
    } else {
        [unroll] for (uint j = 0u; j < 8u; j++) gsIn[gOff + j * 16u] = LoadPix(ic, iy, ix0 + (int)j, inHW, inGn, inSilu);
    }
}

// Flush staged rows [rowBase, rowBase+4) of tileWidth px (32 or 16) x 64 oc.
void FlushRows(uint tid, int bx, int by, uint rowBase, uint tileWidth, uint ocBase, uint outHW, bool hasSkip, uint act) {
    uint chunks = tileWidth >> 3;             // 8-px chunks per row: 4 or 2
    uint total = 64u * 4u * chunks;           // uint4 stores
    for (uint u = tid; u < total; u += 256u) {
        uint chunk  = u % chunks;
        uint rowIn4 = (u / chunks) & 3u;
        uint ocL    = u / (chunks * 4u);
        uint ocG = ocBase + ocL;
        uint gy = (uint)by + rowBase + rowIn4;
        if (gy >= Hout || ocG >= Cout) continue;
        float bias = gsBias[ocL];
        uint xStart = (uint)bx + chunk * 8u;
        uint dstBase = ocG * outHW + gy * Wout + xStart;
        uint sBase = ((rowIn4 * 32u + chunk * 8u) * 64u) + ocL;
        if (xStart + 8u <= Wout && (xStart & 1u) == 0u) {
            uint4 sk = hasSkip ? LoadB4(skipBuf, dstBase * 2u) : uint4(0, 0, 0, 0);
            uint4 o4;
            [unroll] for (uint j = 0u; j < 4u; j++) {
                float v0 = (float)gsIn[sBase + (j * 2u)      * 64u] + bias;
                float v1 = (float)gsIn[sBase + (j * 2u + 1u) * 64u] + bias;
                if (hasSkip) { v0 += f16tof32(sk[j] & 0xFFFFu); v1 += f16tof32(sk[j] >> 16u); }
                o4[j] = f32tof16(clamp(ApplyAct(v0, act), -65504.0f, 65504.0f)) | (f32tof16(clamp(ApplyAct(v1, act), -65504.0f, 65504.0f)) << 16u);
            }
            StoreB4(dstBuf, dstBase * 2u, o4);
        } else {
            for (uint j = 0u; j < 8u; j += 2u) {
                if (xStart + j >= Wout) break;
                float v0 = (float)gsIn[sBase + j * 64u] + bias;
                float v1 = (float)gsIn[sBase + (j + 1u) * 64u] + bias;
                if (hasSkip) {
                    uint sk = LoadB1(skipBuf, (dstBase + j) * 2u);
                    v0 += f16tof32(sk & 0xFFFFu); v1 += f16tof32(sk >> 16u);
                }
                uint o = f32tof16(clamp(ApplyAct(v0, act), -65504.0f, 65504.0f));
                if (xStart + j + 1u < Wout)
                    o |= f32tof16(clamp(ApplyAct(v1, act), -65504.0f, 65504.0f)) << 16u;
                else {
                    uint old = LoadB1(dstBuf, (dstBase + j) * 2u);
                    o |= old & 0xFFFF0000u;
                }
                StoreB1(dstBuf, (dstBase + j) * 2u, o);
            }
        }
    }
}

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    bool s2 = (stride == 2u);
    uint tileW = s2 ? 16u : 32u;
    int bx = (int)(gid.x * tileW);
    int by = (int)(gid.y * 8u);
    uint ocBase = gid.z * 64u;
    uint ocTile = gid.z;
    uint inHW = Hin * Win;

    bool hasBias = (flags & 1u) != 0u;
    bool hasSkip = (flags & 2u) != 0u;
    uint act     = (flags >> 2u) & 3u;
    bool asymPad = (flags & 32u) != 0u;
    bool inGn    = (flags & 64u) != 0u;
    bool inSilu  = (flags & 128u) != 0u;
    uint kTiles  = (op == 1u) ? (Cin / 16u) : ((Cin / 16u) * 9u);

    if (tid < 64u) {
        uint oc = ocBase + tid;
        gsBias[tid] = (hasBias && oc < Cout) ? asfloat(WA.Load(bOff + oc * 4u)) : 0.0f;
    }

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint ocGrp = wid & 3u;
    uint pg    = wid >> 2;          // 0..3
    uint ocL   = ocGrp * 16u;

    MatC a0 = MatC::Splat((float16_t)0.0h), a1 = MatC::Splat((float16_t)0.0h), a2 = MatC::Splat((float16_t)0.0h), a3 = MatC::Splat((float16_t)0.0h);
    MatC a4 = MatC::Splat((float16_t)0.0h), a5 = MatC::Splat((float16_t)0.0h), a6 = MatC::Splat((float16_t)0.0h), a7 = MatC::Splat((float16_t)0.0h);

    if (!s2) {
        // ---------------- stride 1: 32x8 tile, wave = 8 rows x 8 px x 16 oc ----------------
        uint xOff = pg * 8u;
        for (uint ic0 = 0u; ic0 < Cin; ic0 += 16u) {
            if (op == 1u) {
                // 8 rows x 32 px x 16 ic = 512 chunks-of-8? 8*4*16 = 512 uint4
                for (uint u = tid; u < 512u; u += 256u) {
                    uint chunk = u & 3u;
                    uint hy = (u >> 2) & 7u;
                    uint ic = u >> 5;
                    uint gOff = (hy * 32u + chunk * 8u) * 16u + ic;
                    Load8(ic0 + ic, by + (int)hy, bx + (int)(chunk * 8u), gOff, inHW, inGn, inSilu);
                }
            } else {
                // interior 10 rows x 32 px x 16 ic = 640 uint4
                for (uint u = tid; u < 640u; u += 256u) {
                    uint chunk = u & 3u;
                    uint rowIc = u >> 2;
                    uint ic = rowIc / 10u;
                    uint hy = rowIc - ic * 10u;
                    uint gOff = (hy * 34u + 1u + chunk * 8u) * 16u + ic;
                    Load8(ic0 + ic, by - 1 + (int)hy, bx + (int)(chunk * 8u), gOff, inHW, inGn, inSilu);
                }
                // left/right halo columns: 10 rows x 16 ic
                for (uint r = tid; r < 160u; r += 256u) {
                    uint ic = r / 10u;
                    uint hy = r - ic * 10u;
                    int iy = by - 1 + (int)hy;
                    gsIn[(hy * 34u +  0u) * 16u + ic] = LoadPix(ic0 + ic, iy, bx - 1, inHW, inGn, inSilu);
                    gsIn[(hy * 34u + 33u) * 16u + ic] = LoadPix(ic0 + ic, iy, bx + 32, inHW, inGn, inSilu);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            if (op == 1u) {
                MatB b = LoadBDir(ocTile, kTiles, ic0 >> 4, ocL);
                a0.MultiplyAccumulate(MatA::Load(gsIn, (0u * 32u + xOff) * 16u, 16u, MatrixLayout::RowMajor), b);
                a1.MultiplyAccumulate(MatA::Load(gsIn, (1u * 32u + xOff) * 16u, 16u, MatrixLayout::RowMajor), b);
                a2.MultiplyAccumulate(MatA::Load(gsIn, (2u * 32u + xOff) * 16u, 16u, MatrixLayout::RowMajor), b);
                a3.MultiplyAccumulate(MatA::Load(gsIn, (3u * 32u + xOff) * 16u, 16u, MatrixLayout::RowMajor), b);
                a4.MultiplyAccumulate(MatA::Load(gsIn, (4u * 32u + xOff) * 16u, 16u, MatrixLayout::RowMajor), b);
                a5.MultiplyAccumulate(MatA::Load(gsIn, (5u * 32u + xOff) * 16u, 16u, MatrixLayout::RowMajor), b);
                a6.MultiplyAccumulate(MatA::Load(gsIn, (6u * 32u + xOff) * 16u, 16u, MatrixLayout::RowMajor), b);
                a7.MultiplyAccumulate(MatA::Load(gsIn, (7u * 32u + xOff) * 16u, 16u, MatrixLayout::RowMajor), b);
            } else {
                [unroll] for (uint ky = 0u; ky < 3u; ky++) {
                    [unroll] for (uint kx = 0u; kx < 3u; kx++) {
                        MatB b = LoadBDir(ocTile, kTiles, (ic0 >> 4) * 9u + ky * 3u + kx, ocL);
                        uint xb = xOff + kx;  // gs column 0 = left halo (input bx-1), so tap kx=0 starts at column xOff
                        a0.MultiplyAccumulate(MatA::Load(gsIn, ((0u + ky) * 34u + xb) * 16u, 16u, MatrixLayout::RowMajor), b);
                        a1.MultiplyAccumulate(MatA::Load(gsIn, ((1u + ky) * 34u + xb) * 16u, 16u, MatrixLayout::RowMajor), b);
                        a2.MultiplyAccumulate(MatA::Load(gsIn, ((2u + ky) * 34u + xb) * 16u, 16u, MatrixLayout::RowMajor), b);
                        a3.MultiplyAccumulate(MatA::Load(gsIn, ((3u + ky) * 34u + xb) * 16u, 16u, MatrixLayout::RowMajor), b);
                        a4.MultiplyAccumulate(MatA::Load(gsIn, ((4u + ky) * 34u + xb) * 16u, 16u, MatrixLayout::RowMajor), b);
                        a5.MultiplyAccumulate(MatA::Load(gsIn, ((5u + ky) * 34u + xb) * 16u, 16u, MatrixLayout::RowMajor), b);
                        a6.MultiplyAccumulate(MatA::Load(gsIn, ((6u + ky) * 34u + xb) * 16u, 16u, MatrixLayout::RowMajor), b);
                        a7.MultiplyAccumulate(MatA::Load(gsIn, ((7u + ky) * 34u + xb) * 16u, 16u, MatrixLayout::RowMajor), b);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    } else {
        // ---------------- stride 2: 16x8 output tile, wave = 4 rows x 8 px x 16 oc ----------------
        // SLM pitch 33, 17 rows. padShift: asym (0,1,0,1) -> 0, symmetric -> -1.
        int padShift = asymPad ? 0 : -1;
        uint rowBlk = pg >> 1;     // 0..1 -> rows 0..3 or 4..7
        uint colBlk = pg & 1u;     // 0..1 -> x 0..7 or 8..15
        uint oy0 = rowBlk * 4u;
        uint xOff = colBlk * 8u;
        for (uint ic0 = 0u; ic0 < Cin; ic0 += 16u) {
            // 17 rows x 33 cols x 16 ic. Load 4 chunks of 8 cols (32) + col 32.
            for (uint u = tid; u < 17u * 16u * 4u; u += 256u) {
                uint chunk = u & 3u;
                uint rowIc = u >> 2;
                uint ic = rowIc / 17u;
                uint hy = rowIc - ic * 17u;
                uint gOff = (hy * 33u + chunk * 8u) * 16u + ic;
                Load8(ic0 + ic, by * 2 + padShift + (int)hy, bx * 2 + padShift + (int)(chunk * 8u), gOff, inHW, inGn, inSilu);
            }
            for (uint r = tid; r < 17u * 16u; r += 256u) {
                uint ic = r / 17u;
                uint hy = r - ic * 17u;
                gsIn[(hy * 33u + 32u) * 16u + ic] = LoadPix(ic0 + ic, by * 2 + padShift + (int)hy, bx * 2 + padShift + 32, inHW, inGn, inSilu);
            }
            GroupMemoryBarrierWithGroupSync();

            [unroll] for (uint ky = 0u; ky < 3u; ky++) {
                [unroll] for (uint kx = 0u; kx < 3u; kx++) {
                    MatB b = LoadBDir(ocTile, kTiles, (ic0 >> 4) * 9u + ky * 3u + kx, ocL);
                    // output pixel x maps to input x*2; 8 consecutive output px = stride 2 input px = 32 elements
                    uint xb = xOff * 2u + kx;
                    a0.MultiplyAccumulate(MatA::Load(gsIn, (((oy0 + 0u) * 2u + ky) * 33u + xb) * 16u, 32u, MatrixLayout::RowMajor), b);
                    a1.MultiplyAccumulate(MatA::Load(gsIn, (((oy0 + 1u) * 2u + ky) * 33u + xb) * 16u, 32u, MatrixLayout::RowMajor), b);
                    a2.MultiplyAccumulate(MatA::Load(gsIn, (((oy0 + 2u) * 2u + ky) * 33u + xb) * 16u, 32u, MatrixLayout::RowMajor), b);
                    a3.MultiplyAccumulate(MatA::Load(gsIn, (((oy0 + 3u) * 2u + ky) * 33u + xb) * 16u, 32u, MatrixLayout::RowMajor), b);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    // ---- Epilogue: stage 4 rows at a time into gsOut [row][x][oc], stride 64 ----
    uint outHW = Hout * Wout;
    [unroll] for (uint pass = 0u; pass < 2u; pass++) {
        uint rowBase = pass * 4u;
        if (!s2) {
            // every wave owns all 8 rows of its xChunk/ocGrp
            uint xb = pg * 8u;
            if (pass == 0u) {
                a0.Store(gsIn, ((0u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
                a1.Store(gsIn, ((1u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
                a2.Store(gsIn, ((2u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
                a3.Store(gsIn, ((3u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
            } else {
                a4.Store(gsIn, ((0u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
                a5.Store(gsIn, ((1u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
                a6.Store(gsIn, ((2u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
                a7.Store(gsIn, ((3u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
            }
        } else {
            // wave owns 4 rows: rowBlk selects pass
            if ((pg >> 1) == pass) {
                uint xb = (pg & 1u) * 8u;
                a0.Store(gsIn, ((0u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
                a1.Store(gsIn, ((1u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
                a2.Store(gsIn, ((2u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
                a3.Store(gsIn, ((3u * 32u + xb) * 64u) + ocL, 64u, MatrixLayout::RowMajor);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        FlushRows(tid, bx, by, rowBase, tileW, ocBase, outHW, hasSkip, act);
        GroupMemoryBarrierWithGroupSync();
    }
}

