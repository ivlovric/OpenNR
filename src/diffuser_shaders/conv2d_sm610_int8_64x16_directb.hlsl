// OpenNR conv2d SM 6.10 INT8 W8A8 variant: 64x16 wave tile + ColMajor direct-B.
// Activations INT8 NCHW (per-tensor scale), weights INT8 ColMajor packed (per-output-channel scale).
// Accumulator INT32. Epilogue: y = acc * aScale * wScale[oc] + bias (+ skip), optional act, store FP16.
// Wave16, 256 threads. Same tiling/grid as conv2d_sm610_fp16_64x16_directb:
//   stride 1: tile 32x8 px x 64 oc, grid (ceil(Wout/32), ceil(Hout/8), ceil(Cout/64))
//   stride 2: tile 16x8 px x 64 oc, grid (ceil(Wout/16), ceil(Hout/8), ceil(Cout/64))
// Packed INT8 weights at wOff: [ocTile][kTile][ocL 0..63][k 0..31], k contiguous (ColMajor B 32x16).
//   3x3: kTile = (ic0/32)*9 + ky*3 + kx ; 1x1: kTile = ic0/32. Requires Cin % 32 == 0.
// CB reuse: gnWOff = byte offset of wScale[Cout] floats in WA; gnBOff = byte offset of the aScale float in WA.
// SLM words: gsIn 10*34*8 uint (~10.9 KB) + gsOut 2*32*64 int (~16 KB) + bias/scale 0.5 KB.
#include "gpu_presets.hlsli"
#include <dx/linalg.h>
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint op, Cin, Cout, Hin;
    uint Win, Hout, Wout, stride;
    uint srcBuf, dstBuf, skipBuf, flags;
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

groupshared uint  gsIn[17 * 33 * 8]; // stride 2 needs 17x33x8 words (was 34*10*8, too small); reused as INT32 epilogue staging [row][x][oc] stride 64 (2*32*64) after the K loop
groupshared float gsBias[64];
groupshared float gsWs[64];
groupshared float gsAS;

using MatA = Matrix<ComponentType::I8,  8, 32, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::I8, 32, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::I32, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

MatB LoadBDir(uint ocTile, uint kTiles, uint kTile, uint ocL) {
    uint byteOff = ((ocTile * kTiles + kTile) * 64u + ocL) * 32u;
    return MatB::Load(WA, wOff + byteOff, 32u, MatrixLayout::ColMajor);
}

uint LoadByte(uint ic, int iy, int ix, uint inHW) {
    if (iy < 0 || iy >= (int)Hin || ix < 0 || ix >= (int)Win) return 0u;
    uint addr = ic * inHW + (uint)iy * Win + (uint)ix;
    uint w = LoadB1(srcBuf, addr & ~3u);
    return (w >> ((addr & 3u) * 8u)) & 0xFFu;
}

// Pack 4 consecutive input channels (icBase..icBase+3) of one pixel into one SLM word.
// wordIndex = pixelIndex * 8 + (icLocal/4)
void StorePixel4(uint wordIndex, uint icBase, int iy, int ix, uint inHW) {
    uint v = LoadByte(icBase + 0u, iy, ix, inHW)
           | (LoadByte(icBase + 1u, iy, ix, inHW) << 8)
           | (LoadByte(icBase + 2u, iy, ix, inHW) << 16)
           | (LoadByte(icBase + 3u, iy, ix, inHW) << 24);
    gsIn[wordIndex] = v;
}

void FlushRowsI8(uint tid, int bx, int by, uint rowBase, uint tileWidth, uint ocBase, uint outHW, bool hasSkip, uint act) {
    uint chunks = tileWidth >> 3;
    uint total = 64u * 2u * chunks; // 2 staged rows
    float aSc = gsAS;
    for (uint u = tid; u < total; u += 256u) {
        uint chunk  = u % chunks;
        uint rowIn2 = (u / chunks) & 1u;
        uint ocL    = u / (chunks * 2u);
        uint ocG = ocBase + ocL;
        uint gy = (uint)by + rowBase + rowIn2;
        if (gy >= Hout || ocG >= Cout) continue;
        float scale = aSc * gsWs[ocL];
        float bias = gsBias[ocL];
        uint xStart = (uint)bx + chunk * 8u;
        uint dstBase = ocG * outHW + gy * Wout + xStart;
        uint sBase = (rowIn2 * 32u + chunk * 8u) * 64u + ocL;
        if (xStart + 8u <= Wout && (xStart & 1u) == 0u) {
            uint4 sk = hasSkip ? LoadB4(skipBuf, dstBase * 2u) : uint4(0, 0, 0, 0);
            uint4 o4;
            [unroll] for (uint j = 0u; j < 4u; j++) {
                float v0 = (float)asint(gsIn[sBase + (j * 2u)      * 64u]) * scale + bias;
                float v1 = (float)asint(gsIn[sBase + (j * 2u + 1u) * 64u]) * scale + bias;
                if (hasSkip) { v0 += f16tof32(sk[j] & 0xFFFFu); v1 += f16tof32(sk[j] >> 16u); }
                o4[j] = f32tof16(clamp(ApplyAct(v0, act), -65504.0f, 65504.0f)) | (f32tof16(clamp(ApplyAct(v1, act), -65504.0f, 65504.0f)) << 16u);
            }
            StoreB4(dstBuf, dstBase * 2u, o4);
        } else {
            for (uint j = 0u; j < 8u; j += 2u) {
                if (xStart + j >= Wout) break;
                float v0 = (float)asint(gsIn[sBase + j * 64u]) * scale + bias;
                float v1 = (float)asint(gsIn[sBase + (j + 1u) * 64u]) * scale + bias;
                if (hasSkip) {
                    uint sk = LoadB1(skipBuf, (dstBase + j) * 2u);
                    v0 += f16tof32(sk & 0xFFFFu); v1 += f16tof32(sk >> 16u);
                }
                uint o = f32tof16(clamp(ApplyAct(v0, act), -65504.0f, 65504.0f));
                if (xStart + j + 1u < Wout) o |= f32tof16(clamp(ApplyAct(v1, act), -65504.0f, 65504.0f)) << 16u;
                else o |= LoadB1(dstBuf, (dstBase + j) * 2u) & 0xFFFF0000u;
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
    uint kTiles  = (op == 1u) ? (Cin / 32u) : ((Cin / 32u) * 9u);

    if (tid < 64u) {
        uint oc = ocBase + tid;
        gsBias[tid] = (hasBias && oc < Cout) ? asfloat(WA.Load(bOff + oc * 4u)) : 0.0f;
        gsWs[tid]   = (oc < Cout) ? asfloat(WA.Load(gnWOff + oc * 4u)) : 0.0f;
    }
    if (tid == 0u) gsAS = asfloat(WA.Load(gnBOff));

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);
    uint ocGrp = wid & 3u;
    uint pg    = wid >> 2;
    uint ocL   = ocGrp * 16u;

    MatC a0, a1, a2, a3;
    MatC a4, a5, a6, a7;
    a0 = MatC::Splat(0); a1 = MatC::Splat(0); a2 = MatC::Splat(0); a3 = MatC::Splat(0);
    a4 = MatC::Splat(0); a5 = MatC::Splat(0); a6 = MatC::Splat(0); a7 = MatC::Splat(0);

    if (!s2) {
        uint xOff = pg * 8u;
        for (uint ic0 = 0u; ic0 < Cin; ic0 += 32u) {
            if (op == 1u) {
                // 8 rows x 32 px x 8 words = 2048 words
                for (uint u = tid; u < 2048u; u += 256u) {
                    uint w4 = u & 7u;
                    uint hx = (u >> 3) & 31u;
                    uint hy = u >> 8;
                    uint pix = hy * 32u + hx;
                    StorePixel4(pix * 8u + w4, ic0 + w4 * 4u, by + (int)hy, bx + (int)hx, inHW);
                }
            } else {
                // 10 rows x 34 px x 8 words = 2720 words
                for (uint u = tid; u < 2720u; u += 256u) {
                    uint w4 = u & 7u;
                    uint px = (u >> 3) % 34u;
                    uint hy = (u >> 3) / 34u;
                    uint pix = hy * 34u + px;
                    StorePixel4(pix * 8u + w4, ic0 + w4 * 4u, by - 1 + (int)hy, bx - 1 + (int)px, inHW);
                }
            }
            GroupMemoryBarrierWithGroupSync();

            if (op == 1u) {
                MatB b = LoadBDir(ocTile, kTiles, ic0 >> 5, ocL);
                a0.MultiplyAccumulate(MatA::Load(gsIn, (0u * 32u + xOff) * 32u, 32u, MatrixLayout::RowMajor), b);
                a1.MultiplyAccumulate(MatA::Load(gsIn, (1u * 32u + xOff) * 32u, 32u, MatrixLayout::RowMajor), b);
                a2.MultiplyAccumulate(MatA::Load(gsIn, (2u * 32u + xOff) * 32u, 32u, MatrixLayout::RowMajor), b);
                a3.MultiplyAccumulate(MatA::Load(gsIn, (3u * 32u + xOff) * 32u, 32u, MatrixLayout::RowMajor), b);
                a4.MultiplyAccumulate(MatA::Load(gsIn, (4u * 32u + xOff) * 32u, 32u, MatrixLayout::RowMajor), b);
                a5.MultiplyAccumulate(MatA::Load(gsIn, (5u * 32u + xOff) * 32u, 32u, MatrixLayout::RowMajor), b);
                a6.MultiplyAccumulate(MatA::Load(gsIn, (6u * 32u + xOff) * 32u, 32u, MatrixLayout::RowMajor), b);
                a7.MultiplyAccumulate(MatA::Load(gsIn, (7u * 32u + xOff) * 32u, 32u, MatrixLayout::RowMajor), b);
            } else {
                [unroll] for (uint ky = 0u; ky < 3u; ky++) {
                    [unroll] for (uint kx = 0u; kx < 3u; kx++) {
                        MatB b = LoadBDir(ocTile, kTiles, (ic0 >> 5) * 9u + ky * 3u + kx, ocL);
                        uint xb = xOff + kx;  // gs column 0 = left halo (input bx-1), so tap kx=0 starts at column xOff
                        a0.MultiplyAccumulate(MatA::Load(gsIn, ((0u + ky) * 34u + xb) * 32u, 32u, MatrixLayout::RowMajor), b);
                        a1.MultiplyAccumulate(MatA::Load(gsIn, ((1u + ky) * 34u + xb) * 32u, 32u, MatrixLayout::RowMajor), b);
                        a2.MultiplyAccumulate(MatA::Load(gsIn, ((2u + ky) * 34u + xb) * 32u, 32u, MatrixLayout::RowMajor), b);
                        a3.MultiplyAccumulate(MatA::Load(gsIn, ((3u + ky) * 34u + xb) * 32u, 32u, MatrixLayout::RowMajor), b);
                        a4.MultiplyAccumulate(MatA::Load(gsIn, ((4u + ky) * 34u + xb) * 32u, 32u, MatrixLayout::RowMajor), b);
                        a5.MultiplyAccumulate(MatA::Load(gsIn, ((5u + ky) * 34u + xb) * 32u, 32u, MatrixLayout::RowMajor), b);
                        a6.MultiplyAccumulate(MatA::Load(gsIn, ((6u + ky) * 34u + xb) * 32u, 32u, MatrixLayout::RowMajor), b);
                        a7.MultiplyAccumulate(MatA::Load(gsIn, ((7u + ky) * 34u + xb) * 32u, 32u, MatrixLayout::RowMajor), b);
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    } else {
        int padShift = asymPad ? 0 : -1;
        uint rowBlk = pg >> 1;
        uint colBlk = pg & 1u;
        uint oy0 = rowBlk * 4u;
        uint xOff = colBlk * 8u;
        for (uint ic0 = 0u; ic0 < Cin; ic0 += 32u) {
            // 17 rows x 33 px x 8 words = 4488 words
            for (uint u = tid; u < 4488u; u += 256u) {
                uint w4 = u & 7u;
                uint px = (u >> 3) % 33u;
                uint hy = (u >> 3) / 33u;
                uint pix = hy * 33u + px;
                StorePixel4(pix * 8u + w4, ic0 + w4 * 4u, by * 2 + padShift + (int)hy, bx * 2 + padShift + (int)px, inHW);
            }
            GroupMemoryBarrierWithGroupSync();
            [unroll] for (uint ky = 0u; ky < 3u; ky++) {
                [unroll] for (uint kx = 0u; kx < 3u; kx++) {
                    MatB b = LoadBDir(ocTile, kTiles, (ic0 >> 5) * 9u + ky * 3u + kx, ocL);
                    uint xb = xOff * 2u + kx;
                    // stride 2 output pixels: input step 2 px * 32 ic = 64 elements
                    a0.MultiplyAccumulate(MatA::Load(gsIn, (((oy0 + 0u) * 2u + ky) * 33u + xb) * 32u, 64u, MatrixLayout::RowMajor), b);
                    a1.MultiplyAccumulate(MatA::Load(gsIn, (((oy0 + 1u) * 2u + ky) * 33u + xb) * 32u, 64u, MatrixLayout::RowMajor), b);
                    a2.MultiplyAccumulate(MatA::Load(gsIn, (((oy0 + 2u) * 2u + ky) * 33u + xb) * 32u, 64u, MatrixLayout::RowMajor), b);
                    a3.MultiplyAccumulate(MatA::Load(gsIn, (((oy0 + 3u) * 2u + ky) * 33u + xb) * 32u, 64u, MatrixLayout::RowMajor), b);
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    uint outHW = Hout * Wout;
    // 4 passes of 2 rows
    [unroll] for (uint pass = 0u; pass < 4u; pass++) {
        uint rowBase = pass * 2u;
        if (!s2) {
            uint xb = pg * 8u;
            if (pass == 0u) {
                a0.Store(gsIn, (0u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
                a1.Store(gsIn, (1u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
            } else if (pass == 1u) {
                a2.Store(gsIn, (0u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
                a3.Store(gsIn, (1u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
            } else if (pass == 2u) {
                a4.Store(gsIn, (0u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
                a5.Store(gsIn, (1u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
            } else {
                a6.Store(gsIn, (0u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
                a7.Store(gsIn, (1u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
            }
        } else {
            // wave owns rows oy0..oy0+3. pass covers rows rowBase..rowBase+1
            uint oy0 = (pg >> 1) * 4u;
            uint xb = (pg & 1u) * 8u;
            if (oy0 == rowBase) {
                a0.Store(gsIn, (0u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
                a1.Store(gsIn, (1u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
            } else if (oy0 + 2u == rowBase) {
                a2.Store(gsIn, (0u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
                a3.Store(gsIn, (1u * 32u + xb) * 64u + ocL, 64u, MatrixLayout::RowMajor);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        FlushRowsI8(tid, bx, by, rowBase, tileW, ocBase, outHW, hasSkip, act);
        GroupMemoryBarrierWithGroupSync();
    }
}

