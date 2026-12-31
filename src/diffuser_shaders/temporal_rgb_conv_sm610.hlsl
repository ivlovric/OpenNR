// OpenNR TemporalRGBAdapter: SM 6.10 LinAlg Matrix (dx::linalg) Generic NHWC FP16 Conv2d
// Per-GPU #ifdef presets via gpu_presets.hlsli (Intel Wave16 / NVIDIA Wave32 / AMD Wave32)
// Tile: BM=64 output pixels x BN=64 output channels, BK=16 input channels -> 12.25 KB SLM (max occupancy!)
#include <dx/linalg.h>
#include "gpu_presets.hlsli"
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint Cin, Cout, Hin, Win;
    uint Hout, Wout, stride, kSize; // kSize: 1 or 3
    uint srcBuf, dstBuf, skipBuf, flags; // flags: bit0=hasBias, bit1=hasSkip, bit2=SiLU
    uint wOff, bOff, pad0, pad1;
};

ByteAddressBuffer W : register(t0);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

groupshared float16_t gsA[64 * 16];  // 2 KB
groupshared float16_t gsB[16 * 64];  // 2 KB
groupshared float16_t gsC[64 * 64];  // 8 KB
groupshared float     gsBias[64];    // 0.25 KB

using MatA = Matrix<ComponentType::F16,  8, 16, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::F16,  8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

#if GPU_WAVE_SIZE == 32u
[WaveSize(32)]
#endif
[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint p0 = gid.x * 64u;
    uint oc0 = gid.y * 64u;
    uint NPix = Hout * Wout;

    bool hasBias = (flags & 1u) != 0u;
    bool hasSkip = (flags & 2u) != 0u;
    bool doSilu  = (flags & 4u) != 0u;

    if (tid < 64u) {
        uint oc = oc0 + tid;
        gsBias[tid] = (hasBias && oc < Cout) ? asfloat(W.Load(bOff + oc * 4u)) : 0.0f;
    }

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);

    // Precompute (iyBase, ixBase) for cooperative A-load: 128 threads load 64 pixels x 16 ch (each loads 8 fp16 = uint4!)
    uint aPix = tid >> 1;          // 0..63
    uint aCh  = (tid & 1u) * 8u;   // 0 or 8
    uint gPix = p0 + aPix;
    uint oy = gPix / Wout;
    uint ox = gPix - oy * Wout;
    int iyBase = (int)(oy * stride) - (int)(kSize >> 1);
    int ixBase = (int)(ox * stride) - (int)(kSize >> 1);

    // Cooperative B-load: 128 threads load 16 ic x 64 oc (each loads 8 fp16 = uint4!)
    uint bIc = tid >> 3;           // 0..15
    uint bOc = (tid & 7u) * 8u;    // 0, 8, ..., 56
    uint gOc = oc0 + bOc;

#if GPU_WAVE_SIZE == 16u
    // Intel Wave16: 8 waves x 8 pixels = 64 pixels, 4 MatC tiles (64 oc) per wave
    MatC c0 = MatC::Splat((float16_t)0.0h), c1 = MatC::Splat((float16_t)0.0h);
    MatC c2 = MatC::Splat((float16_t)0.0h), c3 = MatC::Splat((float16_t)0.0h);
#else
    // NVIDIA / AMD Wave32: 4 waves x 16 pixels (2 bands of 8) = 64 pixels, 8 MatC tiles per wave
    MatC c00 = MatC::Splat((float16_t)0.0h), c01 = MatC::Splat((float16_t)0.0h);
    MatC c02 = MatC::Splat((float16_t)0.0h), c03 = MatC::Splat((float16_t)0.0h);
    MatC c10 = MatC::Splat((float16_t)0.0h), c11 = MatC::Splat((float16_t)0.0h);
    MatC c12 = MatC::Splat((float16_t)0.0h), c13 = MatC::Splat((float16_t)0.0h);
#endif

    for (uint ky = 0; ky < kSize; ky++) {
        int iy = iyBase + (int)ky;
        bool yOk = (gPix < NPix) && (iy >= 0) && (iy < (int)Hin);
        for (uint kx = 0; kx < kSize; kx++) {
            int ix = ixBase + (int)kx;
            bool inOk = yOk && (ix >= 0) && (ix < (int)Win);
            uint inPixOff = inOk ? (((uint)iy * Win + (uint)ix) * Cin) : 0u;
            uint wKernelOff = wOff + ((ky * kSize + kx) * Cin * Cout) * 2u;

            for (uint ic0 = 0; ic0 < Cin; ic0 += 16u) {
                // Load gsA[aPix][aCh..aCh+7]
                uint aDst = aPix * 16u + aCh;
                if (inOk) {
                    uint4 av = LoadB4(srcBuf, (inPixOff + ic0 + aCh) * 2u);
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        gsA[aDst + j * 2u]      = asfloat16((uint16_t)(av[j] & 0xFFFFu));
                        gsA[aDst + j * 2u + 1u] = asfloat16((uint16_t)(av[j] >> 16u));
                    }
                } else {
                    [unroll] for (uint j = 0; j < 8u; j++) gsA[aDst + j] = (float16_t)0.0h;
                }

                // Load gsB[bIc][bOc..bOc+7]
                uint bDst = bIc * 64u + bOc;
                if (gOc < Cout) {
                    uint4 wv = W.Load4(wKernelOff + ((ic0 + bIc) * Cout + gOc) * 2u);
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        gsB[bDst + j * 2u]      = asfloat16((uint16_t)(wv[j] & 0xFFFFu));
                        gsB[bDst + j * 2u + 1u] = asfloat16((uint16_t)(wv[j] >> 16u));
                    }
                } else {
                    [unroll] for (uint j = 0; j < 8u; j++) gsB[bDst + j] = (float16_t)0.0h;
                }
                GroupMemoryBarrierWithGroupSync();

#if GPU_WAVE_SIZE == 16u
                MatA a0 = MatA::Load(gsA, wid * 8u * 16u, 16u, MatrixLayout::RowMajor);
                MatB b0 = MatB::Load(gsB,  0u, 64u, MatrixLayout::RowMajor);
                MatB b1 = MatB::Load(gsB, 16u, 64u, MatrixLayout::RowMajor);
                MatB b2 = MatB::Load(gsB, 32u, 64u, MatrixLayout::RowMajor);
                MatB b3 = MatB::Load(gsB, 48u, 64u, MatrixLayout::RowMajor);
                c0.MultiplyAccumulate(a0, b0); c1.MultiplyAccumulate(a0, b1);
                c2.MultiplyAccumulate(a0, b2); c3.MultiplyAccumulate(a0, b3);
#else
                MatA a0 = MatA::Load(gsA, (wid * 16u + 0u) * 16u, 16u, MatrixLayout::RowMajor);
                MatA a1 = MatA::Load(gsA, (wid * 16u + 8u) * 16u, 16u, MatrixLayout::RowMajor);
                MatB b0 = MatB::Load(gsB,  0u, 64u, MatrixLayout::RowMajor);
                MatB b1 = MatB::Load(gsB, 16u, 64u, MatrixLayout::RowMajor);
                MatB b2 = MatB::Load(gsB, 32u, 64u, MatrixLayout::RowMajor);
                MatB b3 = MatB::Load(gsB, 48u, 64u, MatrixLayout::RowMajor);
                c00.MultiplyAccumulate(a0, b0); c01.MultiplyAccumulate(a0, b1);
                c02.MultiplyAccumulate(a0, b2); c03.MultiplyAccumulate(a0, b3);
                c10.MultiplyAccumulate(a1, b0); c11.MultiplyAccumulate(a1, b1);
                c12.MultiplyAccumulate(a1, b2); c13.MultiplyAccumulate(a1, b3);
#endif
                GroupMemoryBarrierWithGroupSync();
            }
        }
    }

#if GPU_WAVE_SIZE == 16u
    c0.Store(gsC, wid * 8u * 64u +  0u, 64u, MatrixLayout::RowMajor);
    c1.Store(gsC, wid * 8u * 64u + 16u, 64u, MatrixLayout::RowMajor);
    c2.Store(gsC, wid * 8u * 64u + 32u, 64u, MatrixLayout::RowMajor);
    c3.Store(gsC, wid * 8u * 64u + 48u, 64u, MatrixLayout::RowMajor);
#else
    c00.Store(gsC, (wid * 16u + 0u) * 64u +  0u, 64u, MatrixLayout::RowMajor);
    c01.Store(gsC, (wid * 16u + 0u) * 64u + 16u, 64u, MatrixLayout::RowMajor);
    c02.Store(gsC, (wid * 16u + 0u) * 64u + 32u, 64u, MatrixLayout::RowMajor);
    c03.Store(gsC, (wid * 16u + 0u) * 64u + 48u, 64u, MatrixLayout::RowMajor);
    c10.Store(gsC, (wid * 16u + 8u) * 64u +  0u, 64u, MatrixLayout::RowMajor);
    c11.Store(gsC, (wid * 16u + 8u) * 64u + 16u, 64u, MatrixLayout::RowMajor);
    c12.Store(gsC, (wid * 16u + 8u) * 64u + 32u, 64u, MatrixLayout::RowMajor);
    c13.Store(gsC, (wid * 16u + 8u) * 64u + 48u, 64u, MatrixLayout::RowMajor);
#endif
    GroupMemoryBarrierWithGroupSync();

    // Epilogue: 128 threads write 64 pixels x 64 oc (each thread writes 4 chunks of 8 fp16 = 32 fp16)
    uint eOc = (tid & 7u) * 8u;
    uint eGoc = oc0 + eOc;
    if (eGoc >= Cout) return;
    uint eP0 = tid >> 3; // 0..15, stride 16 -> 4 pixels per thread
    [unroll] for (uint s = 0; s < 4u; s++) {
        uint lp = eP0 + s * 16u;
        uint gp = p0 + lp;
        if (gp >= NPix) break;
        uint outAddr = (gp * Cout + eGoc) * 2u;
        uint4 sk = hasSkip ? LoadB4(skipBuf, outAddr) : uint4(0,0,0,0);
        uint4 out4;
        [unroll] for (uint j = 0; j < 4u; j++) {
            float y0 = (float)gsC[lp * 64u + eOc + j * 2u]      + gsBias[eOc + j * 2u];
            float y1 = (float)gsC[lp * 64u + eOc + j * 2u + 1u] + gsBias[eOc + j * 2u + 1u];
            if (doSilu) { y0 = y0 / (1.0f + exp(-y0)); y1 = y1 / (1.0f + exp(-y1)); }
            if (hasSkip) { y0 += f16tof32(sk[j] & 0xFFFFu); y1 += f16tof32(sk[j] >> 16u); }
            out4[j] = f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u);
        }
        StoreB4(dstBuf, outAddr, out4);
    }
}
