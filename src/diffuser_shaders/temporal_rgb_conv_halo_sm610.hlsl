// OpenNR TemporalRGBAdapter: SM 6.10 LinAlg Matrix (dx::linalg) 2D-Halo NHWC 3x3 Stride-1 Conv2d
// Output tile: 8 rows x 16 cols (128 pixels) x 64 output channels!
// Input halo: 10 x 18 x 16 FP16 (5.6 KB SLM) loaded ONCE per ic0 -> 6.4x less activation VRAM traffic!
// Per-GPU #ifdef presets via gpu_presets.hlsli (Intel Wave16 / NVIDIA Wave32 / AMD Wave32)
#include <dx/linalg.h>
#include "gpu_presets.hlsli"
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint Cin, Cout, Hin, Win;
    uint Hout, Wout, stride, kSize;
    uint srcBuf, dstBuf, skipBuf, flags; // bit0=hasBias, bit1=hasSkip, bit2=SiLU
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

// SLM: gsA (5.6 KB) + gsB (2 KB) + gsC (16 KB) + gsBias (0.25 KB) = 23.9 KB (4 TGs/Xe2-core!)
groupshared float16_t gsA[10 * 18 * 16];
groupshared float16_t gsB[16 * 64];
groupshared float16_t gsC[128 * 64];
groupshared float     gsBias[64];

using MatA = Matrix<ComponentType::F16,  8, 16, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::F16,  8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

#if GPU_WAVE_SIZE == 32u
[WaveSize(32)]
#endif
[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint bx = gid.x * 16u;
    uint by = gid.y * 8u;
    uint oc0 = gid.z * 64u;

    bool hasBias = (flags & 1u) != 0u;
    bool hasSkip = (flags & 2u) != 0u;
    bool doSilu  = (flags & 4u) != 0u;

    if (tid < 64u) {
        uint oc = oc0 + tid;
        gsBias[tid] = (hasBias && oc < Cout) ? asfloat(W.Load(bOff + oc * 4u)) : 0.0f;
    }

    uint lanes = WaveGetLaneCount();
    uint wid = WaveReadLaneFirst(tid / lanes);

    // Precompute halo coords for tid < 180 (each thread loads 1 halo pixel x 16 ch = 2 uint4s!)
    uint hy = tid / 18u;
    uint hx = tid - hy * 18u;
    int iy = (int)by + (int)hy - 1;
    int ix = (int)bx + (int)hx - 1;
    bool haloOk = (tid < 180u) && (iy >= 0) && (iy < (int)Hin) && (ix >= 0) && (ix < (int)Win);
    uint haloPixOff = haloOk ? (((uint)iy * Win + (uint)ix) * Cin) : 0u;

    // Weight load mapping: 256 threads load 16 ic x 64 oc = 1024 fp16 -> 4 fp16 (uint2) per thread
    uint bIc = tid >> 4;          // 0..15
    uint bOc = (tid & 15u) * 4u;  // 0, 4, ..., 60
    uint gOc = oc0 + bOc;

#if GPU_WAVE_SIZE == 16u
    // Intel Wave16: 16 waves -> wRow = wid>>1 (0..7), wHalf = wid&1 (0..1 -> 8 consecutive ox)
    uint wRow = wid >> 1;
    uint wHalf = wid & 1u;
    MatC c0 = MatC::Splat((float16_t)0.0h), c1 = MatC::Splat((float16_t)0.0h);
    MatC c2 = MatC::Splat((float16_t)0.0h), c3 = MatC::Splat((float16_t)0.0h);
#else
    // NVIDIA / AMD Wave32: 8 waves -> each wave handles 1 row x both halves (16 ox = 2 bands of 8)
    uint wRow = wid;
    MatC c00 = MatC::Splat((float16_t)0.0h), c01 = MatC::Splat((float16_t)0.0h);
    MatC c02 = MatC::Splat((float16_t)0.0h), c03 = MatC::Splat((float16_t)0.0h);
    MatC c10 = MatC::Splat((float16_t)0.0h), c11 = MatC::Splat((float16_t)0.0h);
    MatC c12 = MatC::Splat((float16_t)0.0h), c13 = MatC::Splat((float16_t)0.0h);
#endif

    for (uint ic0 = 0; ic0 < Cin; ic0 += 16u) {
        // Load 10x18x16 halo ONCE for all 9 (ky,kx) taps!
        if (tid < 180u) {
            uint aDst = tid * 16u;
            if (haloOk) {
                uint4 v0 = LoadB4(srcBuf, (haloPixOff + ic0 + 0u) * 2u);
                uint4 v1 = LoadB4(srcBuf, (haloPixOff + ic0 + 8u) * 2u);
                [unroll] for (uint j = 0; j < 4u; j++) {
                    gsA[aDst + j * 2u]       = asfloat16((uint16_t)(v0[j] & 0xFFFFu));
                    gsA[aDst + j * 2u + 1u]  = asfloat16((uint16_t)(v0[j] >> 16u));
                    gsA[aDst + 8u + j * 2u]  = asfloat16((uint16_t)(v1[j] & 0xFFFFu));
                    gsA[aDst + 9u + j * 2u]  = asfloat16((uint16_t)(v1[j] >> 16u));
                }
            } else {
                [unroll] for (uint j = 0; j < 16u; j++) gsA[aDst + j] = (float16_t)0.0h;
            }
        }

        [unroll] for (uint ky = 0; ky < 3u; ky++) {
            [unroll] for (uint kx = 0; kx < 3u; kx++) {
                uint wKernelOff = wOff + ((ky * 3u + kx) * Cin * Cout) * 2u;
                uint bDst = bIc * 64u + bOc;
                if (gOc < Cout) {
                    uint2 wv = W.Load2(wKernelOff + ((ic0 + bIc) * Cout + gOc) * 2u);
                    gsB[bDst + 0u] = asfloat16((uint16_t)(wv.x & 0xFFFFu));
                    gsB[bDst + 1u] = asfloat16((uint16_t)(wv.x >> 16u));
                    gsB[bDst + 2u] = asfloat16((uint16_t)(wv.y & 0xFFFFu));
                    gsB[bDst + 3u] = asfloat16((uint16_t)(wv.y >> 16u));
                } else {
                    gsB[bDst+0u] = (float16_t)0.0h; gsB[bDst+1u] = (float16_t)0.0h;
                    gsB[bDst+2u] = (float16_t)0.0h; gsB[bDst+3u] = (float16_t)0.0h;
                }
                GroupMemoryBarrierWithGroupSync();

#if GPU_WAVE_SIZE == 16u
                MatA a0 = MatA::Load(gsA, ((wRow + ky) * 18u + (wHalf * 8u + kx)) * 16u, 16u, MatrixLayout::RowMajor);
                MatB b0 = MatB::Load(gsB,  0u, 64u, MatrixLayout::RowMajor);
                MatB b1 = MatB::Load(gsB, 16u, 64u, MatrixLayout::RowMajor);
                MatB b2 = MatB::Load(gsB, 32u, 64u, MatrixLayout::RowMajor);
                MatB b3 = MatB::Load(gsB, 48u, 64u, MatrixLayout::RowMajor);
                c0.MultiplyAccumulate(a0, b0); c1.MultiplyAccumulate(a0, b1);
                c2.MultiplyAccumulate(a0, b2); c3.MultiplyAccumulate(a0, b3);
#else
                MatA a0 = MatA::Load(gsA, ((wRow + ky) * 18u + (0u + kx)) * 16u, 16u, MatrixLayout::RowMajor);
                MatA a1 = MatA::Load(gsA, ((wRow + ky) * 18u + (8u + kx)) * 16u, 16u, MatrixLayout::RowMajor);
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
    uint cBase = wid * 8u * 64u;
    c0.Store(gsC, cBase +  0u, 64u, MatrixLayout::RowMajor);
    c1.Store(gsC, cBase + 16u, 64u, MatrixLayout::RowMajor);
    c2.Store(gsC, cBase + 32u, 64u, MatrixLayout::RowMajor);
    c3.Store(gsC, cBase + 48u, 64u, MatrixLayout::RowMajor);
#else
    uint cBase0 = (wRow * 2u + 0u) * 8u * 64u;
    uint cBase1 = (wRow * 2u + 1u) * 8u * 64u;
    c00.Store(gsC, cBase0 +  0u, 64u, MatrixLayout::RowMajor);
    c01.Store(gsC, cBase0 + 16u, 64u, MatrixLayout::RowMajor);
    c02.Store(gsC, cBase0 + 32u, 64u, MatrixLayout::RowMajor);
    c03.Store(gsC, cBase0 + 48u, 64u, MatrixLayout::RowMajor);
    c10.Store(gsC, cBase1 +  0u, 64u, MatrixLayout::RowMajor);
    c11.Store(gsC, cBase1 + 16u, 64u, MatrixLayout::RowMajor);
    c12.Store(gsC, cBase1 + 32u, 64u, MatrixLayout::RowMajor);
    c13.Store(gsC, cBase1 + 48u, 64u, MatrixLayout::RowMajor);
#endif
    GroupMemoryBarrierWithGroupSync();

    // Epilogue: 256 threads write 128 pixels x 64 oc (each thread writes 4 pixels x 8 oc = 32 fp16)
    uint eOc = (tid & 7u) * 8u;
    uint eGoc = oc0 + eOc;
    if (eGoc >= Cout) return;
    uint eP0 = tid >> 3; // 0..31, stride 32 -> 4 pixels per thread
    [unroll] for (uint s = 0; s < 4u; s++) {
        uint lp = eP0 + s * 32u;
        uint oy = by + (lp >> 4);
        uint ox = bx + (lp & 15u);
        if (oy >= Hout || ox >= Wout) continue;
        uint outAddr = ((oy * Wout + ox) * Cout + eGoc) * 2u;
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
