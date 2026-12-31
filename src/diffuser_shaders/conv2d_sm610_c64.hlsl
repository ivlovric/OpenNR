// SM 6.10 XMX Tiled 3x3 Conv2d for TAEF2 (Cin=64, Cout=64, stride=1, pad=1, NCHW FP16, Wout%8==0)
// 8x8 spatial output tile (M=64) x 64 output channels (N=64), 128 threads (8 waves on Wave16)
#include <dx/linalg.h>
using namespace dx::linalg;

cbuffer CB : register(b0) {
    uint op, Cin, Cout, Hin;
    uint Win, Hout, Wout, stride;
    uint srcBuf, dstBuf, skipBuf, flags; // flags: bit0=hasBias, bit1=hasSkip, bits2..3=act(0=none,1=ReLU,2=SiLU)
    uint wOff, bOff, gnWOff, gnBOff;
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint LoadB1(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
uint4 LoadB4(uint b, uint o) { return b==0?B0.Load4(o):b==1?B1.Load4(o):b==2?B2.Load4(o):b==3?B3.Load4(o):B4.Load4(o); }
void StoreB4(uint b, uint o, uint4 v) { if(b==0)B0.Store4(o,v); else if(b==1)B1.Store4(o,v); else if(b==2)B2.Store4(o,v); else if(b==3)B3.Store4(o,v); else B4.Store4(o,v); }

float ApplyAct(float x, uint act) {
    if (act == 1u) return max(x, 0.0f);
    if (act == 2u) return x / (1.0f + exp(-x));
    return x;
}

groupshared float16_t gsIn[10 * 10 * 16];  // 3.2 KB: [hy*10 + hx][ic]
groupshared float16_t gsW[3 * 16 * 64];    // 6.0 KB: [kx][ic][oc]
groupshared float16_t gsOut[64 * 64];      // 8.0 KB: [oy*8 + ox][oc]
groupshared float     gsBias[64];          // 0.25 KB

using MatA = Matrix<ComponentType::F16, 8, 16, MatrixUse::A, MatrixScope::Wave>;
using MatB = Matrix<ComponentType::F16, 16, 16, MatrixUse::B, MatrixScope::Wave>;
using MatC = Matrix<ComponentType::F16, 8, 16, MatrixUse::Accumulator, MatrixScope::Wave>;

[numthreads(128, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    int bx = (int)(gid.x * 8u);
    int by = (int)(gid.y * 8u);
    uint inHW = Hin * Win;

    bool hasBias = (flags & 1u) != 0u;
    bool hasSkip = (flags & 2u) != 0u;
    uint act = (flags >> 2u) & 3u;

    if (tid < 64u) {
        gsBias[tid] = hasBias ? asfloat(WA.Load(bOff + tid * 4u)) : 0.0f;
    }

    uint lanes = WaveGetLaneCount();
    uint nw = max(1u, 128u / lanes);
    uint wid = WaveReadLaneFirst(tid / lanes);

    if (nw == 8u) {
        // Wave16 fast path: each wave owns 1 output row (oy = wid, ox = 0..7) x 64 output channels!
        MatC c0 = MatC::Splat((float16_t)0.0h);
        MatC c1 = MatC::Splat((float16_t)0.0h);
        MatC c2 = MatC::Splat((float16_t)0.0h);
        MatC c3 = MatC::Splat((float16_t)0.0h);

        for (uint ic0 = 0; ic0 < 64u; ic0 += 16u) {
            // 1. Cooperative load of 10x10x16 input halo (160 rows of 10 pixels; 128 threads -> 1..2 rows/thread)
            for (uint r = tid; r < 160u; r += 128u) {
                uint ic = r & 15u;
                uint hy = r >> 4; // 0..9
                int iy = by - 1 + (int)hy;
                if (iy >= 0 && iy < (int)Hin) {
                    uint rowBase = ((ic0 + ic) * inHW + (uint)iy * Win);
                    // Load bx..bx+7 as a single uint4 (since bx is a multiple of 8, byte addr is 16-byte aligned!)
                    uint4 mid = LoadB4(srcBuf, (rowBase + (uint)bx) * 2u);
                    [unroll] for (uint j = 0; j < 4u; j++) {
                        gsIn[(hy * 10u + 1u + j * 2u)      * 16u + ic] = asfloat16((uint16_t)(mid[j] & 0xFFFFu));
                        gsIn[(hy * 10u + 1u + j * 2u + 1u) * 16u + ic] = asfloat16((uint16_t)(mid[j] >> 16u));
                    }
                    // Left halo pixel (bx - 1)
                    float16_t vL = (float16_t)0.0h;
                    if (bx > 0) {
                        uint addrL = (rowBase + (uint)(bx - 1)) * 2u;
                        uint wL = LoadB1(srcBuf, addrL & ~3u);
                        vL = asfloat16((uint16_t)((addrL & 2u) ? (wL >> 16u) : (wL & 0xFFFFu)));
                    }
                    gsIn[(hy * 10u + 0u) * 16u + ic] = vL;
                    // Right halo pixel (bx + 8)
                    float16_t vR = (float16_t)0.0h;
                    if (bx + 8 < (int)Win) {
                        uint addrR = (rowBase + (uint)(bx + 8)) * 2u;
                        uint wR = LoadB1(srcBuf, addrR & ~3u);
                        vR = asfloat16((uint16_t)((addrR & 2u) ? (wR >> 16u) : (wR & 0xFFFFu)));
                    }
                    gsIn[(hy * 10u + 9u) * 16u + ic] = vR;
                } else {
                    [unroll] for (uint hx = 0; hx < 10u; hx++) gsIn[(hy * 10u + hx) * 16u + ic] = (float16_t)0.0h;
                }
            }

            // 2. Loop ky = 0..2: load 3 x [16, 64] weights into gsW, then 3 x 4 XMX ops!
            [unroll] for (uint ky = 0; ky < 3u; ky++) {
                // 3072 weights / 128 threads = 24 floats/thread: (oc in 0..63, ic in 0..15, kx in 0..2)
                // Thread tid handles 8 (oc, ic) pairs x 3 kx = 24 weights!
                uint oc = tid & 63u;
                uint icHalf = (tid >> 6) * 8u; // 0 or 8
                uint wOcBase = wOff + oc * 64u * 9u * 4u + (ic0 + icHalf) * 9u * 4u + ky * 3u * 4u;
                [unroll] for (uint di = 0; di < 8u; di++) {
                    uint ic = icHalf + di;
                    uint wAddr = wOcBase + di * 9u * 4u;
                    gsW[(0u * 16u + ic) * 64u + oc] = (float16_t)asfloat(WA.Load(wAddr + 0u));
                    gsW[(1u * 16u + ic) * 64u + oc] = (float16_t)asfloat(WA.Load(wAddr + 4u));
                    gsW[(2u * 16u + ic) * 64u + oc] = (float16_t)asfloat(WA.Load(wAddr + 8u));
                }
                GroupMemoryBarrierWithGroupSync();

                [unroll] for (uint kx = 0; kx < 3u; kx++) {
                    MatA a  = MatA::Load(gsIn, ((wid + ky) * 10u + kx) * 16u, 16u, MatrixLayout::RowMajor);
                    MatB b0 = MatB::Load(gsW,  (kx * 16u) * 64u + 0u,  64u, MatrixLayout::RowMajor);
                    MatB b1 = MatB::Load(gsW,  (kx * 16u) * 64u + 16u, 64u, MatrixLayout::RowMajor);
                    MatB b2 = MatB::Load(gsW,  (kx * 16u) * 64u + 32u, 64u, MatrixLayout::RowMajor);
                    MatB b3 = MatB::Load(gsW,  (kx * 16u) * 64u + 48u, 64u, MatrixLayout::RowMajor);
                    c0.MultiplyAccumulate(a, b0);
                    c1.MultiplyAccumulate(a, b1);
                    c2.MultiplyAccumulate(a, b2);
                    c3.MultiplyAccumulate(a, b3);
                }
                GroupMemoryBarrierWithGroupSync();
            }
        }

        // 3. Store c0..c3 into gsOut[64, 64]
        c0.Store(gsOut, wid * 8u * 64u + 0u,  64u, MatrixLayout::RowMajor);
        c1.Store(gsOut, wid * 8u * 64u + 16u, 64u, MatrixLayout::RowMajor);
        c2.Store(gsOut, wid * 8u * 64u + 32u, 64u, MatrixLayout::RowMajor);
        c3.Store(gsOut, wid * 8u * 64u + 48u, 64u, MatrixLayout::RowMajor);
        GroupMemoryBarrierWithGroupSync();
    } else {
        // Vendor-adaptive Wave32/64 path
        for (uint i = tid; i < 64u * 64u; i += 128u) gsOut[i] = (float16_t)0.0h;
        GroupMemoryBarrierWithGroupSync();
        for (uint wm = wid; wm < 8u; wm += nw) {
            MatC c0 = MatC::Splat((float16_t)0.0h);
            MatC c1 = MatC::Splat((float16_t)0.0h);
            MatC c2 = MatC::Splat((float16_t)0.0h);
            MatC c3 = MatC::Splat((float16_t)0.0h);
            for (uint ic0 = 0; ic0 < 64u; ic0 += 16u) {
                for (uint r = tid; r < 160u; r += 128u) {
                    uint ic = r & 15u; uint hy = r >> 4;
                    int iy = by - 1 + (int)hy;
                    if (iy >= 0 && iy < (int)Hin) {
                        uint rowBase = ((ic0 + ic) * inHW + (uint)iy * Win);
                        uint4 mid = LoadB4(srcBuf, (rowBase + (uint)bx) * 2u);
                        [unroll] for (uint j = 0; j < 4u; j++) {
                            gsIn[(hy * 10u + 1u + j * 2u)      * 16u + ic] = asfloat16((uint16_t)(mid[j] & 0xFFFFu));
                            gsIn[(hy * 10u + 1u + j * 2u + 1u) * 16u + ic] = asfloat16((uint16_t)(mid[j] >> 16u));
                        }
                        float16_t vL = (float16_t)0.0h;
                        if (bx > 0) { uint aL = (rowBase + (uint)(bx - 1)) * 2u; uint wL = LoadB1(srcBuf, aL & ~3u); vL = asfloat16((uint16_t)((aL & 2u)?(wL>>16u):(wL&0xFFFFu))); }
                        gsIn[(hy * 10u + 0u) * 16u + ic] = vL;
                        float16_t vR = (float16_t)0.0h;
                        if (bx + 8 < (int)Win) { uint aR = (rowBase + (uint)(bx + 8)) * 2u; uint wR = LoadB1(srcBuf, aR & ~3u); vR = asfloat16((uint16_t)((aR & 2u)?(wR>>16u):(wR&0xFFFFu))); }
                        gsIn[(hy * 10u + 9u) * 16u + ic] = vR;
                    } else {
                        [unroll] for (uint hx = 0; hx < 10u; hx++) gsIn[(hy * 10u + hx) * 16u + ic] = (float16_t)0.0h;
                    }
                }
                [unroll] for (uint ky = 0; ky < 3u; ky++) {
                    uint oc = tid & 63u; uint icHalf = (tid >> 6) * 8u;
                    uint wOcBase = wOff + oc * 64u * 9u * 4u + (ic0 + icHalf) * 9u * 4u + ky * 3u * 4u;
                    [unroll] for (uint di = 0; di < 8u; di++) {
                        uint ic = icHalf + di; uint wAddr = wOcBase + di * 9u * 4u;
                        gsW[(0u * 16u + ic) * 64u + oc] = (float16_t)asfloat(WA.Load(wAddr + 0u));
                        gsW[(1u * 16u + ic) * 64u + oc] = (float16_t)asfloat(WA.Load(wAddr + 4u));
                        gsW[(2u * 16u + ic) * 64u + oc] = (float16_t)asfloat(WA.Load(wAddr + 8u));
                    }
                    GroupMemoryBarrierWithGroupSync();
                    [unroll] for (uint kx = 0; kx < 3u; kx++) {
                        MatA a  = MatA::Load(gsIn, ((wm + ky) * 10u + kx) * 16u, 16u, MatrixLayout::RowMajor);
                        MatB b0 = MatB::Load(gsW,  (kx * 16u) * 64u + 0u,  64u, MatrixLayout::RowMajor);
                        MatB b1 = MatB::Load(gsW,  (kx * 16u) * 64u + 16u, 64u, MatrixLayout::RowMajor);
                        MatB b2 = MatB::Load(gsW,  (kx * 16u) * 64u + 32u, 64u, MatrixLayout::RowMajor);
                        MatB b3 = MatB::Load(gsW,  (kx * 16u) * 64u + 48u, 64u, MatrixLayout::RowMajor);
                        c0.MultiplyAccumulate(a, b0); c1.MultiplyAccumulate(a, b1);
                        c2.MultiplyAccumulate(a, b2); c3.MultiplyAccumulate(a, b3);
                    }
                    GroupMemoryBarrierWithGroupSync();
                }
            }
            c0.Store(gsOut, wm * 8u * 64u + 0u,  64u, MatrixLayout::RowMajor);
            c1.Store(gsOut, wm * 8u * 64u + 16u, 64u, MatrixLayout::RowMajor);
            c2.Store(gsOut, wm * 8u * 64u + 32u, 64u, MatrixLayout::RowMajor);
            c3.Store(gsOut, wm * 8u * 64u + 48u, 64u, MatrixLayout::RowMajor);
            GroupMemoryBarrierWithGroupSync();
        }
    }

    // 4. Coalesced NCHW writeback: 64 channels x 8 rows = 512 uint4 writes; 128 threads -> 4 uint4/thread!
    uint oc = tid & 63u;
    uint oyHalf = (tid >> 6) * 4u; // 0 or 4
    float bias = gsBias[oc];
    uint outHW = Hout * Wout;
    [unroll] for (uint dy = 0; dy < 4u; dy++) {
        uint oy = oyHalf + dy;
        uint gy = (uint)by + oy;
        if (gy >= Hout) break;
        uint outAddr = (oc * outHW + gy * Wout + (uint)bx) * 2u;
        uint4 sk = hasSkip ? LoadB4(skipBuf, outAddr) : uint4(0,0,0,0);
        uint4 res;
        [unroll] for (uint j = 0; j < 4u; j++) {
            float v0 = (float)gsOut[(oy * 8u + j * 2u)      * 64u + oc] + bias;
            float v1 = (float)gsOut[(oy * 8u + j * 2u + 1u) * 64u + oc] + bias;
            if (hasSkip) {
                v0 += f16tof32(sk[j] & 0xFFFFu);
                v1 += f16tof32(sk[j] >> 16u);
            }
            v0 = clamp(ApplyAct(v0, act), -65504.0f, 65504.0f);
            v1 = clamp(ApplyAct(v1, act), -65504.0f, 65504.0f);
            res[j] = f32tof16(v0) | (f32tof16(v1) << 16u);
        }
        StoreB4(dstBuf, outAddr, res);
    }
}

