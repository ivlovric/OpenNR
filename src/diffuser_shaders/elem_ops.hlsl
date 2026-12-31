// Elementwise & Split/Concat ops for Flux2 DiT (parameterized MLP hidden width via p9, default 9216)
// mode 0: SwiGLU [M, 2*mlpH] -> [M, mlpH]
// mode 1: Concat [M, 3072] (src0) + [M, mlpH] (src1) -> [M, 3072 + mlpH] (dst)
// mode 2: SplitQKV [M, 9216] (src0) -> Q(B2), K(B3), V(B4) at tokOff (stride 3072)
// mode 3: SplitSingleQKVMLP [M, 9216 + 2*mlpH] (src0) -> Q(B2), K(B3), V(B4) at tokOff + SwiGLU -> MLP(dstBuf, dstOff, stride mlpH)
// mode 4: CopyAuxFp16 WA[srcOff] -> dstBuf[dstOff] (M uint32 words)
cbuffer CB : register(b0) {
    uint mode, M, tokOff, srcBuf;
    uint dstBuf, srcOff, dstOff, auxBuf;
    uint auxOff, p9, p10, p11;
    uint p12, p13, p14, p15;
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B2 : register(u2);
RWByteAddressBuffer B3 : register(u3);
RWByteAddressBuffer B4 : register(u4);

uint LoadB(uint b, uint o) { return b==0?B0.Load(o):b==1?B1.Load(o):b==2?B2.Load(o):b==3?B3.Load(o):B4.Load(o); }
void StoreB(uint b, uint o, uint v) { if(b==0)B0.Store(o,v); else if(b==1)B1.Store(o,v); else if(b==2)B2.Store(o,v); else if(b==3)B3.Store(o,v); else B4.Store(o,v); }
float silu(float x) { return x / (1.0f + exp(-x)); }

[numthreads(256, 1, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint idx = dtid.x;
    uint mlpH = (p9 != 0u) ? p9 : 9216u;
    uint mlpHalf = mlpH >> 1u;
    if (mode == 0u) {
        // SwiGLU: M * (mlpH/2) pairs (2 fp16 per thread)
        uint total = M * mlpHalf;
        if (idx >= total) return;
        uint m = idx / mlpHalf;
        uint c2 = (idx % mlpHalf) * 2u;
        uint inStride = mlpH * 2u;
        uint pA = LoadB(srcBuf, srcOff + (m * inStride + c2) * 2u);
        uint pB = LoadB(srcBuf, srcOff + (m * inStride + mlpH + c2) * 2u);
        float y0 = silu(f16tof32(pA & 0xFFFFu)) * f16tof32(pB & 0xFFFFu);
        float y1 = silu(f16tof32(pA >> 16u))    * f16tof32(pB >> 16u);
        StoreB(dstBuf, dstOff + (m * mlpH + c2) * 2u, f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u));
    } else if (mode == 1u) {
        // Concat: M * ((3072 + mlpH)/2) pairs
        uint catDim = 3072u + mlpH;
        uint catHalf = catDim >> 1u;
        uint total = M * catHalf;
        if (idx >= total) return;
        uint m = idx / catHalf;
        uint c2 = (idx % catHalf) * 2u;
        uint v = (c2 < 3072u)
            ? LoadB(srcBuf, srcOff + ((tokOff + m) * 3072u + c2) * 2u)
            : LoadB(auxBuf, auxOff + (m * mlpH + (c2 - 3072u)) * 2u);
        StoreB(dstBuf, dstOff + (m * catDim + c2) * 2u, v);
    } else if (mode == 2u) {
        // SplitQKV: M * 4608 pairs -> Q(B2), K(B3), V(B4) at tokOff
        uint total = M * 4608u;
        if (idx >= total) return;
        uint m = idx / 4608u;
        uint rem = idx % 4608u;
        uint part = rem / 1536u;       // 0=Q, 1=K, 2=V
        uint c2 = (rem % 1536u) * 2u;
        uint v = LoadB(srcBuf, srcOff + (m * 9216u + part * 3072u + c2) * 2u);
        uint dAddr = ((tokOff + m) * 3072u + c2) * 2u;
        if (part == 0u) B2.Store(dAddr, v);
        else if (part == 1u) B3.Store(dAddr, v);
        else B4.Store(dAddr, v);
    } else if (mode == 3u) {
        // SplitSingleQKVMLP: M * (4608 + mlpH/2) threads -> 0..4607: Q/K/V, 4608..: SwiGLU(MLP)
        uint rowThreads = 4608u + mlpHalf;
        uint rowStride = 9216u + 2u * mlpH;
        uint total = M * rowThreads;
        if (idx >= total) return;
        uint m = idx / rowThreads;
        uint rem = idx % rowThreads;
        if (rem < 4608u) {
            uint part = rem / 1536u;
            uint c2 = (rem % 1536u) * 2u;
            uint v = LoadB(srcBuf, srcOff + (m * rowStride + part * 3072u + c2) * 2u);
            uint dAddr = ((tokOff + m) * 3072u + c2) * 2u;
            if (part == 0u) B2.Store(dAddr, v);
            else if (part == 1u) B3.Store(dAddr, v);
            else B4.Store(dAddr, v);
        } else {
            uint c2 = (rem - 4608u) * 2u;
            uint pA = LoadB(srcBuf, srcOff + (m * rowStride + 9216u + c2) * 2u);
            uint pB = LoadB(srcBuf, srcOff + (m * rowStride + 9216u + mlpH + c2) * 2u);
            float y0 = silu(f16tof32(pA & 0xFFFFu)) * f16tof32(pB & 0xFFFFu);
            float y1 = silu(f16tof32(pA >> 16u))    * f16tof32(pB >> 16u);
            StoreB(dstBuf, dstOff + (m * mlpH + c2) * 2u, f32tof16(clamp(y0, -65504.0f, 65504.0f)) | (f32tof16(clamp(y1, -65504.0f, 65504.0f)) << 16u));
        }
    } else if (mode == 4u) {
        if (idx >= M) return;
        StoreB(dstBuf, dstOff + idx * 4u, WA.Load(srcOff + idx * 4u));
    }
}
