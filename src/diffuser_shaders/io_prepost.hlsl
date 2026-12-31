// Pre/Post IO between OpenNR FP32 NCHW buffers (srcW x srcH) and Diffuser FP16 padded (W x Hp)
// mode 0: Resize + Reflect-pad RGB [0,1] (B4[srcOff] fp32 3xsrcHxsrcW -> B0[0] fp16 3xHpxW)
// mode 1: Resize + Reflect-pad Depth + depth_normals (B4[srcOff] fp32 1xsrcHxsrcW -> B1[0] fp16 4xHpxW)
// mode 2: Crop + Resize & Output (B0[0] fp16 3xHpxW -> B4[dstOff] fp32 3xsrcHxsrcW; flag bit0: 1=delta(out-rgb), 0=absolute rgb)
// mode 3: Resize + Reflect-pad RGB [-1,1] for Full Klein VAE encoder (B4[srcOff] fp32 -> B0[0] fp16)
cbuffer CB : register(b0) {
    uint mode, W, H, Hp;
    uint srcOff, dstOff, rgbOff, flags;
    uint srcW, srcH, padTop, contentW;   // contentW: logical net width (<= W); 0 = W (no width padding)
    uint r12, r13, r14, r15;
};
RWByteAddressBuffer B0 : register(u0);
RWByteAddressBuffer B1 : register(u1);
RWByteAddressBuffer B4 : register(u4);

// [reslow] horizontal padding on the right (W > contentW): columns contentW..W-1 mirror contentW-2, contentW-3, ...
// Without width padding (contentW == W) this is the old edge clamp, so existing presets are unchanged.
uint ReflectX(int x, uint Wc, uint Wp) {
    if (Wc == Wp) return (uint)clamp(x, 0, (int)Wc - 1);
    int xs = x;
    if (xs >= (int)Wc) xs = 2 * (int)Wc - 2 - xs;
    return (uint)clamp(xs, 0, (int)Wc - 1);
}

uint ReflectY(int y, uint H_, uint pTop) {
    int ys = y - (int)pTop;
    if (ys < 0) ys = -ys;
    if (ys >= (int)H_) ys = 2 * (int)H_ - 2 - ys;
    return (uint)clamp(ys, 0, (int)H_ - 1);
}

float SampleSrc(uint baseOff, uint c, uint x, uint y, uint sW, uint sH, uint dW, uint dH) {
    uint hw = sH * sW;
    if (sW == dW && sH == dH) {
        return asfloat(B4.Load(baseOff + (c * hw + y * sW + x) * 4u));
    }
    float fx = ((float)x + 0.5f) * ((float)sW / (float)dW) - 0.5f;
    float fy = ((float)y + 0.5f) * ((float)sH / (float)dH) - 0.5f;
    int x0 = clamp((int)floor(fx), 0, (int)sW - 1);
    int y0 = clamp((int)floor(fy), 0, (int)sH - 1);
    int x1 = min(x0 + 1, (int)sW - 1);
    int y1 = min(y0 + 1, (int)sH - 1);
    float tx = saturate(fx - (float)x0);
    float ty = saturate(fy - (float)y0);
    uint cb = c * hw;
    float v00 = asfloat(B4.Load(baseOff + (cb + (uint)y0 * sW + (uint)x0) * 4u));
    float v10 = asfloat(B4.Load(baseOff + (cb + (uint)y0 * sW + (uint)x1) * 4u));
    float v01 = asfloat(B4.Load(baseOff + (cb + (uint)y1 * sW + (uint)x0) * 4u));
    float v11 = asfloat(B4.Load(baseOff + (cb + (uint)y1 * sW + (uint)x1) * 4u));
    return lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty);
}

float LoadB0F16(uint idx) {
    uint addr = idx * 2u;
    uint w = B0.Load(addr & ~3u);
    return f16tof32((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu));
}

float SampleB0(uint c, uint x, uint y, uint dW, uint dH, uint sW, uint sH, uint pTop) {
    uint hw = Hp * W;
    if (sW == dW && sH == dH) {
        return saturate(LoadB0F16(c * hw + (y + pTop) * W + x));
    }
    float fx = ((float)x + 0.5f) * ((float)dW / (float)sW) - 0.5f;
    float fy = ((float)y + 0.5f) * ((float)H / (float)sH) - 0.5f;
    int x0 = clamp((int)floor(fx), 0, (int)dW - 1);
    int y0 = clamp((int)floor(fy), 0, (int)H - 1);
    int x1 = min(x0 + 1, (int)dW - 1);
    int y1 = min(y0 + 1, (int)H - 1);
    float tx = saturate(fx - (float)x0);
    float ty = saturate(fy - (float)y0);
    uint cb = c * hw;
    float v00 = saturate(LoadB0F16(cb + ((uint)y0 + pTop) * W + (uint)x0));
    float v10 = saturate(LoadB0F16(cb + ((uint)y0 + pTop) * W + (uint)x1));
    float v01 = saturate(LoadB0F16(cb + ((uint)y1 + pTop) * W + (uint)x0));
    float v11 = saturate(LoadB0F16(cb + ((uint)y1 + pTop) * W + (uint)x1));
    return lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty);
}

float LoadDepthPadded(int y, int x, uint sW, uint sH, uint pTop, uint cW) {
    uint ys = ReflectY(clamp(y, 0, (int)Hp - 1), H, pTop);
    uint xs = ReflectX(x, cW, W);
    return SampleSrc(srcOff, 0u, xs, ys, sW, sH, cW, H);
}

[numthreads(16, 16, 1)]
void CSMain(uint3 dtid : SV_DispatchThreadID) {
    uint sW = (srcW > 0u) ? srcW : W;
    uint sH = (srcH > 0u) ? srcH : H;
    uint pTop = padTop;
    uint cW = (contentW > 0u && contentW <= W) ? contentW : W;
    uint x0 = dtid.x * 2u;
    uint y = dtid.y;

    if (mode == 0u || mode == 3u) {
        if (x0 >= W || y >= Hp) return;
        uint ys = ReflectY((int)y, H, pTop);
        uint xs0 = ReflectX((int)x0, cW, W);
        uint xs1 = ReflectX((int)(x0 + 1u), cW, W);
        uint hwOut = Hp * W;
        for (uint c = 0u; c < 3u; c++) {
            float v0 = SampleSrc(srcOff, c, xs0, ys, sW, sH, cW, H);
            float v1 = SampleSrc(srcOff, c, xs1, ys, sW, sH, cW, H);
            if (mode == 3u) { v0 = v0 * 2.0f - 1.0f; v1 = v1 * 2.0f - 1.0f; }
            uint dstIdx = c * hwOut + y * W + x0;
            B0.Store(dstIdx * 2u, f32tof16(v0) | (f32tof16(v1) << 16u));
        }
    } else if (mode == 1u) {
        if (x0 >= W || y >= Hp) return;
        uint hwOut = Hp * W;
        float sc = 600.0f * ((float)cW / 640.0f);
        float d0[4], d1[4];
        [unroll] for (uint k = 0u; k < 2u; k++) {
            int ix = (int)(x0 + k);
            int iy = (int)y;
            float dc = LoadDepthPadded(iy, ix, sW, sH, pTop, cW);
            float gx = LoadDepthPadded(iy, ix + 1, sW, sH, pTop, cW) - LoadDepthPadded(iy, ix - 1, sW, sH, pTop, cW);
            float gy = LoadDepthPadded(iy + 1, ix, sW, sH, pTop, cW) - LoadDepthPadded(iy - 1, ix, sW, sH, pTop, cW);
            float nx = -gx * 0.5f * sc;
            float ny = -gy * 0.5f * sc;
            float nz = 1.0f;
            float invN = rsqrt(max(nx * nx + ny * ny + nz * nz, 1e-12f));
            if (k == 0u) { d0[0] = dc; d0[1] = nx * invN; d0[2] = ny * invN; d0[3] = nz * invN; }
            else         { d1[0] = dc; d1[1] = nx * invN; d1[2] = ny * invN; d1[3] = nz * invN; }
        }
        [unroll] for (uint c = 0u; c < 4u; c++) {
            uint dstIdx = c * hwOut + y * W + x0;
            B1.Store(dstIdx * 2u, f32tof16(d0[c]) | (f32tof16(d1[c]) << 16u));
        }
    } else if (mode == 2u) {
        if (x0 >= sW || y >= sH) return;
        uint hwOut = sH * sW;
        bool asDelta = (flags & 1u) != 0u;
        for (uint c = 0u; c < 3u; c++) {
            float o0 = SampleB0(c, x0, y, cW, H, sW, sH, pTop);
            uint outIdx0 = c * hwOut + y * sW + x0;
            if (asDelta) o0 -= asfloat(B4.Load(rgbOff + outIdx0 * 4u));
            B4.Store(dstOff + outIdx0 * 4u, asuint(o0));
            if (x0 + 1u < sW) {
                float o1 = SampleB0(c, x0 + 1u, y, cW, H, sW, sH, pTop);
                uint outIdx1 = outIdx0 + 1u;
                if (asDelta) o1 -= asfloat(B4.Load(rgbOff + outIdx1 * 4u));
                B4.Store(dstOff + outIdx1 * 4u, asuint(o1));
            }
        }
    }
}

