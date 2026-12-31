// Latent-Space History Warp & Blend for FLUX.2-Klein Temporal Diffuser (Enhancer-style)
// Exact match to train_base_student_hist.py:
//   Mode 2 (1 thread): clear B1[outAuxOff] validCount = 0
//   Mode 0 (H8 x W8):  downsample acc_mv (UV -> latent px) & has (avg > 0.5) from srcW x srcH -> H8 x W8,
//                      respecting io_prepost.hlsl reflect-padding (padTop, contentW), atomically count valid cells.
//   Mode 1 (128*nImg): warp prevLat [32, H8, W8] fp16 with bilinear (align_corners=True, border clamp),
//                      blend z_hist = globalOk ? (has8 * z_w + (1 - has8) * z_ref) : z_ref,
//                      patchify and write hist_tok [128, nImg] fp32 + has_tok [4, nImg] fp32 to B3[0..].
cbuffer CB : register(b0) {
    uint mode, latH, latW, p3;
    uint p4, p5, p6, p7;
    uint p8, p9, p10, p11;
    uint p12, p13, p14, p15;
};
ByteAddressBuffer WA : register(t2);
RWByteAddressBuffer B0 : register(u0); // Mode 0 input: histMv [2, srcH, srcW] fp32 at 0, hasSrc [srcH, srcW] fp32 at p4
RWByteAddressBuffer B1 : register(u1); // prevLat [32, H8, W8] fp16 at 0; aux at p3 (validCount @ +0, mv8 @ +256, has8 @ +256+2*H8*W8*4)
RWByteAddressBuffer B2 : register(u2); // ref_tok [128, nImg] fp32 at 0
RWByteAddressBuffer B3 : register(u3); // output: hist_tok [128, nImg] fp32 at 0, has_tok [4, nImg] fp32 at 128*nImg*4
RWByteAddressBuffer B4 : register(u4);

uint ReflectX(int x, uint Wc) {
    if (Wc <= 1u) return 0u;
    int xs = x;
    if (xs < 0) xs = -xs;
    if (xs >= (int)Wc) xs = 2 * (int)Wc - 2 - xs;
    return (uint)clamp(xs, 0, (int)Wc - 1);
}

uint ReflectY(int y, uint H_, uint pTop) {
    if (H_ <= 1u) return 0u;
    int ys = y - (int)pTop;
    if (ys < 0) ys = -ys;
    if (ys >= (int)H_) ys = 2 * (int)H_ - 2 - ys;
    return (uint)clamp(ys, 0, (int)H_ - 1);
}

float LoadF16B1(uint elemIdx) {
    uint addr = elemIdx * 2u;
    uint w = B1.Load(addr & ~3u);
    return f16tof32((addr & 2u) ? (w >> 16u) : (w & 0xFFFFu));
}

[numthreads(256, 1, 1)]
void CSMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID) {
    uint tid = gtid.x;
    uint W8 = latW * 2u;
    uint H8 = latH * 2u;
    uint nLat = W8 * H8;
    uint nImg = latH * latW;

    if (mode == 2u) {
        if (gid.x == 0u && tid == 0u) {
            B1.Store(p3, 0u);
        }
        return;
    }

    if (mode == 0u) {
        // p3 = outAuxOff in B1, p4 = hasSrcOff in B0, p5 = srcW, p6 = srcH,
        // p7 = W, p8 = H, p9 = Hp, p10 = padTop, p11 = contentW
        uint idx = gid.x * 256u + tid;
        if (idx >= nLat) return;
        uint ly = idx / W8;
        uint lx = idx % W8;
        uint sW = (p5 > 0u) ? p5 : p7;
        uint sH = (p6 > 0u) ? p6 : p8;
        uint H_ = p8;
        uint pTop = p10;
        uint cW = (p11 > 0u && p11 <= p7) ? p11 : p7;
        uint sPlane = sW * sH;

        float sumDx = 0.0f, sumDy = 0.0f, sumHas = 0.0f;
        uint yBase = ly * 8u;
        uint xBase = lx * 8u;
        for (uint dy = 0u; dy < 8u; dy++) {
            uint ys = ReflectY((int)(yBase + dy), H_, pTop);
            uint sy = (sH == H_) ? ys : (uint)clamp((int)(((float)ys + 0.5f) * (float)sH / (float)H_), 0, (int)sH - 1);
            for (uint dx = 0u; dx < 8u; dx++) {
                uint xs = ReflectX((int)(xBase + dx), cW);
                uint sx = (sW == cW) ? xs : (uint)clamp((int)(((float)xs + 0.5f) * (float)sW / (float)cW), 0, (int)sW - 1);
                uint so = sy * sW + sx;
                sumDx  += asfloat(B0.Load(so * 4u));
                sumDy  += asfloat(B0.Load((sPlane + so) * 4u));
                sumHas += asfloat(B0.Load(p4 + so * 4u));
            }
        }
        // Convert averaged UV offset -> latent-grid pixel offset (matches avg_pool2d(acc_mv_px, 8) / 8.0)
        float dxLat = (sumDx / 64.0f) * ((float)cW / 8.0f);
        float dyLat = (sumDy / 64.0f) * ((float)H_ / 8.0f);
        float hasVal = ((sumHas / 64.0f) > 0.5f) ? 1.0f : 0.0f;

        uint mv8Off  = p3 + 256u;
        uint has8Off = mv8Off + 2u * nLat * 4u;
        B1.Store(mv8Off + idx * 4u, asuint(dxLat));
        B1.Store(mv8Off + (nLat + idx) * 4u, asuint(dyLat));
        B1.Store(has8Off + idx * 4u, asuint(hasVal));
        if (hasVal > 0.5f) {
            uint dummy;
            B1.InterlockedAdd(p3, 1u, dummy);
        }
        return;
    }

    if (mode == 1u) {
        // p3 = outAuxOff in B1, p4 = canUsePrev (0 or 1)
        uint idx = gid.x * 256u + tid;
        uint total = 128u * nImg;
        if (idx >= total) return;

        uint cPatch = idx / nImg;
        uint pix = idx % nImg;
        uint ty = pix / latW;
        uint tx = pix % latW;
        uint c = cPatch >> 2;
        uint py = (cPatch >> 1) & 1u;
        uint px = cPatch & 1u;
        uint ly = ty * 2u + py;
        uint lx = tx * 2u + px;
        uint latIdx = ly * W8 + lx;

        uint validCnt = B1.Load(p3);
        bool globalOk = (p4 != 0u) && ((float)validCnt >= 0.05f * (float)nLat);

        float refVal = asfloat(B2.Load(idx * 4u));
        float h8 = 0.0f;
        float histVal = refVal;

        if (globalOk) {
            uint mv8Off  = p3 + 256u;
            uint has8Off = mv8Off + 2u * nLat * 4u;
            h8 = asfloat(B1.Load(has8Off + latIdx * 4u));
            if (h8 > 0.5f) {
                float dx = asfloat(B1.Load(mv8Off + latIdx * 4u));
                float dy = asfloat(B1.Load(mv8Off + (nLat + latIdx) * 4u));
                // Bilinear warp matching F.grid_sample(..., mode="bilinear", padding_mode="border", align_corners=True)
                float fx = clamp((float)lx + dx, 0.0f, (float)(W8 - 1u));
                float fy = clamp((float)ly + dy, 0.0f, (float)(H8 - 1u));
                uint x0 = (uint)floor(fx); uint x1 = min(x0 + 1u, W8 - 1u);
                uint y0 = (uint)floor(fy); uint y1 = min(y0 + 1u, H8 - 1u);
                float wx = fx - (float)x0;
                float wy = fy - (float)y0;
                uint cBase = c * nLat;
                float v00 = LoadF16B1(cBase + y0 * W8 + x0);
                float v01 = LoadF16B1(cBase + y0 * W8 + x1);
                float v10 = LoadF16B1(cBase + y1 * W8 + x0);
                float v11 = LoadF16B1(cBase + y1 * W8 + x1);
                histVal = lerp(lerp(v00, v01, wx), lerp(v10, v11, wx), wy);
            }
        }

        B3.Store(idx * 4u, asuint(histVal));
        if (c == 0u) {
            // cPatch in 0..3 corresponds to sub-cell (py, px)
            B3.Store((128u * nImg + cPatch * nImg + pix) * 4u, asuint(globalOk ? h8 : 0.0f));
        }
    }
}
