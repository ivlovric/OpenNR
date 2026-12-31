// [vox_rgb_gate] Half-res FP16+SLM Pure HLSL cs_6_2 (-enable-16bit-types) post-pass for the OpenNR Enhancer + direct voxel RGB bounce.
// Runs Conv1 (11->16) and Conv2+Head (16->16->1) at half resolution (W/2 x H/2) for ~4x speedup,
// then bilinearly upsamples scalar gate g to full resolution with highlight rolloff (1 - y_base) and VoxRgbStrength.

cbuffer VrgParams : register(b0) {
    uint  W;
    uint  H;
    uint  W2;
    uint  H2;
    uint  W8;
    uint  H8;
    uint  rgbOff4;
    uint  depOff4;
    uint  outOff4;
    uint  strOff4;
    float voxRgbStrength;
};

StructuredBuffer<float>   gW       : register(t0); // 3937 floats: w0(1584), b0(16), w1(2304), b1(16), w2(16), b2(1)
StructuredBuffer<float>   gVoxOrig : register(t1); // 9 * H8 * W8 FP32 NCHW
RWStructuredBuffer<float> gIO      : register(u0); // N.io (rgb, gdepth, strength, outDelta)
RWStructuredBuffer<uint>  gFeat    : register(u1); // [0..W2*H2*8): FP16x2 h1; [W2*H2*8..W2*H2*9): asuint(gHalf)
RWStructuredBuffer<float> gVox8    : register(u2); // 10 * H8 * W8 FP32 NCHW (E_col[0..2], v[3..8], log1p_Elum[9])

static const uint OFF_W0 = 0;
static const uint OFF_B0 = 1584;
static const uint OFF_W1 = 1600;
static const uint OFF_B1 = 3904;
static const uint OFF_W2 = 3920;
static const uint OFF_B2 = 3936;

float SafeF(float x)    { return isfinite(x) ? x : 0.0; }
float SiLU(float x)     { return x / (1.0 + exp(-x)); }
float Softplus(float x) { return (x > 20.0) ? x : log(1.0 + exp(x)); }

// Pass 1: 1/8-res voxel preprocessing (E_col + log1p(E_lum))
[numthreads(8, 8, 1)]
void CSVrgPre(uint3 id : SV_DispatchThreadID) {
    if (id.x >= W8 || id.y >= H8) return;
    uint p8 = W8 * H8;
    uint idx = id.y * W8 + id.x;
    float3 vr = float3(SafeF(gVoxOrig[0 * p8 + idx]), SafeF(gVoxOrig[1 * p8 + idx]), SafeF(gVoxOrig[2 * p8 + idx]));
    float3 E_lin = max(exp(clamp(vr, 0.0, 5.0)) - 1.0, 0.0);
    float  E_lum = dot(E_lin, float3(0.2126, 0.7152, 0.0722));
    float3 E_col = E_lin / (1.0 + 0.35 * E_lum);
    gVox8[0 * p8 + idx] = E_col.x;
    gVox8[1 * p8 + idx] = E_col.y;
    gVox8[2 * p8 + idx] = E_col.z;
    [unroll] for (uint c = 3; c < 9; ++c) gVox8[c * p8 + idx] = SafeF(gVoxOrig[c * p8 + idx]);
    gVox8[9 * p8 + idx] = log(1.0 + E_lum);
}

float SampleVox8(uint ch, float fx, float fy) {
    int x0 = int(floor(fx)), y0 = int(floor(fy));
    float tx = fx - float(x0), ty = fy - float(y0);
    int cx0 = clamp(x0, 0, int(W8) - 1), cx1 = clamp(x0 + 1, 0, int(W8) - 1);
    int cy0 = clamp(y0, 0, int(H8) - 1), cy1 = clamp(y0 + 1, 0, int(H8) - 1);
    uint base = ch * (W8 * H8);
    float v00 = gVox8[base + uint(cy0) * W8 + uint(cx0)];
    float v10 = gVox8[base + uint(cy0) * W8 + uint(cx1)];
    float v01 = gVox8[base + uint(cy1) * W8 + uint(cx0)];
    float v11 = gVox8[base + uint(cy1) * W8 + uint(cx1)];
    return lerp(lerp(v00, v10, tx), lerp(v01, v11, tx), ty);
}

float LoadHalfDepth(int hx, int hy) {
    uint x0 = uint(clamp(hx * 2,     0, int(W) - 1));
    uint x1 = uint(clamp(hx * 2 + 1, 0, int(W) - 1));
    uint y0 = uint(clamp(hy * 2,     0, int(H) - 1));
    uint y1 = uint(clamp(hy * 2 + 1, 0, int(H) - 1));
    return 0.25 * (gIO[depOff4 + y0 * W + x0] + gIO[depOff4 + y0 * W + x1] +
                   gIO[depOff4 + y1 * W + x0] + gIO[depOff4 + y1 * W + x1]);
}

// Pass 2 (half-res W2 x H2): 18x18x11 FP16 tile + SLM weights -> Conv1(11->16, 3x3) + SiLU
groupshared float16_t sIn[18][18][11];
groupshared float16_t sW0[99][16];
groupshared float16_t sB0[16];

void LoadGateHalfPixel(int sx, int sy, int hx, int hy) {
    if (hx < 0 || hy < 0 || hx >= int(W2) || hy >= int(H2)) {
        [unroll] for (uint c = 0; c < 11; ++c) sIn[sy][sx][c] = float16_t(0.0);
        return;
    }
    uint hw = W * H;
    uint x0 = uint(min(hx * 2,     int(W) - 1));
    uint x1 = uint(min(hx * 2 + 1, int(W) - 1));
    uint y0 = uint(min(hy * 2,     int(H) - 1));
    uint y1 = uint(min(hy * 2 + 1, int(H) - 1));
    uint i00 = y0 * W + x0, i10 = y0 * W + x1, i01 = y1 * W + x0, i11 = y1 * W + x1;
    float3 rgb = 0.25 * (
        saturate(float3(gIO[rgbOff4 + i00], gIO[rgbOff4 + hw + i00], gIO[rgbOff4 + 2 * hw + i00])) +
        saturate(float3(gIO[rgbOff4 + i10], gIO[rgbOff4 + hw + i10], gIO[rgbOff4 + 2 * hw + i10])) +
        saturate(float3(gIO[rgbOff4 + i01], gIO[rgbOff4 + hw + i01], gIO[rgbOff4 + 2 * hw + i01])) +
        saturate(float3(gIO[rgbOff4 + i11], gIO[rgbOff4 + hw + i11], gIO[rgbOff4 + 2 * hw + i11])));
    float d  = 0.25 * (gIO[depOff4 + i00] + gIO[depOff4 + i10] + gIO[depOff4 + i01] + gIO[depOff4 + i11]);
    float dL = LoadHalfDepth(max(hx - 1, 0), hy);
    float dR = LoadHalfDepth(min(hx + 1, int(W2) - 1), hy);
    float dU = LoadHalfDepth(hx, max(hy - 1, 0));
    float dD = LoadHalfDepth(hx, min(hy + 1, int(H2) - 1));
    sIn[sy][sx][0] = float16_t(dot(rgb, float3(0.2126, 0.7152, 0.0722)));
    sIn[sy][sx][1] = float16_t(d);
    sIn[sy][sx][2] = float16_t(tanh((dR - dL) * 15.0));
    sIn[sy][sx][3] = float16_t(tanh((dD - dU) * 15.0));
    float fx = (float(hx) + 0.5) * (float(W8) / float(W2)) - 0.5;
    float fy = (float(hy) + 0.5) * (float(H8) / float(H2)) - 0.5;
    [unroll] for (uint c = 0; c < 7; ++c) sIn[sy][sx][4 + c] = float16_t(SampleVox8(3 + c, fx, fy));
}

[numthreads(16, 16, 1)]
void CSVrgConv1(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    int gx0 = int(gid.x) * 16 - 1;
    int gy0 = int(gid.y) * 16 - 1;
    uint lin = gtid.y * 16 + gtid.x;
    for (uint t = lin; t < 18 * 18; t += 256) LoadGateHalfPixel(int(t % 18), int(t / 18), gx0 + int(t % 18), gy0 + int(t / 18));
    for (uint i = lin; i < 1584; i += 256) sW0[i % 99][i / 99] = float16_t(gW[OFF_W0 + i]);
    if (lin < 16) sB0[lin] = float16_t(gW[OFF_B0 + lin]);
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= W2 || dtid.y >= H2) return;
    float16_t acc[16];
    [unroll] for (uint oc = 0; oc < 16; ++oc) acc[oc] = sB0[oc];
    [unroll] for (uint ky = 0; ky < 3; ++ky) {
        [unroll] for (uint kx = 0; kx < 3; ++kx) {
            uint k = ky * 3 + kx;
            [unroll] for (uint ic = 0; ic < 11; ++ic) {
                float16_t v = sIn[gtid.y + ky][gtid.x + kx][ic];
                uint r = ic * 9 + k;
                [unroll] for (uint oc = 0; oc < 16; ++oc) acc[oc] = mad(v, sW0[r][oc], acc[oc]);
            }
        }
    }
    uint outBase = (dtid.y * W2 + dtid.x) * 8;
    [unroll] for (uint p = 0; p < 8; ++p) {
        float a = SiLU(float(acc[p * 2]));
        float b = SiLU(float(acc[p * 2 + 1]));
        gFeat[outBase + p] = f32tof16(a) | (f32tof16(b) << 16);
    }
}

// Pass 3 (half-res W2 x H2): Conv2(16->16, 3x3) + SiLU + Conv3(16->1, 1x1) + Softplus -> gHalf
groupshared float16_t sH[18][18][16];
groupshared float16_t sW1[144][16];
groupshared float16_t sB1[16];
groupshared float16_t sW2[16];

[numthreads(16, 16, 1)]
void CSVrgConv2Out(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {
    int gx0 = int(gid.x) * 16 - 1;
    int gy0 = int(gid.y) * 16 - 1;
    uint lin = gtid.y * 16 + gtid.x;
    for (uint t = lin; t < 18 * 18; t += 256) {
        int sy = int(t / 18), sx = int(t % 18);
        int px = gx0 + sx, py = gy0 + sy;
        if (px < 0 || py < 0 || px >= int(W2) || py >= int(H2)) {
            [unroll] for (uint c = 0; c < 16; ++c) sH[sy][sx][c] = float16_t(0.0);
        } else {
            uint b = (uint(py) * W2 + uint(px)) * 8;
            [unroll] for (uint p = 0; p < 8; ++p) {
                uint pk = gFeat[b + p];
                sH[sy][sx][p * 2]     = float16_t(f16tof32(pk & 0xFFFF));
                sH[sy][sx][p * 2 + 1] = float16_t(f16tof32(pk >> 16));
            }
        }
    }
    for (uint i = lin; i < 2304; i += 256) sW1[i % 144][i / 144] = float16_t(gW[OFF_W1 + i]);
    if (lin < 16) { sB1[lin] = float16_t(gW[OFF_B1 + lin]); sW2[lin] = float16_t(gW[OFF_W2 + lin]); }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= W2 || dtid.y >= H2) return;
    float16_t acc[16];
    [unroll] for (uint oc = 0; oc < 16; ++oc) acc[oc] = sB1[oc];
    [unroll] for (uint ky = 0; ky < 3; ++ky) {
        [unroll] for (uint kx = 0; kx < 3; ++kx) {
            uint k = ky * 3 + kx;
            [unroll] for (uint ic = 0; ic < 16; ++ic) {
                float16_t v = sH[gtid.y + ky][gtid.x + kx][ic];
                uint r = ic * 9 + k;
                [unroll] for (uint oc = 0; oc < 16; ++oc) acc[oc] = mad(v, sW1[r][oc], acc[oc]);
            }
        }
    }
    float z = gW[OFF_B2];
    [unroll] for (uint c = 0; c < 16; ++c) z += SiLU(float(acc[c])) * float(sW2[c]);
    float g = Softplus(z);
    uint gOff = W2 * H2 * 8;
    gFeat[gOff + dtid.y * W2 + dtid.x] = asuint(g);
}

// Pass 4 (full-res W x H): bilinear upsample gHalf + highlight rolloff (1 - y_base) + VoxRgbStrength
[numthreads(16, 16, 1)]
void CSVrgApply(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= W || dtid.y >= H) return;
    float gx = (float(dtid.x) + 0.5) * (float(W2) / float(W)) - 0.5;
    float gy = (float(dtid.y) + 0.5) * (float(H2) / float(H)) - 0.5;
    int x0 = int(floor(gx)), y0 = int(floor(gy));
    float tx = gx - float(x0), ty = gy - float(y0);
    int cx0 = clamp(x0, 0, int(W2) - 1), cx1 = clamp(x0 + 1, 0, int(W2) - 1);
    int cy0 = clamp(y0, 0, int(H2) - 1), cy1 = clamp(y0 + 1, 0, int(H2) - 1);
    uint gOff = W2 * H2 * 8;
    float g00 = asfloat(gFeat[gOff + uint(cy0) * W2 + uint(cx0)]);
    float g10 = asfloat(gFeat[gOff + uint(cy0) * W2 + uint(cx1)]);
    float g01 = asfloat(gFeat[gOff + uint(cy1) * W2 + uint(cx0)]);
    float g11 = asfloat(gFeat[gOff + uint(cy1) * W2 + uint(cx1)]);
    float g_up = lerp(lerp(g00, g10, tx), lerp(g01, g11, tx), ty);

    float fx = (float(dtid.x) + 0.5) * (float(W8) / float(W)) - 0.5;
    float fy = (float(dtid.y) + 0.5) * (float(H8) / float(H)) - 0.5;
    float3 E_col = float3(SampleVox8(0, fx, fy), SampleVox8(1, fx, fy), SampleVox8(2, fx, fy));

    uint hw = W * H;
    uint idx = dtid.y * W + dtid.x;
    float3 rgb   = float3(gIO[rgbOff4 + idx], gIO[rgbOff4 + hw + idx], gIO[rgbOff4 + 2 * hw + idx]);
    float3 dBase = float3(gIO[outOff4 + idx], gIO[outOff4 + hw + idx], gIO[outOff4 + 2 * hw + idx]);
    float  str   = gIO[strOff4] * max(voxRgbStrength, 0.0);
    float3 y_base = saturate(rgb + dBase);
    float3 albedo_proxy = 0.15 + 0.85 * saturate(rgb);
    float3 delta_vox = str * g_up * (1.0 - y_base) * albedo_proxy * E_col;
    float3 y_new = saturate(y_base + delta_vox);
    float3 dNew  = y_new - rgb;
    gIO[outOff4 + idx]          = dNew.x;
    gIO[outOff4 + hw + idx]     = dNew.y;
    gIO[outOff4 + 2 * hw + idx] = dNew.z;
}
// Pass 5 & 6 (full-res W x H): High-pass raster detail restore (sigma = 1.5, 11-tap separable Gaussian, radius 5).
// Exact equivalent of y_hp = saturate(y + ((x - G(x)) - (y - G(y)))) = saturate(x + G(y - x)).
// Since gIO[outOff4..] holds dNew = y_new - rgb after CSVrgApply, blurring dNew with G(sigma=1.5)
// and clamping y_hp = saturate(rgb + G(dNew)) restores the high-frequency raster texture
// while keeping low-frequency GI delta untouched. sigma=1.5 (offline SOTTR test) keeps ~90% of native
// sharpness vs ~55% with sigma=1.0, with ~98% of the low-frequency GI preserved.
// Weights: exp(-0.5*(k/1.5)^2), normalized so w0 + 2*(w1+..+w5) = 1.
static const float HP_W0 = 0.26601172;
static const float HP_W1 = 0.21300554;
static const float HP_W2 = 0.10936069;
static const float HP_W3 = 0.03600077;
static const float HP_W4 = 0.00759876;
static const float HP_W5 = 0.00102838;

[numthreads(16, 16, 1)]
void CSVrgHpH(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= W || dtid.y >= H) return;
    uint hw = W * H;
    uint row = dtid.y * W;
    int ix = int(dtid.x);
    int wm1 = int(W) - 1;
    uint xm5 = uint(clamp(ix - 5, 0, wm1));
    uint xm4 = uint(clamp(ix - 4, 0, wm1));
    uint xm3 = uint(clamp(ix - 3, 0, wm1));
    uint xm2 = uint(clamp(ix - 2, 0, wm1));
    uint xm1 = uint(clamp(ix - 1, 0, wm1));
    uint x0  = uint(ix);
    uint xp1 = uint(clamp(ix + 1, 0, wm1));
    uint xp2 = uint(clamp(ix + 2, 0, wm1));
    uint xp3 = uint(clamp(ix + 3, 0, wm1));
    uint xp4 = uint(clamp(ix + 4, 0, wm1));
    uint xp5 = uint(clamp(ix + 5, 0, wm1));
    [unroll] for (uint c = 0; c < 3; ++c) {
        uint base = outOff4 + c * hw + row;
        float acc = HP_W0 * gIO[base + x0]
                  + HP_W1 * (gIO[base + xm1] + gIO[base + xp1])
                  + HP_W2 * (gIO[base + xm2] + gIO[base + xp2])
                  + HP_W3 * (gIO[base + xm3] + gIO[base + xp3])
                  + HP_W4 * (gIO[base + xm4] + gIO[base + xp4])
                  + HP_W5 * (gIO[base + xm5] + gIO[base + xp5]);
        gFeat[c * hw + row + x0] = asuint(acc);
    }
}

[numthreads(16, 16, 1)]
void CSVrgHpV(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= W || dtid.y >= H) return;
    uint hw = W * H;
    uint x0 = dtid.x;
    int iy = int(dtid.y);
    int hm1 = int(H) - 1;
    uint ym5 = uint(clamp(iy - 5, 0, hm1)) * W;
    uint ym4 = uint(clamp(iy - 4, 0, hm1)) * W;
    uint ym3 = uint(clamp(iy - 3, 0, hm1)) * W;
    uint ym2 = uint(clamp(iy - 2, 0, hm1)) * W;
    uint ym1 = uint(clamp(iy - 1, 0, hm1)) * W;
    uint y0  = uint(iy) * W;
    uint yp1 = uint(clamp(iy + 1, 0, hm1)) * W;
    uint yp2 = uint(clamp(iy + 2, 0, hm1)) * W;
    uint yp3 = uint(clamp(iy + 3, 0, hm1)) * W;
    uint yp4 = uint(clamp(iy + 4, 0, hm1)) * W;
    uint yp5 = uint(clamp(iy + 5, 0, hm1)) * W;
    uint idx = y0 + x0;
    [unroll] for (uint c = 0; c < 3; ++c) {
        uint fbase = c * hw + x0;
        float dBlur = HP_W0 * asfloat(gFeat[fbase + y0])
                    + HP_W1 * (asfloat(gFeat[fbase + ym1]) + asfloat(gFeat[fbase + yp1]))
                    + HP_W2 * (asfloat(gFeat[fbase + ym2]) + asfloat(gFeat[fbase + yp2]))
                    + HP_W3 * (asfloat(gFeat[fbase + ym3]) + asfloat(gFeat[fbase + yp3]))
                    + HP_W4 * (asfloat(gFeat[fbase + ym4]) + asfloat(gFeat[fbase + yp4]))
                    + HP_W5 * (asfloat(gFeat[fbase + ym5]) + asfloat(gFeat[fbase + yp5]));
        float rgb = gIO[rgbOff4 + c * hw + idx];
        float yHp = saturate(rgb + dBlur);
        gIO[outOff4 + c * hw + idx] = yHp - rgb;
    }
}