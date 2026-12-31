// Pure HLSL pyramidal Optical Flow Motion Vector pass (cs_6_2) for OpenNR Standalone.
// Outputs backward flow in full-resolution pixels: mv = prev_pos - cur_pos
// so OpenNR's reprojection (puv = uv + mv / float2(W, H)) samples the matching pixel
// in the previous frame.

cbuffer OFParams : register(b0) {
    uint  srcW;
    uint  srcH;
    uint  dstW;
    uint  dstH;
    uint  hasDepth;
    uint  hasCoarse;
    uint  firstFrame;
    int   searchRadius;
    float scaleX;
    float scaleY;
    float depthWeight;
    float pad0;
};

Texture2D<float4>   gTex0 : register(t0);
Texture2D<float4>   gTex1 : register(t1);
Texture2D<float4>   gTex2 : register(t2);
RWTexture2D<float2> gOut  : register(u0);

// [depthfix 2026-12-24] standalone depth can be smaller than the colour (dynamic resolution): map colour-res pixels onto it
int2 DepthPx(int2 p) {
    uint dw, dh; gTex1.GetDimensions(dw, dh);
    if (dw == srcW && dh == srcH) return p;
    float2 t = (float2(p) + 0.5) * float2(dw, dh) / max(float2(srcW, srcH), 1.0);
    return clamp(int2(t), int2(0, 0), int2(dw, dh) - 1);
}
int2 DepthPx2(int2 p) {   // upsample pass: gTex2 is the depth
    uint dw, dh; gTex2.GetDimensions(dw, dh);
    if (dw == dstW && dh == dstH) return p;
    float2 t = (float2(p) + 0.5) * float2(dw, dh) / max(float2(dstW, dstH), 1.0);
    return clamp(int2(t), int2(0, 0), int2(dw, dh) - 1);
}

float CalcLuma(float3 rgb) {
    float3 c = max(rgb, 0.0);
    float l = dot(c, float3(0.2126, 0.7152, 0.0722));
    return l / (1.0 + l);
}

[numthreads(8, 8, 1)]
void CSOFDown0(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstW || id.y >= dstH) return;
    int2 base = int2(id.xy) * 4;
    int2 lim  = int2(int(srcW) - 1, int(srcH) - 1);
    float lumaSum = 0.0;
    float dSum    = 0.0;
    [unroll] for (int dy = 0; dy < 4; ++dy) {
        [unroll] for (int dx = 0; dx < 4; ++dx) {
            int2 p = min(base + int2(dx, dy), lim);
            lumaSum += CalcLuma(gTex0.Load(int3(p, 0)).rgb);
            if (hasDepth != 0) dSum += gTex1.Load(int3(DepthPx(p), 0)).x;
        }
    }
    gOut[id.xy] = float2(lumaSum * 0.0625, dSum * 0.0625);
}

[numthreads(8, 8, 1)]
void CSOFDown2(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstW || id.y >= dstH) return;
    int2 base = int2(id.xy) * 2;
    int2 lim  = int2(int(srcW) - 1, int(srcH) - 1);
    float2 s = gTex0.Load(int3(min(base + int2(0, 0), lim), 0)).xy
             + gTex0.Load(int3(min(base + int2(1, 0), lim), 0)).xy
             + gTex0.Load(int3(min(base + int2(0, 1), lim), 0)).xy
             + gTex0.Load(int3(min(base + int2(1, 1), lim), 0)).xy;
    gOut[id.xy] = s * 0.25;
}

float PatchCost3(int2 p, int2 mv, int2 lim, float curD) {
    float cost = 0.0;
    [unroll] for (int py = -1; py <= 1; ++py) {
        [unroll] for (int px = -1; px <= 1; ++px) {
            int2 pc = clamp(p + int2(px, py), int2(0, 0), lim);
            int2 pp = clamp(p + mv + int2(px, py), int2(0, 0), lim);
            float2 c = gTex0.Load(int3(pc, 0)).xy;
            float2 r = gTex1.Load(int3(pp, 0)).xy;
            float w = (hasDepth != 0) ? (1.0 / (1.0 + abs(c.y - curD) * 40.0)) : 1.0;
            cost += abs(c.x - r.x) * w;
            if (hasDepth != 0) cost += abs(c.y - r.y) * depthWeight * w;
        }
    }
    return cost;
}

float PatchCost5(int2 p, int2 mv, int2 lim, float curD) {
    float cost = 0.0;
    [unroll] for (int py = -2; py <= 2; ++py) {
        [unroll] for (int px = -2; px <= 2; ++px) {
            int2 pc = clamp(p + int2(px, py), int2(0, 0), lim);
            int2 pp = clamp(p + mv + int2(px, py), int2(0, 0), lim);
            float2 c = gTex0.Load(int3(pc, 0)).xy;
            float2 r = gTex1.Load(int3(pp, 0)).xy;
            float w = (hasDepth != 0) ? (1.0 / (1.0 + abs(c.y - curD) * 40.0)) : 1.0;
            cost += abs(c.x - r.x) * w;
            if (hasDepth != 0) cost += abs(c.y - r.y) * depthWeight * w;
        }
    }
    return cost;
}

[numthreads(8, 8, 1)]
void CSOFMatch(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstW || id.y >= dstH) return;
    if (firstFrame != 0) {
        gOut[id.xy] = float2(0.0, 0.0);
        return;
    }

    int2 p   = int2(id.xy);
    int2 lim = int2(int(dstW) - 1, int(dstH) - 1);
    float curD = (hasDepth != 0) ? gTex0.Load(int3(p, 0)).y : 0.0;

    float2 coarse = float2(0.0, 0.0);
    if (hasCoarse != 0) {
        float2 cf = (float2(id.xy) + 0.5) * float2(float(srcW) / float(dstW), float(srcH) / float(dstH)) - 0.5;
        int2 cp0 = int2(floor(cf));
        float2 fr = saturate(cf - float2(cp0));
        int2 clim = int2(int(srcW) - 1, int(srcH) - 1);
        float2 v00 = gTex2.Load(int3(clamp(cp0 + int2(0, 0), int2(0, 0), clim), 0)).xy;
        float2 v10 = gTex2.Load(int3(clamp(cp0 + int2(1, 0), int2(0, 0), clim), 0)).xy;
        float2 v01 = gTex2.Load(int3(clamp(cp0 + int2(0, 1), int2(0, 0), clim), 0)).xy;
        float2 v11 = gTex2.Load(int3(clamp(cp0 + int2(1, 1), int2(0, 0), clim), 0)).xy;
        coarse = lerp(lerp(v00, v10, fr.x), lerp(v01, v11, fr.x), fr.y) * float2(scaleX, scaleY);
    }

    int2 c0 = int2(round(coarse));
    int R = clamp(searchRadius, 1, 3);
    bool use5 = (hasCoarse == 0);

    int2 bestOff = int2(0, 0);
    float bestCost = 1e30;
    for (int oy = -R; oy <= R; ++oy) {
        for (int ox = -R; ox <= R; ++ox) {
            int2 cand = c0 + int2(ox, oy);
            float reg = 0.002 * (abs(float(ox)) + abs(float(oy)));
            float cost = (use5 ? PatchCost5(p, cand, lim, curD) : PatchCost3(p, cand, lim, curD)) + reg;
            if (cost < bestCost) {
                bestCost = cost;
                bestOff = int2(ox, oy);
            }
        }
    }

    int2 bestCand = c0 + bestOff;
    float cM = use5 ? PatchCost5(p, bestCand, lim, curD) : PatchCost3(p, bestCand, lim, curD);
    float cL = use5 ? PatchCost5(p, bestCand + int2(-1, 0), lim, curD) : PatchCost3(p, bestCand + int2(-1, 0), lim, curD);
    float cR = use5 ? PatchCost5(p, bestCand + int2( 1, 0), lim, curD) : PatchCost3(p, bestCand + int2( 1, 0), lim, curD);
    float cU = use5 ? PatchCost5(p, bestCand + int2( 0,-1), lim, curD) : PatchCost3(p, bestCand + int2( 0,-1), lim, curD);
    float cD = use5 ? PatchCost5(p, bestCand + int2( 0, 1), lim, curD) : PatchCost3(p, bestCand + int2( 0, 1), lim, curD);

    float denX = cL - 2.0 * cM + cR;
    float denY = cU - 2.0 * cM + cD;
    float subX = (denX > 1e-4) ? clamp(0.5 * (cL - cR) / denX, -0.5, 0.5) : 0.0;
    float subY = (denY > 1e-4) ? clamp(0.5 * (cU - cD) / denY, -0.5, 0.5) : 0.0;

    gOut[id.xy] = float2(bestCand) + float2(subX, subY);
}

void SortPair(inout float a, inout float b) {
    float lo = min(a, b);
    float hi = max(a, b);
    a = lo; b = hi;
}

float Median9(float v[9]) {
    SortPair(v[1], v[2]); SortPair(v[4], v[5]); SortPair(v[7], v[8]);
    SortPair(v[0], v[1]); SortPair(v[3], v[4]); SortPair(v[6], v[7]);
    SortPair(v[1], v[2]); SortPair(v[4], v[5]); SortPair(v[7], v[8]);
    SortPair(v[0], v[3]); SortPair(v[5], v[8]); SortPair(v[4], v[7]);
    SortPair(v[3], v[6]); SortPair(v[1], v[4]); SortPair(v[2], v[5]);
    SortPair(v[4], v[7]); SortPair(v[4], v[2]); SortPair(v[6], v[4]);
    SortPair(v[4], v[2]);
    return v[4];
}

[numthreads(8, 8, 1)]
void CSOFSmooth(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstW || id.y >= dstH) return;
    int2 p = int2(id.xy);
    int2 lim = int2(int(dstW) - 1, int(dstH) - 1);
    float2 cLD = gTex1.Load(int3(p, 0)).xy;

    float vx[9], vy[9];
    float2 nFlow[9];
    float  nW[9];
    int k = 0;
    [unroll] for (int oy = -1; oy <= 1; ++oy) {
        [unroll] for (int ox = -1; ox <= 1; ++ox) {
            int2 q = clamp(p + int2(ox, oy), int2(0, 0), lim);
            float2 nf = gTex0.Load(int3(q, 0)).xy;
            float2 nLD = gTex1.Load(int3(q, 0)).xy;
            float w = exp(-abs(nLD.x - cLD.x) * 8.0);
            if (hasDepth != 0) w *= exp(-abs(nLD.y - cLD.y) * 40.0);
            if (ox == 0 && oy == 0) w *= 1.5;
            vx[k] = nf.x; vy[k] = nf.y;
            nFlow[k] = nf; nW[k] = w;
            k++;
        }
    }

    float2 med = float2(Median9(vx), Median9(vy));
    float2 acc = float2(0.0, 0.0);
    float wSum = 0.0;
    [unroll] for (int i = 0; i < 9; ++i) {
        float dist = length(nFlow[i] - med);
        float rw = nW[i] * exp(-dist * 1.5);
        acc += nFlow[i] * rw;
        wSum += rw;
    }
    gOut[id.xy] = (wSum > 1e-6) ? (acc / wSum) : med;
}

[numthreads(8, 8, 1)]
void CSOFUpsample(uint3 id : SV_DispatchThreadID) {
    if (id.x >= dstW || id.y >= dstH) return;
    float2 f = (float2(id.xy) + 0.5) * float2(float(srcW) / float(dstW), float(srcH) / float(dstH)) - 0.5;
    int2 p0 = int2(floor(f));
    float2 fr = saturate(f - float2(p0));
    int2 lim = int2(int(srcW) - 1, int(srcH) - 1);

    float dFull = (hasDepth != 0) ? gTex2.Load(int3(DepthPx2(int2(id.xy)), 0)).x : 0.0;

    int2 c00 = clamp(p0 + int2(0, 0), int2(0, 0), lim);
    int2 c10 = clamp(p0 + int2(1, 0), int2(0, 0), lim);
    int2 c01 = clamp(p0 + int2(0, 1), int2(0, 0), lim);
    int2 c11 = clamp(p0 + int2(1, 1), int2(0, 0), lim);

    float w00 = (1.0 - fr.x) * (1.0 - fr.y);
    float w10 = fr.x * (1.0 - fr.y);
    float w01 = (1.0 - fr.x) * fr.y;
    float w11 = fr.x * fr.y;

    if (hasDepth != 0) {
        w00 /= (1e-3 + abs(dFull - gTex1.Load(int3(c00, 0)).y));
        w10 /= (1e-3 + abs(dFull - gTex1.Load(int3(c10, 0)).y));
        w01 /= (1e-3 + abs(dFull - gTex1.Load(int3(c01, 0)).y));
        w11 /= (1e-3 + abs(dFull - gTex1.Load(int3(c11, 0)).y));
    }

    float2 mv = gTex0.Load(int3(c00, 0)).xy * w00 +
                gTex0.Load(int3(c10, 0)).xy * w10 +
                gTex0.Load(int3(c01, 0)).xy * w01 +
                gTex0.Load(int3(c11, 0)).xy * w11;
    float wSum = w00 + w10 + w01 + w11;
    mv = (wSum > 1e-6) ? (mv / wSum) : float2(0.0, 0.0);
    gOut[id.xy] = mv * float2(scaleX, scaleY);
}
