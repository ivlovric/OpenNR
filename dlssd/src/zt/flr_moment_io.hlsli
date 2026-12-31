// FLR moment tile I/O: 16x16 px tile per 256-thread group, pixels ordered cell-major (SSxSS cells), so each 16-px MMA chunk lies inside one cell.
Texture2D<float4> tAcc : register(t0);
Texture2D<float4> tNrm : register(t1);
Texture2D<float> tDepth : register(t2);
Texture2D<float4> tAlb : register(t3);
#ifdef FUSED
RWTexture2DArray<float4> uPar : register(u0);
#else
RWTexture2DArray<float4> uMom : register(u0);
#endif
#define CPR (16 / SS)
#define NC (CPR * CPR)
#define CPC (SS * SS / 16)   // 16-px chunks per cell
groupshared float Msum[NC * NMS * 4];
uint2 CellXY(uint2 gid, uint c) { return gid * CPR + uint2(c % CPR, c / CPR); }
bool CellValid(uint2 cxy) { return all(cxy * SS < gDim); }
void PixelOf(uint gi, uint2 gid, out uint2 pix, out bool valid)
{
    uint c = gi / (SS * SS), k = gi % (SS * SS);
    pix = gid * 16 + uint2(c % CPR, c / CPR) * SS + uint2(k % SS, k / SS);
    valid = all(pix < gDim);
}
void LoadPix(uint2 p, bool valid, out float x[NCOL])
{
    float g[NK]; uint2 q = min(p, gDim - 1);
    Guides(tDepth[q], tNrm[q].xyz, tAlb[q].rgb, g);
    float3 y = tAcc[q].rgb;
    [unroll] for (uint i = 0; i < NK; ++i) x[i] = g[i];   // [zt] edge cells replicate the clamped border pixel (no partial-cell bias at any resolution)
    [unroll] for (uint c = 0; c < 3; ++c) x[NK + c] = y[c];
}
void WriteCells(uint gi, uint2 gid)
{
    GroupMemoryBarrierWithGroupSync();
#ifdef FUSED
    if (gi < NC)
    {
        uint2 cxy = CellXY(gid, gi);
        if (CellValid(cxy))
        {
            float mom[NMS * 4]; float par[NPS * 4];
            [unroll] for (uint m = 0; m < NMS * 4; ++m) mom[m] = Msum[gi * NMS * 4 + m];
            SolveCell(mom, par);
            [unroll] for (uint s = 0; s < NPS; ++s) uPar[uint3(cxy, s)] = float4(par[4 * s], par[4 * s + 1], par[4 * s + 2], par[4 * s + 3]);
        }
    }
#else
    for (uint t = gi; t < NC * NMS; t += 256)
    {
        uint c = t / NMS, s = t % NMS; uint2 cxy = CellXY(gid, c);
        uint b = c * NMS * 4 + s * 4;
        if (CellValid(cxy)) uMom[uint3(cxy, s)] = float4(Msum[b], Msum[b + 1], Msum[b + 2], Msum[b + 3]);
    }
#endif
}

