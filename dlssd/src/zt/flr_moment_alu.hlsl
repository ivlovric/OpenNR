// FLR moment pass, ALU fallback: cs_6_0 FP32 TGSM, or cs_6_6 -DUSE_FP16 (FP16 TGSM storage + FP16 products, FP32 accumulate). -DFUSED: + per-cell solve.
#include "flr_common.hlsli"
#include "flr_moment_io.hlsli"
groupshared real Xs[256 * NCOL];
[numthreads(256, 1, 1)]
void CSMain(uint gi : SV_GroupIndex, uint3 gid : SV_GroupID)
{
    uint2 pix; bool valid; PixelOf(gi, gid.xy, pix, valid);
    float x[NCOL]; LoadPix(pix, valid, x);
    [unroll] for (uint i = 0; i < NCOL; ++i) Xs[gi * NCOL + i] = (real)x[i];
    for (uint z = gi; z < NC * NMS * 4; z += 256) Msum[z] = 0;
    GroupMemoryBarrierWithGroupSync();
    for (uint t = gi; t < NC * NMOM; t += 256)
    {
        uint c = t / NMOM, m = t % NMOM, a, b; Decode(m, a, b);
        float s = 0; uint base = c * SS * SS;
        [loop] for (uint p = 0; p < SS * SS; ++p) s += float(Xs[(base + p) * NCOL + a] * Xs[(base + p) * NCOL + b]);
        Msum[c * NMS * 4 + m] = s * (1.0 / (SS * SS));
    }
    WriteCells(gi, gid.xy);
}
