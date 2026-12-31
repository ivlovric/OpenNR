// Game RR inputs -> canonical denoiser inputs (render resolution). cs_6_0.
// colour RGBA16F (NaN/neg cleaned, clamped), albedo = sat(diffuse+specular) or 0.5, normal (unit, xyz) + view depth R32F, MV in pixels (prev = cur + mv) + valid flag.
#include "common.hlsli"
Texture2D<float4> Col  : register(t0);
Texture2D<float4> Diff : register(t1);
Texture2D<float4> Spec : register(t2);
Texture2D<float4> Nrm  : register(t3);
Texture2D<float4> Dep  : register(t4);
Texture2D<float4> MV   : register(t5);
RWTexture2D<float4> uCol : register(u0);
RWTexture2D<float4> uAlb : register(u1);
RWTexture2D<float4> uNrm : register(u2);
RWTexture2D<float>  uZ   : register(u3);
RWTexture2D<float4> uMV  : register(u4);
float LinZ(float d) { return gInv != 0 ? 1.0 / max(d, 1e-8) : 1.0 / max(1.0 - d, 1e-8); }
float ZofD(float d) { if (gHasCam == 0) return LinZ(d); float dd = d - gA; if (abs(dd) < 1e-12) dd = 1e-12; float z = gB / dd; return (z > 0 && z < 1e9) ? z : 1e9; }
[numthreads(8, 8, 1)]
void CSMain(uint3 id : SV_DispatchThreadID)
{
    if (any(id.xy >= gDim)) return;
    int3 p = int3(id.xy, 0);
    float4 c = Col.Load(p);
    if (any(isnan(c)) || any(isinf(c))) c = float4(0, 0, 0, 1);
    c.rgb = clamp(c.rgb, 0.0, ZT_HMAX);
    float3 a = 0;
    if (gHasDiff != 0) a += Diff.Load(p).rgb;
    if (gHasSpec != 0) a += Spec.Load(p).rgb;
    a = (gHasDiff | gHasSpec) != 0 ? saturate(a) : float3(0.5, 0.5, 0.5);
    if (any(isnan(a))) a = float3(0.5, 0.5, 0.5);
    float3 n = float3(0, 0, 1);
    if (gNrmKind != 0) { float3 t = Nrm.Load(p).xyz; if (gNrmKind == 2) t = t * 2.0 - 1.0; if (dot(t, t) > 1e-6 && !any(isnan(t))) n = normalize(t); }
    float z = gHasDep != 0 ? ZofD(Dep.Load(p).x) : 1.0;
    float2 mv = gHasMV != 0 ? MV.Load(p).xy * float2(gMvx, gMvy) : float2(0, 0);
    if (any(isnan(mv)) || any(abs(mv) > 1e5)) mv = 0;
    uCol[id.xy] = c;
    uAlb[id.xy] = float4(a, 1);
    uNrm[id.xy] = float4(n, 0);
    uZ[id.xy] = z;
    uMV[id.xy] = float4(mv, 1.0, 0);
}

