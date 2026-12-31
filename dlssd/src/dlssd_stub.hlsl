// OpenNR dlssd stub shaders (our own code).
// CSDump*: copy one texture (mip 0) into a float4 structured buffer for readback.
// CSBlit : bilinear render-res colour -> display-res output (fallback output path, no TAA, no denoise).
cbuffer C : register(b0)
{
    uint W;      // dump: texture width   | blit: render width
    uint H;      // dump: texture height  | blit: render height
    uint OutW;   // blit: output width
    uint OutH;   // blit: output height
    float InvTexW; // blit: 1 / colour texture width
    float InvTexH; // blit: 1 / colour texture height
    uint Pad0;
    uint Pad1;
};

#if defined(DUMP_U)
Texture2D<uint4> Src : register(t0);
#elif defined(DUMP_I)
Texture2D<int4> Src : register(t0);
#else
Texture2D<float4> Src : register(t0);
#endif

#if defined(BLIT)
RWTexture2D<float4> Out : register(u0);
SamplerState Lin : register(s0);
#else
RWStructuredBuffer<float4> Dst : register(u0);

[numthreads(8, 8, 1)]
void CSDump(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= W || id.y >= H) return;
    Dst[id.y * W + id.x] = float4(Src.Load(int3(id.xy, 0)));
}

#endif

#if defined(BLIT)
[numthreads(8, 8, 1)]
void CSBlit(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= OutW || id.y >= OutH) return;
    float2 p = (float2(id.xy) + 0.5) * float2(W, H) / float2(OutW, OutH); // render-res pixel coords
    Out[id.xy] = Src.SampleLevel(Lin, p * float2(InvTexW, InvTexH), 0);
}
#endif
