// OpenNR zero-training denoiser (dlssd stub): shared root constants (24 dwords, b0). Layout = bench common.hlsli + game-input fields.
cbuffer RC : register(b0)
{
    uint2 gDim;      // render width, height (any size)
    uint  gStep;     // a-trous step
    uint  gMode;     // 1 = history valid (0 = reset / first frame); a-trous: bit0 = last pass (remodulate into output)
    float gP0;
    float gP1;
    uint  gPad0;
    uint  gPad1;
    uint  gInv;      // prep: depth inverted
    uint  gHasDiff;
    uint  gHasSpec;
    uint  gNrmKind;  // 0 none, 1 signed float, 2 unorm-encoded
    uint  gHasDep;
    uint  gHasMV;
    float gMvx;      // MV.Scale.X
    float gMvy;
    float gA;        // z_view = gB / (depth - gA) when gHasCam
    float gB;
    uint  gHasCam;
    uint  gPad2;
};
typedef float  real;
typedef float2 real2;
typedef float3 real3;
typedef float4 real4;
real3 RGB2YCoCg(real3 c) { return real3(dot(c, real3(0.25, 0.5, 0.25)), dot(c, real3(0.5, 0.0, -0.5)), dot(c, real3(-0.25, 0.5, -0.25))); }
real3 YCoCg2RGB(real3 y) { return real3(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z); }
real Luma(real3 c) { return dot(c, real3(0.2126, 0.7152, 0.0722)); }
#define ZT_ALB_EPS 0.03
#define ZT_HMAX 65000.0
