@echo off
setlocal
call "%~dp0..\..\tools\opennr_env.bat"
set "INC=%DXC_INC%"
set "SD=%OPENNR_ROOT%\src\diffuser_shaders"
set OUT=%1
if "%OUT%"=="" set OUT=%OPENNR_ROOT%\tmp\diffuser_shaders_out

if not exist "%OUT%\cso" mkdir "%OUT%\cso"
if not exist "%OUT%\cso_cs62" mkdir "%OUT%\cso_cs62"

echo [0/6] Compiling core diffuser cs_6_2 and SM 6.10 support shaders...
if not exist "%OUT%\cso" mkdir "%OUT%\cso"
if not exist "%OUT%\cso_cs62" mkdir "%OUT%\cso_cs62"
for %%F in (conv2d dit_io hist_warp taef_skip elem_ops io_prepost qknorm_rope) do (
  "%DXC%" -T cs_6_2 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\%%F.hlsl" -Fo "%OUT%\cso\%%F.cso" || exit /b 1
  copy /y "%OUT%\cso\%%F.cso" "%OUT%\cso_cs62\%%F.cso" >nul
)
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\repack_w.hlsl" -Fo "%OUT%\cso\repack_w.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\repack_w_colmaj.hlsl" -Fo "%OUT%\cso\repack_w_colmaj.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\flash_attn.hlsl" -Fo "%OUT%\cso_cs62\flash_attn.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\linear_cs62.hlsl" -Fo "%OUT%\cso_cs62\linear.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% "%SD%\linear_sm610.hlsl" -Fo "%OUT%\cso\linear.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% "%SD%\flash_attn_sm610.hlsl" -Fo "%OUT%\cso\flash_attn.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% "%SD%\flash_attn_opt12.hlsl" -Fo "%OUT%\cso\flash_attn_opt12.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% "%SD%\conv2d_sm610_c64.hlsl" -Fo "%OUT%\cso\conv2d_c64.cso" || exit /b 1
echo [1/4] Compiling SM 6.10 LinAlg Matrix W8A8 GEMM (Intel / NVIDIA / AMD)...
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\linear_w8a8_final.hlsl" -Fo "%OUT%\cso\linear_w8a8_final.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\linear_w8a8_v3_64x16_colmaj_directb.hlsl" -Fo "%OUT%\cso\linear_w8a8_v3_64x16_colmaj_directb.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_NVIDIA "%SD%\linear_w8a8_final.hlsl" -Fo "%OUT%\cso\linear_w8a8_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_AMD    "%SD%\linear_w8a8_final.hlsl" -Fo "%OUT%\cso\linear_w8a8_amd.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\quant_a.hlsl" -Fo "%OUT%\cso\quant_a.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\repack_w4.hlsl" -Fo "%OUT%\cso\repack_w4.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\linear_w4a8.hlsl" -Fo "%OUT%\cso\linear_w4a8.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_NVIDIA "%SD%\linear_w4a8.hlsl" -Fo "%OUT%\cso\linear_w4a8_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_AMD    "%SD%\linear_w4a8.hlsl" -Fo "%OUT%\cso\linear_w4a8_amd.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -DGPU_VENDOR_INTEL "%SD%\linear_w4a8_cs62.hlsl" -Fo "%OUT%\cso_cs62\linear_w4a8_cs62.cso" || exit /b 1

echo [2/4] Compiling SM 6.10 LinAlg Matrix FlashAttention-2 BQ=128 (Intel / NVIDIA / AMD)...
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\flash_attn_bq128.hlsl" -Fo "%OUT%\cso\flash_attn_bq128.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_NVIDIA "%SD%\flash_attn_bq128.hlsl" -Fo "%OUT%\cso\flash_attn_bq128_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_AMD    "%SD%\flash_attn_bq128.hlsl" -Fo "%OUT%\cso\flash_attn_bq128_amd.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\quant_qkv.hlsl" -Fo "%OUT%\cso\quant_qkv.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\quant_qkv_colv.hlsl" -Fo "%OUT%\cso\quant_qkv_colv.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\flash_attn_bq128_i8.hlsl" -Fo "%OUT%\cso\flash_attn_bq128_i8.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\flash_attn_bq64_i8_v4_gsq.hlsl" -Fo "%OUT%\cso\flash_attn_bq64_i8_v4_gsq.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\quant_qkv_focal.hlsl" -Fo "%OUT%\cso\quant_qkv_focal.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\focal_pool_kv.hlsl" -Fo "%OUT%\cso\focal_pool_kv.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -DGPU_VENDOR_INTEL  "%SD%\flash_attn_focal_i8.hlsl" -Fo "%OUT%\cso\flash_attn_focal_i8.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -DGPU_VENDOR_NVIDIA "%SD%\flash_attn_focal_i8_nvidia.hlsl" -Fo "%OUT%\cso\flash_attn_focal_i8_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\flash_attn_focal_i8_portable.hlsl" -Fo "%OUT%\cso\flash_attn_focal_i8_portable.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_NVIDIA "%SD%\flash_attn_bq128_i8.hlsl" -Fo "%OUT%\cso\flash_attn_bq128_i8_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_AMD    "%SD%\flash_attn_bq128_i8.hlsl" -Fo "%OUT%\cso\flash_attn_bq128_i8_amd.cso" || exit /b 1

echo [3/4] Compiling cs_6_2 Fallback W8A16 64x64 GEMM...
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -DGPU_VENDOR_INTEL "%SD%\linear_cs62.hlsl" -Fo "%OUT%\cso_cs62\linear_64x64.cso" || exit /b 1

echo [4/4] Compiling TemporalRGBAdapter (SM 6.10 Intel/NVIDIA/AMD + cs_6_2)...
if not exist "%OUT%\cso_temporal" mkdir "%OUT%\cso_temporal"
for %%E in (PackUnshuffleCS GnStatsCS GnApplyCS UpConcatCS ShuffleBlendCS) do (
  "%DXC%" -T cs_6_2 -E %%E -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\temporal_rgb_ops.hlsl" -Fo "%OUT%\cso_temporal\%%E.cso" || exit /b 1
)
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\temporal_rgb_conv_sm610.hlsl"      -Fo "%OUT%\cso_temporal\conv_sm610_intel.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_NVIDIA "%SD%\temporal_rgb_conv_sm610.hlsl"      -Fo "%OUT%\cso_temporal\conv_sm610_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_AMD    "%SD%\temporal_rgb_conv_sm610.hlsl"      -Fo "%OUT%\cso_temporal\conv_sm610_amd.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\temporal_rgb_conv_halo_sm610.hlsl" -Fo "%OUT%\cso_temporal\conv_halo_sm610_intel.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_NVIDIA "%SD%\temporal_rgb_conv_halo_sm610.hlsl" -Fo "%OUT%\cso_temporal\conv_halo_sm610_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_AMD    "%SD%\temporal_rgb_conv_halo_sm610.hlsl" -Fo "%OUT%\cso_temporal\conv_halo_sm610_amd.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\temporal_rgb_conv_cs62.hlsl" -Fo "%OUT%\cso_temporal\conv_cs62.cso" || exit /b 1

echo [5/5] Compiling fused ln_adaln (WaveActiveSum + W8A8 quant)...
"%DXC%" -T cs_6_2 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% "%SD%\ln_adaln.hlsl" -Fo "%OUT%\cso\ln_adaln.cso" || exit /b 1
copy /y "%OUT%\cso\ln_adaln.cso" "%OUT%\cso_cs62\ln_adaln.cso" >nul
echo [6/6] Compiling general SM 6.10 conv2d (Intel/NVIDIA/AMD) + Full VAE mid_attn...
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\conv2d_sm610.hlsl" -Fo "%OUT%\cso\conv2d_sm610.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_NVIDIA "%SD%\conv2d_sm610.hlsl" -Fo "%OUT%\cso\conv2d_sm610_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_AMD    "%SD%\conv2d_sm610.hlsl" -Fo "%OUT%\cso\conv2d_sm610_amd.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\vae_mid_attn.hlsl" -Fo "%OUT%\cso\vae_mid_attn.cso" || exit /b 1
copy /y "%OUT%\cso\vae_mid_attn.cso" "%OUT%\cso_cs62\vae_mid_attn.cso" >nul
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  "%SD%\vae_mid_attn_sm610.hlsl" -Fo "%OUT%\cso\vae_mid_attn_sm610.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_NVIDIA "%SD%\vae_mid_attn_sm610.hlsl" -Fo "%OUT%\cso\vae_mid_attn_sm610_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_AMD    "%SD%\vae_mid_attn_sm610.hlsl" -Fo "%OUT%\cso\vae_mid_attn_sm610_amd.cso" || exit /b 1
"%DXC%" -T cs_6_2  -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -DVAE_ATTN_D=256u "%SD%\vae_mid_attn.hlsl" -Fo "%OUT%\cso\vae_mid_attn_d256.cso" || exit /b 1
copy /y "%OUT%\cso\vae_mid_attn_d256.cso" "%OUT%\cso_cs62\vae_mid_attn_d256.cso" >nul
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_INTEL  -DVAE_ATTN_D=256u "%SD%\vae_mid_attn_sm610.hlsl" -Fo "%OUT%\cso\vae_mid_attn_d256_sm610.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_NVIDIA -DVAE_ATTN_D=256u "%SD%\vae_mid_attn_sm610.hlsl" -Fo "%OUT%\cso\vae_mid_attn_d256_sm610_nvidia.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% -DGPU_VENDOR_AMD    -DVAE_ATTN_D=256u "%SD%\vae_mid_attn_sm610.hlsl" -Fo "%OUT%\cso\vae_mid_attn_d256_sm610_amd.cso" || exit /b 1
echo BUILD_DIFFUSER_SHADERS_OK



rem Portable SM 6.10 shaders (Wave32, F16 16x16x16 / I8 16x32x16 / I8 32x32x32)
rem NOTE: Compile with DXC 1.10.2611.19+ WITHOUT -I deps\dxc\hlsl (uses built-in <dx/linalg.h>)
for %%S in (linear_w8a8_portable linear_w4a8_portable flash_attn_bq128_portable flash_attn_bq128_i8_portable conv2d_sm610_portable vae_mid_attn_sm610_portable) do (
    "%DXC%" -T cs_6_10 -E CSMain -HV 2021 -O3 -enable-16bit-types -DGPU_VENDOR_AMD -I "%SD%" "%SD%\%%S.hlsl" -Fo "%OUT%\%%S.cso" || exit /b 1
)
