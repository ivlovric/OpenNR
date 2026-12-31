@echo off
setlocal
call "%~dp0..\tools\opennr_env.bat"
set "INC=%DXC_INC%"
set SD=%~dp0..\src\diffuser_shaders
set OUT=%OPENNR_TMP%\gemm_attn_bench\cso

if not exist "%OUT%" mkdir "%OUT%"
echo [1/2] Compiling FlashAttention-2 INT8 variants...
for %%Q in (quant_qkv quant_qkv_colv) do (
  "%DXC%" -T cs_6_2 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\%%Q.hlsl" -Fo "%OUT%\%%Q.cso" || exit /b 1
)
for %%V in (flash_attn_bq128_i8 flash_attn_bq128_i8_v2_32x32 flash_attn_bq128_i8_v3_directkv flash_attn_bq64_i8_v4_gsq) do (
  "%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -I "%INC%" -DGPU_VENDOR_INTEL "%SD%\%%V.hlsl" -Fo "%OUT%\%%V.cso" || exit /b 1
)

echo [2/2] Building %OPENNR_TMP%\attn_bench.exe...
call "%~dp0..\tools\opennr_vcvars.bat" || exit /b 1
cd /d %~dp0
cl /nologo /O2 /EHsc /std:c++20 attn_bench.cpp /Fe:%OPENNR_TMP%\attn_bench.exe /Fo%OPENNR_TMP%\gemm_attn_bench\attn_bench_ /link d3d12.lib dxgi.lib || exit /b 1
echo ATTN_BENCH_BUILD_OK
