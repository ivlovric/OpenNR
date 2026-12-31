@echo off
setlocal
call "%~dp0..\tools\opennr_env.bat"
set "INC=%DXC_INC%"
set SD=%~dp0..\src\diffuser_shaders
set OUT=%OPENNR_TMP%\gemm_attn_bench\cso

if not exist "%OUT%" mkdir "%OUT%"
echo [1/2] Compiling repack + W8A8 GEMM SM 6.10 variants...
for %%R in (repack_w repack_w_colmaj) do (
  "%DXC%" -T cs_6_2 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\%%R.hlsl" -Fo "%OUT%\%%R.cso" || exit /b 1
)
for %%V in (linear_w8a8_final linear_w8a8_v2s_64x16_sb linear_w8a8_v3_64x16_colmaj linear_w8a8_v3_64x16_colmaj_directb linear_w8a8_v3_128x16_sb linear_w8a8_v3_128x16_colmaj) do (
  "%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -I "%INC%" -DGPU_VENDOR_INTEL "%SD%\%%V.hlsl" -Fo "%OUT%\%%V.cso" || exit /b 1
)

echo [2/2] Building %OPENNR_TMP%\gemm_bench.exe...
call "%~dp0..\tools\opennr_vcvars.bat" || exit /b 1
cd /d %~dp0
cl /nologo /O2 /EHsc /std:c++20 gemm_bench.cpp /Fe:%OPENNR_TMP%\gemm_bench.exe /Fo%OPENNR_TMP%\gemm_attn_bench\gemm_bench_ /link d3d12.lib dxgi.lib || exit /b 1
echo GEMM_BENCH_BUILD_OK
