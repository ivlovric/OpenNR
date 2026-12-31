@echo off
rem Builds the convolution micro-benchmark (tests/conv_bench.cpp) and its shaders into <repo>\tmp\conv_bench.
rem Usage: tests\build_conv_bench.bat
rem Requires Visual Studio 2022 C++ tools and dxc.exe 1.10 or newer. Building does not use the GPU.
setlocal
call "%~dp0..\tools\opennr_env.bat"
set "INC=%DXC_INC%"
set SD=%~dp0..\src\diffuser_shaders
set OUT=%OPENNR_TMP%\conv_bench\cso
if not exist "%OUT%" mkdir "%OUT%"
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -I "%INC%" -DGPU_VENDOR_INTEL "%SD%\conv2d_sm610.hlsl" -Fo "%OUT%\conv2d_sm610.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -I "%INC%" -DGPU_VENDOR_INTEL "%SD%\conv2d_sm610_fp16_directb_sametile.hlsl" -Fo "%OUT%\directb_sametile.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -I "%INC%" -DGPU_VENDOR_INTEL "%SD%\conv2d_sm610_fp16_64x16_directb.hlsl" -Fo "%OUT%\fp16_64x16_directb.cso" || exit /b 1
"%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" -I "%INC%" -DGPU_VENDOR_INTEL "%SD%\conv2d_sm610_int8_64x16_directb.hlsl" -Fo "%OUT%\int8_64x16_directb.cso" || exit /b 1
call "%~dp0..\tools\opennr_vcvars.bat" || exit /b 1
cd /d %~dp0
cl /nologo /O2 /EHsc /std:c++20 conv_bench.cpp /Fe:%OPENNR_TMP%\conv_bench\conv_bench.exe /Fo%OPENNR_TMP%\conv_bench\conv_bench.obj /link d3d12.lib dxgi.lib || exit /b 1
if not exist "%OPENNR_TMP%\conv_bench\D3D12" mkdir "%OPENNR_TMP%\conv_bench\D3D12"
copy /y "%OPENNR_ROOT%\deps\agility\bin\x64\D3D12Core.dll" "%OPENNR_TMP%\conv_bench\D3D12\" >nul || exit /b 1
echo CONV_BENCH_BUILD_OK

