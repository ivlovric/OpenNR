@echo off
rem Builds a complete OpenNR_Bench package: OpenNR_Bench.exe, the shader bundle and the OpenNR Enhancer kernels.
rem Usage: bench\build_bench_package.bat [output-directory]
rem   output-directory defaults to <repo>\tmp\OpenNR_Bench
rem Requires Visual Studio 2022 with the C++ x64 tools and a DirectX Shader Compiler (dxc.exe 1.10 or newer).
rem The Diffuser shaders come from src\diffuser_shaders; the Enhancer kernels are copied from models\linalg\enhancer_v1.
rem No GPU is used.
setlocal
call "%~dp0..\tools\opennr_env.bat"
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%OPENNR_TMP%\OpenNR_Bench"
for %%F in ("%OUT%") do set "OUT=%%~fF"
set "SD=%OPENNR_ROOT%\src\diffuser_shaders"
set "ENH=%OPENNR_ROOT%\models\linalg\enhancer_v1"
if not defined DXC (echo ERROR: dxc.exe was not found. Install the Windows SDK or set DXC. & exit /b 1)
if not exist "%ENH%\cso_m16" (echo ERROR: %ENH% is missing. & exit /b 1)

call "%~dp0build_bench.bat" "%OUT%" || exit /b 1
call "%OPENNR_ROOT%\scripts\build\build_diffuser_shaders.bat" "%OUT%\cso_bundle" || exit /b 1

echo Compiling the additional benchmark shaders...
set "C=%OUT%\cso_bundle\cso"
for %%S in (linear_w8a8_portable linear_w4a8_portable flash_attn_bq128_portable flash_attn_bq128_i8_portable conv2d_sm610_portable vae_mid_attn_sm610_portable) do (
  move /y "%OUT%\cso_bundle\%%S.cso" "%C%\%%S.cso" >nul || exit /b 1
)
for %%S in (linear_w8a8_nv_m32_128x128_bk64_sb linear_w8a8_nv_m32_64x128_db linear_w8a8_nv_m16_128x128_db linear_w8a8_nv_m16_64x128_db linear_w8a8_nv_m16_directB linear_w4a8_nv_m16_128x128_db linear_w4a8_nv_m16_64x128_db conv2d_sm610_nv_32x4 conv2d_sm610_fp16_64x16_directb flash_attn_i8_nv_bq64 flash_attn_f16_nv_bq64) do (
  "%DXC%" -T cs_6_10 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" %DXC_INC_FLAG% "%SD%\%%S.hlsl" -Fo "%C%\%%S.cso" || exit /b 1
)
for %%S in (swiglu_vec4_2d swiglu_vec4_unroll2) do (
  "%DXC%" -T cs_6_2 -E CSMain -HV 2021 -enable-16bit-types -I "%SD%" "%SD%\%%S.hlsl" -Fo "%OUT%\cso_bundle\cso_cs62\%%S.cso" || exit /b 1
)

echo Copying the OpenNR Enhancer kernels...
set "K=%OUT%\kernels\enhancer"
for %%D in (cso cso_cs62 cso_m16) do if not exist "%K%\%%D" mkdir "%K%\%%D"
for %%B in (01_E0_0 03_E1_0 06_E2_0 11_E3_0 16_B_0_p1 41_D0_a) do (
  copy /y "%ENH%\cso\%%B_linalg.cso" "%K%\cso\%%B_linalg.cso" >nul || exit /b 1
  copy /y "%ENH%\cso_cs62\%%B_plain.cso" "%K%\cso_cs62\%%B_plain.cso" >nul || exit /b 1
)
xcopy /y /q /i "%ENH%\cso_m16\*" "%K%\cso_m16\" >nul || exit /b 1

copy /y "%~dp0README.md" "%OUT%\README.md" >nul || exit /b 1
copy /y "%~dp0report.schema.json" "%OUT%\report.schema.json" >nul || exit /b 1
if not exist "%OUT%\.github\ISSUE_TEMPLATE" mkdir "%OUT%\.github\ISSUE_TEMPLATE"
copy /y "%OPENNR_ROOT%\.github\ISSUE_TEMPLATE\bench_report.yml" "%OUT%\.github\ISSUE_TEMPLATE\bench_report.yml" >nul || exit /b 1
echo OPENNR_BENCH_PACKAGE_OK: %OUT%
