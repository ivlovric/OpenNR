@echo off
setlocal
call "%~dp0..\..\tools\opennr_env.bat"
call "%~dp0..\..\tools\opennr_vcvars.bat" || exit /b 1
set OUT=%1
if "%OUT%"=="" set OUT=%OPENNR_TMP%\opennr_bench_out
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OUT%\D3D12" mkdir "%OUT%\D3D12"
cd /d %~dp0
cl /nologo /O2 /EHsc /std:c++20 /MT /I"%OPENNR_ROOT%\deps\agility\include" /I"%OPENNR_ROOT%\src" /I. opennr_bench.cpp /Fe:"%OUT%\OpenNR_Bench.exe" /Fo%OPENNR_TMP%\opennr_bench_ /link d3d12.lib dxgi.lib shell32.lib || exit /b 1
copy /y "%OPENNR_ROOT%\deps\agility\bin\x64\D3D12Core.dll" "%OUT%\D3D12\D3D12Core.dll" >nul || exit /b 1
echo OPENNR_BENCH_BUILD_OK: %OUT%\OpenNR_Bench.exe

