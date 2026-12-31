@echo off
rem Builds OpenNR_Bench.exe (static CRT) into an output directory.
rem Usage: bench\build_bench.bat [output-directory]
rem   output-directory defaults to <repo>\tmp\opennr_bench_out
rem Requires Visual Studio 2022 with the C++ x64 tools. No GPU is used.
setlocal
call "%~dp0..\tools\opennr_env.bat"
call "%~dp0..\tools\opennr_vcvars.bat" || exit /b 1
set "OUT=%~1"
if "%OUT%"=="" set "OUT=%OPENNR_TMP%\opennr_bench_out"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OUT%\D3D12" mkdir "%OUT%\D3D12"
pushd "%~dp0"
cl /nologo /O2 /EHsc /std:c++20 /MT /I"%OPENNR_ROOT%\deps\agility\include" /I"%OPENNR_ROOT%\src" /I. opennr_bench.cpp /Fe:"%OUT%\OpenNR_Bench.exe" /Fo"%OPENNR_TMP%\opennr_bench_" /link d3d12.lib dxgi.lib shell32.lib || (popd & exit /b 1)
popd
copy /y "%OPENNR_ROOT%\deps\agility\bin\x64\D3D12Core.dll" "%OUT%\D3D12\D3D12Core.dll" >nul || exit /b 1
del /q "%OUT%\OpenNR_Bench.lib" "%OUT%\OpenNR_Bench.exp" 2>nul
echo OPENNR_BENCH_BUILD_OK: %OUT%\OpenNR_Bench.exe
