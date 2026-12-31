@echo off
setlocal
call "%~dp0..\tools\opennr_env.bat"
rem DirectML GEMM ceiling benchmark (test only). DirectML 1.15.4 headers/lib from %OPENNR_TMP%\dml\pkg.
set DML=%OPENNR_TMP%\dml\pkg
if not exist %OPENNR_TMP%\dml mkdir %OPENNR_TMP%\dml
call "%~dp0..\tools\opennr_vcvars.bat" || exit /b 1
cd /d %~dp0
cl /nologo /O2 /EHsc /std:c++20 /I "%DML%\include" dml_gemm_bench.cpp /Fe:%OPENNR_TMP%\dml\dml_gemm_bench.exe /Fo%OPENNR_TMP%\dml\dml_gemm_bench_ /link d3d12.lib dxgi.lib version.lib || exit /b 1
echo DML_GEMM_BENCH_BUILD_OK
