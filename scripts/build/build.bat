@echo off
rem Builds this repository (OpenNR.dll + OpenNR_dlssd.dll) with the vendored dependencies in deps/.
setlocal
call "%~dp0..\..\tools\opennr_env.bat"
call "%~dp0..\..\tools\opennr_vcvars.bat" || exit /b 1
set "B=%~1"
if "%B%"=="" set "B=%OPENNR_ROOT%\build"
cmake -S "%OPENNR_ROOT%" -B "%B%" -G "Visual Studio 17 2022" -A x64 || exit /b 1
cmake --build "%B%" --config Release -- /m:4 || exit /b 1
echo BUILD_OK
