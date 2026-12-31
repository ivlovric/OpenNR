@echo off
rem Loads the MSVC x64 build environment from the newest Visual Studio / Build Tools found by vswhere.
set "OPENNR_VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "OPENNR_VSINSTALL="
if exist "%OPENNR_VSWHERE%" for /f "usebackq delims=" %%I in (`"%OPENNR_VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "OPENNR_VSINSTALL=%%I"
if not defined OPENNR_VSINSTALL (echo ERROR: Visual Studio with the C++ x64 tools was not found & exit /b 1)
call "%OPENNR_VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
exit /b 0
