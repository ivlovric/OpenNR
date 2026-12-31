@echo off
rem Shared tool locations for OpenNR build scripts (repo-relative, no machine-specific paths).
rem Sets OPENNR_ROOT, OPENNR_TMP (scratch, default <repo>\tmp), DXC (dxc.exe) and DXC_INC (HLSL headers with dx/linalg.h).
rem Set OPENNR_TMP, DXC or DXC_INC before calling to override.
for %%R in ("%~dp0..") do if not defined OPENNR_ROOT set "OPENNR_ROOT=%%~fR"
if not defined OPENNR_TMP set "OPENNR_TMP=%OPENNR_ROOT%\tmp"
if not exist "%OPENNR_TMP%" mkdir "%OPENNR_TMP%"
set "TEMP=%OPENNR_TMP%"
set "TMP=%OPENNR_TMP%"
if not defined DXC_INC set "DXC_INC=%OPENNR_ROOT%\deps\dxc\hlsl"
if defined DXC goto :dxc_done
for /f "delims=" %%D in ('where dxc.exe 2^>nul') do if not defined DXC set "DXC=%%D"
if defined DXC goto :dxc_done
for /f "delims=" %%V in ('dir /b /ad /o-n "%ProgramFiles(x86)%\Windows Kits\10\bin" 2^>nul') do if not defined DXC if exist "%ProgramFiles(x86)%\Windows Kits\10\bin\%%V\x64\dxc.exe" set "DXC=%ProgramFiles(x86)%\Windows Kits\10\bin\%%V\x64\dxc.exe"
:dxc_done
exit /b 0
