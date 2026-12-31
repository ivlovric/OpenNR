@echo off
rem build the per-dispatch profiler (copy of the engine header with opt-in timestamp hooks)
call "%~dp0..\tools\opennr_env.bat"
call "%~dp0..\tools\opennr_vcvars.bat" || exit /b 1
cd /d %~dp0
cl /nologo /O2 /EHsc /std:c++20 /I. diffuser_profile.cpp /Fe:%OPENNR_TMP%\diffuser_profile.exe /Fo%OPENNR_TMP%\diffuser_profile\prof_build_ /link d3d12.lib dxgi.lib || exit /b 1
echo PROFILE_BUILD_OK
rem run (GPU must be free): cd /d %OPENNR_TMP%  then  diffuser_profile.exe <pkgDir> <label> 10 3 %OPENNR_TMP%\diffuser_profile\prof
rem analyze:                python tests\diffuser_profile_analyze.py %OPENNR_TMP%\diffuser_profile\prof <label> ...

