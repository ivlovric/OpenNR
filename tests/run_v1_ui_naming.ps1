. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_v1_ui_naming.ps1
$ErrorActionPreference = 'Continue'
# Regression [v1-release 2026-12-27]: CPU-only unit test for OpenNR Plugin v1 UI, naming, style, and release docs.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'v1_ui_naming')
New-Item -ItemType Directory -Force $out | Out-Null
$vc = Join-Path $OpenNRRepo 'tools\opennr_vcvars.bat'
$bat = "@echo off`r`ncall `"$vc`" >nul`r`ncd /d `"$out`"`r`ncl /nologo /O2 /EHsc /std:c++20 /I`"$repo\src`" `"$repo\tests\v1_ui_naming_test.cpp`" /Fe:v1_ui_naming_test.exe`r`n"
[IO.File]::WriteAllText("$out\build.bat", $bat)
Remove-Item "$out\v1_ui_naming_test.exe" -ErrorAction SilentlyContinue
cmd /c "$out\build.bat"
if (-not (Test-Path "$out\v1_ui_naming_test.exe")) { "V1_UI_NAMING FAIL: build failed"; exit 1 }
& "$out\v1_ui_naming_test.exe" $repo
exit $LASTEXITCODE
