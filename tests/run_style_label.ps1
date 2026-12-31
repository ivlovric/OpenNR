. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_style_label.ps1
$ErrorActionPreference = 'Continue'
# Regression [stylelabel]: CPU-only. Builds tests/style_label_test.cpp against src/diffuser_style_label.h.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'style_label')
New-Item -ItemType Directory -Force $out | Out-Null
$vc = Join-Path $OpenNRRepo 'tools\opennr_vcvars.bat'
$q = [char]34
$bat = '@echo off' + [char]13 + [char]10 + 'call ' + $q + $vc + $q + ' >nul' + [char]13 + [char]10 + 'cd /d ' + $q + $out + $q + [char]13 + [char]10 + 'cl /nologo /O2 /EHsc /std:c++20 /I ' + $q + $repo + '\src' + $q + ' ' + $q + $repo + '\tests\style_label_test.cpp' + $q + ' /Fe:style_label_test.exe' + [char]13 + [char]10
[IO.File]::WriteAllText("$out\build.bat", $bat)
Remove-Item "$out\style_label_test.exe" -ErrorAction SilentlyContinue
cmd /c "$out\build.bat"
if (-not (Test-Path "$out\style_label_test.exe")) { "STYLE_LABEL FAIL: build failed"; exit 1 }
& "$out\style_label_test.exe" $repo
exit $LASTEXITCODE
