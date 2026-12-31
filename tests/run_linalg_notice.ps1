. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_linalg_notice.ps1
$ErrorActionPreference = 'Continue'
# Regression [linalg-notice]: CPU-only. Builds tests/linalg_notice_test.cpp against src/linalg_notice.h.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'linalg_notice')
New-Item -ItemType Directory -Force $out | Out-Null
$vc = Join-Path $OpenNRRepo 'tools\opennr_vcvars.bat'
$q = [char]34
$bat = '@echo off' + [char]13 + [char]10 + 'call ' + $q + $vc + $q + ' >nul' + [char]13 + [char]10 + 'cd /d ' + $q + $out + $q + [char]13 + [char]10 + 'cl /nologo /O2 /EHsc /std:c++20 /I ' + $q + $repo + '\src' + $q + ' ' + $q + $repo + '\tests\linalg_notice_test.cpp' + $q + ' /Fe:linalg_notice_test.exe' + [char]13 + [char]10
[IO.File]::WriteAllText("$out\build.bat", $bat)
Remove-Item "$out\linalg_notice_test.exe" -ErrorAction SilentlyContinue
cmd /c "$out\build.bat"
if (-not (Test-Path "$out\linalg_notice_test.exe")) { "LINALG_NOTICE FAIL: build failed"; exit 1 }
& "$out\linalg_notice_test.exe" $repo
exit $LASTEXITCODE
