. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_status_dup.ps1
$ErrorActionPreference = 'Continue'
# Regression [statusdup]: CPU-only. Builds tests/status_dup_test.cpp with StatusContextsLocked extracted from src/opennr_provider.cpp.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'statusdup')
New-Item -ItemType Directory -Force $out | Out-Null
$src = [IO.File]::ReadAllText("$repo\src\opennr_provider.cpp")
$a = $src.IndexOf('static constexpr uint64_t kStatusActiveMs')
$b = $src.IndexOf('static bool MakeBuffer', $a)
if ($a -lt 0 -or $b -lt 0) { "STATUS_DUP FAIL: StatusContextsLocked not found in src/opennr_provider.cpp"; exit 1 }
$code = $src.Substring($a, $b - $a)
$t = [IO.File]::ReadAllText("$repo\tests\status_dup_test.cpp")
[IO.File]::WriteAllText("$out\status_dup_test_gen.cpp", $t.Replace('EXTRACTED_CODE', $code))
$vc = Join-Path $OpenNRRepo 'tools\opennr_vcvars.bat'
$bat = "@echo off`r`ncall `"$vc`" >nul`r`ncd /d `"$out`"`r`ncl /nologo /O2 /EHsc /std:c++20 status_dup_test_gen.cpp /Fe:status_dup_test.exe`r`n"
[IO.File]::WriteAllText("$out\build.bat", $bat)
Remove-Item "$out\status_dup_test.exe" -ErrorAction SilentlyContinue
cmd /c "$out\build.bat" | Out-Null
if (-not (Test-Path "$out\status_dup_test.exe")) { "STATUS_DUP FAIL: build failed"; exit 1 }
& "$out\status_dup_test.exe" $repo
exit $LASTEXITCODE
