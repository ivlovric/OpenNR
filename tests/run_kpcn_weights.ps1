. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_kpcn_weights.ps1
$ErrorActionPreference = 'Continue'
# Regression [kpcn-ext]: CPU-only. Builds tests/kpcn_weights_test.cpp against src/kpcn_weights.h and checks
# the shipped models/denoiser/opennr_kpcn_v1.kpcn, header validation, selection and built-in fallback.
# Also checks the Python exporter round-trip (tools/export_kpcn.py).
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'kpcn_weights')
Remove-Item $out -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $out | Out-Null
$vc = Join-Path $OpenNRRepo 'tools\opennr_vcvars.bat'
$q = [char]34
$nl = [string][char]13 + [string][char]10
$bat = '@echo off' + $nl + 'call ' + $q + $vc + $q + ' >nul' + $nl + 'cd /d ' + $q + $out + $q + $nl + 'cl /nologo /O2 /EHsc /std:c++20 /I' + $q + $repo + '\src' + $q + ' ' + $q + $repo + '\tests\kpcn_weights_test.cpp' + $q + ' /Fe:kpcn_weights_test.exe' + $nl
[IO.File]::WriteAllText("$out\build.bat", $bat)
cmd /c "$out\build.bat"
if (-not (Test-Path "$out\kpcn_weights_test.exe")) { "KPCN_WEIGHTS FAIL: build failed"; exit 1 }
& "$out\kpcn_weights_test.exe" $repo "$out\scratch"
if ($LASTEXITCODE -ne 0) { exit 1 }
$fail = 0
python "$repo\tools\export_kpcn.py" pack --builtin "$out\py_builtin.kpcn" | Out-Null
if ((Get-FileHash "$out\py_builtin.kpcn").Hash -ne (Get-FileHash "$repo\models\denoiser\opennr_kpcn_v1.kpcn").Hash) { "KPCN_WEIGHTS FAIL: Python exporter output differs from shipped opennr_kpcn_v1.kpcn"; $fail = 1 } else { "PASS Python exporter --builtin reproduces shipped opennr_kpcn_v1.kpcn" }
python "$repo\tools\export_kpcn.py" unpack "$repo\models\denoiser\opennr_kpcn_v1.kpcn" "$out\payload.bin" | Out-Null
python "$repo\tools\export_kpcn.py" pack "$out\payload.bin" "$out\repacked.kpcn" | Out-Null
if ((Get-FileHash "$out\repacked.kpcn").Hash -ne (Get-FileHash "$repo\models\denoiser\opennr_kpcn_v1.kpcn").Hash) { "KPCN_WEIGHTS FAIL: unpack/pack round-trip differs"; $fail = 1 } else { "PASS Python unpack/pack round-trip" }
python "$repo\tools\export_kpcn.py" check "$out\payload.bin" 2>$null | Out-Null
if ($LASTEXITCODE -eq 0) { "KPCN_WEIGHTS FAIL: checker accepted a headerless raw dump"; $fail = 1 } else { "PASS Python checker rejects headerless raw dump" }
$prov = Get-Content "$repo\src\opennr_provider.cpp" -Raw
if ($prov -notmatch 'OpenNR_KpcnWeightsGet') { "KPCN_WEIGHTS FAIL: OpenNR.dll does not export OpenNR_KpcnWeightsGet"; $fail = 1 } else { "PASS OpenNR.dll exports OpenNR_KpcnWeightsGet" }
Remove-Item $out -Recurse -Force -ErrorAction SilentlyContinue
if ($fail) { exit 1 }
"KPCN_WEIGHTS PASS"
exit 0
