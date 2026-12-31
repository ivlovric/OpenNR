. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_opennr_denoiser_weights.ps1
$ErrorActionPreference = 'Continue'
# Regression [denoiser]: CPU-only. Builds tests/opennr_denoiser_weights_test.cpp against src/opennr_denoiser_weights.h and checks
# the shipped models/denoiser/opennr_denoiser_v1.onrd, header validation, selection and built-in fallback.
# Also checks the Python exporter round-trip (tools/export_opennr_denoiser.py).
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'denoiser_weights')
Remove-Item $out -Recurse -Force -ErrorAction SilentlyContinue
New-Item -ItemType Directory -Force $out | Out-Null
$vc = Join-Path $OpenNRRepo 'tools\opennr_vcvars.bat'
$q = [char]34
$nl = [string][char]13 + [string][char]10
$bat = '@echo off' + $nl + 'call ' + $q + $vc + $q + ' >nul' + $nl + 'cd /d ' + $q + $out + $q + $nl + 'cl /nologo /O2 /EHsc /std:c++20 /I' + $q + $repo + '\src' + $q + ' ' + $q + $repo + '\tests\opennr_denoiser_weights_test.cpp' + $q + ' /Fe:denoiser_weights_test.exe' + $nl
[IO.File]::WriteAllText("$out\build.bat", $bat)
cmd /c "$out\build.bat"
if (-not (Test-Path "$out\denoiser_weights_test.exe")) { "OPENNR_DENOISER_WEIGHTS FAIL: build failed"; exit 1 }
& "$out\denoiser_weights_test.exe" $repo "$out\scratch"
if ($LASTEXITCODE -ne 0) { exit 1 }
$fail = 0
python "$repo\tools\export_opennr_denoiser.py" pack --builtin "$out\py_builtin.onrd" | Out-Null
if ((Get-FileHash "$out\py_builtin.onrd").Hash -ne (Get-FileHash "$repo\models\denoiser\opennr_denoiser_v1.onrd").Hash) { "OPENNR_DENOISER_WEIGHTS FAIL: Python exporter output differs from shipped opennr_denoiser_v1.onrd"; $fail = 1 } else { "PASS Python exporter --builtin reproduces shipped opennr_denoiser_v1.onrd" }
python "$repo\tools\export_opennr_denoiser.py" unpack "$repo\models\denoiser\opennr_denoiser_v1.onrd" "$out\payload.bin" | Out-Null
python "$repo\tools\export_opennr_denoiser.py" pack "$out\payload.bin" "$out\repacked.onrd" | Out-Null
if ((Get-FileHash "$out\repacked.onrd").Hash -ne (Get-FileHash "$repo\models\denoiser\opennr_denoiser_v1.onrd").Hash) { "OPENNR_DENOISER_WEIGHTS FAIL: unpack/pack round-trip differs"; $fail = 1 } else { "PASS Python unpack/pack round-trip" }
python "$repo\tools\export_opennr_denoiser.py" check "$out\payload.bin" 2>$null | Out-Null
if ($LASTEXITCODE -eq 0) { "OPENNR_DENOISER_WEIGHTS FAIL: checker accepted a headerless raw dump"; $fail = 1 } else { "PASS Python checker rejects headerless raw dump" }
$prov = Get-Content "$repo\src\opennr_provider.cpp" -Raw
if ($prov -notmatch 'OpenNR_DenoiserWeightsGet') { "OPENNR_DENOISER_WEIGHTS FAIL: OpenNR.dll does not export OpenNR_DenoiserWeightsGet"; $fail = 1 } else { "PASS OpenNR.dll exports OpenNR_DenoiserWeightsGet" }
Remove-Item $out -Recurse -Force -ErrorAction SilentlyContinue
if ($fail) { exit 1 }
"OPENNR_DENOISER_WEIGHTS PASS"
exit 0
