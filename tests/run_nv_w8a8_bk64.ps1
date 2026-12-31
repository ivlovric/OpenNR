# Usage: powershell -File tests/run_nv_w8a8_bk64.ps1
# Regression [nvidia-w8a8-bk64]: CPU only. Builds and runs tests/nv_w8a8_bk64_test.cpp.
# Checks NVIDIA W8A8 selection order (bk64_sb -> m32_64x128_db -> portable -> cs_6_2), tile sizes,
# real-vendor gating, shader tile/K-step/groupshared assumptions and shipped linear shapes.
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
$tmp = Join-Path $OpenNRTmp 'nv_bk64_test'
New-Item -ItemType Directory -Force $tmp | Out-Null
$exe = Join-Path $tmp 'nv_w8a8_bk64_test.exe'
$q = '"'
$cmd = 'call "' + $repo + '\tools\opennr_vcvars.bat" >nul && cl /nologo /EHsc /std:c++17 ' + $q + $PSScriptRoot + '\nv_w8a8_bk64_test.cpp' + $q + ' /Fe:' + $q + $exe + $q + ' /Fo:' + $q + $tmp + '\nv_w8a8_bk64_test.obj' + $q
cmd /c $cmd | Out-Null
if ($LASTEXITCODE -ne 0) { 'NV_W8A8_BK64 FAIL (build)'; exit 1 }
$models = $env:OPENNR_SHIPPED_LINALG
if (-not $models) { $models = Join-Path $repo 'models\linalg' }
if (Test-Path $models) { & $exe $repo $models } else { & $exe $repo }
exit $LASTEXITCODE