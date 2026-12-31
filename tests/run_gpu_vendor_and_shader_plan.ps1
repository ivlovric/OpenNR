# Regression [gpu-vendor-and-shader-plan]: CPU only. Builds tests/gpu_vendor_and_shader_plan_test.cpp and checks
# GPU vendor detection and the shader plan chosen for each vendor.
# Usage: powershell -File tests/run_gpu_vendor_and_shader_plan.ps1
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
$tmp = $OpenNRTmp
$exe = Join-Path $tmp 'gpu_vendor_and_shader_plan_test.exe'
$q = '"'
$cmd = 'call "' + $repo + '\tools\opennr_vcvars.bat" >nul && ' +
       'cl /nologo /EHsc /std:c++17 /I' + $q + $repo + '\src' + $q + ' ' + $q + $PSScriptRoot + '\gpu_vendor_and_shader_plan_test.cpp' + $q +
       ' /Fe:' + $q + $exe + $q + ' /Fo:' + $q + $tmp + '\gpu_vendor_test.obj' + $q + ' dxgi.lib d3d12.lib'
cmd /c $cmd
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $exe $repo
exit $LASTEXITCODE
