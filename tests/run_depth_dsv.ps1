. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_depth_dsv.ps1
$ErrorActionPreference = 'Continue'
# Regression [depth-dsv]: WARP software D3D11, no GPU. Checks that the Standalone depth copy reads the real depth
# even when the game still has that depth bound as a DSV, and that the old path returned zeros.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'depth_dsv')
New-Item -ItemType Directory -Force $out | Out-Null
$vc = Join-Path $repo 'tools\opennr_vcvars.bat'
$q = [char]34
$bat = '@echo off' + [char]13 + [char]10 + 'call ' + $q + $vc + $q + ' >nul' + [char]13 + [char]10 + 'cd /d ' + $q + $out + $q + [char]13 + [char]10 + 'cl /nologo /O2 /EHsc /std:c++20 /I ' + $q + $repo + '\src' + $q + ' ' + $q + $repo + '\tests\depth_dsv_test.cpp' + $q + ' /Fe:depth_dsv_test.exe /link d3d11.lib d3dcompiler.lib dxgi.lib' + [char]13 + [char]10
[IO.File]::WriteAllText("$out\build.bat", $bat)
Remove-Item "$out\depth_dsv_test.exe" -ErrorAction SilentlyContinue
cmd /c "$out\build.bat"
if (-not (Test-Path "$out\depth_dsv_test.exe")) { "DEPTH_DSV FAIL: build failed"; exit 1 }
& "$out\depth_dsv_test.exe"
if ($LASTEXITCODE -ne 0) { exit 1 }
$br = Get-Content "$repo\src\standalone\dx11_bridge.cpp" -Raw
if ($br -notmatch 'CopyDepthPlaneToSharedImpl\([^;]*true\)') { "DEPTH_DSV FAIL: dx11_bridge.cpp does not use the unbinding copy"; exit 1 }
"  ok   dx11_bridge.cpp uses the unbinding copy"
"DEPTH_DSV PASS"
exit 0
