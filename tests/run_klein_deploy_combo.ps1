. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')

$ErrorActionPreference = 'Continue'
# Regression: game-path harness built from current engine sources, using package cso folders.
# Legacy 4D+8S with fixed dit_io.cso must match the rolled-back engine.
# Base 5D+20S with fixed dit_io.cso must match the PyTorch reference.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$games = Get-Process | Where-Object { $_.ProcessName -match 'Hellblade|Prey|Cyberpunk|BrightMemory|re9|Resident|Hogwarts' }
if ($games) { 'GAME RUNNING - abort'; exit 2 }
$repo = Split-Path -Parent $PSScriptRoot
$W = (Join-Path $OpenNRTmp 'kf2')
if (-not (Test-Path "$W\game_path_old.exe")) { 'missing old harness'; exit 1 }
cmd /c "call `"$repo\tools\opennr_vcvars.bat`" >nul && cd /d $W && cl /nologo /O2 /EHsc /std:c++20 /I$repo\src game_path_style.cpp /Fe:game_path_gate.exe /Fo:gp_gate.obj /link d3d12.lib dxgi.lib" | Out-Null
if (-not (Test-Path "$W\game_path_gate.exe")) { 'harness build failed'; exit 1 }
Push-Location $W
$env:OPENNR_DIFF_PKG = "$W\pk_4d8s_old\"
& "$W\game_path_old.exe" 1280 720 0 "$W\out\G_4d8s_old_720.f32" 0 2 | Out-Null
& "$W\game_path_old.exe" 1280 720 1 "$W\out\K_4d8s_old_720_delta.f32" 0 2 | Out-Null
$env:OPENNR_DIFF_PKG = "$W\pk_4d8s_fix\"
Remove-Item Env:OPENNR_DIFF_STYLE -ErrorAction SilentlyContinue
& "$W\game_path_gate.exe" 1280 720 0 "$W\out\Q_4d8s_gate_fixcso_720.f32" 0 2 | Out-Null
& "$W\game_path_gate.exe" 1280 720 1 "$W\out\U_4d8s_gate_delta_720.f32" 0 2 | Out-Null
$env:OPENNR_DIFF_PKG = "$W\pk_base_fix\"
$env:OPENNR_DIFF_STYLE = '5'
& "$W\game_path_gate.exe" 1024 576 0 "$W\out\S_base_gate_realistic.f32" 0 3 | Out-Null
Remove-Item Env:OPENNR_DIFF_STYLE -ErrorAction SilentlyContinue
Remove-Item Env:OPENNR_DIFF_PKG -ErrorAction SilentlyContinue
Pop-Location
& python "$repo\tests\check_klein_deploy_combo.py"
exit $LASTEXITCODE
