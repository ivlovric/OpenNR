. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
$ErrorActionPreference = 'Continue'
# Regression runner: Diffuser presets 480p (mode 4) and 360p (mode 5) on the live game path.
# Usage: powershell -File tests/run_diff_res_low.ps1
#   OPENNR_RESLOW_PKG  Diffuser package folder (required). Uses the GPU. Aborts if a game is running.
# Builds tests/diffuser_game_path.cpp from the current sources into $OpenNRTmp\reslow and checks dims + outputs.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$games = Get-Process | Where-Object { $_.ProcessName -match 'Hellblade|Prey|Cyberpunk|AmidEvil|BrightMemory|requiem' }
if ($games) { "GAME RUNNING - abort"; exit 2 }
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'reslow')
New-Item -ItemType Directory -Force $out | Out-Null
if (-not (Test-Path "$out\D3D12\D3D12Core.dll")) { New-Item -ItemType Directory -Force "$out\D3D12" | Out-Null; Copy-Item (Join-Path $OpenNRRepo 'deps\agility\bin\x64\D3D12Core.dll') "$out\D3D12\" }
cmd /c 'call "'$repo'\tools\opennr_vcvars.bat" >nul && cd /d "'$repo'\tests" && cl /nologo /O2 /EHsc /std:c++20 /I..\src diffuser_game_path.cpp /Fe:'$out'\game_path.exe /Fo:'$out'\game_path.obj /link d3d12.lib dxgi.lib' | Out-Null
if (-not (Test-Path "$out\game_path.exe")) { "harness build failed"; exit 1 }
foreach ($s in @(@(854,480), @(1920,1080))) { Copy-Item "$OpenNRTmp\game_path_in_$($s[0])x$($s[1])_X.f32" "$out\in_$($s[0])x$($s[1])_X.f32" -Force; Copy-Item "$OpenNRTmp\game_path_in_$($s[0])x$($s[1])_D.f32" "$out\in_$($s[0])x$($s[1])_D.f32" -Force }
python -c "import numpy as np; from PIL import Image; X=np.fromfile(r'$OpenNRTmp\game_path_in_960x540_X.f32',np.float32).reshape(3,540,960); D=np.fromfile(r'$OpenNRTmp\game_path_in_960x540_D.f32',np.float32).reshape(540,960); r=lambda a: np.asarray(Image.fromarray(a.astype(np.float32), mode='F').resize((640,360), Image.BILINEAR), np.float32); np.stack([r(c) for c in X]).astype(np.float32).tofile(r'$OpenNRTmp\reslow\in_640x360_X.f32'); r(D).astype(np.float32).tofile(r'$OpenNRTmp\reslow\in_640x360_D.f32')"
if (-not $env:OPENNR_RESLOW_PKG) { 'Set OPENNR_RESLOW_PKG to a Diffuser package folder'; exit 2 }; $env:OPENNR_DIFF_PKG = $env:OPENNR_RESLOW_PKG; 'pkg ' + $env:OPENNR_DIFF_PKG
Remove-Item Env:OPENNR_DIFFUSER_LEGACY_XMX -ErrorAction SilentlyContinue
Push-Location $out
$log = @()
foreach ($c in @(@(4,854,480), @(5,640,360), @(4,1920,1080), @(5,1920,1080), @(2,854,480))) {
  foreach ($dl in 1, 0) {
    $tag = if ($dl) { 'd' } else { 'f' }
    Copy-Item "$out\in_$($c[1])x$($c[2])_X.f32" "$OpenNRTmp\game_path_in_$($c[1])x$($c[2])_X.f32" -Force
    Copy-Item "$out\in_$($c[1])x$($c[2])_D.f32" "$OpenNRTmp\game_path_in_$($c[1])x$($c[2])_D.f32" -Force
    $r = & "$out\game_path.exe" $c[1] $c[2] $dl "$out\m$($c[0])_$($c[1])x$($c[2])_$tag.f32" 0 $c[0] 2>&1 | ForEach-Object { "$_" }
    $line = "m$($c[0]) src $($c[1])x$($c[2]) delta=$dl exit=$LASTEXITCODE :: " + (($r | Where-Object { $_ -match 'res |DONE|FAIL|removed' }) -join ' | ')
    $log += $line; $line
  }
}
Pop-Location
$log | Set-Content "$out\run.log"
Remove-Item Env:OPENNR_DIFF_PKG -ErrorAction SilentlyContinue
python "$repo\tests\check_diff_res_low.py" --gpu $out
exit $LASTEXITCODE
