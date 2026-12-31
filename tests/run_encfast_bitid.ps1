. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
$ErrorActionPreference = 'Continue'
# Regression runner: fast encoder convolution end-to-end bit-identity (see check_encfast_bitid.py).
# Builds the game-path harness from the current src/diffuser_engine.h into $OpenNRTmp\encfast_bitid and runs a
# full-VAE Diffuser package and a compact-VAE Diffuser package at 960x540 mode 2. Uses the GPU.
# Usage: powershell -File tests/run_encfast_bitid.ps1
#   OPENNR_ENCFAST_FULLVAE_PKG     full-VAE Diffuser package folder (required)
#   OPENNR_ENCFAST_COMPACTVAE_PKG  compact-VAE Diffuser package folder (required)
# Aborts if a game is running.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$games = Get-Process | Where-Object { $_.ProcessName -match 'Hellblade|Prey|Cyberpunk|AmidEvil|BrightMemory|requiem' }
if ($games) { "GAME RUNNING - abort"; exit 2 }
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'encfast_bitid')
New-Item -ItemType Directory -Force $out | Out-Null
if (-not (Test-Path "$out\D3D12\D3D12Core.dll")) { New-Item -ItemType Directory -Force "$out\D3D12" | Out-Null; Copy-Item (Join-Path $OpenNRRepo 'deps\agility\bin\x64\D3D12Core.dll') "$out\D3D12\" }
cmd /c "call `"$repo\tools\opennr_vcvars.bat`" >nul && cd /d $repo\tests && cl /nologo /O2 /EHsc /std:c++20 /I..\src diffuser_game_path.cpp /Fe:$out\game_path.exe /Fo$out\game_path.obj /link d3d12.lib dxgi.lib" | Out-Null
if (-not (Test-Path "$out\game_path.exe")) { "harness build failed"; exit 1 }
Push-Location $out
Remove-Item Env:OPENNR_DIFFUSER_LEGACY_XMX, Env:OPENNR_DIFFUSER_NO_ENCFAST, Env:OPENNR_DIFFUSER_ENCFAST_DEC -ErrorAction SilentlyContinue
$env:OPENNR_DIFFUSER_ENCFAST_LOG = '1'
if (-not $env:OPENNR_ENCFAST_FULLVAE_PKG -or -not $env:OPENNR_ENCFAST_COMPACTVAE_PKG) { 'Set OPENNR_ENCFAST_FULLVAE_PKG and OPENNR_ENCFAST_COMPACTVAE_PKG to Diffuser package folders'; exit 2 }
foreach ($m in @(@('fullvae', $env:OPENNR_ENCFAST_FULLVAE_PKG), @('compactvae', $env:OPENNR_ENCFAST_COMPACTVAE_PKG))) {
  $env:OPENNR_DIFF_PKG = $m[1]
  foreach ($d in 0, 1) {
    $tag = if ($d) { 'd' } else { 'f' }
    $r = & "$out\game_path.exe" 960 540 $d "$out\new_$($m[0])_960x540_m2_$tag.f32" 0 2 2>&1 | ForEach-Object { "$_" }
    "$($m[0]) delta=$d exit=$LASTEXITCODE :: " + (($r | Where-Object { $_ -match 'enc-fast|DONE|FAIL' }) -join ' | ')
  }
}
Pop-Location
Remove-Item Env:OPENNR_DIFF_PKG, Env:OPENNR_DIFFUSER_ENCFAST_LOG -ErrorAction SilentlyContinue
python "$repo\tests\check_encfast_bitid.py" $out
exit $LASTEXITCODE
