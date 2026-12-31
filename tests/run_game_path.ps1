. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Regression runner: offline live game path (Delta and Full RGB) for two Diffuser packages, plus new-vs-old XMX kernel parity.
# Usage: powershell -File tests/run_game_path.ps1
#   OPENNR_GAME_PATH_PKG_A  first Diffuser package folder (required)
#   OPENNR_GAME_PATH_PKG_B  second Diffuser package folder (required)
#   Expects the harness at $OpenNRTmp\game_path_run.exe and inputs game_path_in_<W>x<H>_X.f32 in $OpenNRTmp.
#   Uses the GPU. Aborts if a game is running. tests/check_game_path.py checks the outputs.
$ErrorActionPreference = 'Continue'
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
cd $OpenNRTmp
$games = Get-Process | Where-Object { $_.ProcessName -match 'Hellblade|Prey|Cyberpunk|AmidEvil' }
if ($games) { "GAME RUNNING - abort"; exit 2 }
Remove-Item Env:OPENNR_DIFFUSER_LEGACY_XMX -ErrorAction SilentlyContinue
if (-not $env:OPENNR_GAME_PATH_PKG_A -or -not $env:OPENNR_GAME_PATH_PKG_B) { 'Set OPENNR_GAME_PATH_PKG_A and OPENNR_GAME_PATH_PKG_B to Diffuser package folders'; exit 2 }
foreach ($mdl in @(@('pkg_a', $env:OPENNR_GAME_PATH_PKG_A), @('pkg_b', $env:OPENNR_GAME_PATH_PKG_B))) {
  $env:OPENNR_DIFF_PKG = $mdl[1]
  foreach ($c in @(@(854,480,2), @(1366,768,1), @(960,540,2), @(960,540,3), @(1920,1080,0))) {
    foreach ($d in 1, 0) {
      $o = "$OpenNRTmp\game_path_reg_$($mdl[0])_$($c[0])x$($c[1])_m$($c[2])_" + $(if ($d) { 'd' } else { 'f' }) + ".f32"
      $r = & $OpenNRTmp\game_path_run.exe $c[0] $c[1] $d $o 0 $c[2] 2>&1 | ForEach-Object { "$_" }
      "$($mdl[0]) $($c[0])x$($c[1]) m$($c[2]) delta=$d exit=$LASTEXITCODE :: " + (($r | Where-Object { $_ -match 'DONE|FAIL|loaded|res ' }) -join ' | ')
    }
  }
}
# New-vs-old XMX kernel output parity on the real game path (second package at 960x540 Full RGB)
$env:OPENNR_DIFF_PKG = $env:OPENNR_GAME_PATH_PKG_B
$env:OPENNR_DIFFUSER_LEGACY_XMX = '1'
$o_leg = "$OpenNRTmp\game_path_reg_pkg_b_960x540_m2_f_legacy.f32"
$r_leg = & $OpenNRTmp\game_path_run.exe 960 540 0 $o_leg 0 2 2>&1 | ForEach-Object { "$_" }
"pkg_b_legacy 960x540 m2 delta=0 exit=$LASTEXITCODE :: " + (($r_leg | Where-Object { $_ -match 'DONE|FAIL|loaded|res ' }) -join ' | ')
Remove-Item Env:OPENNR_DIFFUSER_LEGACY_XMX -ErrorAction SilentlyContinue
Remove-Item Env:OPENNR_DIFF_PKG -ErrorAction SilentlyContinue
"REG_GAME_DONE"
