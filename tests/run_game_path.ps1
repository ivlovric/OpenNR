. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
$ErrorActionPreference = 'Continue'
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
cd $OpenNRTmp
$games = Get-Process | Where-Object { $_.ProcessName -match 'Hellblade|Prey|Cyberpunk|AmidEvil' }
if ($games) { "GAME RUNNING - abort"; exit 2 }
Remove-Item Env:OPENNR_DIFFUSER_LEGACY_XMX -ErrorAction SilentlyContinue
foreach ($mdl in @(@('5d20s', (Join-Path $OpenNRRepo 'models\linalg\klein_5d20s_1step\')), @('4d8s', (Join-Path $OpenNRRepo 'models\linalg\klein_4d8s_w8a8\')))) {
  $env:OPENNR_DIFF_PKG = $mdl[1]
  foreach ($c in @(@(854,480,2), @(1366,768,1), @(960,540,2), @(960,540,3), @(1920,1080,0))) {
    foreach ($d in 1, 0) {
      $o = "$OpenNRTmp\game_path_reg_$($mdl[0])_$($c[0])x$($c[1])_m$($c[2])_" + $(if ($d) { 'd' } else { 'f' }) + ".f32"
      $r = & $OpenNRTmp\game_path_run.exe $c[0] $c[1] $d $o 0 $c[2] 2>&1 | ForEach-Object { "$_" }
      "$($mdl[0]) $($c[0])x$($c[1]) m$($c[2]) delta=$d exit=$LASTEXITCODE :: " + (($r | Where-Object { $_ -match 'DONE|FAIL|loaded|res ' }) -join ' | ')
    }
  }
}
# New-vs-old XMX kernel output parity on real game path (4D+8S at 960x540 Full RGB)
$env:OPENNR_DIFF_PKG = (Join-Path $OpenNRRepo 'models\linalg\klein_4d8s_w8a8\')
$env:OPENNR_DIFFUSER_LEGACY_XMX = '1'
$o_leg = "$OpenNRTmp\game_path_reg_4d8s_960x540_m2_f_legacy.f32"
$r_leg = & $OpenNRTmp\game_path_run.exe 960 540 0 $o_leg 0 2 2>&1 | ForEach-Object { "$_" }
"4d8s_legacy 960x540 m2 delta=0 exit=$LASTEXITCODE :: " + (($r_leg | Where-Object { $_ -match 'DONE|FAIL|loaded|res ' }) -join ' | ')
Remove-Item Env:OPENNR_DIFFUSER_LEGACY_XMX -ErrorAction SilentlyContinue
Remove-Item Env:OPENNR_DIFF_PKG -ErrorAction SilentlyContinue
"REG_GAME_DONE"
