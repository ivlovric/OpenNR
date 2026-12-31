. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_prey_depth_snapshot.ps1
$ErrorActionPreference = 'Continue'
# Regression [prey-depth-snapshot]: CPU-only. Builds tests/prey_depth_snapshot_test.cpp against
# src/standalone/depth_snapshot_policy.h and checks that a second depth clear with no draws in between
# keeps the pre-clear snapshot of the scene. Also checks the tracker source uses the new rule.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'prey_depth_snapshot')
New-Item -ItemType Directory -Force $out | Out-Null
$vc = Join-Path $repo 'tools\opennr_vcvars.bat'
$q = [char]34
$bat = '@echo off' + [char]13 + [char]10 + 'call ' + $q + $vc + $q + ' >nul' + [char]13 + [char]10 + 'cd /d ' + $q + $out + $q + [char]13 + [char]10 + 'cl /nologo /O2 /EHsc /std:c++20 /I ' + $q + $repo + '\src' + $q + ' ' + $q + $repo + '\tests\prey_depth_snapshot_test.cpp' + $q + ' /Fe:prey_depth_snapshot_test.exe' + [char]13 + [char]10
[IO.File]::WriteAllText("$out\build.bat", $bat)
Remove-Item "$out\prey_depth_snapshot_test.exe" -ErrorAction SilentlyContinue
cmd /c "$out\build.bat"
if (-not (Test-Path "$out\prey_depth_snapshot_test.exe")) { "PREY_DEPTH_SNAPSHOT FAIL: build failed"; exit 1 }
& "$out\prey_depth_snapshot_test.exe"
if ($LASTEXITCODE -ne 0) { exit 1 }
$src = ((Get-Content "$repo\src\standalone\depth_tracker.cpp") | Where-Object { $_.TrimStart() -notmatch '^//' }) -join [char]10
if ($src -match 'e\.draws >= 10 && e\.draws >= e\.drawsAtSnapshot') { "PREY_DEPTH_SNAPSHOT FAIL: old cumulative snapshot rule still in depth_tracker.cpp"; exit 1 }
if ($src -notmatch 'DepthSnapshotShouldReplace\(segDraws') { "PREY_DEPTH_SNAPSHOT FAIL: depth_tracker.cpp does not use DepthSnapshotShouldReplace"; exit 1 }
"  ok   depth_tracker.cpp uses the per-segment snapshot rule"
"PREY_DEPTH_SNAPSHOT PASS"
exit 0
