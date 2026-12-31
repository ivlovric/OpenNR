. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_capch_layout.ps1
$ErrorActionPreference = 'Continue'
# Regression [capch-layout]: headless ImGui, CPU only. Channel LED + checkbox + label must stay inside the window.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'capch_layout')
New-Item -ItemType Directory -Force $out | Out-Null
$imgui = Join-Path $repo 'deps\imgui'
$vc = Join-Path $repo 'tools\opennr_vcvars.bat'
$q = [char]34
$bat = '@echo off' + [char]13 + [char]10 + 'call ' + $q + $vc + $q + ' >nul' + [char]13 + [char]10 + 'cd /d ' + $q + $out + $q + [char]13 + [char]10 + 'cl /nologo /O2 /EHsc /std:c++17 /I ' + $q + $imgui + $q + ' ' + $q + $repo + '\tests\capch_layout_test.cpp' + $q + ' ' + $q + $imgui + '\imgui.cpp' + $q + ' ' + $q + $imgui + '\imgui_draw.cpp' + $q + ' ' + $q + $imgui + '\imgui_tables.cpp' + $q + ' ' + $q + $imgui + '\imgui_widgets.cpp' + $q + ' /Fe:capch_layout_test.exe' + [char]13 + [char]10
[IO.File]::WriteAllText("$out\build.bat", $bat)
Remove-Item "$out\capch_layout_test.exe" -ErrorAction SilentlyContinue
cmd /c "$out\build.bat"
if (-not (Test-Path "$out\capch_layout_test.exe")) { "CAPCH_LAYOUT FAIL: build failed"; exit 1 }
& "$out\capch_layout_test.exe"
if ($LASTEXITCODE -ne 0) { exit 1 }
$cap = Get-Content "$repo\src\capture_impl.h" -Raw
$a = $cap.IndexOf('auto drawChCell = [&](int i) {')
$b = $cap.IndexOf('auto drawChGroup', $a)
$cell = $cap.Substring($a, $b - $a)
if ($cell -match 'ledFn\(') { "CAPCH_LAYOUT FAIL: drawChCell still draws the LED through StatusFlags"; exit 1 }
"  ok   drawChCell draws the LED inline, not through StatusFlags"
$g = $cap.IndexOf('auto drawChGroup = [&]')
$grp = $cap.Substring($g, 900)
if ($grp -match '!ApiStatusFlags\(a\) && ImGui::GetCurrentContext\(\)') { "CAPCH_LAYOUT FAIL: channel groups still skip the two-column table when StatusFlags exists"; exit 1 }
"  ok   channel groups use the two-column table in Standalone too"
"CAPCH_LAYOUT PASS"
exit 0
