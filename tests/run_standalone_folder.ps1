. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_standalone_folder.ps1
$ErrorActionPreference = 'Continue'
# Regression [standalone-folder]: CPU-only. Builds tests/standalone_folder_test.cpp against src/opennr_paths.h,
# and checks the sources: no EnableExperimentalFeatures in standalone, provider uses the central data dir.
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'standalone_folder\test')
New-Item -ItemType Directory -Force $out | Out-Null
$vc = Join-Path $OpenNRRepo 'tools\opennr_vcvars.bat'
$q = [char]34
$bat = '@echo off' + [char]13 + [char]10 + 'call ' + $q + $vc + $q + ' >nul' + [char]13 + [char]10 + 'cd /d ' + $q + $out + $q + [char]13 + [char]10 + 'cl /nologo /O2 /EHsc /std:c++20 /I ' + $q + $repo + '\src' + $q + ' ' + $q + $repo + '\tests\standalone_folder_test.cpp' + $q + ' /Fe:standalone_folder_test.exe' + [char]13 + [char]10
[IO.File]::WriteAllText("$out\build.bat", $bat)
Remove-Item "$out\standalone_folder_test.exe" -ErrorAction SilentlyContinue
cmd /c "$out\build.bat"
if (-not (Test-Path "$out\standalone_folder_test.exe")) { "STANDALONE_FOLDER FAIL: build failed"; exit 1 }
& "$out\standalone_folder_test.exe"
if ($LASTEXITCODE -ne 0) { exit 1 }
$fail = 0
$sa = ((Get-Content "$repo\src\standalone\plugin_host.cpp") | Where-Object { $_.TrimStart() -notmatch '^//' }) -join [char]10
if ($sa -match 'EnableExperimentalFeatures\s*\(') { "STANDALONE_FOLDER FAIL: EnableExperimentalFeatures still called in standalone"; $fail = 1 } else { "  ok   EnableExperimentalFeatures not called in standalone" }
if ($sa -match 'D3D12_OptiScaler') { "STANDALONE_FOLDER FAIL: standalone still names D3D12_OptiScaler"; $fail = 1 } else { "  ok   standalone does not name D3D12_OptiScaler" }
$pv = Get-Content "$repo\src\opennr_provider.cpp" -Raw
if ($pv -notmatch 'g_dllDir = lay\.dataDir;') { "STANDALONE_FOLDER FAIL: provider data dir is not the central layout"; $fail = 1 } else { "  ok   provider data dir comes from onr_paths layout" }
$hits = Select-String -Path "$repo\src\opennr_provider.cpp" -Pattern 'g_dllDir\s*=\s*fs::path\(p\)'
if ($hits) { "STANDALONE_FOLDER FAIL: provider still sets g_dllDir from the module folder directly"; $fail = 1 }
if ($fail) { exit 1 }
"STANDALONE_FOLDER PASS"
exit 0
