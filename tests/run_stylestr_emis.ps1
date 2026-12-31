. (Join-Path $PSScriptRoot 'opennr_tmp.ps1')
# Usage: powershell -File tests\run_stylestr_emis.ps1
$ErrorActionPreference = 'Continue'
# Regression [stylestr + emissive]: CPU-only unit test (see stylestr_emis_test.cpp).
$env:TEMP = $OpenNRTmp; $env:TMP = $OpenNRTmp
$repo = Split-Path -Parent $PSScriptRoot
$out = (Join-Path $OpenNRTmp 'stylestr')
New-Item -ItemType Directory -Force $out | Out-Null
$eng = [IO.File]::ReadAllText("$repo\src\diffuser_engine.h")
$a = $eng.IndexOf('    static float HalfToFloat(uint16_t h) {')
$b = $eng.IndexOf('    bool SetStyle(', $a)
$hl = [IO.File]::ReadAllText("$repo\src\opennr.hlsl")
$c = $hl.IndexOf('static const float HOLO_MASK_LO')
$d = $hl.IndexOf('return maskTrust * changeTrust;', $c)
if ($a -lt 0 -or $b -lt 0 -or $c -lt 0 -or $d -lt 0) { "STYLESTR_EMIS FAIL: code not found"; exit 1 }
$d = $hl.IndexOf('}', $d) + 1
$t = [IO.File]::ReadAllText("$repo\tests\stylestr_emis_test.cpp")
$t = $t.Replace('EXTRACT_STYLE', $eng.Substring($a, $b - $a)).Replace('EXTRACT_EMIS', $hl.Substring($c, $d - $c))
[IO.File]::WriteAllText("$out\stylestr_emis_gen.cpp", $t)
$vc = Join-Path $OpenNRRepo 'tools\opennr_vcvars.bat'
$bat = "@echo off`r`ncall `"$vc`" >nul`r`ncd /d `"$out`"`r`ncl /nologo /O2 /EHsc /std:c++20 stylestr_emis_gen.cpp /Fe:stylestr_emis_test.exe`r`n"
[IO.File]::WriteAllText("$out\build.bat", $bat)
Remove-Item "$out\stylestr_emis_test.exe" -ErrorAction SilentlyContinue
cmd /c "$out\build.bat" | Out-Null
if (-not (Test-Path "$out\stylestr_emis_test.exe")) { "STYLESTR_EMIS FAIL: build failed"; exit 1 }
& "$out\stylestr_emis_test.exe" $repo
exit $LASTEXITCODE
