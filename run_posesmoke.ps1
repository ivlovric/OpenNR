# [posecap 2026-12-02] pose capture smoke (synthetic, no game). Usage: run_posesmoke.ps1 -W 1920 -H 1080 -T 12 [-Tp 25]
param([int]$W=640,[int]$H=360,[double]$T=8,[double]$Tp=0,[double]$TpMs=118,[string]$Out='')
$ErrorActionPreference = 'Stop'
if (Get-Process -Name 'Cyberpunk2077*' -EA SilentlyContinue) { 'ABORT: Cyberpunk 2077 running (no GPU work while a game runs)'; exit 10 }
$ram = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB; $disk = (Get-PSDrive -Name ([IO.Path]::GetPathRoot($PSScriptRoot).TrimEnd('\:'))).Free / 1GB
if ($ram -lt 6 -or $disk -lt 12) { "ABORT: RAM $([int]$ram) GB / disk $([int]$disk) GB"; exit 11 }
$repo = $PSScriptRoot; $b = if ($env:OPENNR_BUILD_DIR) { $env:OPENNR_BUILD_DIR } else { Join-Path $repo 'build' }; $cfg = if ($env:OPENNR_BUILD_CONFIG) { $env:OPENNR_BUILD_CONFIG } else { 'Release' }; $st = Join-Path $repo 'tmp\posesmoke_stage'; if (-not $Out) { $Out = Join-Path $repo 'tmp\posesmoke_out' }
New-Item -ItemType Directory -Force $st, $Out | Out-Null
Copy-Item "$b\$cfg\OpenNR.dll","$b\$cfg\sl.interposer.dll","$b\$cfg\opennr_posesmoke.exe" $st -Force
New-Item -ItemType Directory -Force "$st\runtime" | Out-Null; if ($env:OPENNR_RUNTIME_DIR) { Copy-Item "$env:OPENNR_RUNTIME_DIR\*" "$st\runtime" -Force }
$exe = "$st\opennr_posesmoke.exe"; $dll = "$st\OpenNR.dll"; $log = "$Out\smoke_${W}x${H}.log"; '' | Set-Content $log
function Run($mode, $tt, $arg) { $o = & $exe $dll $Out $mode $W $H $tt $arg 2>&1; $o | Add-Content $log; $j = $o | ? { $_ -match '"burst_dir"' } | select -Last 1; if (!$j) { "FAIL $mode"; $o | select -Last 5; exit 20 }; ($j | ConvertFrom-Json).burst_dir }
$env:OPENNR_CAP_POSEREF = 'off'
$pt = Run 'pt' $T 0; "pt  -> $pt"
$env:OPENNR_CAP_POSEREF = $pt
$rt = Run 'rt' $T 0.0037; "rt  -> $rt"
Remove-Item Env:OPENNR_CAP_POSEREF
$rt2 = Run 'rt' $T 0.0071; "rt2 -> $rt2 (auto ref, multi-run)"
$lat = Run 'lat' 1.5 0; "lat -> $lat"
if ($Tp -gt 0) { $env:OPENNR_CAP_POSEREF = 'off'; $tpDir = Run 'tp' $Tp $TpMs; "tp  -> $tpDir"; $tp2 = Run 'tp' $Tp 60; "tp60 -> $tp2" }
"PT=$pt"; "RT=$rt"; "RT2=$rt2"; "LAT=$lat"; if ($Tp -gt 0) { "TP=$tpDir" }


