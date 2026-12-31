# Phase 1 offline capture smoke (synthetic scene, no game). Light GPU use (640x360, ~5 s). Refuses to run while a game runs.
$ErrorActionPreference = 'Stop'
$games = Get-Process | ? { $_.Name -ne 'LosslessScaling' -and ($_.Path -like '*steamapps\common*' -or $_.Path -like '*Epic Games*' -or $_.Name -match 'DOOMTheDarkAges|Cyberpunk2077|Returnal|Hellblade') }
if ($games) { "ABORT: game running: $($games.Name -join ', ')"; exit 10 }
$ram = (Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB; $disk = (Get-PSDrive -Name ([IO.Path]::GetPathRoot($PSScriptRoot).TrimEnd('\:'))).Free / 1GB
if ($ram -lt 4 -or $disk -lt 5) { "ABORT: RAM $ram GB / disk $disk GB"; exit 11 }
$repo = $PSScriptRoot; $b = if ($env:OPENNR_BUILD_DIR) { $env:OPENNR_BUILD_DIR } else { Join-Path $repo 'build' }; $cfg = if ($env:OPENNR_BUILD_CONFIG) { $env:OPENNR_BUILD_CONFIG } else { 'Release' }; $st = "$b\capsmoke"; $out = "$b\capsmoke_out"
New-Item -ItemType Directory -Force "$st\runtime", $out | Out-Null
Copy-Item "$b\$cfg\OpenNR.dll" $st -Force
if ($env:OPENNR_RUNTIME_DIR) { Copy-Item "$env:OPENNR_RUNTIME_DIR\*" "$st\runtime" -Force }
& "$b\$cfg\opennr_capsmoke.exe" "$st\OpenNR.dll" $out 640 360 90 | Tee-Object "$b\capsmoke.log"
"capsmoke exit $LASTEXITCODE"
$burst = gci "$out\opennr_capsmoke" -Directory -Filter 'burst_*' | sort LastWriteTime | select -Last 1
$pair = gci "$out\opennr_capsmoke" -Filter 'pair_*.exr' | sort LastWriteTime | select -Last 1
if (Test-Path "$repo\tools\capcheck.py") { python "$repo\tools\capcheck.py" $burst.FullName --dx 2 --dy 1 --pair $pair.FullName | Tee-Object "$b\capcheck.json"; "capcheck exit $LASTEXITCODE" } else { "capcheck skipped (tools\capcheck.py not present)" }
gc "$st\OpenNR.log" -Tail 25
