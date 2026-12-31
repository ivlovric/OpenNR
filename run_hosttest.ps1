param([string]$Exe='opennr_smoke_ctrl.exe',[string]$HostMode='1',[int]$Frames=200,[string]$St='',[string]$Pattern='host check|livecheck (D|v|delta)|failed')
# [dmlhost] offline test: waits until no game / q2rtx / python GPU job runs, then runs the smoke harness once (never kills anything)
$repo = $PSScriptRoot; $b = if ($env:OPENNR_BUILD_DIR) { $env:OPENNR_BUILD_DIR } else { Join-Path $repo 'build' }; if (-not $St) { $St = Join-Path $b 'smoke_st' }; $x = if ($env:OPENNR_SMOKE_EXE_DIR) { $env:OPENNR_SMOKE_EXE_DIR } else { $St }
$i=0; while((Get-Process | ?{$_.Name -match 'Hogwarts|q2rtx|^python'}) -and $i -lt 150){ Start-Sleep 2; $i++ }
if(Get-Process | ?{$_.Name -match 'Hogwarts|q2rtx|^python'}){ 'BUSY after wait'; exit 3 }
if((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory -lt 4GB/1KB){ 'LOW RAM'; exit 4 }
Remove-Item "$St\dmlcheck\*" -Recurse -Force -ErrorAction SilentlyContinue
$env:OPENNR_NET='opennr_enhancer_v1_linalg'; $env:OPENNR_RES='0'; $env:OPENNR_DMLCHECK_DIR="$St\dmlcheck"
if($HostMode -ne ''){ $env:OPENNR_DML_HOST=$HostMode } else { Remove-Item Env:OPENNR_DML_HOST -ErrorAction SilentlyContinue }
Remove-Item "$St\OpenNR.log" -ErrorAction SilentlyContinue
"start $(Get-Date -Format HH:mm:ss) after $($i*2) s wait: $Exe host=$HostMode"
Push-Location $St; & "$x\$Exe" "$St\OpenNR.dll" in_color.f32 in_depth.f32 640 360 $Frames out.f32 2>&1 | Select-Object -Last 4 | Out-Host; Pop-Location
Get-Content "$St\OpenNR.log" | Select-String -Pattern $Pattern | % { $_.Line }
