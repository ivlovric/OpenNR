param([string]$Name,[string]$Cmd,[string]$Log)
$p = Start-Process -FilePath cmd.exe -ArgumentList "/c $Cmd > `"$Log`" 2>&1" -PassThru -WindowStyle Hidden
$min=1e9
while (-not $p.HasExited) { $f=(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB; if ($f -lt $min) {$min=$f}
  if ($f -lt 4) { "RAMGUARD kill $Name free=$f GB" | Add-Content $Log; Get-CimInstance Win32_Process | ? { $_.ParentProcessId -eq $p.Id } | % { taskkill /T /F /PID $_.ProcessId | Out-Null }; taskkill /T /F /PID $p.Id | Out-Null; break }
  Start-Sleep 2 }
"$Name exit=$($p.ExitCode) minFreeGB=$([math]::Round($min,1))"
