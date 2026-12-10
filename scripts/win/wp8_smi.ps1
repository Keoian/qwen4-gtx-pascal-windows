# wp8_smi.ps1 — WP8: poll nvidia-smi while a GPU workload runs, for clock/throttle correlation.
# Appends one CSV line per poll to -OutFile until -Minutes elapse or -StopFlag appears (a file the
# caller deletes to end the poll early). Read-only monitoring; still run under the GPU lock per
# RULES.md when a workload is running.
param(
    [string]$OutFile = "$env:TEMP\opencode\wp8\smi.csv",
    [double]$Minutes = 10,
    [string]$StopFlag = ""
)
$dir = Split-Path $OutFile -Parent
if (-not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
"timestamp,sm_mhz,mem_mhz,throttle,util_gpu_pct,util_mem_pct,power_w,temp_c" | Set-Content $OutFile
$deadline = (Get-Date).AddMinutes($Minutes)
$fields = 'timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,utilization.gpu,utilization.memory,power.draw,temperature.gpu'
while ((Get-Date) -lt $deadline) {
    if ($StopFlag -and (Test-Path $StopFlag)) { break }
    $line = & nvidia-smi --query-gpu=$fields --format=csv,noheader,nounits 2>$null
    if ($line) { Add-Content $OutFile $line }
    Start-Sleep -Milliseconds 120
}
Write-Host "wp8_smi: poll ended, $(Get-Content $OutFile | Measure-Object -Line).Lines lines in $OutFile"
