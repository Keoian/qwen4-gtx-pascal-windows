# wp17_gemm_run.ps1 — WP17 Run C (manual retry after the missing-cublas-DLL hang): acquire the GPU
# lock, run wp17_gemm.exe on the default shapes and on the engine's own shapes (run A's GEMM_LOG),
# release. Artifacts -> logs\wp17-run\run-c\.
$ErrorActionPreference = 'Stop'
$orch = 'C:\git\ai\orchestration'
$lock = Join-Path $orch 'gpu.lock'
$cdir = Join-Path $orch 'logs\wp17-run\run-c'
New-Item -ItemType Directory -Force -Path $cdir | Out-Null
$drv = Join-Path $orch 'logs\wp17-run\driver.log'
function Log([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $drv; Write-Host $m }

$waited = 0
while ($true) {
    if (-not (Test-Path $lock)) {
        try { New-Item -ItemType Directory -Path $lock | Out-Null; 'WP17' | Set-Content (Join-Path $lock 'owner.txt'); break }
        catch { Start-Sleep -Seconds 15; $waited += 15; continue }
    }
    Start-Sleep -Seconds 15
    $waited += 15
    if ($waited -gt 3600) { Log 'ERROR: waited 1 h for the lock'; exit 1 }
}
Log "gemm-run: lock acquired after $waited s"
try {
    $wp = Join-Path $env:TEMP 'opencode\wp17'
    Push-Location $wp
    Log 'Run C: default shapes'
    & .\wp17_gemm.exe 2>&1 | Set-Content (Join-Path $cdir 'gemm-default.txt')
    $shapes = @()
    if (Test-Path (Join-Path $orch 'logs\wp17-run\run-a\stderr.txt')) {
        $mm = Select-String -Path (Join-Path $orch 'logs\wp17-run\run-a\stderr.txt') -Pattern 'pf_gemm: rows (\d+) cols (\d+) C (\d+) ldo' |
            ForEach-Object { $_.Matches[0].Groups[1].Value + ' ' + $_.Matches[0].Groups[2].Value + ' ' + $_.Matches[0].Groups[3].Value } |
            Select-Object -Unique
        $shapes = @($mm)
    }
    if ($shapes.Count -gt 0) {
        $flat = @()
        foreach ($s in $shapes) { $flat += $s -split ' ' }
        Log "Run C: $($shapes.Count) engine shapes"
        & .\wp17_gemm.exe @flat 2>&1 | Set-Content (Join-Path $cdir 'gemm-engine-shapes.txt')
    }
    Pop-Location
    Log 'Run C done'
} catch {
    Log "ERROR: $_"
} finally {
    if (Test-Path $lock) {
        $o = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
        if ($o -eq 'WP17') { Remove-Item $lock -Recurse -Force; Log 'gemm-run: lock released' }
        else { Log "WARNING: lock owner is '$o', not releasing" }
    }
}