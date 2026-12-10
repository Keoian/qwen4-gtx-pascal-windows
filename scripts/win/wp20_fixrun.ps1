# wp20_fixrun.ps1 - WP20: the fix cycle, one lock hold (RULES.md line 12: edit->build->ctest->run).
# The fix (logs/wp20-fix.patch): ring_sum's FNX_NCARD==1 branch in engine/src/kernels.cu was the port's
# identity - but on one card the fold itself (ring_x's addend: the routed experts' weighted rows + the
# gated shared row) only existed inside k_ring, so bo_f was NEVER written by the window path and every
# decode window lost every layer's FFN output (the real-prompt greedy collapse; the prompt path folds
# with k_pfr_addend and is unaffected - logs/wp20-rootcause.md). The branch now launches k_moe_fold
# (the same math) when a RingMoe with parts is given; the bo_a rounds (no RingMoe) keep the identity.
# kernels.cu was WP19's while its report carried placeholder text; reports/WP19.md is FINAL (01:56),
# so the edit is cleared by the launch prompt. WP1's FNX_KTIME instrumentation is untouched.
# Steps: lock -> assert box quiet -> backup kernels.cu -> apply the patch -> build (TESTS=1) -> ctest
# -> rebuild the dump driver + a fixed WP18 driver against the new objects -> dump sanity (2 prompts)
# -> mini-sweep (4 prompts x 64, greedy vs the reference) -> release. ctest failure restores the backup.
param()
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run = 'C:\git\ai\orchestration\logs\wp20-run'
$run18 = 'C:\git\ai\orchestration\logs\wp18-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$kernels = Join-Path $repo 'engine\src\kernels.cu'
$backup = Join-Path $env:TEMP 'opencode\wp20\kernels.cu.pre-wp20'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$manifest4 = Join-Path $run 'manifest4.txt'

$baseEnv = [ordered]@{
    FNX_SH_IN = '0'
    FNX_P100_DMA = '0'
    FNX_P100_ATTN_DEC = '1'
    FNX_ARENA_RESERVE_MIB = '256'
    FNX_PF_STAGE_MIB = '128'
    FNX_EXPERT_PROFILE = (Join-Path $repo 'engine\data\expert-routes-q35.bin')
    FNX_MAX_CTX = '4096'
}

function Hash-Of([string]$path) { (Get-FileHash $path -Algorithm SHA256).Hash.Substring(0, 16) }

function Acquire-Lock([string]$why) {
    $deadline = (Get-Date).AddMinutes(300)
    while ((Get-Date) -lt $deadline) {
        try {
            New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
            Set-Content (Join-Path $lock 'owner.txt') "WP20 ($why)"
            Write-Host ("[{0}] gpu.lock acquired: {1}" -f (Get-Date -Format 'HH:mm:ss'), $why)
            return
        } catch {
            $owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
            Write-Host ("[{0}] gpu.lock held by {1} - waiting 30 s" -f (Get-Date -Format 'HH:mm:ss'), $owner)
            Start-Sleep -Seconds 30
        }
    }
    throw 'gpu.lock: timed out after 300 min'
}

function Release-Lock {
    $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
    if ($owner -match 'WP20') {
        Remove-Item $lock -Recurse -Force
        Write-Host ("[{0}] gpu.lock released" -f (Get-Date -Format 'HH:mm:ss'))
    }
}

function Assert-No-Engine {
    $deadline = (Get-Date).AddMinutes(30)
    while ((Get-Date) -lt $deadline) {
        $p = Get-Process strata-split-1,split_fnx_run,wp18_drv,wp20_dump_drv,wp20_fixdrv -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Write-Host ("[{0}] engine process(es) still running - waiting 60 s" -f (Get-Date -Format 'HH:mm:ss'))
        Start-Sleep -Seconds 60
    }
    foreach ($n in 'strata-split-1','split_fnx_run','wp18_drv','wp20_dump_drv','wp20_fixdrv') {
        if (Get-Process $n -ErrorAction SilentlyContinue) { throw "$n is already running (H1)" }
    }
    $freeMB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    Write-Host ("free RAM: {0} MiB" -f $freeMB)
    if ($freeMB -lt 18000) { throw "free RAM $freeMB MiB < 18000 - the engine load needs the box" }
}

$status = @()
$patched = $false
Acquire-Lock 'wp20 fix cycle'
try {
    Assert-No-Engine
    # ---- the backup + the patch (exact-text replacement; fail loudly if the text moved)
    if (-not (Test-Path $backup)) { Copy-Item $kernels $backup }
    $src = Get-Content $kernels -Raw
    $old = @"
#if FNX_NCARD == 1
    // one card (Scream-1070): the card computed the whole FF width of every row, so x already holds the
    // finished sums - the ring has nothing to gather and the round is the identity (the buffers are allocated,
    // one word, and never touched)
    (void) r; (void) x; (void) T; (void) tag; (void) st; (void) m;
    return;
#else
"@
    # the file's em-dash: match it exactly as it is (space em-dash space)
    $old = $old.Replace('sums - the ring', 'sums ' + [char]0x2014 + ' the ring')
    $new = @"
#if FNX_NCARD == 1
    // one card (Scream-1070): the card computed the whole FF width of every row, so the ring has nothing to
    // gather between cards - but the round still owes x the fold itself: with a RingMoe, x must become the
    // routed experts' weighted rows plus the gated shared row (ring_x's addend, the fold k_pfr_addend makes
    // for the prompt path). The moe kernels leave their per-expert partials in m.part and never write x, so
    // without this fold bo_f stays zero and every window loses every layer's FFN output (WP20: the
    // real-prompt greedy collapse - logs/wp20-rootcause.md). The bo_a rounds carry no RingMoe: identity.
    if (m.part) {
        const int grid = (int) (((size_t) T * N + 255) / 256);
        k_moe_fold<<<grid, 256, 0, (cudaStream_t) st>>>(x, m.part, m.topw, m.logits, T, m.lat);
        ck_launch("ring_sum fold");
    }
    (void) r; (void) tag; (void) call;
    return;
#else
"@
    $new = $new.Replace('cards - but the round', 'cards ' + [char]0x2014 + ' but the round')
    $kernel = @"

// WP20 (Scream-1070): the one card's MoE fold - ring_x's addend for every row of x (the routed experts'
// weighted rows plus the gated shared row), the sum the prompt path makes with k_pfr_addend (prefill.cu).
__global__ void k_moe_fold(float* __restrict__ x, const float* __restrict__ part, const float* __restrict__ topw,
                           const float* __restrict__ logits, int T, const float* __restrict__ lat) {
    for (size_t e = blockIdx.x * (size_t) blockDim.x + threadIdx.x; e < (size_t) T * N; e += (size_t) gridDim.x * blockDim.x) {
        const int t = (int) (e / N), i = (int) (e % N);
        float s = 0.f;
        if (lat) s = lat[(size_t) t * N + i];   // edge0_patch.py: U's output
        else {
#pragma unroll
            for (int k = 0; k < TOPK; ++k) s = fmaf(topw[t * TOPK + k], part[((size_t) t * TOPK + k) * N + i], s);
        }
        x[e] = fmaf(sigm(logits[(size_t) t * (NEXP + 1) + NEXP]), part[((size_t) T * TOPK + t) * N + i], s);
    }
}

"@
    if ($src.Contains('k_moe_fold')) {
        $status += 'patch: already applied (k_moe_fold present) - skipping the edit'
    } else {
        # the tree's line endings: normalise the anchors/replacements to match, keep the file's own
        $old = $old.Replace("`r`n", "`n")
        $new = $new.Replace("`r`n", "`n")
        $kernel = $kernel.Replace("`r`n", "`n")
        $nl = if ($src.Contains("`r`n")) { "`r`n" } else { "`n" }
        if ($nl -ne "`n") {
            $old = $old.Replace("`n", $nl)
            $new = $new.Replace("`n", $nl)
            $kernel = $kernel.Replace("`n", $nl)
        }
        if (-not $src.Contains($old)) { throw 'patch: the anchor text was not found in kernels.cu - the tree moved; re-derive the patch' }
        $anchorText = 'size_t ring_ag_words(int rows) { return (size_t) 2 * rows * N * 2; }'
        if (-not $src.Contains($anchorText)) { throw 'patch: the kernel anchor was not found' }
        $src = $src.Replace($old, $new)
        $src = $src.Replace($anchorText, $anchorText + $kernel)
        [System.IO.File]::WriteAllText($kernels, $src, (New-Object System.Text.UTF8Encoding($false)))
        $patched = $true
        $status += ("patch: applied (kernels.cu {0} -> {1})" -f (Hash-Of $backup), (Hash-Of $kernels))
    }
    Write-Host $status[-1]

    # ---- the build (STATE.md section 4; WP19's fixcycle env: the venv's ninja+cmake, TESTS=1, the
    # llama.cpp safe.directory workaround for build.bat's pin-fetch) + ctest
    $env:PATH = 'C:\git\PolyStrata\.venv\Scripts;' + $env:PATH
    $env:TESTS = '1'
    $env:GIT_CONFIG_COUNT = '1'
    $env:GIT_CONFIG_KEY_0 = 'safe.directory'
    $env:GIT_CONFIG_VALUE_0 = "$repo/third_party/llama.cpp"
    $blog = Join-Path $env:TEMP 'opencode\wp20\build_fix.log'
    Write-Host 'building (build.bat 1 q35) ...'
    $t0 = Get-Date
    cmd /c "C:\git\ai\Scream-1070\build.bat 1 q35 > `"$blog`" 2>&1"
    $brc = $LASTEXITCODE
    $status += ("build rc={0} dur={1:N0}s log={2}" -f $brc, ((Get-Date) - $t0).TotalSeconds, $blog)
    Write-Host $status[-1]
    if ($brc -ne 0) {
        Get-Content $blog -Tail 30
        throw "the build failed (rc=$brc)"
    }
    $ctest = 'C:\git\PolyStrata\.venv\Lib\site-packages\cmake\data\bin\ctest.exe'
    $t0 = Get-Date
    & $ctest --test-dir (Join-Path $repo 'build') 2>&1 | Tee-Object -FilePath (Join-Path $run 'ctest-fix.txt') | Select-Object -Last 4 | ForEach-Object { Write-Host $_ }
    $status += ("ctest rc={0} dur={1:N0}s" -f $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds)
    if ($LASTEXITCODE -ne 0) {
        if ($patched) { Copy-Item $backup $kernels -Force; $status += 'ctest FAILED - kernels.cu restored from the backup' }
        throw 'ctest failed'
    }

    # ---- the drivers against the fixed objects
    & (Join-Path $repo 'scripts\win\wp20_build_dumpdrv.ps1') | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'the dump-driver rebuild failed' }
    $status += 'dump driver rebuilt against the fixed objects'
    # a fixed WP18 driver: wp18_drv.cpp linked against the tree's (now fixed) objects
    $drvOut = Join-Path $env:TEMP 'opencode\wp20'
    $drvExe = Join-Path $drvOut 'wp20_fixdrv.exe'
    # reuse wp18_build_drv.ps1's recipe via its own script is not parameterised; compile+link inline
    $objects = @(
        'split\CMakeFiles\split_fnx_run.dir\src\gguf.cpp.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\model.cpp.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\store.cpp.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\elastic.cpp.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\moe_mma.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\p100_moe.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\engine.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\engine_common.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\prefill.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\session.cpp.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\batch.cpp.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\cpu_experts.cpp.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\win_compat.cpp.obj',
        'split\CMakeFiles\split_fnx_run.dir\src\dflash2.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\kernels_p0.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\kernels_p1.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\kernels_p2.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\kernels_p3.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\kernels_p4.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\kernels_p5.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\kernels_p6.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\kernels_p7.cu.obj',
        'split\CMakeFiles\split_fnx_run.dir\kernels_p8.cu.obj'
    )
    foreach ($o in $objects) {
        if (-not (Test-Path (Join-Path $repo "build\$o"))) { throw "missing engine object: $o" }
    }
    $cuda = 'C:\git\PolyStrata-data\cuda-12.9.1'
    $nvcc = Join-Path $cuda 'bin\nvcc.exe'
    $vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
    $vs = & $vswhere -version '[17.0,18.0)' -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
    $vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
    $defines = '-DFNX_27B=0 -DFNX_ARCH=61 -DFNX_DIR=\"C:/git/ai/Scream-1070/engine\" -DFNX_HOSTRING=1 -DFNX_NCARD=1 -DFNX_Q35=1'
    $flags = '-D_WINDOWS -Xcompiler=" /EHsc" -Xcompiler="-O2 -Ob2" -DNDEBUG -std=c++17 "--generate-code=arch=compute_61,code=[sm_61]" -Xcompiler=-MD --use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets -include C:/git/ai/Scream-1070/engine/p100_compat.h'
    $includes = '-I' + $repo + '\engine\src -I' + $repo + '\engine\tools -I' + $repo + '\third_party\llama.cpp\ggml\src\ggml-cuda -I' + $repo + '\third_party\llama.cpp\ggml\src -I' + $repo + '\third_party\llama.cpp\ggml\include -isystem ' + $cuda + '\include'
    $objs_arg = ($objects | ForEach-Object { '"' + (Join-Path $repo "build\$_") + '"' }) -join ' '
    $libs = 'cublas.lib cuda.lib cublasLt.lib cudadevrt.lib cudart.lib kernel32.lib user32.lib gdi32.lib winspool.lib shell32.lib ole32.lib oleaut32.lib uuid.lib comdlg32.lib advapi32.lib'
    $drvSrc = Join-Path $repo 'scripts\win\wp18_drv\wp18_drv.cpp'
    $drvObj = Join-Path $drvOut 'wp20_fixdrv.obj'
    $bat = Join-Path $drvOut 'build_fixdrv.bat'
    @"
@echo off
call "$vcvars" >nul 2>&1 || exit /b 1
set "PATH=$cuda\bin;%PATH%"
cd /d "$(Join-Path $repo 'build')"
"$nvcc" $defines $flags $includes -c "$drvSrc" -o "$drvObj" || exit /b 2
link.exe /machine:x64 /INCREMENTAL:NO /subsystem:console $objs_arg "$drvObj" /LIBPATH:$cuda\lib\x64 $libs /OUT:"$drvExe" || exit /b 3
"@ | Set-Content -Path $bat -Encoding ascii
    $t0 = Get-Date
    cmd /c "`"$bat`" > $(Join-Path $drvOut 'build_fixdrv.log') 2>&1"
    if ($LASTEXITCODE -ne 0) { Get-Content (Join-Path $drvOut 'build_fixdrv.log') -Tail 20; throw 'the fixed driver build failed' }
    foreach ($d in 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll') {
        $s = Join-Path $repo "build\split\$d"
        if (-not (Test-Path $s)) { $s = Join-Path $cuda "bin\$d" }
        Copy-Item $s $drvOut -Force
    }
    $status += ("wp20_fixdrv.exe built in {0:N0}s hash {1}" -f ((Get-Date) - $t0).TotalSeconds, (Hash-Of $drvExe))
    Write-Host $status[-1]

    # ---- the runs: the dump sanity (2 prompts) + the mini-sweep (4 prompts x 64, greedy vs the reference)
    foreach ($k in $baseEnv.Keys) { Set-Item "Env:$k" $baseEnv[$k] }
    $dumpDir = Join-Path $run 'dump-fixed'
    New-Item -ItemType Directory -Force -Path $dumpDir | Out-Null
    $dumpDrv = Join-Path $env:TEMP 'opencode\wp20\wp20_dump_drv.exe'
    Write-Host 'dump sanity: wp20_dump_drv on math_solve + translate (Nwin 2) ...'
    $t0 = Get-Date
    & $dumpDrv $model (Join-Path $run 'inputs\manifest_ms2.txt') $dumpDir (Join-Path $run18 'cont') 2 1> (Join-Path $dumpDir 'stdout.txt') 2> (Join-Path $dumpDir 'stderr.txt')
    $status += ("dump drv rc={0} dur={1:N0}s" -f $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds)
    Write-Host $status[-1]
    if ($LASTEXITCODE -ne 0) { throw 'the dump run failed' }

    $sweepDir = Join-Path $run 'sweep-fixed'
    New-Item -ItemType Directory -Force -Path $sweepDir | Out-Null
    Write-Host 'mini-sweep: wp20_fixdrv on the 4 prompts x 64 ...'
    $t0 = Get-Date
    & $drvExe $model $manifest4 $sweepDir (Join-Path $run18 'cont') 64 1> (Join-Path $sweepDir 'stdout.txt') 2> (Join-Path $sweepDir 'stderr.txt')
    $status += ("mini-sweep rc={0} dur={1:N0}s" -f $LASTEXITCODE, ((Get-Date) - $t0).TotalSeconds)
    Write-Host $status[-1]
    if ($LASTEXITCODE -ne 0) { throw 'the mini-sweep failed' }
    # the first divergence vs the reference, per prompt
    Get-Content $manifest4 | ForEach-Object {
        if ($_ -and $_ -notmatch '^#') {
            $name = ($_ -split '\s+')[0]
            $g = Join-Path $sweepDir "$name.drv.greedy"
            $r = Join-Path $run18 "ref\$name.greedy"
            if ((Test-Path $g) -and (Test-Path $r)) {
                $ga = @(Get-Content $g | ForEach-Object { $_.Trim() } | Where-Object { $_ })
                $ra = @(Get-Content $r | ForEach-Object { $_.Trim() } | Where-Object { $_ })
                $m = [Math]::Min($ga.Count, $ra.Count)
                $d = -1
                for ($i = 0; $i -lt $m; $i++) { if ($ga[$i] -ne $ra[$i]) { $d = $i; break } }
                $agree = 0; for ($i = 0; $i -lt $m; $i++) { if ($ga[$i] -eq $ra[$i]) { $agree++ } }
                $status += ("  {0}: greedy {1} tok, first div {2}, agree {3}/{4}" -f $name, $ga.Count, $(if ($d -lt 0) { 'NONE' } else { "$d ($($ga[$d]) vs $($ra[$d]))" }), $agree, $m)
                Write-Host $status[-1]
            }
        }
    }
} catch {
    $status += ("FAILED: " + $_.Exception.Message)
    Write-Host $status[-1]
} finally {
    Set-Content (Join-Path $run 'fixrun-STATUS.txt') ($status -join "`n")
    foreach ($k in $baseEnv.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    Release-Lock
}
Write-Host 'wp20_fixrun: done'