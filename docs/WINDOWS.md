# Scream-1070: Qwen4-35B-A3B on a GeForce 10-series card, Windows

Published as [Keoian/qwen4-gtx-pascal-windows](https://github.com/Keoian/qwen4-gtx-pascal-windows); the working
title in these docs and in the design notes remains **Scream-1070**.

The Windows port of [Scream-P100](https://github.com/Keoian/Scream-P100) (itself the all-cards split engine from
Strata/sFNX, Megla123's Qwen4 branch) for 10-series Pascal cards — the GTX 1070 this port is developed on, and
every 1050/1050 Ti/1060/1070/1080/1080 Ti, plus the sm_60 Tesla P40/P100 path that shares the codebase. One card,
8–11 GB of VRAM, 32 GB of RAM, Windows 10/11.

Base: Scream-P100 `d3afabd` (main, the production-proven build from the dual-P100 box). MIT license travels with
it; credit Megla123, Keoian, and zzzprojectpage (their special kernels land here phase by phase — see the plan in
`docs/` history and the repo's commit log).

## What runs where

| | Linux (Scream-P100) | Windows (this port) |
|---|---|---|
| cards | 2–4 (production), any count the shapes allow | **1** (the point of the port); 2–4 still build |
| arch | sm_60 (P100) | **sm_61** (GeForce 10-series); sm_60 builds kept working |
| host compiler | g++ | MSVC cl.exe (nvcc does not take clang-cl on Windows) |
| dp4a | vmad/xmad emulations (sm_60 has no instruction) | **native `__dp4a`** on sm_61; emulations kept for sm_60 |
| model | UD-Q4_K_XL / Q8_0 on 2×16 GB | **UD-Q2_K_XL** on 8 GB (16.2 GB resident; IQ2_XS is the lean tier) |

## Requirements

- Windows 10/11, an NVIDIA driver from the **580 branch** (the last for Pascal; CUDA 13 dropped it — the engine
  needs the 12.x driver API the 580 branch carries)
- **CUDA 12.x toolkit** (this port is built and run with 12.9.1; a portable extraction works — the build guards the
  one header a lean extraction can lack, `cuda_profiler_api.h`)
- **Visual Studio 2022** with "Desktop development with C++" (MSVC 14.4x — CUDA 12.9's nvcc knows it; a VS 2026-only
  box may find nvcc refuse the toolset)
- **CMake** ≥ 3.22 and **Ninja** (both found automatically when on PATH; `NINJA` names ninja.exe otherwise)
- git (the build fetches the pinned llama.cpp headers into `third_party/llama.cpp` when missing)
- 32 GB RAM (Q2_K_XL's host copies plus Windows; the engram table then wants SSD room), an NVMe for the model

## Build

```bat
build.bat                     one card, Qwen4-35B-A3B's engine (MODEL=q35), sm_61
build.bat 2 q35               two cards (strata-split-2)
build.bat 1 fnx               Qwen3.8-Flash-Next's engine instead
set ARCH=60 && build.bat 1 q35    Tesla P40/P100 (sm_60)
```

Environment: `CUDA` (toolkit root, default `C:\git\PolyStrata-data\cuda-12.9.1`), `JOBS` (default 8; each nvcc job
takes 1–2 GB of RAM — never build beside a loaded engine on a box whose RAM it pins), `GG` (llama.cpp checkout),
`NINJA`, `TESTS=1` (also build the CPU unit tests, then `ctest --test-dir build`).

The result: `build\split\strata-split-1.exe`, with the CUDA runtime DLLs (cudart, cuBLAS) copied beside it. Run it
with the toolkit's `bin` on PATH or the copied DLLs next to the exe; `nvcuda.dll` (the driver API the engine's VMM
arenas need) comes with the display driver.

## What the port changes vs the Linux engine

All in `engine/src/win_compat.hpp` (+ `win_compat.cpp` on Windows): one place for the POSIX surface, every call
the POSIX one it stands for on Linux, so the Linux build is untouched.

- **Files and mappings**: `CreateFileMapping`/`MapViewOfFile` for the GGUF shards (24 GB+ shards map fine),
  `ReadFile` with explicit offsets for the Stager's pieces, `VirtualAlloc` for the anonymous copies.
- **No O_DIRECT on Windows**: the Stager's tail reads are not sector-sized, so the engine reads through the page
  cache — the same bytes, the system cache reclaims on its own (the loader's own copies keep the working set).
  `mincore` answers "not cached"; the read path is identical to a Linux file system that refuses O_DIRECT.
- **No NUMA, no CPU affinity**: a desktop has one node; `numa_ring.hpp` stubs itself off, the card threads and the
  CPU pool's threads are not pinned (`cpu_experts.cpp`, `engine_common.cu`'s `pin_to_card`, `p100_dma.cuh`'s
  `dma_pin` all return early). The page-cache and `madvise` hints are no-ops; `malloc_trim` and `ioprio` too.
- **MSVC**: `cpu_experts.cpp` compiles `/arch:AVX2` (MSVC has no per-function target attribute; `cpu_simd()` still
  checks at run time with `__cpuidex`). **The Windows binary asks for an AVX2 CPU** — every 10-series-era x86-64
  has one (Haswell 2013+), but a pre-AVX2 machine would run vectorized scalar steps it cannot execute. The
  CPU-EXACT oracle's `unsigned __int128` is a small emulation on MSVC; `__builtin_file/line/expect/mul_overflow/
  add_overflow/clzll` get fallbacks in `win_compat.hpp`.
- **sm_61**: `p100_compat.h` leaves `__dp4a` as the native instruction on sm_61 (one instruction a sum instead of
  four vmads) and keeps the bit-exact sm_60 emulations for P100/P40 builds. `FNX_ARCH=61` everywhere else; the
  kernels' `FNX_ARCH < 70` branches are the same ones the P100 runs.

## The model

UD-Q2_K_XL from `unsloth/Qwen4-35B-A3B-GGUF` (27.7 GB in two shards; 16.2 GB resident with the engram table):

```
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf
https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q2_K_XL/Qwen4-35B-A3B-UD-Q2_K_XL-00002-of-00002.gguf
```

Accuracy context (Unsloth Dynamic v3.1, 300 questions, BF16 = 95.3%): UD-Q2_K_XL 94.8% (−0.6), mean KLD 0.093,
top-1 89.0%, BFCL v3 0.873 — the accuracy/speed sweet spot for 32 GB; UD-IQ2_XS (13.0 GB resident, 93.8%, KLD
0.162) is the lean tier, UD-Q3_K_XL (19.4 GB, 94.0%, KLD 0.057) the stretch. IQ2-class quants loop more often:
presence_penalty 1.5 when the output degrades.

## Status (the plan's gates)

Updated 10 Dec 2026 (WP25 pass-5: wave-4 integrated — **WP22's re-gate (8/8 PASS — the VOID section resolved)**,
**WP23's default flip (the full stack is the compiled-in default)**, WP24's durable split-GGUF home for the eval
gate, WP25's commit+push of the working tree; WP6 pass-4 had integrated wave-3: WP14's probe-shape fix, WP15's
dead levers, WP16/16b's knob matrix, WP17's prefill 8x, WP18's real-text reference + the collapse finding, WP19's
decode attribution, **WP20's collapse root cause + fix**, WP21's permanent eval gate; pass-3 had integrated
wave-2: WP8/WP9/WP10/WP13; pass-2 wave-1: WP1/WP4/WP5/WP7; see the Ledger at the top of the plan/hand-off). The plan and the per-session
hand-off live outside the repository
(`C:\Users\Faile\.opencode\plan\qwen4-pascal-1070-plan.md` and `qwen4-pascal-1070-HANDOFF.md`);
run logs and probe output were in `%TEMP%\opencode\` — **volatile, wiped on reboot**; since 2026-12-09 the record
is preserved at `C:\git\ai\orchestration\evidence\` (local-only; its `INDEX.md` maps every file to the claim it
backs, with a LOST section — `agent-ref-trees.md` and `handoff_trace_f1\` were gone before preservation).
Where a gate below cites evidence, that is where the evidence is.

**The wave-3 correctness event (read this before quoting any pre-10-Dec decode number):** WP18's llama.cpp
reference exposed that the engine's greedy **collapsed on real prompts in every config** (bench output was
`95726` repeated; every test to that point used synthetic ids). WP20 root-caused it to the port's 1-card
`ring_sum` identity (commit `bcdc386`): it made each decode window's MoE round a pure no-op, but the expert
weighted-sum **fold** only existed inside the 2-card ring kernels — so on one card **nothing ever wrote `bo_f`**
and every window lost every layer's FFN output (the prompt path was unaffected: `k_pfr_addend` runs before the
exchange on every card count). **Fixed by `k_moe_fold`** (kernels.cu, 1-card branch — the
`k_pfr_addend`/`ring_x` math; always on, not a knob). Gate: 21-prompt teacher-forced top-1 **23.19% → 97.05%**;
bench with the recommended flags **260.1 reading / 44.3 writing tok/s**. Consequence for the record: **all
pre-WP20 decode-side parity/quality claims are VOID** — and **WP22's official re-gate then resolved that VOID
section: 8/8 knob configs PASS the ≥90% gate on the fixed binary** (96.68-97.05% top-1; the spread vs default is
the near-tie fp class; `FNX_DRAFT_SKIP` measured inert — do not adopt; `FNX_OVER_T1` stays opt-in). **WP23 then
made the full stack the compiled-in default** (user-approved): the no-env build gates **96.90%** and benches
**269.6-273.3 reading / 43.9-44.0 writing** (synthetic) and **217.9 / 19.5** (real text, drafts 68/173). The
off-values that reproduce the pre-WP23 engine exactly: `FNX_ROWS_F32=0 FNX_ROWS_GU_G=0` (or `2`) `FNX_PF_F32=0
FNX_PF_JOBV=0` (`docs/SWITCHES.md` names them per flag). WP24 gave the gate's 25.33 GiB split GGUF a durable home
(`C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\` — no longer volatile `%TEMP%`).

| Gate | State |
|---|---|
| Windows build, sm_61, one card (R1 build half) | **done** — the current `build\split\strata-split-1.exe` (sha256(16) 0D80FF643877CAED, 10 Dec 07:04) is **WP23's defaults-flipped rebuild**: HEAD `4d4b25d` engine + the wave-1/2/3 edits (**committed by WP25**: WP1 `FNX_KTIME`, WP9 `FNX_OVER_T1`, WP10 `FNX_ROWS_GU_G`, WP13 `FNX_ROWS_F32`, WP17 `FNX_PF_F32`, WP19 `FNX_DRAFT_SKIP`/`FNX_Q8S_R4_T`, WP20 `k_moe_fold` — the correctness fix, always on — and **WP23's four default flips: the full stack is compiled in**; `FNX_OVER_T1`/`FNX_DRAFT_SKIP`/`FNX_Q8S_R4_T` stay default OFF): build green, all 90 targets (nvcc 12.9.1 + MSVC 14.44 + Ninja; `orchestration\logs\wp23-run\build.log`) |
| CPU parity tests on Windows (`split_cpu_experts_test`, `split_cpu_exact_test`, …) | **10/10 (27.85 s) against the WP23 defaults-flipped build**, no env (`logs\wp23-run\ctest-default.txt`); `cpu_exact_gpu_test` (not a ctest member) bit-for-bit in **all four regimes** (new default fp32+G4 — the gate; F32=0; pre-WP23; F32=1+G0); before it, 10/10 against the WP20 fixed build and flag-off AND flag-on against WP19's build and the wave-2 rebuild (WP13). The earlier 10/10 (2026-12-08 18:44 build, `ctest_flush.log`, 29.85 s) is preserved at `orchestration\evidence\`. **None of the ten tests exercises real-prompt output quality** — that gap is closed by the eval gate below, not by ctest |
| **Real-text quality gate (new, WP21/WP20; re-gated WP22)** | **built, proven, and re-gated** — `scripts\win\eval_gate.ps1`: 21 real prompts (WP18's set) vs a llama.cpp CPU fp32 reference (cache `scripts\win\eval_ref\`, sha256-manifested; the reference's 25.33 GiB split GGUF lives at its durable home `C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\` — WP24), tokenizer `scripts\win\eval_tok\` (104 verify checks), any `-EnvSet` flags, aggregate teacher-forced top-1 ≥ 90% or exit 1; `bench_text.ps1` for real-text speed/acceptance. The gate FAILED the pre-fix binary (23.19%, correctly); **WP22's official re-gate on the fixed binary: 8/8 configs PASS (96.68-97.05%)**, and **the default build (WP23's flip, no env) gates 96.90% / KL 1.085e-02** — at the four off-values it reproduces the pre-WP23 default exactly (97.05%). Mandatory for every future engine change |
| Engine serves a request on one card (R1) | **green** — Q2_K_XL loaded (553.8 s cold, 187.3 s warm), `READY 4096`, prompt + generations, MTP drafting engaged (`first_light\`, `dma0\`) |
| mmap shim on 24 GB+ shards (R3) | **green** — 16.16 GB shard read at 0.92-1.03 GB/s through the page-cache path, the 11.5 GB engram locked in RAM in 18.7 s |
| CUDA graphs under WDDM (R2) | **partly** — warm-up and GEN windows capture and run, no capture failure, `launch 0.2 ms` a round. Formally open until the speed work closes it |
| The decode path is not stalled | **open — this is the blocker.** One `k_dma_wait` times out per layer (40 × the 4e9-cycle budget ≈ 81.6 s), so `FNX_P100_DMA=1` runs at 0.0 tok/s; the interim path (`FNX_P100_DMA=0`, `scripts\win\dma0.ps1`) serves at **8.9-9.4 tok/s** on the pre-wave-2 default bits (bench: 11.9 writing @ 4096 ctx; **23.5 with `FNX_ROWS_F32=1`**; **44 writing — the no-env default since WP23** — see the bench row). **Re-settled 2026-12-09 by in-engine measurement (WP1, `FNX_KTIME=1`):** the earlier "the FFN is the 12 GB/s wall" claim *and* its "mis-attributed buckets" rebuttal are both dead — the profiler's gu/down buckets **are** the true kernel walls, and in context the FFN kernels run at **~13 GB/s = 48% of the T=1 window**. **Wave-2 closure (9 Dec):** WP8 root-caused that rate — there is **no in-context slowdown** (the standalone baseline ran `job.n=0`, load-only); the kernels are **HFMA2-chain-bound on GP104's slow FP16 pipe**, and `FNX_ROWS_F32=1` (opt-in) removes the bound: FFN 31.7→9.9 ms per T=1 round, writing +88%. WP9 identified the "cache" bucket (~17 ms at T=1) as the **uninstrumented `moe_cache` expert copy on the window stream** (212 MB/round at 13.0 GB/s); `FNX_OVER_T1=1` (opt-in) hides it (window −10%). The copy kernel is **not** the wall: 12.9-13.0 GB/s in context (the interleave probe's "0.9 GB/s" was an artefact). The DMA=1 no-service still does **not** reproduce in any isolated test (S1-S12, `--interleave`, `--selflock` all clean; emulated-memop self-lock rejected) — it is **emergent to the full engine**. Evidence: `orchestration\logs\wp1-ktime.md`, `wp1-run\`, `wp8-ffn-slowdown.md`, `wp9-cache17.md`, `wp13-ffn-f32.md` |
| Baseline bench vs the Tiel tuned bar (~40 tok/s writing, ~630-700 prompt reading) | **run 9 Dec (WP4)** — first baseline: **34.4 tok/s reading** (512 tok / 14,889 ms) / **11.9 tok/s writing** (128 / 10,742 ms), greedy, 4096 ctx, `FNX_P100_DMA=0` + `FNX_CPU_EXPERTS=1`; min free RAM 2 MiB. Vs the Tiel bar: a **record, not pass/fail** — 4096 ctx is the 8 GB card's ceiling. `bench.ps1` had two latent bugs (unused `$Ctx`; a parse-section `-f` precedence trap); both fixed. *Progression since: 34.5/23.5 with `FNX_ROWS_F32=1` (WP13); 34.5/25.4 with F32+GU_G=4 (WP16); 260.1 / 44.3 with the full recommended set on the WP20-fixed build (`logs\wp20-run\bench-wp20.txt`); **269.6-273.3 / 43.9-44.0 no-env on the WP23 defaults-flipped build** (`logs\wp23-run\`, bench ×2) — writing **over** the ~40 bar on the default bits, reading ~2.5x under. Real text: 217.9 read / 19.5 write, drafts 68/173 (WP23 bench_text).* Evidence: `orchestration\logs\wp4-baseline.md`, `wp4-run\`, `logs\wp20-run\`, `logs\wp23-run\` |
| Tier 1 tricks (multi-token AVX2 dots, HFMA2 Split-K attention, fused Qwen4 experts) | pending — zzzprojectpage's kernels, plus the sm_61 pack below |

## The WDDM hand-off (the live problem)

**Which path stalls.** The decode path's `k_dma_wait` (`engine/src/p100_dma.cuh`), not the CPU mailbox. Both
`first_light` and `dma0` runs had the engine turn `FNX_CPU_EXPERTS` off by itself (no decoder for this build),
so `b->cpux == nullptr` and the 40 × 2.04 s per window is the copier's wait. Earlier text here said
`cpu_loop`; that was wrong. `cpu_light` is the only run that engaged the CPU path, and its log is empty.

**The measurements that closed the guesses.** `scripts\win\probe_wddm.cu` (rewritten as a 32-case matrix; output
in `%TEMP%\opencode\probe_wddm*.log`) tests the engine's shape against a spinner whose residency is *confirmed*
by a word in page-locked mapped host memory before the host produces the answer. Device reports
`concurrentKernels=1 asyncEngineCount=1 streamMemOps(v1)=0 64bit=0 priorities=[0,-5]`.

| what the probe says | result |
|---|---|
| GPU → page-locked mapped host memory | visible in ~0.4 ms |
| `cuStreamWriteValue32` on a private `cudaStreamNonBlocking` stream, seen by a spinning kernel | 6-20 µs |
| the engine's exact shape: 1 MiB pinned H2D, then the memop, on a stream nothing syncs | flag lands, ~100 µs |
| as above, plus `cuStreamSynchronize`/`cudaStreamQuery` on the writer | no difference |
| as above, from inside a **captured graph**, and from a **second host thread** | flag lands, ~100 µs |
| the same bytes from a **pageable** source | also lands; only the submit slows (345 µs vs 1 MiB; 1.95 ms at 8 MiB) |
| a flag written by a **second kernel** instead of a memop | **never arrives** — full timeout |
| two kernels on two streams, no dependencies | **the second starts only after the first finishes** |

So, definitively: **deferred submission is not it** (the memop lands even with a copy in front of it, from a
graph, from another thread, with nothing forcing submission); **the writer thread not running is not it**
(the trace shows it issuing every list, in 0.4-1.3 ms); **pageable sources are not it** (and the engine's
sources are page-locked anyway — `model.cpp:357-364`, `cudaHostAlloc(...Mapped)`). What replaces them is a
property of this box: **copies and stream memops overlap an executing kernel, kernels never overlap each other**.
Any protocol where a kernel waits for the host and the host's answer would need another GPU kernel deadlocks to
its timeout here — which is also why the fallback that works (`FNX_P100_DMA=0`, kernel copies, 8.9 tok/s) works.

**What the engine's own trace shows** (`FNX_HANDOFF_TRACE=1`, and `FNX_SPIN_TIMEOUT_CYC=2e8` so a stalled window
costs seconds instead of 82 s — `scripts\win\handoff_trace.ps1`): the copier sees every list and issues it, with
every call returning success — `list 2: 7 experts of 802816+450560 B, 109 ms after the last, issued in 2030 us,
flag write 0, queue device not ready, last error no error`. The wait times out anyway, with the flag still at its
starting value: `k_dma_wait: list 1 never landed in 200000879 cycles (flag 0 flag_gu 0 gu_done[0] 0 dn_done[0] 0
seq 1)`. 70 of 71 lists time out while the window runs, and the four flags then move in one burst afterwards.
Shortening the budget from 4e9 to 2e8 cycles cut a layer from 2040 ms to ~100 ms, i.e. the wait itself, holding
the GPU, is what the 82 s is made of — but the rows never arrive, so this is a diagnosis, not a fix.

**What forced the batch, and what that proved** (`FNX_DMA_FLUSH=1` = `cuStreamSynchronize` on the copier's own
stream after the flag write, `2`/`3` = a non-blocking `cuStreamQuery`; with the trace on, the line also reads the
VRAM word back — `handoff_trace.ps1 -Flush 1`, `%TEMP%\opencode\handoff_trace_f1\`):

```
list 1:  7 experts, issued in 4698 us, flush 1 in 4145182 us, flag write 0, flag now 1, last error no error
list 40: 8 experts, issued in 1544 us, flush 1 in  927 us,    flag write 0, flag now 40, last error no error
```

The same thread, the same stream, the same bytes: **a batch submitted inside a window took 4.15 s to execute; the
same batch submitted in the gap between windows took 927 µs.** And after each one `flag now` is what was written,
so the copies and the memop are correct — they are simply not *executed* while the window holds the card. 4145182 µs
is exactly one window at the 2e8-cycle budget: the batch ran when the window ended.

**Reading those two numbers as "the submit is refused" was wrong, and the per-call breakdown says so.** Timing every
`cudaMemcpyAsync` and every memop inside `dma_loop`'s issue loop (`p100_dma.cuh:286-317`, trace-only, printed as
`calls … worst copy … worst memop …`) and running with no flush at all
(`%TEMP%\opencode\handoff_trace\stderr.txt`, 366 lists): **the calls cost 50-350 µs, not a window** — median 124 µs
over the run, worst 14.3 ms once. So in the engine's real default path nothing is refused: every list is accepted
immediately and ~94 % of them are eventually executed, with the flag's rise against `seq` showing a lag that grows
to ~23 lists and never drains. The window ends, the request continues, the next window asks again. What the flush
runs measured is therefore a *forced* behaviour: `cuStreamSynchronize` on that stream waits for the device (4.15 s),
and with `-Flush 2` the query changes what the driver accepts afterwards, so the issue loop itself blocked for a
window (`issued in 4119958 us`) and the copier saw ~40 of 345 lists. **The flush experiment created the artefact it
measured** — which is worth writing down because "one list per window" looked like a clean finding for a day.

**Everything the miniature then refused to reproduce.** `scripts\win\probe_starve.cu` builds the window itself —
40 (post, wait, hold) layers in one captured graph, answered list-by-list by a `dma_loop`-shaped thread into a
`cuMemMap` arena — and adds, one variable at a time, every property the engine has that the earlier probes lacked.
All of them pass at 1.05-1.75 ms a layer with zero timeouts (`%TEMP%\opencode\probe_starve*.log`, `probe_s10.log`,
`probe_s11.log`, `probe_s12.log`):

| variable | case | result |
|---|---|---|
| graph vs eager, one window | S2 | clean both ways |
| publish with a plain store instead of a memop | S3 | clean |
| an event fork/join branch inside the captured window (`fork2`/`join2`, `engine.cu:2056-2060`) | S4 | clean, 3 repeats |
| queue depth: 8 and 16 kernels per layer (320 and 640 nodes, the real window's size) | S4 | clean |
| a busy queue behind the wait (1, 2, 5, 20 real kernels) | S1 | clean (1 in 6 stalls at tail=1, recovers) |
| the GPU held by one kernel for 5, 20, 100, 400 ms | S7 | side batch executed at ~1 ms, inside the kernel |
| 8 GiB of `cudaHostAllocMapped`, faulted | S6 | no effect |
| copies from a `cudaHostAllocMapped` source, as the engine's expert copies are | S6 | no effect |
| the engine's issue shape: a memop after *every* copy, 16 copies + 18 memops | all | no effect (2× the API cost, still served) |
| the next round already queued: one graph replayed 3, 10, 40 times with no host sync | S8 | 400 hand-offs, all answered, 1.7 ms/layer |
| the window reading the very allocation the copies land in (16 and 64 MB/layer), against the same reads from an unrelated buffer | S10 | clean both ways — 2.8-2.9 ms/layer either way |
| the demand: 2, 4, 8, 16 MB per list into a window of ~0.9 ms of real reads | S11 | clean; the window **paces itself to the bus**, 0.24-1.71 ms/layer = 8.3-9.4 GB/s |
| a **1 GiB** `cuMemMap` arena with a **fresh destination slot for every list**, plus a scattered 10 MB/layer gather from it, as `cache_plan`'s slots really are | S12 | clean; 7.1-7.5 GB/s of H2D alongside a real gather (new pages cost 1.33 vs 1.07 ms/layer, and nothing more) |

The conclusion is not that the engine is wrong but that **this box's behaviour is a property of the running window
that no reconstruction reproduces** — after ~60 controlled variants, the remaining differences are inside the real
window's kernels, and bisecting them costs a 20-minute build each. What is settled: the engine needs 40 host-answered
hand-offs inside every window; the submits are not refused (microseconds each); the bus is not the excuse (the bytes
it is asked to carry would fit inside the round with room to spare, next section); and the channel *is* answered
perfectly when the device has nothing else to run — the lag closes to 1-2 lists during the warm-up windows and only
goes to ~14 once the real `gu`/`down` kernels are in there. **So the missing service is caused by the round's own
kernels**, which is the last thing no miniature has, and the same thing Phase 4 is about. A protocol change inside the
window cannot fix it either way: `want` is a device word the graph itself increments (`moe.cuh:556-559`), so there is
no host-side wait to substitute, and dropping the spin only lets the window read rows that have not landed.

**One control that cannot be run, so nobody tries it again:** `handoff_trace.ps1 -NoMtp` (no `--mtp nextn`, hence no
draft graph in the same stream's queue) does not exist as a configuration — `sfnx` refuses: `--native and --mtp are
required`. The draft model's window is always in the feeding pattern, which is why `probe_starve.cu` S8 replays one
graph back-to-back rather than dropping a second model.

**Two traps to keep in mind.** (1) A stalled run still answers with a clean `DONE`: the timeout bit is
`DmaDev::err`/`CpuDev::err`, which never reaches `window_error` (`engine_impl.hpp:212-220` reads `b.ring.err`
alone) — 0 tok/s, never an `ERR`. The device-side timeout print described above is what makes it visible, and is
worth keeping for that reason alone. (2) Nothing on an `NCARD=1` build uses `cuStreamWaitValue32` at all (every
such site is `#if NCARD == 2`), so there is no working memop user here to compare the failing one against.

## What fixing the hand-off can buy (the bytes per token)

> **⚠ Re-assessed 2026-12-09 with measured numbers (WP1 `FNX_KTIME`; supersedes both the original FFN ceilings
> and their ~01:20 withdrawal).** The withdrawal said the FFN rates were mis-attributed bucket artefacts; the
> in-engine globaltimer measurement now shows the buckets **are** the true kernel walls — and the kernels really
> do run at **~13 GB/s in context** (gu_true 20.2 ms/round at T=1 = 5.2x the 3.9 ms standalone, with **zero copy
> launches** in that window). So this section's original ~12 GB/s FFN figure was, coincidentally, close to the
> measured in-context rate. What changes is the interpretation: the FFN is the largest term (**48% of the T=1
> window**, 31.4 ms of 65.7 ms); the copy kernel is **not** the wall (12.9-13.0 GB/s in context; 0 bytes at
> T=1); and the "~20 tok/s" ceiling arithmetic below must absorb the unexplained "cache" bucket (~17 ms at T=1,
> zero copy — wave-2 WP9) before it can be quoted as a ceiling. The staged-bytes measurements (~270 MB/token
> PCIe worst-ish case, dedup + resident-skip; the protocol-served-correctly findings) stand. The
> settled/open/dead summary is the Ledger at the top of the plan/hand-off.
>
> **⚠ Wave-2 update (9 Dec, WP6 pass-3 — WP8/WP9/WP13).** Two of that banner's readings are themselves
> superseded: (1) the "5.2x the standalone" FFN gap **was a baseline artefact** — every standalone FFN number
> ran `job.n=0` (load-only); at the engine's job shape the kernels run the same speed standalone and in context
> and are **HFMA2-chain-bound** on GP104's slow FP16 pipe (WP8; all memory-side hypotheses measured dead).
> (2) "Zero bytes copied at T=1" was true only of the *instrumented* kernel — the `moe_cache` copy on the window
> stream moves 212 MB/round there (WP9), which is exactly the "cache" bucket. Both terms now have opt-in fixes
> in the working tree: **`FNX_ROWS_F32=1`** takes the T=1 FFN from 31.7 to **9.9 ms** (bench writing
> 12.5 → **23.5 tok/s**, parity exact *(pre-`k_moe_fold`; VOID since resolved by WP22's re-gate — see Status above)*),
> and **`FNX_OVER_T1=1`** hides the T=1 copy (window −10%). For the
> arithmetic below that means the FFN term of the `max(FFN, bus)` is no longer ~32 ms — with `FNX_ROWS_F32` the
> ~32 ms PCIe term dominates it, so a served mid-window pipeline's ceiling now rests on the copy channel alone.
> The DMA=1 stall that blocks that channel is untouched by all of this.



`scripts\win\probe_starve.cu bw` measures the bus this design would live or die on, in the engine's own chunk
shapes (512 MiB streamed, a page-locked source larger than any cache, so it reads RAM and not a cache):

```
BW 8 MiB        chunk   8.00 MiB, 512 MiB streamed: idle    42526 us =  12.62 GB/s | under a 400 ms kernel    42521 us =  12.63 GB/s
BW expert gu    chunk   0.77 MiB, 512 MiB streamed: idle    43975 us =  12.21 GB/s | under a 400 ms kernel    43951 us =  12.22 GB/s
BW expert pair  chunk   1.20 MiB, 512 MiB streamed: idle    43481 us =  12.35 GB/s | under a 400 ms kernel    43390 us =  12.37 GB/s
```

Two things follow, and a third that this first measurement hid. **Copies overlap compute here at full rate**: a 400
ms kernel on another stream moves the figure by 0.1%. And **the ceiling is ~12.6 GB/s** — for a kernel that does not
touch memory: `k_hold` counts cycles and reads nothing. The engine's FFN does read DRAM, and that is a different
neighbour to share the card with. S10-S12 below, where the window reads 10-64 MB of real rows per layer while the
copier feeds it, measure **9.4 GB/s against a memory-idle kernel and 7.4 GB/s against one that reads**. The lower
figure is the number the design has to live with, and it is ~40 % under the headline one.

### What a window can get while it runs (S10-S12)

Three cases added to `scripts\win\probe_starve.cu` (`s10`, `s11`, `s12` modes; `%TEMP%\opencode\probe_s10.log`,
`probe_s11.log`, `probe_s12.log`), each a 40-layer captured graph replayed three times with no host sync, a copier
thread answering its lists, and a wait kernel per layer with the engine's 2e8-cycle budget. These are the last
structural differences between the engine and the miniature, and all of them came back clean:

| case | what it adds | result |
|---|---|---|
| S10 | the window *reads the arena the copies land in* (16-64 MB/layer), and the same reads aimed at an unrelated buffer as the control | 0 timeouts both ways — an allocation being read does not block copies into it |
| S11 | the demand sweep: 2, 4, 8, 16 MB per list against a window of ~0.9 ms of real reads | 0 timeouts; the window's own rate follows the list size — 0.24, 0.45, 0.86, 1.71 ms/layer, i.e. it **paces itself to the bus at 8.3-9.4 GB/s** |
| S12 | a **1 GiB `cuMemMap` arena** with a **different destination slot for every list**, plus a scattered 10 MB/layer gather out of the same reservation, as `cache_plan`'s slots and the FFN's reads are | 0 timeouts; 7.1-7.5 GB/s sustained H2D against a real gather. Rotating destinations cost 1.33 vs 1.07 ms/layer against a fixed one: new pages are not free, but they are not a stall either |

So: the copy engine is served inside a busy window, the window paces itself to it, and the ceiling in that regime is
**~7.4 GB/s with an FFN-shaped read alongside, ~9.4 GB/s without one**. Which is the arithmetic this design lives or
dies by — but the demand is **not** the worst case I first multiplied. The trace gives the real figure: summing the
`DMA trace` lines of one request (`%TEMP%\opencode\handoff_trace_nowait\stderr.txt`)—

```
240 lists served, mean 3.58 experts per list, total 1073.6 MiB staged over a request that produced 4 tokens
```

The engine deduplicates and does not stage what is already resident, so **only ~65 % of the layers ask for anything**
(35 % of the lists the window wanted were never posted, and no logged list has `n = 0`) and a list averages 3.6
experts, not 8. The number to design the *staging path* against is **~270 MB of PCIe per token**, not the 401 MB
worst case. Keep the two figures apart — they answer different questions (clarified 9 Dec; the hand-off's Ledger
ordered this pass, as the two had been conflated):

| | |
|---|---|
| expert bytes per token over **PCIe** (what staging moves), worst case all misses | 8 x 40 x 1.253 MB = 401 MB — **not what happens** |
| expert bytes per token over **PCIe**, measured (dedup + resident-skip) | **~270 MB** |
| expert bytes per token the FFN reads from **VRAM** (all 8×40 activations, resident + staged alike — the FFN reads them wherever they live) | the full **~401 MB** either way |
| the window's own compute at `T=1` | 48.7 ms — 17 ms not FFN + 32 ms of FFN reading VRAM at ~12 GB/s of its 253 *(rate re-confirmed 9 Dec by ktime: the true in-context rate is ~13 GB/s and the FFN is 48% of the window — see the banner above)* |
| what ~270 MB needs at the measured concurrent 7.4-9.4 GB/s | **29-36 ms — it fits inside the round** |
| a perfectly served mid-window pipeline | 17 + max(32 FFN, 32 bus) ≈ 49 ms → **~20 tok/s** *(ceiling reading superseded — see the banner: the unexplained ~17 ms cache bucket and the measured in-context FFN wall must be added before this is quoted)* |
| the same bytes staged *ahead of* the window, where nothing overlaps | 17 + 32 + 32 ≈ 81 ms → **~12 tok/s** |
| today's `FNX_P100_DMA=0`, reading the same bytes inside the kernels in demand order | 112 ms → **8.9 tok/s**, measured |

So the design's premise survives its own arithmetic: **the bus is not the wall.** What is left has no bandwidth excuse.
The lag curve of one request (`%TEMP%\opencode\trace_nowait.log`, waits at 2e6 cycles so the round runs at its true
93.7 ms, of which 44.66 ms is 40 x 1.1 ms of pure timeout) is the clearest picture of the real problem:

| the window | lists asked for | the flag at its end | what that says |
|---|---|---|---|
| 1st-2nd (warm-up, few kernels competing) | 1-119 | 0, 40, 80 | served one round exactly behind, no catch-up |
| 3rd-4th | 120-199 | 141, 197 | **catches up: the lag closes to 1-2 lists** |
| 5th-9th (real decode) | 200-368 | 227, 267, 307, 345 | **pinned at 12-14: +25 served against +360 asked** |

Two facts there. The protocol, the memops, the arena addressing and the wait itself **work on this box** — with the
device otherwise idle the lag closes to 1-2 lists, which is the healthy steady state. And once the real round runs,
the same channel delivers ~7 % of a demand that would fit with 25 % to spare, so no wait ever lands and the window
advances one timeout per layer. The same log's `fnx: arena: card 0: 459 MiB free after its arena` is why the misses
cannot simply be held: the slots are not there (the expert set is 12.8 GiB on an 8 GiB card, so ~9.5 % residency is
what this box holds, not a mistake to be fixed).

What a round costs *without* the stall, from the same window's own profile (in
`%TEMP%\opencode\handoff_trace_f2\stderr.txt`; every bucket except `cache` is unaffected by it):

| `T` | the round without `cache` | per token | the same round with the waits timed out |
|---|---|---|---|
| 1 | 48.7 ms (`gu` 19.2 + `down` 12.6 + `hc` 3.4 + `qkvz` 4.0 + `head` 3.1 + ~6 other) | 48.7 ms → **20 tok/s** | 4.13 s |
| 2 | 74.1 ms (`gu` 35.4 + `down` 20.2 + ~18 other) | 37.0 ms → 27 tok/s | 4.16 s |
| 3 | 98.9 ms (`gu` 54.1 + `down` 25.8 + ~19 other) | 33.0 ms → 30 tok/s | 4.08 s |

Read together, these say three things, and they are the reason the effort now belongs somewhere else.

**1. The FFN kernels are the first wall for every design, including `FNX_P100_DMA=0`.** `gu` + `down` read the
from VRAM in 32 ms at `T=1` — ~12 GB/s of the card's ~253 GB/s. *(9 Dec: vindicated by direct in-engine
measurement — WP1's ktime puts the true FFN wall at 31.4 ms / 48% of the T=1 window at ~13 GB/s in context; see
the banner above.)* *(Wave-2, 9 Dec: the wall's cause is now measured — it is **not** the memory system: the
kernels are HFMA2-chain-bound on GP104's slow FP16 pipe while the memory system hides underneath (WP8). The
"3x there" this paragraph asks for has been delivered by `FNX_ROWS_F32=1` (opt-in): FFN 31.7 → 9.9 ms, a 3.2x —
WP13.)* (From VRAM in every configuration: `cache_plan`
points `ec.ep_gu[g]` at the slot the moment it claims it, `moe.cuh:182-184`, landed or not, which is also why a
stalled window produces text at all.) A 3x there lifts the ceiling of *any* staging design to ~28 tok/s; nothing in
the queue does.

**2. The two hand-off fixes are worth 2.3x and 1.3x, and only one of them is a mechanism problem.** The mid-window
path that already exists is worth **8.9 -> ~20 tok/s**, because its copies hide inside the FFN's reads and the bytes
fit (29-36 ms of bus against a 49 ms round). It needs one thing: the device to service that stream during a real
round, which S1-S12 say it will and the engine says it does not. The ahead-of-window rewrite — a host-side predictor,
a host slot allocator, `DmaFill` issued at `engine_common.cu:1078`, none of which exists today — gives up the
overlap and lands at **~12 tok/s** for that cost. *(9 Dec: the memop→copy doorbell — the other banked fix, 3.7x on
the hand-off primitive — is parked as WP3: a real throughput win, never the stall's fix. The interim
copy→memcpyAsync swap is parked too: WP1 measured the copy kernel at 12.9-13.0 GB/s in context, so there is no
14x rate left to bank.)*

**3. Past ~20 tok/s the hand-off stops mattering.** Wider windows are the next lever (48.7 → 33.0 ms/token from
`T=1` to `T=3`, because ~17 ms of a round is fixed) but that is an MTP-acceptance question, and staging scales with
rows too (`TOPK` per row, `DMA_MAX` = `MAXT` * `TOPK` = 128, `p100_dma_box.cuh:5`), so the bytes per token do not
amortize: at `T=3`, 270 MB against a 33 ms/token round is again ~9 GB/s, the whole concurrent bus. **The order the
numbers support is Phase-4 `gu`/`down` kernels first, the mid-window service second, an ahead-of-window feature
last** — and Phase 4 first is likely to change the answer to the second question, because both are questions about
what those two kernels do to the memory system while the copy engine is trying to write them. *(9 Dec: this
ordering is the one the ktime numbers resurrected — the FFN kernels are the window's largest term at ~13 GB/s in
context, so kernel work (WP5's per-type `kRowG`, wave-2 WP10) leads again. Wave-2 close: WP10's `FNX_ROWS_GU_G`
and WP13's `FNX_ROWS_F32` (the bigger lever — FFN −69%) both landed, opt-in; and WP8 measured the kernels as
compute-bound, so the "they starve the memory system" half of this paragraph's speculation has no mechanism —
the FFN win and the copy-channel question are now independent.)*

**The shape of the remaining bug, stated as sharply as the data allows.** Not "the queue lags" and not "the bus is
full": the same channel, in the same process, is served to a 1-2 list lag while the device has nothing else to run,
and to ~7 % of a demand it could carry while the real round runs. So the thing to find is what about the real round's
kernels stops the copy channel — which is a question about `gu`/`down`, and answering it well probably requires making
them faster anyway (Phase 4), not about `p100_dma.cuh`. Until then the interim path stands: `FNX_P100_DMA=0` at 8.9
tok/s, with this instrumentation one environment variable away.

## The sm_61 pack from 7mz4-dev (a reference, not a second engine)

`https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels` (cloned beside this repo) publishes a
working sm_61 port for Qwen4-35B-A3B: **62 tok/s decoding at 256K and ~805 tok/s reading a 91K prompt
on a GTX 1080 Ti 11 GB**, against 33 tok/s for llama.cpp on the same card. It is a 687 KB patch
against **upstream Strata 0.1.73** (`Niko1221/Strata` @ `781d7d55a`), 79 files: `kq_expert_sm60.cuh`,
`kq_dense_sm60.cuh`, `fused_gr.cu`, the SIMT QSA selection in `qsa_select.cu`, multi-token AVX2 dots
in `kq_dots_avx2.cpp`, a DFlash2 Q4 draft head, and the `qwen4_split_gguf.py` trunk/PLE splitter.

It is not our engine and it does not run here as-is:

- Upstream keeps its own split engine off Windows (`engine/src/split/CMakeLists.txt:25`, "needs a
  Linux CUDA or Linux/Windows HIP build" — the line we lifted for this port), and the pack's own
  platform surface is wide: `O_DIRECT` for `--ple-io direct`, `madvise`/THP knobs, sysfs reads,
  `<unistd.h>` in ~96 files. Its run config also targets 11 GB (262K context, `--kv-resident 20480`,
  `--vram-reserve-mib 768`); its README says 8 GB cards take 64-128K, a lower resident KV, a higher
  reserve.
- Its model pack is an Omako/Omadou IQ4_XS **split** trunk (19 GB) plus a PLE table (11 GB), which we
  do not have; our files are the combined UD shards. Same-file parity would mean splitting one of ours
  with their tool.
- The patch as shipped is **CRLF**, and `git apply` fails three files with it; after normalizing to LF
  it applies cleanly to `781d7d55a` (`git apply --check` is silent). A tree at that commit is at
  `C:\git\ai\strata-sm61-src`.

What we take from it is measured knowledge for Phase 4, in particular the negative results, which are
the expensive kind: **GU_NT512 hurts on sm_61, DENSE_F32 is a tie, NCM=4 is noise** — and a fourth, measured
here 9 Dec (WP13): their **s16x2 IMAD/`__dp4a` dot route is 3.5x slower than a plain fp32-accumulate dot** at
this kernel's operating point (0.349 vs 0.099 ms, T=1 n=8) and flips 1/8 of rows' argmax (it needs the pack's
q8_1 int8 activations) — on GP104 the fp32 pipe is full-rate, so fp32 accumulation is the escape from the FP16
pipe, not integer dots. Their adopted sm_61 set (`KQ_EXPERT_SM60`, `KQ_DENSE_SM60`, `PATTN_SM60`, `SELECT_SIMT=2`, `KQ256`,
`HC_Q8`, `LFUSE`, `DF2_HEAD_Q4`; `sm61/build-flags-sm61.txt`, `sm61/docs/SPEED-NOTES.md`). A 1080 Ti
and a 1070 share the architecture, not the memory budget, so the flags inform our tuning and their
numbers stay theirs.

## Credits

- **Megla123** — the Qwen4-35B-A3B port of the split engine (Scream-P100's `main`), its templates and docs
- **Keoian** — the P100 production builds, the Qwen4 numbers, this port
- **zzzprojectpage** — the special kernels this port is working through (`P100-Strata-Special-Kernels`)
- **John Fink (sFNX/Strata)** — the engine everything here descends from