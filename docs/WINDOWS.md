# Scream-1070: Qwen4-35B-A3B on a GeForce 10-series card, Windows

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

| Gate | State |
|---|---|
| Windows build, sm_61, one card (R1 build half) | see the repo's commit history |
| CPU parity tests on Windows (`split_cpu_experts_test`, `split_cpu_exact_test`, …) | see the commit history |
| Engine serves a request on one card (R1) | pending — first light after the build |
| CUDA graphs under WDDM (R2) | pending — measured or eager fallback costed |
| mmap shim on 24 GB+ shards (R3) | pending — Q2_K_XL shard load |
| Baseline bench vs the Tiel tuned bar (~40 tok/s writing, ~630-700 prompt reading) | pending |
| Tier 1 tricks (multi-token AVX2 dots, HFMA2 Split-K attention, fused Qwen4 experts) | pending — zzzprojectpage's kernels |

## Credits

- **Megla123** — the Qwen4-35B-A3B port of the split engine (Scream-P100's `main`), its templates and docs
- **Keoian** — the P100 production builds, the Qwen4 numbers, this port
- **zzzprojectpage** — the special kernels this port is working through (`P100-Strata-Special-Kernels`)
- **John Fink (sFNX/Strata)** — the engine everything here descends from