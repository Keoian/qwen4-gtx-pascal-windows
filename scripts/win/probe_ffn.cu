// probe_ffn.cu - standalone micro-benchmark of the decode-window MoE FFN kernels (p100_moe_rows.cuh), so a kernel change can be A/B'd in
// seconds instead of a 20-minute engine build. It includes the engine's real headers and calls the real launcher p100_moe_rows_phase, so it
// measures the real code. It does NOT re-implement the kernels.
//
// The FFN the decode window runs (p100_moe_rows.cuh, included by p100_moe.cu:662):
//   gu  = k_moe_rows<TY=18> (IQ3_XXS)
//   down = k_moe_rows<TY=21> (IQ3_S) and k_moe_rows<TY=23> (IQ4_XS)
//   k_moe_rows_d is Q5_K/Q6_KH only, not used here. The lanes-a-row, threads-a-block, grid and shared tables all come from the launcher.
//
// Weight bytes per row are the engine's own (kGrBytes<TY> per group x ngr groups), fixed by type and K, so the sizes below are not chosen:
//   gu  IQ3_XXS TY=18 K=2048 ngr=8 -> 8*kGrBytes<18>(98)  = 784  B/row, expert 1024*784  = 802816 B
//   down IQ3_S    TY=21 K=512  ngr=2 -> 2*kGrBytes<21>(110) = 220 B/row, expert 2048*220 = 450560 B
//   down IQ4_XS   TY=23 K=512  ngr=2 -> 2*kGrBytes<23>(136) = 272 B/row, expert 2048*272 = 557056 B
//
// Preamble mirrors build.bat / CMakeLists: sm_61, the ggml-common.h decl+impl that make the IQ grid tables (iq3xxs_grid[], iq3s_grid[],
// ksigns_iq2xs[], kvalues_iq4nl[], iq1s_grid_gpu[]) device constants, and the engine's GgmlType enum (gguf.hpp:25), NOT llama.cpp's.
// Build: after vcvars64, nvcc -arch=sm_61 -O3 -std=c++17 -Wno-deprecated-gpu-targets --ptxas-options=-v probe_ffn.cu -lcuda (flags in mkffn.bat).
// Run with no engine loaded (Get-Process strata-split-1 empty). --diag prints occupancy / regs / shared / device props.
// --sweep (WP5): the decode operating point (T=1, n=8) for gu/down only, one SWEEP line per (G, kernel, T) + an OCC line
// with regs/occupancy; FNX_ROW_G is compile-time, so mkffn.bat rebuilds the probe per G in {1,2,4,8} and runs --sweep on each.
// WP14 (9 Dec 2026): the default workload is now the engine's shape - every job carries job.n = T tokens (the engine's
// router gives every job n >= 1: moe.cuh:538; T=1 -> 8 distinct experts x 1 token). WP8 measured that the old job.n = 0
// default (weights load+decode, token path skipped via row_run's `if (k >= n) continue`) is a different workload the
// engine never runs: gu 0.099 ms load-only vs 0.50-0.62 ms at the engine's operating point. --n0 keeps the old shape
// as an explicitly labelled legacy mode (the pre-WP14 baseline's numbers, for continuity only).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define FNX_ARCH 61
#define FNX_NCARD 3
#define FNX_Q35 1
#define FNX_27B 0

// ggml-common.h: the IQ grid tables tabs_kernel builds (decl + impl, CUDA -> static const __device__ arrays)
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

// the engine's GgmlType enum (gguf.hpp:25)
namespace fnx {
enum GgmlType : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9, T_Q2_K = 10,
    T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15, T_IQ2_XXS = 16, T_IQ3_XXS = 18, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22,
    T_IQ4_XS = 23, T_IQ1_M = 29, T_BF16 = 30, T_Q2_0 = 42, T_I8 = 24, T_I32 = 26, T_NVFP4 = 40, T_Q6_KH = 46,
};
// minimal copies of the engine symbols p100_moe_rows.cuh needs (it pulls Job, DW, ExpertCache, the model constants, the enum).
// p100_moe_rows_phase_w is forward-declared here the way p100_over.hpp does in the real build.
constexpr int NEXP = 256, MAXT = 16, TOPK = 8, NL = 40, EC_POOLS = 4;
constexpr int JOB_CPU = 1 << 16;
struct Job {
    int w = 0;
    int n = 0;
    int y[MAXT];
    int out[MAXT];
};
struct Q8S {
    int8_t* q = nullptr;
    uint16_t* d = nullptr;
};
struct DW {
    void* p = nullptr;
    uint32_t type = 0;
    int n_in = 0, n_out = 0;
    size_t row_bytes = 0;
    Q8S s;
    const char* const* ep = nullptr;
};
struct ExpertCache {
    int n_slots = 0;
    int n_dyn = 0;
    int n_pools = 0;
    int pool_of[NL] = {};
    int s0[EC_POOLS] = {}, n[EC_POOLS] = {};
    int clock_k = 1;
    size_t slot_bytes[EC_POOLS] = {}, dn_off[EC_POOLS] = {};
    char* pool[EC_POOLS] = {};
    const char** ep_gu = nullptr;
    const char** ep_dn = nullptr;
    const char** host_gu = nullptr;
    const char** host_dn = nullptr;
    int* slot_of = nullptr;
    int* owner = nullptr;
    unsigned char* ref = nullptr;
    int* hand = nullptr;
    int arena_pool = -1;
    unsigned char arena_full = 0;
    unsigned char arena_all = 0;
    int* lent = nullptr;
    int* fill = nullptr;
    int* fill_list = nullptr;
    float* prior = nullptr;
};
struct NocMode {
    int g2 = 0;
    int split = 0;
    int memo = 0;
};
inline const NocMode& noc_mode() {
    static NocMode m;
    return m;
}
void p100_moe_rows_phase_w(const DW& A, size_t sa, const Job* jobs, const int* njobs, int njobs_cap, int T, const uint16_t* x, float* out, int phase, void* st, const unsigned* done, const unsigned* want, const int* list, int layer, unsigned* err);
}

#include "p100_iq_gemm.cuh"
#include "p100_moe_rows.cuh"

using namespace fnx;

// WP5 (FFN sweep, 9 Dec 2026): p100_moe_rows.cuh declares fnx::ktime_slot (WP1's FNX_KTIME instrumentation);
// the engine defines it in engine.cu, which this probe does not link. Null here: the kernels' ktime atomics are
// skipped (a.kt null), i.e. the probe always measures the kernels with the instrumentation off — the same
// behaviour as the engine without FNX_KTIME. If the header's declaration ever goes away, drop this stub.
namespace fnx {
unsigned long long* ktime_slot(int) { return nullptr; }
}

static void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) { std::fprintf(stderr, "cuda error %s: %s\n", where, cudaGetErrorString(e)); std::fflush(stderr); std::exit(2); }
}
static void check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "cuda error: %s\n", cudaGetErrorString(e)); std::fflush(stderr); std::exit(2); }
}
static void dalloc(void* p) { if (p) cudaFree(p); }

// one cell: median ms of 15 timed runs (3 warm-ups), GB/s of weight reads
struct Cell {
    double ms;
    double gb;
};

// WP14: workload shape. false (default) = the engine's shape: every job runs the token path for all T window
// tokens (job.n = T; exactly the engine at T=1, where the router gives 8 distinct experts x 1 token each).
// true (--n0) = the legacy weights-only shape (job.n = 0: loads + decodes weights, skips the token path),
// kept for continuity with the pre-WP14 baseline; the engine never runs it (WP8).
static bool g_job_n0 = false;

// bench one expert type over Ts (tokens) x ns (experts per launch). Returns cells[ti*nN+ni].
static std::vector<Cell> bench(int ty, const char* name, int n_out, int n_in, size_t row_bytes, const int* Ts, int nT, const int* ns, int nN) {
    std::printf("ENTER bench %s ty=%d n_out=%d n_in=%d row_bytes=%zu\n", name, ty, n_out, n_in, row_bytes); std::fflush(stdout);
    const size_t sa = size_t(n_out) * row_bytes;          // expert stride (packed)
    const size_t expert_bytes = size_t(n_out) * row_bytes;
    const int maxN = ns[nN - 1], maxT = Ts[nT - 1];

    // weights: NEXP experts of n_out rows of row_bytes; a spread pattern keeps every block scale (d) a finite non-zero fp16.
    // Filled on the HOST then copied: cudaMalloc returns DEVICE memory, which the CPU cannot read/write directly (that write is the AV).
    const size_t wbytes = size_t(NEXP) * expert_bytes;
    unsigned char* wh = new unsigned char[wbytes];
    for (size_t i = 0; i < wbytes; i++) wh[i] = (unsigned char)(0x20u + (i & 0x1Fu));
    unsigned* w = nullptr; check(cudaMalloc(&w, wbytes), "alloc weights");
    check(cudaMemcpy(w, wh, wbytes, cudaMemcpyHostToDevice), "copy weights");
    delete[] wh;
    std::printf("  weights: %zu bytes, host->device (ty=%d)\n", wbytes, ty); std::fflush(stdout);

    // activations x: [maxT][n_in] fp16; outputs Y: [maxT][n_out] fp32 (Y is kernel-written, never host-read)
    const size_t xbytes = size_t(maxT) * n_in * sizeof(__half);
    __half* xhHost = new __half[size_t(maxT) * n_in];
    for (int i = 0; i < maxT * n_in; i++) xhHost[i] = __float2half((i & 1) ? 0.75f : 1.25f);
    __half* xh = nullptr; check(cudaMalloc(&xh, xbytes), "alloc x");
    check(cudaMemcpy(xh, xhHost, xbytes, cudaMemcpyHostToDevice), "copy x");
    delete[] xhHost;
    float* Y = nullptr; check(cudaMalloc(&Y, size_t(maxT) * n_out * sizeof(float)), "alloc Y");
    std::printf("  alloc x,Y (n_out=%d n_in=%d)\n", n_out, n_in); std::fflush(stdout);

    // jobs: maxN on host, copied per (T, n) cell. Each job = one expert; y[k]=k, out[k]=k. The per-job token
    // count (job.n) is set per T below (WP14): engine shape job.n = T, legacy --n0 job.n = 0.
    std::vector<Job> hj(maxN);
    for (int e = 0; e < maxN; e++) {
        hj[e].w = e;
        for (int k = 0; k < MAXT; k++) { hj[e].y[k] = k; hj[e].out[k] = k; }
    }
    Job* dj = nullptr; check(cudaMalloc(&dj, maxN * sizeof(Job)), "alloc jobs");
    int* dnjobs = nullptr; check(cudaMalloc(&dnjobs, sizeof(int)), "alloc njobs");
    DW A{}; A.n_in = n_in; A.n_out = n_out; A.row_bytes = row_bytes; A.type = (uint32_t)ty; A.ep = nullptr;
    const uint16_t* x = reinterpret_cast<const uint16_t*>(xh);   // ldx_u = n_in/8 (uint4)
    cudaStream_t s = nullptr;

    std::vector<Cell> cells(size_t(nT) * nN);
    for (int ti = 0; ti < nT; ti++) {
        const int T = Ts[ti];
        // WP14: the engine's jobs always carry n >= 1 tokens (moe.cuh:538: job.n = the expert's routed-token
        // count; T=1 -> 8 distinct experts x 1 token). Default: every job processes all T window tokens
        // (job.n = T; the kernel caps at min(TT, n) and y[k]=k keeps every token row valid). At T>1 the engine
        // spreads the same TOPK*T pairs over more distinct experts than this grid's n column reaches - job.n=T
        // keeps the per-launch pair total n*T == TOPK*T at n=TOPK, and is exactly the engine at T=1.
        // --n0 restores job.n = 0 (the load-only shape the engine never runs).
        const int jn = g_job_n0 ? 0 : std::min(T, MAXT);
        for (int e = 0; e < maxN; e++) hj[e].n = jn;
        for (int ni = 0; ni < nN; ni++) {
            const int n = ns[ni];
            cudaMemcpy(dj, hj.data(), size_t(n) * sizeof(Job), cudaMemcpyHostToDevice);
            cudaMemcpy(dnjobs, &n, sizeof(int), cudaMemcpyHostToDevice);
            A.p = reinterpret_cast<void*>(w);
            for (int wu = 0; wu < 3; wu++) p100_moe_rows_phase(A, sa, dj, dnjobs, n, T, x, Y, 1, (void*)s);
            cudaDeviceSynchronize();
            cudaEvent_t beg, end; cudaEventCreate(&beg); cudaEventCreate(&end);
            std::vector<double> ts(15);
            for (int r = 0; r < 15; r++) {
                cudaEventRecord(beg);
                p100_moe_rows_phase(A, sa, dj, dnjobs, n, T, x, Y, 1, (void*)s);
                cudaEventRecord(end);
                cudaEventSynchronize(end);
                float el = 0; cudaEventElapsedTime(&el, beg, end);
                ts[r] = el;   // ms of one launch
            }
            std::sort(ts.begin(), ts.end());
            double med = ts[7];   // median of 15
            const size_t bytes = size_t(n) * expert_bytes;
            cells[size_t(ti) * nN + ni] = {med, bytes / (med * 1e-3) / 1e9};
        }
    }
    // table: rows T, columns n (experts). GB/s of weight reads per cell.
    std::printf("\n%s  TY=%d  n_out=%d  n_in=%d  row_bytes=%zu  expert_bytes=%zu\n", name, ty, n_out, n_in, row_bytes, expert_bytes);
    std::printf("  %6s", "T\\n");
    for (int ni = 0; ni < nN; ni++) std::printf("  %8d", ns[ni]);
    std::printf("\n");
    for (int ti = 0; ti < nT; ti++) {
        std::printf("  T=%2d", Ts[ti]);
        for (int ni = 0; ni < nN; ni++) std::printf("  %9.2f", cells[size_t(ti) * nN + ni].gb);
        std::printf("\n");
    }
    std::printf("  (GB/s = weight bytes / median ms. WP14 workload: %s)\n",
                g_job_n0 ? "job.n=0 LEGACY load-only - a weights-only rate, NOT the engine's workload"
                         : "job.n=T engine shape - at the decode point the kernel is HFMA2-bound (WP8), so this is the weight-stream rate under real compute");

    cudaFree(w); cudaFree(xh); cudaFree(Y); cudaFree(dj); cudaFree(dnjobs);
    return cells;
}

static double cell_ms(const std::vector<Cell>& c, int T, int n, const int* Ts, int nT, const int* ns, int nN) {
    for (int ti = 0; ti < nT; ti++)
        if (Ts[ti] == T)
            for (int ni = 0; ni < nN; ni++)
                if (ns[ni] == n) return c[size_t(ti) * nN + ni].ms;
    return -1.0;
}

// ----------------------------------------------------------------------------
// WP5 --sweep mode (9 Dec 2026): the FNX_ROW_G lanes-per-row sweep. FNX_ROW_G is compile-time
// (p100_moe_rows.cuh:13-16, kRowG<TY> = FNX_ROW_G for the IQ types), so the sweep is a rebuild sweep:
// mkffn.bat builds this probe once per G in {1,2,4,8} and runs --sweep on each build. This mode benches
// only the decode operating point (T=1, n=8) of the three expert types this model actually runs
// (gu IQ3_XXS TY=18, down IQ3_S TY=21, down IQ4_XS TY=23) through the real launcher, and prints one
// machine-greppable SWEEP line per (G, kernel, T) plus an OCC line with the launch shape and the
// kernel's registers/occupancy as CUDA reports them for this build (the ptxas -v numbers are in the
// build log mkffn.bat keeps). The helpers live in namespace fnx so the header's anonymous-namespace
// symbols (k_moe_rows, kRowG, TabU) resolve unqualified.
// ----------------------------------------------------------------------------
namespace fnx {

// resources + achieved occupancy of the T=1, BT=256 (FNX_ROWS_BT default) launch the sweep measures
template <int TY>
static void sweep_regs(const char* name, int N, int njobs, int sms) {
    constexpr int G = kRowG<TY>;
    constexpr int BT = 256;
    constexpr int smem = int(TabU<TY>::n) * 16;   // rows_launch_bt: the staged tables are the kernel's dynamic smem
    cudaFuncAttributes attr{};
    const cudaError_t ea = cudaFuncGetAttributes(&attr, (const void*)&k_moe_rows<TY, 1, BT, G>);
    int blocks = 0;
    const cudaError_t eb = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, (const void*)&k_moe_rows<TY, 1, BT, G>, BT, size_t(smem));
    const int gx = (N + BT / G - 1) / (BT / G);   // rows_launch_bt's grid.x; grid.y = njobs
    const int total = gx * njobs;
    const double waves = (blocks > 0 && sms > 0) ? double(total) / double(blocks * sms) : 0.0;
    std::printf("OCC G=%d kernel=%s ty=%d TT=1 BT=%d regs=%d smem=%dB attr_err=%d occ_err=%d blocks_per_sm=%d thr_per_sm=%d grid=(%d,%d)=%d bl waves=%.2f\n",
                G, name, TY, BT, attr.numRegs, smem, int(ea), int(eb), blocks, blocks * BT, gx, njobs, total, waves);
    std::fflush(stdout);
}

// the --diag launch line, computed instead of hardcoded (the old text said BT=128 G=8 regardless of the build)
static void diag_launch() {
    const char* e = std::getenv("FNX_ROWS_BT");
    const int bt = e ? std::atoi(e) : 256;   // rows_bt's default
    std::printf("  launch (rows_launch, phase 1): BT=%d (FNX_ROWS_BT), lanes/row kRowG: TY18=%d TY21=%d TY23=%d (FNX_ROW_G, compile-time), rows/block=BT/G\n",
                bt, kRowG<18>, kRowG<21>, kRowG<23>);
    const int gx_gu = (1024 + bt / kRowG<18> - 1) / (bt / kRowG<18>);
    const int gx_dn = (2048 + bt / kRowG<21> - 1) / (bt / kRowG<21>);
    std::printf("  grid @ n=8,T=1: gu TY=18 (%d,8)=%d bl  down TY=21/23 (%d,8)=%d bl\n", gx_gu, gx_gu * 8, gx_dn, gx_dn * 8);
}

static void run_sweep() {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { std::printf("cudaGetDeviceProperties failed\n"); return; }
    std::printf("\n=== --sweep: FNX_ROW_G lanes-per-row at the decode operating point (T=1, n=8; WP14 job.n=T, the engine's shape) ===\n");
    std::printf("SWEEP build: kRowG TY18=%d TY21=%d TY23=%d (compile-time FNX_ROW_G), BT=256 (FNX_ROWS_BT default), phase 1, device %s, %d SMs\n",
                kRowG<18>, kRowG<21>, kRowG<23>, p.name, p.multiProcessorCount);
    std::fflush(stdout);
    const int Ts1[] = {1}, ns8[] = {8};
    struct SRow { int ty; const char* name; int n_out; int n_in; size_t row_bytes; };
    const SRow srows[] = {
        { 18, "gu",         1024, 2048, 784 },   // IQ3_XXS: 8 groups of 98 B a row
        { 21, "down_iq3s",  2048,  512, 220 },   // IQ3_S: 2 groups of 110 B a row
        { 23, "down_iq4xs", 2048,  512, 272 },   // IQ4_XS: 2 groups of 136 B a row
    };
    for (const SRow& r : srows) {
        std::vector<Cell> cells = bench(r.ty, r.name, r.n_out, r.n_in, r.row_bytes, Ts1, 1, ns8, 1);
        const Cell& c = cells[0];
        const int g = r.ty == 18 ? kRowG<18> : r.ty == 21 ? kRowG<21> : kRowG<23>;
        std::printf("SWEEP G=%d kernel=%s ty=%d T=1 n=8 ms=%.3f gb_s=%.2f\n", g, r.name, r.ty, c.ms, c.gb);
        if (r.ty == 18) sweep_regs<18>(r.name, r.n_out, 8, p.multiProcessorCount);
        else if (r.ty == 21) sweep_regs<21>(r.name, r.n_out, 8, p.multiProcessorCount);
        else sweep_regs<23>(r.name, r.n_out, 8, p.multiProcessorCount);
        std::fflush(stdout);
    }
    std::printf("SWEEP done: 3 kernels at T=1 n=8 (one SWEEP line each above; mkffn.bat loops FNX_ROW_G 1/2/4/8)\n");
    std::fflush(stdout);
}

}  // namespace fnx

// ----------------------------------------------------------------------------
// --interleave mode (2026-12-09): test the hypothesis that the engine's slow
// FFN profile is a measurement artifact, not a slow kernel. The engine's
// profile buckets are wall-clock spans between stamps on the window stream
// (engine.cu:1833/1844). In the served config (FNX_P100_DMA=0) the missing
// experts are copied host->device by p100_cache_copy on a SECOND stream (st3)
// forked from the window stream at fork2 and joined at join2 (engine.cu:2056-
// 2069), while the gu rows run on the window stream st (engine.cu:2091) WITHOUT
// waiting for join2 (the join wait is engine.cu:2109, after the down rows). So
// the kernel that the profiler times as "gu" runs concurrently with the copy.
// If the two streams contend for the memory bus, the gu kernel's measured span
// inflates while its own work is unchanged -- exactly the ~5x gap between the
// standalone numbers (gu ~64 GB/s, down ~90) and the engine's buckets (13.4/11.4).
// This mode reproduces that interleaving and measures the inflation directly.
// ----------------------------------------------------------------------------
struct Gu {
    unsigned* w = nullptr;          // NEXP gu experts, contiguous (baseline layout)
    __half* xh = nullptr;
    float* Y = nullptr;
    Job* dj = nullptr;
    int* dnjobs = nullptr;
    DW A{};
    size_t sa = 0, expert_bytes = 0, wbytes = 0;

    // copy-kernel setup (real p100_cache_copy, gu-only 6.42 MB per layer)
    unsigned char* host_gu[8] = {};  // pinned host sources
    char* dev_slots = nullptr;       // device dest the copy writes
    int* slot_of_dev = nullptr;      // device: slot index per expert
    size_t slot_bytes = 0;
    ExpertCache ec{};
    int list[9] = {};          // host template the kernel reads; must be copied to device
    int* list_dev = nullptr;   // device copy of list (kernel reads list[0], list[1+k])
    cudaStream_t st = nullptr, st3 = nullptr;
    void* host_gu_arr = nullptr;   // pinned+mapped array that ec.host_gu points at (device reads it)

    // DMA variant: contiguous pinned src -> device dst, copied via cudaMemcpyAsync
    void* dma_src = nullptr;         // pinned
    char* dma_dst = nullptr;
    size_t dma_bytes = 0;

    // scatter-control: 8 separate blocks + gapped-stride buffer
    unsigned* blk[8] = {};
    unsigned* w_gapped = nullptr;
    size_t gapped_sa = 0;
    void* ep_dev = nullptr;      // pinned host array of 8 device pointers (ep path: separate blocks)
};

static inline void gu_launch(Gu& g, int n, int T, cudaStream_t s) {
    p100_moe_rows_phase(g.A, g.sa, g.dj, g.dnjobs, n, T, reinterpret_cast<const uint16_t*>(g.xh), g.Y, 1, s);
}

// baseline gu allocation: same contiguous weights/activations/jobs as bench(18)
static void gu_alloc(Gu& g) {
    const int n_out = 1024, n_in = 2048; const size_t row_bytes = 784;
    g.expert_bytes = size_t(n_out) * row_bytes;          // 802816
    g.sa = g.expert_bytes;
    g.wbytes = size_t(NEXP) * g.expert_bytes;
    unsigned char* wh = new unsigned char[g.wbytes];
    for (size_t i = 0; i < g.wbytes; i++) wh[i] = (unsigned char)(0x20u + (i & 0x1Fu));
    check(cudaMalloc(&g.w, g.wbytes), "gu w");
    check(cudaMemcpy(g.w, wh, g.wbytes, cudaMemcpyHostToDevice), "gu w");
    delete[] wh;
    const size_t xbytes = size_t(MAXT) * n_in * sizeof(__half);
    __half* xhH = new __half[size_t(MAXT) * n_in];
    for (int i = 0; i < MAXT * n_in; i++) xhH[i] = __float2half((i & 1) ? 0.75f : 1.25f);
    check(cudaMalloc(&g.xh, xbytes), "gu x");
    check(cudaMemcpy(g.xh, xhH, xbytes, cudaMemcpyHostToDevice), "gu x");
    delete[] xhH;
    check(cudaMalloc(&g.Y, size_t(MAXT) * n_out * sizeof(float)), "gu Y");
    std::vector<Job> hj(8);
    // WP14: job.n = 1 - interleave runs at T=1 n=8, the engine's decode operating point (the old n=0 measured
    // the load-only workload's span under the copy, not the engine's).
    for (int e = 0; e < 8; e++) { hj[e].w = e; hj[e].n = 1; for (int k = 0; k < MAXT; k++) { hj[e].y[k]=k; hj[e].out[k]=k; } }
    check(cudaMalloc(&g.dj, 8 * sizeof(Job)), "gu dj");
    check(cudaMemcpy(g.dj, hj.data(), 8 * sizeof(Job), cudaMemcpyHostToDevice), "gu dj");
    check(cudaMalloc(&g.dnjobs, sizeof(int)), "gu dnjobs");
    int n = 8; check(cudaMemcpy(g.dnjobs, &n, sizeof(int), cudaMemcpyHostToDevice), "gu dnjobs");
    g.A = DW{}; g.A.n_in = n_in; g.A.n_out = n_out; g.A.row_bytes = row_bytes; g.A.type = T_IQ3_XXS; g.A.ep = nullptr; g.A.p = reinterpret_cast<void*>(g.w);
}

// build a valid ExpertCache for the REAL p100_cache_copy, gu-only: copy n experts'
// gu rows (802816 B each) from pinned host to device slots. gu_stride==dn_off[p],
// gu_stride+0==slot_bytes[p] (the kernel's sanity check at p100_moe_rows.cuh:1116).
static void copy_setup(Gu& g) {
    const size_t gu_bytes = g.expert_bytes;   // per expert
    g.slot_bytes = gu_bytes;                    // gu-only slot
    const int N = 8;
    for (int e = 0; e < N; e++) {
        cudaHostAlloc((void**)&g.host_gu[e], gu_bytes, cudaHostAllocDefault);
        unsigned char* h = g.host_gu[e];
        for (size_t i = 0; i < gu_bytes; i++) h[i] = (unsigned char)(0x40u + (i & 0x3Fu) + (e & 0xF));
    }
    check(cudaMalloc(&g.dev_slots, size_t(N) * g.slot_bytes), "gu dev_slots");
    int* sod = nullptr; check(cudaMalloc(&sod, N * sizeof(int)), "gu slot_of");
    int sv[8] = {0,1,2,3,4,5,6,7};
    check(cudaMemcpy(sod, sv, sizeof(sv), cudaMemcpyHostToDevice), "gu slot_of");
    g.ec = ExpertCache{};
    g.ec.pool_of[0] = 0;
    g.ec.dn_off[0] = gu_bytes;
    g.ec.slot_bytes[0] = g.slot_bytes;
    g.ec.s0[0] = 0;
    g.ec.pool[0] = g.dev_slots;
    g.ec.slot_of = sod;
    g.slot_of_dev = sod;   // so run_interleave can free the device slot-index array
    // ec.host_gu is a pointer TO an array of host char-pointers. The kernel (on device)
    // reads these sources, so the array and the buffers must be MAPPED pinned memory
    // (the engine uses cudaHostAllocMapped for ec.host_gu); plain host/pinned is not
    // reliably device-readable here -> illegal address.
    for (int e = 0; e < N; e++)
        check(cudaHostAlloc((void**)&g.host_gu[e], gu_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "gu host_gu");
    cudaHostAlloc(&g.host_gu_arr, sizeof(void*) * N, cudaHostAllocMapped | cudaHostAllocPortable);
    for (int e = 0; e < N; e++) ((const char**)g.host_gu_arr)[e] = reinterpret_cast<const char*>(g.host_gu[e]);
    g.ec.host_gu = (const char**)g.host_gu_arr;
    g.list[0] = N;
    for (int e = 0; e < N; e++) g.list[1 + e] = e;
    // kernel reads list[0], list[1+k] as DEVICE pointers; g.list is host, so copy it.
    check(cudaMalloc(&g.list_dev, sizeof(int) * 9), "gu list_dev");
    check(cudaMemcpy(g.list_dev, g.list, sizeof(int) * 9, cudaMemcpyHostToDevice), "gu list_dev cp");
}

// DMA-variant buffers: contiguous pinned host -> device, copied by cudaMemcpyAsync
static void dma_setup(Gu& g) {
    g.dma_bytes = g.expert_bytes * 8;             // 6.42 MB
    cudaHostAlloc(&g.dma_src, g.dma_bytes, cudaHostAllocDefault);
    unsigned char* h = (unsigned char*)g.dma_src;
    for (size_t i = 0; i < g.dma_bytes; i++) h[i] = (unsigned char)(0x60u + (i & 0x7Fu));
    check(cudaMalloc(&g.dma_dst, g.dma_bytes), "gu dma_dst");
}

// scatter-control buffers: 8 SEPARATE 802816-byte blocks (deliberately scattered)
// plus a gapped-stride buffer (experts spaced slot_bytes apart, like the arena)
static void scatter_setup(Gu& g) {
    // 8 SEPARATE 802816-byte blocks (deliberately scattered). Fill on the HOST then
    // copy: cudaMalloc returns DEVICE memory, which the CPU cannot write directly (that
    // write is the access violation).
    unsigned char* hbuf = new unsigned char[g.expert_bytes];
    for (int e = 0; e < 8; e++) {
        check(cudaMalloc(&g.blk[e], g.expert_bytes), "gu blk");
        for (size_t i = 0; i < g.expert_bytes; i++) hbuf[i] = (unsigned char)(0x20u + (i & 0x1Fu) + (e << 3));
        check(cudaMemcpy(g.blk[e], hbuf, g.expert_bytes, cudaMemcpyHostToDevice), "gu blk cp");
    }
    delete[] hbuf;
    g.gapped_sa = g.expert_bytes + 65536;         // 64 KB gap between experts (arena slot stride)
    check(cudaMalloc(&g.w_gapped, g.gapped_sa * 8), "gu w_gapped");
    unsigned char* base = (unsigned char*)g.w_gapped;
    // gapped buffer is one contiguous device alloc: fill host then copy.
    unsigned char* gbuf = new unsigned char[g.gapped_sa * 8];
    for (int e = 0; e < 8; e++)
        for (size_t i = 0; i < g.expert_bytes; i++)
            gbuf[size_t(e) * g.gapped_sa + i] = (unsigned char)(0x20u + (i & 0x1Fu) + (e << 3));
    check(cudaMemcpy(base, gbuf, g.gapped_sa * 8, cudaMemcpyHostToDevice), "gu w_gapped cp");
    delete[] gbuf;
    // ep table: pinned host array of device pointers, one per block (kernel reads a.ep[we_i])
    cudaHostAlloc(&g.ep_dev, sizeof(void*) * 8, cudaHostAllocDefault);
    for (int e = 0; e < 8; e++) ((void**)g.ep_dev)[e] = g.blk[e];
}

static double median15(std::vector<double>& ts) { std::sort(ts.begin(), ts.end()); return ts[7]; }

// time one gu launch alone on the default stream (median of 15, 3 warmups)
static double time_gu_single(Gu& g, int n, int T) {
    for (int w = 0; w < 3; w++) gu_launch(g, n, T, nullptr);
    cudaDeviceSynchronize();
    cudaEvent_t beg, end; cudaEventCreate(&beg); cudaEventCreate(&end);
    std::vector<double> ts(15);
    for (int r = 0; r < 15; r++) {
        cudaEventRecord(beg); gu_launch(g, n, T, nullptr); cudaEventRecord(end);
        cudaEventSynchronize(end); float el = 0; cudaEventElapsedTime(&el, beg, end); ts[r] = el;
    }
    cudaEventDestroy(beg); cudaEventDestroy(end);
    return median15(ts);
}

// time the copy kernel alone on the default stream (median of 15, 3 warmups)
static double time_copy_single(Gu& g) {
    for (int w = 0; w < 3; w++) p100_cache_copy(0, g.expert_bytes, 0, g.ec, g.list_dev, nullptr);
    cudaDeviceSynchronize();
    cudaEvent_t beg, end; cudaEventCreate(&beg); cudaEventCreate(&end);
    std::vector<double> ts(15);
    for (int r = 0; r < 15; r++) {
        cudaEventRecord(beg); p100_cache_copy(0, g.expert_bytes, 0, g.ec, g.list_dev, nullptr); cudaEventRecord(end);
        cudaEventSynchronize(end); float el = 0; cudaEventElapsedTime(&el, beg, end); ts[r] = el;
    }
    cudaEventDestroy(beg); cudaEventDestroy(end);
    return median15(ts);
}

// interleave: two non-blocking streams, fork st3 from st, round-robin gu(st)+copy(st3),
// join after. Time each gu with events on st (the span the profiler sees) and each
// copy on st3; also measure end-to-end wall time of both streams vs the sum of the
// standalone times. Distinguishes "serialization inflates the event span" from
// "the kernels genuinely slow down".
static void interleave_kernel(Gu& g, int n, int T, int burst) {
    cudaStreamCreateWithFlags(&g.st, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&g.st3, cudaStreamNonBlocking);
    double gu_base = time_gu_single(g, n, T);
    double copy_base = time_copy_single(g);
    std::printf("  [copy-kernel interleave] burst=%d gu+copy round-robin\n", burst);
    std::printf("    baseline gu (alone)        : %6.3f ms   %.1f GB/s\n", gu_base, size_t(n)*g.expert_bytes / (gu_base*1e-3)/1e9);
    std::printf("    copy 6.42MB (alone)        : %6.3f ms   %.1f GB/s  (H2D rate of the interim path)\n",
                copy_base, g.dma_bytes / (copy_base*1e-3)/1e9);

    cudaEvent_t fork, join; cudaEventCreate(&fork); cudaEventCreate(&join);
    // warmup interleaved
    cudaEventRecord(fork, g.st); cudaStreamWaitEvent(g.st3, fork, 0);
    for (int w = 0; w < 3; w++) { gu_launch(g, n, T, g.st); p100_cache_copy(0, g.expert_bytes, 0, g.ec, g.list_dev, g.st3); }
    cudaEventRecord(join, g.st3); cudaStreamWaitEvent(g.st, join, 0); cudaDeviceSynchronize();
    // timed burst
    std::vector<double> gu_span(burst), copy_span(burst);
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < burst; r++) {
        cudaEventRecord(fork, g.st); cudaStreamWaitEvent(g.st3, fork, 0);
        cudaEvent_t gb, ge; cudaEventCreate(&gb); cudaEventCreate(&ge);
        cudaEventRecord(gb, g.st); gu_launch(g, n, T, g.st); cudaEventRecord(ge, g.st);
        cudaEvent_t cb, ce; cudaEventCreate(&cb); cudaEventCreate(&ce);
        cudaEventRecord(cb, g.st3); p100_cache_copy(0, g.expert_bytes, 0, g.ec, g.list_dev, g.st3); cudaEventRecord(ce, g.st3);
        cudaEventSynchronize(ge); cudaEventSynchronize(ce);
        float eg = 0, ecp = 0; cudaEventElapsedTime(&eg, gb, ge); cudaEventElapsedTime(&ecp, cb, ce);
        gu_span[r] = eg; copy_span[r] = ecp;
        cudaEventDestroy(gb); cudaEventDestroy(ge); cudaEventDestroy(cb); cudaEventDestroy(ce);
    }
    cudaEventRecord(join, g.st3); cudaStreamWaitEvent(g.st, join, 0); cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    double e2e = std::chrono::duration<double>(t1 - t0).count() * 1000.0;   // ms
    double gu_med = median15(gu_span), copy_med = median15(copy_span);
    double sum_standalone = (gu_base + copy_base) * burst;
    double max_standalone = std::max(gu_base, copy_base) * burst;
    std::printf("    gu span interleaved        : %6.3f ms   %6.2fx baseline   (profiler's gu span)\n", gu_med, gu_med / gu_base);
    std::printf("    copy span interleaved      : %6.3f ms   %6.2fx standalone\n", copy_med, copy_med / copy_base);
    std::printf("    end-to-end wall (both str) : %6.3f ms   vs sum-standalone %.3f  vs max-standalone %.3f\n",
                e2e, sum_standalone, max_standalone);
    std::printf("    => gu inflation %.2fx; combined %.2fx serialized-sum (1.0=fully serialized, ~max/sum=fully overlapped)\n",
                gu_med / gu_base, e2e / sum_standalone);
    cudaEventDestroy(fork); cudaEventDestroy(join);
    cudaStreamDestroy(g.st); cudaStreamDestroy(g.st3);
}

// DMA variant: same interleaving but copies via cudaMemcpyAsync on st3
static void interleave_dma(Gu& g, int n, int T, int burst) {
    cudaStream_t s = nullptr;
    for (int w = 0; w < 3; w++) cudaMemcpyAsync(g.dma_dst, g.dma_src, g.dma_bytes, cudaMemcpyHostToDevice, s);
    cudaDeviceSynchronize();
    cudaEvent_t cbeg, cend; cudaEventCreate(&cbeg); cudaEventCreate(&cend);
    std::vector<double> cts(15);
    for (int r = 0; r < 15; r++) { cudaEventRecord(cbeg); cudaMemcpyAsync(g.dma_dst, g.dma_src, g.dma_bytes, cudaMemcpyHostToDevice, s); cudaEventRecord(cend); cudaEventSynchronize(cend); float el=0; cudaEventElapsedTime(&el, cbeg, cend); cts[r]=el; }
    cudaEventDestroy(cbeg); cudaEventDestroy(cend);
    std::sort(cts.begin(), cts.end());
    double dma_base = cts[7];
    cudaStreamCreateWithFlags(&g.st, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&g.st3, cudaStreamNonBlocking);
    double gu_base = time_gu_single(g, n, T);
    std::printf("  [memcpyAsync interleave] burst=%d\n", burst);
    std::printf("    dma copy 6.42MB (alone)    : %6.3f ms   %.1f GB/s\n", dma_base, g.dma_bytes / (dma_base*1e-3)/1e9);
    cudaEvent_t fork, join; cudaEventCreate(&fork); cudaEventCreate(&join);
    cudaEventRecord(fork, g.st); cudaStreamWaitEvent(g.st3, fork, 0);
    for (int w = 0; w < 3; w++) { gu_launch(g, n, T, g.st); cudaMemcpyAsync(g.dma_dst, g.dma_src, g.dma_bytes, cudaMemcpyHostToDevice, g.st3); }
    cudaEventRecord(join, g.st3); cudaStreamWaitEvent(g.st, join, 0); cudaDeviceSynchronize();
    std::vector<double> gu_span(burst);
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int r = 0; r < burst; r++) {
        cudaEventRecord(fork, g.st); cudaStreamWaitEvent(g.st3, fork, 0);
        cudaEvent_t gb, ge; cudaEventCreate(&gb); cudaEventCreate(&ge);
        cudaEventRecord(gb, g.st); gu_launch(g, n, T, g.st); cudaEventRecord(ge, g.st);
        cudaMemcpyAsync(g.dma_dst, g.dma_src, g.dma_bytes, cudaMemcpyHostToDevice, g.st3);
        cudaEventSynchronize(ge); float eg = 0; cudaEventElapsedTime(&eg, gb, ge); gu_span[r] = eg;
        cudaEventDestroy(gb); cudaEventDestroy(ge);
    }
    cudaEventRecord(join, g.st3); cudaStreamWaitEvent(g.st, join, 0); cudaDeviceSynchronize();
    auto t1 = std::chrono::high_resolution_clock::now();
    double e2e = std::chrono::duration<double>(t1 - t0).count() * 1000.0;
    double gu_med = median15(gu_span);
    double sum_standalone = (gu_base + dma_base) * burst;
    std::printf("    gu span interleaved        : %6.3f ms   %6.2fx baseline   (profiler's gu span)\n", gu_med, gu_med / gu_base);
    std::printf("    end-to-end wall (both str) : %6.3f ms   vs sum-standalone %.3f   (1.0=serialized)\n", e2e, e2e / sum_standalone);
    cudaEventDestroy(fork); cudaEventDestroy(join);
    cudaStreamDestroy(g.st); cudaStreamDestroy(g.st3);
}

// scatter control: baseline gu with experts in scattered 8 separate blocks (via the
// ep pointer-table path, the only way the kernel indexes non-contiguous blocks), and
// with a gapped stride (arena slot layout, via the wa+e*sa path) -- both vs contiguous.
static void scatter_control(Gu& g, int n, int T) {
    // contiguous baseline: expert e at A.p + e*expert_bytes, ep path off
    Gu gc = g; gc.A = g.A; gc.A.p = reinterpret_cast<void*>(g.w); gc.A.ep = nullptr; gc.sa = g.expert_bytes;
    double gcontig = time_gu_single(gc, n, T);
    // scattered: 8 separate blocks, kernel reads expert e from A.ep[e] = blk[e]
    Gu gs = g; gs.A = g.A; gs.A.p = reinterpret_cast<void*>(g.w); gs.A.ep = reinterpret_cast<const char* const*>(g.ep_dev); gs.sa = g.expert_bytes;
    double gscatter = time_gu_single(gs, n, T);
    // gapped stride: experts spaced gapped_sa apart, ep path off
    Gu gg = g; gg.A = g.A; gg.A.p = reinterpret_cast<void*>(g.w_gapped); gg.A.ep = nullptr; gg.sa = g.gapped_sa;
    double ggap = time_gu_single(gg, n, T);
    std::printf("  [scatter control] T=%d n=%d\n", T, n);
    std::printf("    contiguous baseline         : %6.3f ms   %.1f GB/s\n", gcontig, size_t(n)*g.expert_bytes / (gcontig*1e-3)/1e9);
    std::printf("    8 separate blocks (ep path) : %6.3f ms   %.1f GB/s   (%.2fx contiguous)\n", gscatter, size_t(n)*g.expert_bytes / (gscatter*1e-3)/1e9, gscatter / gcontig);
    std::printf("    gapped stride (+64KB/expert): %6.3f ms   %.1f GB/s   (%.2fx contiguous)\n", ggap, size_t(n)*g.expert_bytes / (ggap*1e-3)/1e9, ggap / gcontig);
}

static void run_interleave() {
    std::printf("\n=== --interleave: copy-kernel inflation of the gu span ===\n");
    std::fflush(stdout);
    Gu g; gu_alloc(g); copy_setup(g); dma_setup(g); scatter_setup(g);
    const int n = 8, T = 1, burst = 8;
    interleave_kernel(g, n, T, burst);
    interleave_dma(g, n, T, burst);
    scatter_control(g, n, T);
    // free
    cudaFree(g.w); cudaFree(g.xh); cudaFree(g.Y); cudaFree(g.dj); cudaFree(g.dnjobs);
    for (int e = 0; e < 8; e++) { if (g.host_gu[e]) cudaFreeHost(g.host_gu[e]); cudaFree(g.blk[e]); }
    cudaFree(g.dev_slots); cudaFree(g.slot_of_dev); cudaFree(g.dma_src); cudaFree(g.dma_dst); cudaFree(g.w_gapped);
    cudaFree(g.list_dev);
    cudaFreeHost(g.ep_dev);
    cudaFreeHost(g.host_gu_arr);
}

// ============================================================================
// --selflock: reproduce the engine's DMA=1 producer/consumer hand-off and test
// whether the emulated cuStreamWriteValue32 (a stream memop) self-locks behind
// the window's spin kernel. Engine: k_dma_wait (<<<1,32>>, p100_dma.cuh:89) spins
// on d->flag>=want with a clock64() budget on the window stream st; the copier
// thread on an independent non-blocking stream cs does two cudaMemcpyAsync then
// sets d->flag via cuStreamWriteValue32 (a stream memop, emulated here). If the
// emulated memop runs as a GPU kernel and concurrentKernels=1 blocks it behind
// the resident spin kernel, the flag is never written during the wait -> timeout.
// ============================================================================
#include <cuda.h>

// device word-set modelling DmaDev (want/flag/err)
struct SDev { unsigned want; unsigned flag; unsigned err; };

// consumer: k_dma_wait model. Spin on d->flag>=want with a cycle budget; set
// satisfied (flag reached) or timed_out (budget spent). Single warp (32 threads).
__global__ void __launch_bounds__(32) k_spin(SDev* d, unsigned want, unsigned long long budget,
                                             unsigned* satisfied, unsigned* timed_out) {
    __shared__ unsigned long long limit;
    if (threadIdx.x == 0) limit = clock64() + budget;
    __syncwarp();
    unsigned done = 0;
    while (!done) {
        if (((volatile unsigned*)&d->flag)[0] >= want) { done = 1; }
        else if (clock64() > limit) { *timed_out = 1; done = 1; }
    }
    if (*timed_out == 0) *satisfied = 1;
}
// consumer control: just exits (variant D)
__global__ void k_exit(void) { }
// consumer baseline: spins a fixed cycle count regardless of the flag
__global__ void k_fixedtime(unsigned long long budget) {
    __shared__ unsigned long long limit;
    if (threadIdx.x == 0) limit = clock64() + budget;
    __syncwarp();
    while (clock64() < limit) { }
}
// producer flag-by-kernel: flag = seq
__global__ void k_setflag(unsigned* flag, unsigned seq) { *flag = seq; }

static const size_t BIG_BYTES = 1258291u;   // ~1.2 MB, like one engine expert copy
static const unsigned long long SPIN_BUDGET = 200000000ULL;   // 2e8 cycles (~0.12 s @1.7 GHz)
static const int NITER = 40;

static void run_selflock() {
    std::printf("\n=== --selflock: emulated-memop self-lock behind the window spin ===\n");
    std::fflush(stdout);

    // driver: is the stream-memop supported natively or emulated as a kernel?
    CUresult r = cuInit(0);
    if (r != CUDA_SUCCESS) { std::printf("  cuInit failed: %d\n", (int)r); std::fflush(stdout); return; }
    CUdevice dev = 0; cuDeviceGet(&dev, 0);
    int canMemOp = 0; cuDeviceGetAttribute(&canMemOp, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, dev);
    std::printf("  CU_DEVICE_CAN_USE_STREAM_MEM_OPS = %d (%s)\n", canMemOp,
                canMemOp ? "native stream memop" : "EMULATED as a GPU kernel");
    std::fflush(stdout);

    // device memory: the hand-off word-set, the big-copy dest, satisfied/timed-out flags
    SDev* d = nullptr; check(cudaMalloc(&d, sizeof(SDev)), "selflock d");
    unsigned* d_sat = nullptr; check(cudaMalloc(&d_sat, sizeof(unsigned)), "selflock sat");
    unsigned* d_tmo = nullptr; check(cudaMalloc(&d_tmo, sizeof(unsigned)), "selflock tmo");
    unsigned* dst = nullptr; check(cudaMalloc(&dst, BIG_BYTES), "selflock dst");
    // pinned source for the big copy (must be pinned for a real async H2D)
    unsigned char* src = nullptr; check(cudaHostAlloc((void**)&src, BIG_BYTES, cudaHostAllocDefault), "selflock src");
    for (size_t i = 0; i < BIG_BYTES; i++) src[i] = (unsigned char)(0x5Au + (i & 0x7u));

    cudaStream_t st = nullptr, cs = nullptr;
    check(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "selflock st");
    check(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "selflock cs");

    // flag-set mechanism variants, each ordered AFTER the big copy on cs.
    // d is device memory (cudaMalloc), so &d->flag is a valid CUdeviceptr too.
    auto setFlagA = [&](unsigned seq) {   // A: memop cuStreamWriteValue32 (engine's exact mechanism)
        cuStreamWriteValue32((CUstream)cs, (CUdeviceptr)&d->flag, seq, 0);
    };
    auto setFlagB = [&](unsigned seq) {   // B: flag-by-copy, 4-byte H2D cudaMemcpyAsync after the big copy
        cudaMemcpyAsync((void*)&d->flag, &seq, sizeof(unsigned), cudaMemcpyHostToDevice, cs);
    };
    auto setFlagC = [&](unsigned seq) {   // C: flag-by-kernel <<<1,1>>> on cs
        k_setflag<<<1, 1, 0, cs>>>((unsigned*)&d->flag, seq);
    };

    // per-variant driver: spin on st (want=seq) then producer on cs (big copy + flag-set)
    auto runVariant = [&](const char* name, int variant, bool spin) {
        unsigned long long t0 = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        int sat = 0, tmo = 0, landed = 0;
        for (int i = 0; i < NITER; i++) {
            unsigned seq = (unsigned)(i + 1);
            check(cudaMemset(d_tmo, 0, sizeof(unsigned)));
            check(cudaMemset(d_sat, 0, sizeof(unsigned)));
            if (spin) k_spin<<<1, 32, 0, st>>>(d, seq, SPIN_BUDGET, d_sat, d_tmo);
            else      k_exit<<<1, 1, 0, st>>>();
            check(cudaMemcpyAsync(dst, src, BIG_BYTES, cudaMemcpyHostToDevice, cs));
            if (variant == 1) setFlagA(seq);
            else if (variant == 2) setFlagB(seq);
            else setFlagC(seq);
            check(cudaStreamSynchronize(st));
            check(cudaStreamSynchronize(cs));
            unsigned s = 0, t = 0;
            check(cudaMemcpy(&s, d_sat, sizeof(unsigned), cudaMemcpyDeviceToHost));
            check(cudaMemcpy(&t, d_tmo, sizeof(unsigned), cudaMemcpyDeviceToHost));
            sat += (s != 0); tmo += (t != 0);
            // bytes landed? read back three spread offsets and compare to the source
            // pattern src[i] = 0x5A + (i & 7). (dst is device memory.)
            unsigned char* dstc = reinterpret_cast<unsigned char*>(dst);
            size_t offs[3] = {0u, BIG_BYTES / 2u, BIG_BYTES - 8u};
            unsigned char rb[8]; bool ok = true;
            for (int z = 0; z < 3; z++) {
                check(cudaMemcpy(rb, dstc + offs[z], 8, cudaMemcpyDeviceToHost));
                for (int i = 0; i < 8; i++)
                    if (rb[i] != (unsigned char)(0x5Au + ((offs[z] + (size_t)i) & 7u))) ok = false;
            }
            landed += ok;
        }
        unsigned long long t1 = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        double ms = (t1 - t0) / 1e6;
        std::printf("  %-16s spin=%-5s satisfied=%2d  timed_out=%2d  bytes_landed=%2d/%d  e2e=%.3f ms\n",
                    name, spin ? "yes" : "no", sat, tmo, landed, NITER, ms);
        std::fflush(stdout);
    };

    std::printf("--- producer/consumer hand-off, N=%d, budget=%llu cycles ---\n", NITER, SPIN_BUDGET);
    runVariant("A. memop",       1, true);
    runVariant("B. flag-by-copy",2, true);
    runVariant("C. flag-by-kernel",3, true);
    runVariant("D. no-spin ctrl",1, false);

    // baselines
    std::printf("--- baselines ---\n");
    auto prodOnly = [&](const char* name, int variant) {
        unsigned long long t0 = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        unsigned seq = 7;
        check(cudaMemset((void*)&d->flag, 0, sizeof(unsigned)));
        check(cudaMemcpyAsync(dst, src, BIG_BYTES, cudaMemcpyHostToDevice, cs));
        if (variant == 1) setFlagA(seq); else if (variant == 2) setFlagB(seq); else setFlagC(seq);
        check(cudaStreamSynchronize(cs));
        unsigned long long t1 = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        double ms = (t1 - t0) / 1e6;
        // confirm the flag actually landed
        unsigned fb = 0; check(cudaMemcpy(&fb, (void*)&d->flag, sizeof(unsigned), cudaMemcpyDeviceToHost));
        std::printf("  %-16s no-consumer  e2e=%.3f ms  flag_now=%u (want %u)\n", name, ms, fb, seq);
        std::fflush(stdout);
    };
    prodOnly("A. memop",       1);
    prodOnly("B. flag-by-copy",2);
    prodOnly("C. flag-by-kernel",3);

    // fixed-time consumer (spins a set cycle count, ignores flag) vs this producer
    auto fixedTime = [&](const char* name, int variant) {
        unsigned long long t0 = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        unsigned seq = 5;
        k_fixedtime<<<1, 1, 0, st>>>(SPIN_BUDGET);
        check(cudaMemcpyAsync(dst, src, BIG_BYTES, cudaMemcpyHostToDevice, cs));
        if (variant == 1) setFlagA(seq); else if (variant == 2) setFlagB(seq); else setFlagC(seq);
        check(cudaStreamSynchronize(st));
        check(cudaStreamSynchronize(cs));
        unsigned long long t1 = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::high_resolution_clock::now().time_since_epoch()).count();
        double ms = (t1 - t0) / 1e6;
        std::printf("  %-16s fixed-time-consumer  e2e=%.3f ms (consumer finishes after budget, ignores flag)\n", name, ms);
        std::fflush(stdout);
    };
    fixedTime("A. memop",       1);
    fixedTime("B. flag-by-copy",2);

    // free
    cudaStreamDestroy(st); cudaStreamDestroy(cs);
    cudaFree(d); cudaFree(d_sat); cudaFree(d_tmo); cudaFree(dst);
    cudaFreeHost(src);
}

int main() {
    bool interleave = false, selflock = false, sweep = false, n0 = false;
    for (int a = 1; a < __argc; a++) {
        if (std::strcmp(__argv[a], "--interleave") == 0) interleave = true;
        if (std::strcmp(__argv[a], "--selflock") == 0) selflock = true;
        if (std::strcmp(__argv[a], "--sweep") == 0) sweep = true;
        if (std::strcmp(__argv[a], "--n0") == 0) n0 = true;
    }
    g_job_n0 = n0;

    const int Ts[] = {1, 2, 4, 8, 16};   const int nT = 5;
    const int ns[] = {1, 2, 4, 8};        const int nN = 4;

    std::printf("probe_ffn: decode-window MoE FFN, FNX_Q35, sm_61\n");
    std::fflush(stdout);
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { std::printf("cudaGetDeviceProperties failed\n"); std::fflush(stdout); return 1; }
    std::printf("device: %s  SMs=%d  core=%.0f MHz  bus=%d-bit  L2=%d MB  DRAM=%.0f GB/s\n", p.name, p.multiProcessorCount,
                p.clockRate / 1000.0, p.memoryBusWidth, p.l2CacheSize / 1024 / 1024, p.totalGlobalMem / 1024.0 / 1024.0 / 1024.0);
    std::printf("  concurrentKernels=%d (1=kernels on different streams CAN overlap in exec)\n", p.concurrentKernels);
    std::printf("MODE=%s\n", g_job_n0
        ? "n0-legacy (job.n=0: weights load+decode only, token path skipped - the pre-WP14 baseline's workload; the engine never runs this)"
        : "engine (job.n=T: every job runs the token path for all T window tokens; T=1 n=8 = the engine's decode operating point)");
    std::fflush(stdout);

    if (interleave) { run_interleave(); return 0; }
    if (selflock) { run_selflock(); return 0; }
    if (sweep) { fnx::run_sweep(); return 0; }

    std::vector<Cell> gu, iq3s, iq4x;
    try {
        gu = bench(18, "gu  IQ3_XXS", 1024, 2048, 784, Ts, nT, ns, nN);
        iq3s = bench(21, "down IQ3_S", 2048, 512, 220, Ts, nT, ns, nN);
        iq4x = bench(23, "down IQ4_XS", 2048, 512, 272, Ts, nT, ns, nN);

        // implied per-layer cost at T=1, n=8 (TOPK) for the real mix: 40 layers = 24 IQ3_S down + 16 IQ4_XS down
        const double gu_ms = cell_ms(gu, 1, 8, Ts, nT, ns, nN);
        const double d3_ms = cell_ms(iq3s, 1, 8, Ts, nT, ns, nN);
        const double d4_ms = cell_ms(iq4x, 1, 8, Ts, nT, ns, nN);
        const double down_ms = (24.0 * d3_ms + 16.0 * d4_ms) / 40.0;
        const double layer_ms = gu_ms + down_ms;
        const double gu_gb = size_t(8) * 802816 / (gu_ms * 1e-3) / 1e9;
        const double d3_gb = size_t(8) * 450560 / (d3_ms * 1e-3) / 1e9;
        const double d4_gb = size_t(8) * 557056 / (d4_ms * 1e-3) / 1e9;

        std::printf("\n--- implied per-layer cost, T=1, n=8 (real Qwen4-35B mix, job.n=%s) ---\n", g_job_n0 ? "0 LEGACY" : "T");
        std::printf("  gu  IQ3_XXS : %6.3f ms/layer   %.1f GB/s   (WP8's in-engine wall ~0.51 ms/launch)\n", gu_ms, gu_gb);
        std::printf("  down IQ3_S  : %6.3f ms/layer   %.1f GB/s\n", d3_ms, d3_gb);
        std::printf("  down IQ4_XS : %6.3f ms/layer   %.1f GB/s\n", d4_ms, d4_gb);
        std::printf("  down (mix)  : %6.3f ms/layer\n", down_ms);
        std::printf("  layer total : %6.3f ms/layer  ->  ~%.1f tok/s (one layer per token, T=1)\n", layer_ms, 1000.0 / layer_ms);

        // WP14: the targets are WP8's measured in-engine walls per launch at T=1 (gu_true 20.32-20.63 ms over
        // 40 launches, down_true 11.04 / 40; logs/wp8-run). With the engine-shape default (job.n=T) both sides
        // are the same workload, so this is a direct standalone-vs-in-engine comparison; with --n0 it is not
        // meaningful (load-only vs the real thing) and the numbers are for continuity only.
        const double gu_target = 0.51, down_target = 0.28;
        const double gu_ratio = gu_target / gu_ms, down_ratio = down_target / down_ms;
        const bool close = gu_ms <= 2 * gu_target && gu_ms >= gu_target / 2 && down_ms <= 2 * down_target && down_ms >= down_target / 2;
        std::printf("\n  vs WP8's measured in-engine wall (T=1, n=8, TOPK=8; job.n=%s):\n", g_job_n0 ? "0 LEGACY - not comparable" : "T");
        std::printf("    gu  IQ3_XXS : %1.1fx target  (%.3f ms vs %.2f)\n", gu_ratio, gu_ms, gu_target);
        std::printf("    down(mix)   : %1.1fx target  (%.3f ms vs %.2f)\n", down_ratio, down_ms, down_target);
        std::printf("\n  %s\n", close ? "PASS: within 2x of the in-engine wall" : "OFF: outside 2x of the in-engine wall");
        if (!close) std::printf("      (%1.1fx gu / %1.1fx down vs target ms)\n", gu_ratio, down_ratio);
        if (g_job_n0) {
            std::printf("  NOTE: this run is the legacy job.n=0 workload - the engine never runs it (WP8); the\n");
            std::printf("  numbers are for continuity with the pre-WP14 baseline only. Rerun without --n0 for\n");
            std::printf("  the engine's shape (WP8: sustained n=1 gu 0.500 ms == the in-engine 0.504 within 1%).\n");
        }

#ifdef FNX_DIAG
        std::printf("\n--- diag ---\n");
        std::printf("  device: %s  %d SMs  core=%.0f MHz  256-bit  L2=%d MB  %d GB DRAM (~256 GB/s spec)\n", p.name, p.multiProcessorCount,
                    p.clockRate / 1000.0, p.l2CacheSize / 1024 / 1024, (int)(p.totalGlobalMem / 1024.0 / 1024.0 / 1024.0));
        fnx::diag_launch();
        std::printf("  regs/shared per kernel: this build's log (nvcc --ptxas-options=-v, kept by mkffn.bat) or the OCC lines of --sweep\n");
        std::printf("  achieved of ~256 GB/s: gu %.0f%%  down IQ3_S %.0f%%  down IQ4_XS %.0f%%\n", gu_gb / 256.0 * 100, d3_gb / 256.0 * 100, d4_gb / 256.0 * 100);
#endif
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        std::fflush(stdout);
    }

    return 0;
}
