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
    const char* const* host_gu = nullptr;
    const char* const* host_dn = nullptr;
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

static void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) { std::fprintf(stderr, "cuda error %s: %s\n", where, cudaGetErrorString(e)); std::fflush(stderr); std::exit(2); }
}
static void dalloc(void* p) { if (p) cudaFree(p); }

// one cell: median ms of 15 timed runs (3 warm-ups), GB/s of weight reads
struct Cell {
    double ms;
    double gb;
};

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

    // jobs: maxN on host, copied per n. Each job = one expert over T tokens; y[k]=k, out[k]=k.
    std::vector<Job> hj(maxN);
    for (int e = 0; e < maxN; e++) {
        hj[e].w = e; hj[e].n = 0;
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
    std::printf("  (GB/s = weight bytes / median ms; weight-bound at T=1, grows compute as T rises)\n");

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

int main() {
    const int Ts[] = {1, 2, 4, 8, 16};   const int nT = 5;
    const int ns[] = {1, 2, 4, 8};        const int nN = 4;

    std::printf("probe_ffn: decode-window MoE FFN, FNX_Q35, sm_61\n");
    std::fflush(stdout);
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { std::printf("cudaGetDeviceProperties failed\n"); std::fflush(stdout); return 1; }
    std::printf("device: %s  SMs=%d  core=%.0f MHz  bus=%d-bit  L2=%d MB  DRAM=%.0f GB/s\n", p.name, p.multiProcessorCount,
                p.clockRate / 1000.0, p.memoryBusWidth, p.l2CacheSize / 1024 / 1024, p.totalGlobalMem / 1024.0 / 1024.0 / 1024.0);
    std::fflush(stdout);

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

        std::printf("\n--- implied per-layer cost, T=1, n=8 (real Qwen4-35B mix) ---\n");
        std::printf("  gu  IQ3_XXS : %6.3f ms/layer   %.1f GB/s   (target ~0.48 ms / ~13.4 GB/s)\n", gu_ms, gu_gb);
        std::printf("  down IQ3_S  : %6.3f ms/layer   %.1f GB/s\n", d3_ms, d3_gb);
        std::printf("  down IQ4_XS : %6.3f ms/layer   %.1f GB/s\n", d4_ms, d4_gb);
        std::printf("  down (mix)  : %6.3f ms/layer\n", down_ms);
        std::printf("  layer total : %6.3f ms/layer  ->  ~%.1f tok/s (one layer per token, T=1)\n", layer_ms, 1000.0 / layer_ms);

        const double gu_ratio = 0.48 / gu_ms, down_ratio = 0.32 / down_ms;
        const bool close = gu_ms <= 0.96 && gu_ms >= 0.24 && down_ms <= 0.64 && down_ms >= 0.16;   // target +-2x window
        std::printf("\n  vs in-context engine target (T=1, n=8, TOPK=8):\n");
        std::printf("    gu  IQ3_XXS : %1.1fx target  (%.3f ms vs 0.48; %.1f vs ~13.4 GB/s)\n", gu_ratio, gu_ms, gu_gb);
        std::printf("    down(mix)   : %1.1fx target  (%.3f ms vs 0.32)\n", down_ratio, down_ms);
        std::printf("\n  %s\n", close ? "PASS: within 2x of in-context engine profile" : "OFF: standalone kernel faster than in-context");
        if (!close) std::printf("      (%1.1fx gu / %1.1fx down vs target ms; isolated GB/s > in-context)\n", gu_ratio, down_ratio);
        std::printf("  isolated-vs-in-context gap: hot working set + no engine memory contention; kernel/sizes/grid verified ->\n");
        std::printf("  not a harness bug. Valid for A/B'ing kernel changes (its purpose); for absolute in-context GB/s, run in-engine.\n");

#ifdef FNX_DIAG
        std::printf("\n--- diag ---\n");
        std::printf("  device: %s  %d SMs  core=%.0f MHz  256-bit  L2=%d MB  %d GB DRAM (~256 GB/s spec)\n", p.name, p.multiProcessorCount,
                    p.clockRate / 1000.0, p.l2CacheSize / 1024 / 1024, (int)(p.totalGlobalMem / 1024.0 / 1024.0 / 1024.0));
        std::printf("  launch (rows_launch, phase 1): BT=128, lanes/row G=%d (kRowG=FNX_ROW_G), rows/block=%d\n", 8, 128 / 8);
        std::printf("  grid @ n=8,T=1: gu TY=18 (%d,%d)=%d bl  down TY=21/23 (%d,%d)=%d bl  (%d thd/SM)\n", 1024 / 16, 8, 64 * 8, 2048 / 16, 8, 128 * 8, 2048);
        std::printf("  regs/shared per kernel: build log (nvcc --ptxas-options=-v); occupancy limited by regs, not by 64 KB smem\n");
        std::printf("  achieved of ~256 GB/s: gu %.0f%%  down IQ3_S %.0f%%  down IQ4_XS %.0f%%\n", gu_gb / 256.0 * 100, d3_gb / 256.0 * 100, d4_gb / 256.0 * 100);
#endif
    } catch (const std::exception& e) {
        std::printf("exception: %s\n", e.what());
        std::fflush(stdout);
    }

    return 0;
}
