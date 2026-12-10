// wp15_probe.cu — WP15 (2026-12-09): the zero-copy host-read rate of the REAL row kernels at the engine's
// shape. WP9's lead 1: "read misses from host instead of copying them — the row kernels already resolve
// a.ep[we_i] and evicted experts already carry ep_gu = host_gu". The engine's host expert copies are
// cudaHostAllocMapped with device pointers (model.cpp:357-406), so a cache_plan that leaves a miss's ep
// pointing at the host copy needs NO kernel change — but only if the kernels read pinned host memory at
// a rate that makes the trade (delete the serialized 13 GB/s copy; pay the same PCIe bytes inside the
// weight-load-bound F32 kernels) pay. This probe measures exactly that, with the real launcher
// (p100_moe_rows_phase) at the engine's T=1 shape (8 jobs x job.n=1 — WP8/WP14's warning honored), for
// the model's three expert types:
//   ep=vram  the weights in VRAM, ep -> slot addresses (the today's-hit path; the baseline cell)
//   ep=host  the same weights in cudaHostAllocMapped memory, ep -> cudaHostGetDevicePointer (the
//            zero-copy read path; the GB/s column IS the in-kernel PCIe read rate)
//   ep=mix   WP15_MISS (default 50) per cent of the jobs' experts read from host, the rest from VRAM —
//            the engine's T=1 steady mix (~53% miss) in one launch
// FNX_ROWS_F32 comes from the env (rows_f32() is static-once per process — the runner runs it twice,
// =1 and =0, like WP13's). Timing: WP13's sustained-style med_ms (5 buckets x 200 back-to-back launches,
// median of the buckets). Caveat for the record: the probe's working set is 8 experts (~6.4 MB gu) vs
// the engine's ~400 MB per round, so GP104's 2 MB L2 holds a larger share between launches here than
// in the engine — host and VRAM cells are equally affected, so the comparison holds; the absolute host
// rate is an upper bound.
// Output convention (one line per cell, greppable):  WP15 MODE=sweep ...
// Build: scripts\win\wp15_build.bat (nvcc sm_61, wp13_build's recipe). Run with no engine loaded,
// under the GPU lock (RULES.md), via scripts\win\wp15_phase1.ps1.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>

#include <algorithm>
#include <chrono>
#include <cmath>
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

// the engine's GgmlType enum (gguf.hpp:25) and the minimal symbols p100_moe_rows.cuh needs
// (same preamble as wp13_probe.cu / wp8_probe.cu / probe_ffn.cu, whose builds are proven)
namespace fnx {
enum GgmlType : uint32_t {
    T_F32 = 0, T_F16 = 1, T_Q4_0 = 2, T_Q4_1 = 3, T_Q5_0 = 6, T_Q5_1 = 7, T_Q8_0 = 8, T_Q8_1 = 9, T_Q2_K = 10,
    T_Q3_K = 11, T_Q4_K = 12, T_Q5_K = 13, T_Q6_K = 14, T_Q8_K = 15, T_IQ2_XXS = 16, T_IQ3_XXS = 18, T_IQ4_NL = 20, T_IQ3_S = 21, T_IQ2_S = 22,
    T_IQ4_XS = 23, T_IQ1_M = 29, T_BF16 = 30, T_Q2_0 = 42, T_I8 = 24, T_I32 = 26, T_NVFP4 = 40, T_Q6_KH = 46,
};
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
using namespace strata::kernels::p100f::iqg;

// WP1's header edit declares fnx::ktime_slot (defined in engine.cu, which this probe does not link).
// Null here: the kernels' ktime atomics are skipped (same stub WP5's/WP8's/WP13's probes carry).
namespace fnx {
unsigned long long* ktime_slot(int) { return nullptr; }
}

static void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) { std::fprintf(stderr, "cuda error %s: %s\n", where, cudaGetErrorString(e)); std::fflush(stderr); std::exit(2); }
}

// the engine's decode shapes (wp13_probe.cu's; they match the engine's window: gu 1024 rows of 2048
// values IQ3_XXS 784 B a row; down 2048 rows of 512 values, IQ3_S 220 B / IQ4_XS 272 B a row)
struct Shape {
    int ty;
    const char* name;
    int n_out;
    int n_in;
    size_t row_bytes;
};
static const Shape SHAPES[3] = {
    { 18, "gu_iq3xxs", 1024, 2048, 784 },    // IQ3_XXS: 8 groups of 98 B a row
    { 21, "down_iq3s", 2048, 512, 220 },     // IQ3_S: 2 groups of 110 B a row
    { 23, "down_iq4xs", 2048, 512, 272 },    // IQ4_XS: 2 groups of 136 B a row
};
static const int NJOB = 8;   // the engine's T=1 shape: 8 distinct experts x 1 token

struct Ctx {
    cudaStream_t st = nullptr;
    cudaEvent_t beg = nullptr, end = nullptr;
    Job* dj = nullptr;
    int* dnjobs = nullptr;
    __half* xh = nullptr;
    float* Y = nullptr;
    void* w = nullptr;          // the VRAM copy (ep=vram/mix's VRAM experts)
    void* hw = nullptr;         // the mapped pinned host copy (ep=host/mix's host experts)
    const char* hd = nullptr;   // its device pointer (cudaHostGetDevicePointer)
    const char** ep = nullptr;  // the device ep table (NJOB pointers)
    size_t sa = 0, expert_bytes = 0;
    DW A{};
};

// valid random blocks: every byte random, but each block's d a finite non-zero fp16 in [2^-6, 2^2)
// (the decode's scale; a zero/subnormal d would make a NaN-prone workload). Deterministic seed.
static void fill_blocks(uint32_t ty, size_t nblocks, uint8_t* p, std::mt19937_64& rng) {
    const size_t bb = ty == 18 ? 98 : ty == 21 ? 110 : 136;
    for (size_t b = 0; b < nblocks; b++) {
        uint8_t* q = p + b * bb;
        for (size_t i = 0; i < bb; i++) q[i] = (uint8_t) rng();
        const int e = 5 + (int) (rng() % 14);   // exponent field: 2^-10 .. 2^3-ish, finite non-zero
        const uint16_t dh = (uint16_t) ((e << 10) | (rng() & 1023u));
        std::memcpy(q, &dh, 2);
    }
}

static void ctx_init(Ctx& C, const Shape& S) {
    check(cudaStreamCreateWithFlags(&C.st, cudaStreamNonBlocking), "stream");
    check(cudaEventCreate(&C.beg), "beg");
    check(cudaEventCreate(&C.end), "end");
    C.expert_bytes = size_t(S.n_out) * S.row_bytes;
    C.sa = C.expert_bytes;
    std::mt19937_64 rng(20261209);
    const size_t bb = S.ty == 18 ? 98 : S.ty == 21 ? 110 : 136;
    const size_t nblocks = C.expert_bytes / bb * NJOB;
    std::vector<uint8_t> h(nblocks * bb);
    fill_blocks(S.ty, nblocks, h.data(), rng);
    // the same bytes in VRAM and in mapped page-locked host memory (the engine's two residences)
    check(cudaMalloc(&C.w, h.size()), "alloc weights");
    check(cudaMemcpy(C.w, h.data(), h.size(), cudaMemcpyHostToDevice), "copy weights");
    void* hp = nullptr;
    check(cudaHostAlloc(&hp, h.size(), cudaHostAllocMapped), "alloc host weights");
    std::memcpy(hp, h.data(), h.size());
    C.hw = hp;
    check(cudaHostGetDevicePointer((void**) &C.hd, hp, 0), "mapped pointer");
    // activations: the probes' pattern (finite non-zero fp16)
    const size_t xbytes = size_t(MAXT) * S.n_in * sizeof(__half);
    std::vector<__half> xhH(size_t(MAXT) * S.n_in);
    for (size_t i = 0; i < xhH.size(); i++) xhH[i] = __float2half((i & 1) ? 0.75f : 1.25f);
    check(cudaMalloc(&C.xh, xbytes), "alloc x");
    check(cudaMemcpy(C.xh, xhH.data(), xbytes, cudaMemcpyHostToDevice), "copy x");
    check(cudaMalloc(&C.Y, size_t(MAXT) * S.n_out * sizeof(float)), "alloc Y");
    // jobs: 8, one per expert, n = 1 (the engine's T=1 shape; WP8's warning: job.n >= 1 only)
    std::vector<Job> hj(NJOB);
    for (int e = 0; e < NJOB; e++) {
        hj[e].w = e;
        hj[e].n = 1;
        for (int k = 0; k < MAXT; k++) { hj[e].y[k] = k; hj[e].out[k] = k; }
    }
    check(cudaMalloc(&C.dj, NJOB * sizeof(Job)), "alloc jobs");
    check(cudaMemcpy(C.dj, hj.data(), NJOB * sizeof(Job), cudaMemcpyHostToDevice), "copy jobs");
    check(cudaMalloc(&C.dnjobs, sizeof(int)), "alloc njobs");
    int n = NJOB;
    check(cudaMemcpy(C.dnjobs, &n, sizeof(int), cudaMemcpyHostToDevice), "copy njobs");
    check(cudaMalloc((void**) &C.ep, NJOB * sizeof(const char*)), "alloc ep");
    C.A = DW{};
    C.A.n_in = S.n_in; C.A.n_out = S.n_out; C.A.row_bytes = S.row_bytes; C.A.type = (uint32_t) S.ty;
    C.A.p = C.w;
    C.A.ep = C.ep;
}

// fill the ep table for one mode: vram = every expert at its VRAM slot; host = every expert at its
// mapped host copy; mix = the first WP15_MISS per cent of the jobs' experts at the host copy (the
// engine's T=1 steady ~53% miss), the rest at VRAM. Both residences hold the same bytes.
static void set_ep(Ctx& C, const char* mode) {
    std::vector<const char*> h(NJOB);
    int miss_pc = 50;
    if (!strcmp(mode, "mix")) {
        const char* e = std::getenv("WP15_MISS");
        if (e) miss_pc = std::clamp(std::atoi(e), 0, 100);
    }
    const int n_host = !strcmp(mode, "host") ? NJOB : !strcmp(mode, "mix") ? (NJOB * miss_pc + 50) / 100 : 0;
    for (int e = 0; e < NJOB; e++)
        h[e] = (e < n_host ? C.hd : (const char*) C.w) + size_t(e) * C.sa;
    check(cudaMemcpy(C.ep, h.data(), NJOB * sizeof(const char*), cudaMemcpyHostToDevice), "copy ep");
}

// sustained-style timing: 3 warm-ups, then `buckets` x `per` back-to-back launches, median of the buckets
static double med_ms(Ctx& C, const std::function<void()>& launch, int buckets = 5, int per = 200) {
    for (int i = 0; i < 3; i++) launch();
    check(cudaStreamSynchronize(C.st), "warm sync");
    std::vector<double> walls(buckets);
    for (int b = 0; b < buckets; b++) {
        check(cudaEventRecord(C.beg, C.st), "beg");
        for (int i = 0; i < per; i++) launch();
        check(cudaEventRecord(C.end, C.st), "end");
        check(cudaEventSynchronize(C.end), "sync");
        float el = 0;
        check(cudaEventElapsedTime(&el, C.beg, C.end), "elapsed");
        walls[b] = el / per;
    }
    std::sort(walls.begin(), walls.end());
    return walls[buckets / 2];
}

static void run_sweep(Ctx& C, const Shape& S) {
    const double bytes = double(NJOB) * double(C.expert_bytes);
    const char* f32 = std::getenv("FNX_ROWS_F32");
    for (const char* mode : {"vram", "host", "mix"}) {
        set_ep(C, mode);
        const double ms = med_ms(C, [&] { p100_moe_rows_phase(C.A, C.sa, C.dj, C.dnjobs, NJOB, 1, reinterpret_cast<const uint16_t*>(C.xh), C.Y, 0, (void*) C.st); });
        std::printf("WP15 MODE=sweep ty=%d name=%s ep=%s f32=%s T=1 n=8 ms=%.4f gb_s=%.2f walls\n", S.ty, S.name, mode, f32 ? f32 : "unset", ms, bytes / (ms * 1e-3) / 1e9);
        std::fflush(stdout);
    }
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "--sweep";
    if (mode != "--sweep") {
        std::fprintf(stderr, "usage: wp15_probe --sweep  (FNX_ROWS_F32=0|1, WP15_MISS=<0..100> for ep=mix)\n");
        return 2;
    }
    for (const Shape& S : SHAPES) {
        Ctx C;
        ctx_init(C, S);
        run_sweep(C, S);
    }
    return 0;
}