// wp8_probe.cu — WP8 (2026-12-09): why does the decode MoE FFN gu kernel run ~12.7 GB/s in-engine
// (20.2 ms per T=1 round, 40 launches, WP1's FNX_KTIME) while the same kernel on probe-allocated
// weights runs ~65 GB/s (3.9 ms)? WP1 settled the slowdown is real (not an attribution artifact) and
// copy-free at T=1; this probe isolates WHICH engine memory/execution property produces it, in seconds
// instead of engine builds.
//
// Every mode runs the real launcher (p100_moe_rows_phase) and the real kernel (k_moe_rows<18>), at the
// engine's decode operating point: T=1, 8 jobs (one per distinct expert), job.n=1 (the engine's jobs carry
// their token count; the old probe baseline ran job.n=0, a pure weight-load measurement). Weight bytes per
// cell = 8 * 802816 = 6.42 MB (gu IQ3_XXS: 1024 rows * 784 B).
//
// Output convention (one line per cell, greppable):
//   WP8 MODE=<mode> cell=<name> ms=<median of reps> gb_s=<weight GB/s> [extras]
//
// Modes:
//   diag      device props (concurrentKernels etc.) + the launch shape at T=1 n=8
//   base      contiguous 6.42 MB cudaMalloc weights (the probe baseline; n=0 and n=1 cells)
//   arena     one 454 MiB cudaMalloc arena (the engine's expert-cache size, "experts 0.44 GiB"),
//             8 experts at scattered slot offsets (slot_bytes=1,253,376, the engine's IQ3_S-layer slot),
//             ep = a device pointer table (the engine's ec.ep_gu shape; A.ep != null path)
//   window    40 layers x 8 experts = 320 experts (400 MB) scattered over the arena, ep table 40*256;
//             40 gu launches back to back = one engine window's FFN, eager (per-launch series)
//   wgraph    window's 40-launch sequence captured into a CUDA graph and replayed (the engine runs
//             windows by graph replay, engine_common.cu:1061-1082)
//   pressure  fill VRAM with junk cudaMalloc until free <= 200 MiB (the engine run ends at 161-451 MiB
//             free; WDDM pressure), then re-measure the arena + window cells
//   mapped    weights in cudaHostAllocMapped, read by the kernel over PCIe (the "experts are in RAM"
//             hypothesis signature; ~12-13 GB/s expected if PCIe-bound)
//   sustain   base weights, 20 buckets x 1000 back-to-back launches, per-bucket ms (clock-ramp series)
//   copymix   arena weights; gu on st + p100_cache_copy on st3 with the engine's fork/join2 ordering
//             (the T>=3 shape), gu wall under copy interleave
//
// Build: scripts\win\wp8_build.bat (nvcc sm_61, same flags as mkffn.bat). Run with no engine loaded
// (Get-Process strata-split-1 empty), under the GPU lock (RULES.md).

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

// the engine's GgmlType enum (gguf.hpp:25) and the minimal symbols p100_moe_rows.cuh needs
// (same preamble as probe_ffn.cu, whose build is proven)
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
// the decode-table helpers the --split kernel mirrors (tabs/Tabs/stage_tabs/h2f/RunWords live here;
// p100_moe_rows.cuh:18 uses the same directive inside namespace fnx)
using namespace strata::kernels::p100f::iqg;

// WP1's header edit declares fnx::ktime_slot (defined in engine.cu, which this probe does not link).
// Null here: the kernels' ktime atomics are skipped — the probe measures the kernels with the
// instrumentation off, the engine's default behaviour (same stub WP5's probe carries).
namespace fnx {
unsigned long long* ktime_slot(int) { return nullptr; }
}

static void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) { std::fprintf(stderr, "cuda error %s: %s\n", where, cudaGetErrorString(e)); std::fflush(stderr); std::exit(2); }
}

// the engine's decode shape
static const int GU_NOUT = 1024, GU_NIN = 2048, GU_T = 1, GU_N = 8;
static const size_t GU_ROW_BYTES = 784;
static const size_t GU_EXPERT = size_t(GU_NOUT) * GU_ROW_BYTES;          // 802816 B per gu expert
static const size_t SLOT_BYTES = 1253376;                                // engine slot: gu 802816 + down(IQ3_S) 450560
static const int ARENA_SLOTS = 380;                                      // ~454 MiB: the engine's expert cache ("experts 0.44 GiB")
static const size_t ARENA_BYTES = size_t(ARENA_SLOTS) * SLOT_BYTES;
static const size_t CELL_BYTES = size_t(GU_N) * GU_EXPERT;               // 6422528 B read per gu launch

struct Ctx {
    cudaStream_t st = nullptr, st3 = nullptr;
    cudaEvent_t fork = nullptr, join2 = nullptr, beg = nullptr, end = nullptr;
    size_t sa = SLOT_BYTES;       // expert stride for the a.ep == null path (base: GU_EXPERT)
    // weights
    void* w_contig = nullptr;     // base: 8 experts contiguous (one cudaMalloc)
    void* w_arena = nullptr;      // the arena allocation (arena/window/pressure/copymix)
    void* ep_dev = nullptr;       // device ep table (256*40 entries when the window is set up)
    // jobs / activations
    Job* dj = nullptr;
    int* dnjobs = nullptr;
    __half* xh = nullptr;
    float* Y = nullptr;
    DW A{};
    // mapped (mapped mode + copymix sources)
    void* mapped_h[8] = {};
    void* mapped_d[8] = {};
    // copymix cache
    ExpertCache ec{};
    int* list_dev = nullptr;
    int slot_of_h[8] = {};
    // graph
    cudaGraphExec_t graph = nullptr;
    // pressure junk
    std::vector<void*> junk;
    size_t free0 = 0, total0 = 0;
};

static void ctx_init(Ctx& C) {
    check(cudaStreamCreateWithFlags(&C.st, cudaStreamNonBlocking), "stream st");
    check(cudaStreamCreateWithFlags(&C.st3, cudaStreamNonBlocking), "stream st3");
    check(cudaEventCreate(&C.fork), "fork");
    check(cudaEventCreate(&C.join2), "join2");
    check(cudaEventCreate(&C.beg), "beg");
    check(cudaEventCreate(&C.end), "end");
    // activations: the probe baseline's pattern (finite non-zero fp16)
    const size_t xbytes = size_t(MAXT) * GU_NIN * sizeof(__half);
    __half* xhH = new __half[size_t(MAXT) * GU_NIN];
    for (int i = 0; i < MAXT * GU_NIN; i++) xhH[i] = __float2half((i & 1) ? 0.75f : 1.25f);
    check(cudaMalloc(&C.xh, xbytes), "alloc x");
    check(cudaMemcpy(C.xh, xhH, xbytes, cudaMemcpyHostToDevice), "copy x");
    delete[] xhH;
    check(cudaMalloc(&C.Y, size_t(MAXT) * GU_NOUT * sizeof(float)), "alloc Y");
    // jobs: 8, one per expert; n set per cell (0 = pure load, 1 = the engine's T=1 shape)
    std::vector<Job> hj(GU_N);
    for (int e = 0; e < GU_N; e++) {
        hj[e].w = e;
        hj[e].n = 1;
        for (int k = 0; k < MAXT; k++) { hj[e].y[k] = k; hj[e].out[k] = k; }
    }
    check(cudaMalloc(&C.dj, GU_N * sizeof(Job)), "alloc jobs");
    check(cudaMemcpy(C.dj, hj.data(), GU_N * sizeof(Job), cudaMemcpyHostToDevice), "copy jobs");
    check(cudaMalloc(&C.dnjobs, sizeof(int)), "alloc njobs");
    int n = GU_N;
    check(cudaMemcpy(C.dnjobs, &n, sizeof(int), cudaMemcpyHostToDevice), "copy njobs");
    check(cudaMemGetInfo(&C.free0, &C.total0), "memgetinfo");
}

static void set_job_n(Ctx& C, int n) {
    // the per-job token count lives in the Job array (job.n); the njobs buffer stays the job count (8)
    std::vector<Job> hj(GU_N);
    for (int e = 0; e < GU_N; e++) {
        hj[e].w = e;
        hj[e].n = n;
        for (int k = 0; k < MAXT; k++) { hj[e].y[k] = k; hj[e].out[k] = k; }
    }
    check(cudaMemcpy(C.dj, hj.data(), GU_N * sizeof(Job), cudaMemcpyHostToDevice), "set job n");
}

// one gu launch through the real launcher, phase 0 (the engine's non-overlap path at T=1).
// layer >= 0: A.ep = ep_dev + layer*NEXP (the window's per-layer tables). layer < 0: keep the ep the
// setup chose (null = the contiguous wa + w*sa path, or the setup's 8-expert table).
static void gu_once(Ctx& C, int layer, cudaStream_t s) {
    if (layer >= 0)
        C.A.ep = reinterpret_cast<const char* const*>(reinterpret_cast<char*>(C.ep_dev) + size_t(layer) * NEXP * sizeof(char*));
    p100_moe_rows_phase(C.A, C.sa, C.dj, C.dnjobs, GU_N, GU_T, reinterpret_cast<const uint16_t*>(C.xh), C.Y, 0, (void*) s);
}

// median ms of `reps` timed launches (3 warm-ups), events on C.st
static double med_ms(Ctx& C, const std::function<void()>& launch, int reps = 15) {
    for (int i = 0; i < 3; i++) launch();
    check(cudaStreamSynchronize(C.st), "warm sync");
    std::vector<double> ts(reps);
    for (int r = 0; r < reps; r++) {
        check(cudaEventRecord(C.beg, C.st), "beg");
        launch();
        check(cudaEventRecord(C.end, C.st), "end");
        check(cudaEventSynchronize(C.end), "end sync");
        float el = 0;
        check(cudaEventElapsedTime(&el, C.beg, C.end), "elapsed");
        ts[r] = el;
    }
    std::sort(ts.begin(), ts.end());
    return ts[reps / 2];
}

static void cell(const char* mode, const char* name, double ms) {
    std::printf("WP8 MODE=%s cell=%s ms=%.4f gb_s=%.2f\n", mode, name, ms, CELL_BYTES / (ms * 1e-3) / 1e9);
    std::fflush(stdout);
}

// the engine's slot scatter: expert i of the window (i = layer*8 + e) -> slot (i*137) % ARENA_SLOTS
// (137 coprime with 380 -> 320 distinct scattered slots of the 380)
static int win_slot(int layer, int e) { return ((layer * GU_N + e) * 137) % ARENA_SLOTS; }
static const int ARENA8[8] = {3, 61, 118, 173, 229, 271, 322, 377};

// fill + allocate the arena; ep table with 8 experts at ARENA8 slots (layer < 0) or 40*8 (window)
static void arena_setup(Ctx& C, bool window) {
    unsigned char* h = new unsigned char[ARENA_BYTES];
    for (size_t i = 0; i < ARENA_BYTES; i++) h[i] = (unsigned char) (0x20u + (i & 0x1Fu));
    check(cudaMalloc(&C.w_arena, ARENA_BYTES), "alloc arena");
    check(cudaMemcpy(C.w_arena, h, ARENA_BYTES, cudaMemcpyHostToDevice), "copy arena");
    delete[] h;
    const int entries = window ? NL * NEXP : NEXP;
    std::vector<const char*> ep(entries, nullptr);
    if (window) {
        for (int l = 0; l < NL; l++)
            for (int e = 0; e < GU_N; e++)
                ep[size_t(l) * NEXP + e] = reinterpret_cast<const char*>(C.w_arena) + size_t(win_slot(l, e)) * SLOT_BYTES;
    } else {
        for (int e = 0; e < GU_N; e++) ep[e] = reinterpret_cast<const char*>(C.w_arena) + size_t(ARENA8[e]) * SLOT_BYTES;
    }
    check(cudaMalloc(&C.ep_dev, size_t(entries) * sizeof(char*)), "alloc ep");
    check(cudaMemcpy(C.ep_dev, ep.data(), size_t(entries) * sizeof(char*), cudaMemcpyHostToDevice), "copy ep");
    C.A = DW{};
    C.A.n_in = GU_NIN; C.A.n_out = GU_NOUT; C.A.row_bytes = GU_ROW_BYTES; C.A.type = T_IQ3_XXS;
    C.A.p = C.w_arena;
    C.A.ep = reinterpret_cast<const char* const*>(C.ep_dev);
}

// base: contiguous weights, A.ep = null (the wa + w*sa path), sa = GU_EXPERT
static void base_setup(Ctx& C) {
    C.sa = GU_EXPERT;
    unsigned char* h = new unsigned char[CELL_BYTES];
    for (size_t i = 0; i < CELL_BYTES; i++) h[i] = (unsigned char) (0x20u + (i & 0x1Fu));
    check(cudaMalloc(&C.w_contig, CELL_BYTES), "alloc contig");
    check(cudaMemcpy(C.w_contig, h, CELL_BYTES, cudaMemcpyHostToDevice), "copy contig");
    delete[] h;
    C.A = DW{};
    C.A.n_in = GU_NIN; C.A.n_out = GU_NOUT; C.A.row_bytes = GU_ROW_BYTES; C.A.type = T_IQ3_XXS;
    C.A.p = C.w_contig;
    C.A.ep = nullptr;
}

static void mapped_setup(Ctx& C) {
    for (int e = 0; e < GU_N; e++) {
        check(cudaHostAlloc(&C.mapped_h[e], GU_EXPERT, cudaHostAllocMapped | cudaHostAllocPortable), "alloc mapped");
        unsigned char* h = (unsigned char*) C.mapped_h[e];
        for (size_t i = 0; i < GU_EXPERT; i++) h[i] = (unsigned char) (0x20u + (i & 0x1Fu) + (e << 3));
        check(cudaHostGetDevicePointer(&C.mapped_d[e], C.mapped_h[e], 0), "map pointer");
    }
    std::vector<const char*> ep(NEXP, nullptr);
    for (int e = 0; e < GU_N; e++) ep[e] = reinterpret_cast<const char*>(C.mapped_d[e]);
    check(cudaMalloc(&C.ep_dev, NEXP * sizeof(char*)), "alloc ep(mapped)");
    check(cudaMemcpy(C.ep_dev, ep.data(), NEXP * sizeof(char*), cudaMemcpyHostToDevice), "copy ep(mapped)");
    C.A = DW{};
    C.A.n_in = GU_NIN; C.A.n_out = GU_NOUT; C.A.row_bytes = GU_ROW_BYTES; C.A.type = T_IQ3_XXS;
    C.A.p = nullptr;
    C.A.ep = reinterpret_cast<const char* const*>(C.ep_dev);
}

static void print_diag() {
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, 0), "get props");
    std::printf("WP8 MODE=diag device=%s SMs=%d core=%.0fMHz mem=%.0fMHz bus=%d L2=%dKiB vram=%.0fMiB concurrentKernels=%d asyncEngineCount=%d\n",
                p.name, p.multiProcessorCount, p.clockRate / 1000.0, p.memoryClockRate / 1000.0, p.memoryBusWidth,
                p.l2CacheSize / 1024, p.totalGlobalMem / 1048576.0, p.concurrentKernels, p.asyncEngineCount);
    const int bt = 256, G = 2;
    const int gx = (GU_NOUT + bt / G - 1) / (bt / G);
    std::printf("WP8 MODE=diag launch T=1 n=8: grid=(%d,%d)=%d blocks, %d threads, smem=%zu B (TabU<18>=%d x 16)\n",
                gx, GU_N, gx * GU_N, bt, size_t(256) * 16, 256);
}

// ----------------------------------------------------------------------------
// WP8 --split: the token-path discriminator. The n0->n1 delta (+0.52 ms) is either
// (M-a) the x loads (33.5 MB of requests for a 4 KB buffer) running at memory rate, or
// (M-b) the HFMA2 dependency chains (consumer Pascal's FP16 rate is low — the sm_61 pack's
// IMAD kernels exist for exactly this reason). The kernel's x:HFMA2 ratio is fixed, so job
// parameters cannot separate them; these variants do. All share the engine's TY=18 structure
// (group_load, run_words, the grid/sign decode, the G=2 lane split, the shuffle reduce) and
// differ only in the token path:
//   0: no token path            (= the engine's job.n=0; expect ~0.099 ms)
//   1: x __ldg + HFMA2 chain    (= the engine's job.n=1; expect ~0.5-0.62 ms — sanity gate)
//   2: x __ldg, no HFMA2        (loads alive via the accumulator; separates M-a's loads)
//   3: HFMA2, x staged in smem  (no global x load in the hot loop; the fix candidate)
//   4: HFMA2, x in registers    (no x loads at all; the pure math cost)
// Timing is the sustained style (buckets of 200 back-to-back launches, the engine's condition —
// the engine's 0.504 ms matches --sustain's 0.500, not the event-synced median-of-15's 0.62).
// ----------------------------------------------------------------------------
// A NAMED namespace, not an anonymous one: MSVC/nvcc's stub generator reports the engine header's
// fnx-internal anonymous namespace and a second global anonymous namespace as an ambiguous symbol.
namespace wp8 {

// one run's body at a compile-time IB (the engine unrolls row_run<TY,TT,0..7> the same way). The
// decode (o[], d0) is computed in EVERY mode and kept alive in 0/2 by the scaled adds, so the
// variants differ only in the token path (a dead o[] would let the compiler drop the decode).
template <int MODE, int IB>
__device__ __forceinline__ void wp8_run_one(const uint32_t (&W)[kGrW<18>], const uint4* tab, uint4* xs,
                                            const uint4* xrow, const int run, float& s0) {
    uint32_t rw[RunWords<18>::n];
    run_words<18, IB>(W, rw);
    const uint2* grid = reinterpret_cast<const uint2*>(tab);
    const uint4* sign = tab + 128;
    const uint32_t aux = rw[4];
    const float d0 = h2f(uint16_t(rw[5])) * float(1 + 2 * (int)(aux >> 28)) * 0.25f;
    uint4 o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 sg = sign[(aux >> (7 * j)) & 127];
        const uint2 g1v = grid[rw[j] & 255], g2v = grid[rw[j] >> 8];
        o[j] = make_uint4(g1v.x ^ sg.x, g1v.y ^ sg.y, g2v.x ^ sg.z, g2v.y ^ sg.w);
    }
    if constexpr (MODE == 0 || MODE == 2) {
        // keep the decode alive in the variants that skip the HFMA2 chain (else it is dropped as dead)
        s0 += d0 * 1e-12f + float((o[0].x ^ o[3].w) & 0xfu) * 1e-15f;
    }
    if constexpr (MODE == 0) {
        // nothing (the engine's n=0 skips the token path); the decode stays alive above
    } else if constexpr (MODE == 2) {
        // the x loads, no HFMA2: the accumulator keeps them alive
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 x = __ldg(xrow + 4 * run + q);
            s0 += float(x.x & 0xffffu) * 1e-9f;
        }
    } else {
        // MODE 1/3/4: the engine's HFMA2 chain; x from global __ldg (1), smem (3), registers (4)
        half2 h = __float2half2_rn(0.0f);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 x;
            if constexpr (MODE == 3) x = xs[4 * run + q];
            else if constexpr (MODE == 4) x = make_uint4(0x3f003f00u, 0x3f003f00u, 0x3f003f00u, 0x3f003f00u);
            else x = __ldg(xrow + 4 * run + q);
            const uint4 ow = o[q];
            h = __hfma2(*reinterpret_cast<const half2*>(&ow.x), *reinterpret_cast<const half2*>(&x.x), h);
            h = __hfma2(*reinterpret_cast<const half2*>(&ow.y), *reinterpret_cast<const half2*>(&x.y), h);
            h = __hfma2(*reinterpret_cast<const half2*>(&ow.z), *reinterpret_cast<const half2*>(&x.z), h);
            h = __hfma2(*reinterpret_cast<const half2*>(&ow.w), *reinterpret_cast<const half2*>(&x.w), h);
        }
        const float2 f = __half22float2(h);
        s0 += d0 * (f.x + f.y);
    }
}

template <int MODE>
__global__ void __launch_bounds__(256) k_wp8_rows(RowArgs a) {
    constexpr int GB = 98;   // kGrBytes<18>
    extern __shared__ uint4 tab[];     // the decode tables (TabU<18>::n = 256 uint4), + the x row in MODE 3
    const int tid = int(threadIdx.x), ji = int(blockIdx.y);
    if (ji >= *a.njobs) return;
    const Job* const J = a.jobs + ji;
    const int we_i = __ldg(&J->w);
    const int n = min(1, __ldg(&J->n));   // T=1 only
    const Tabs t = a.t;
    stage_tabs<18>(t, tab, tid, 256);
    uint4* xs = tab + TabU<18>::n;
    if constexpr (MODE == 3) {
        // the token's x row staged once a block (4 KB), like k_moe_rows_w does for Q4_K/Q5_K
        const uint4* xrow0 = a.X + size_t(__ldg(&J->y[0])) * a.ldx_u;
        for (int i = tid; i < a.ldx_u; i += 256) xs[i] = __ldg(xrow0 + i);
    }
    __syncthreads();
    const int row = int(blockIdx.x) * 128 + tid / 2, part = tid % 2, N = a.N;
    float s0 = 0.0f;
    if (row < N && n > 0) {
        const char* base = a.ep ? a.ep[we_i] : a.wa + size_t(we_i) * a.sa;
        const uint8_t* rowp = reinterpret_cast<const uint8_t*>(base) + size_t(row) * a.row_bytes;
        const int g0 = part * 8 / 2, g1 = (part + 1) * 8 / 2;   // ngr=8, G=2
        const uint4* xrow = a.X + size_t(__ldg(&J->y[0])) * a.ldx_u;
        for (int g = g0; g < g1; ++g) {
            uint32_t W[kGrW<18>];
            group_load<18>(rowp + g * GB, int(a.row_bytes) - g * GB, W, false);
            const int r0 = g * 8;
            wp8_run_one<MODE, 0>(W, tab, xs, xrow, r0 + 0, s0);
            wp8_run_one<MODE, 1>(W, tab, xs, xrow, r0 + 1, s0);
            wp8_run_one<MODE, 2>(W, tab, xs, xrow, r0 + 2, s0);
            wp8_run_one<MODE, 3>(W, tab, xs, xrow, r0 + 3, s0);
            wp8_run_one<MODE, 4>(W, tab, xs, xrow, r0 + 4, s0);
            wp8_run_one<MODE, 5>(W, tab, xs, xrow, r0 + 5, s0);
            wp8_run_one<MODE, 6>(W, tab, xs, xrow, r0 + 6, s0);
            wp8_run_one<MODE, 7>(W, tab, xs, xrow, r0 + 7, s0);
        }
    }
    // the G=2 shuffle reduce and the store, as the engine's (TT=1)
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
    if (row < N && part == 0 && n > 0) a.Y[size_t(__ldg(&J->out[0])) * N + row] = s0;
}

template <int MODE>
void split_launch(const RowArgs& a, cudaStream_t s) {
    constexpr size_t smem = size_t(TabU<18>::n) * 16 + (MODE == 3 ? size_t(256) * 16 : 0);
    const dim3 grid((a.N + 127) / 128, a.tk_n);
    k_wp8_rows<MODE><<<grid, 256, smem, s>>>(a);
}

}  // namespace wp8

static void run_split(Ctx& C) {
    base_setup(C);
    set_job_n(C, 1);
    C.A.ep = nullptr;
    RowArgs a{};
    a.t = tabs(C.st);
    a.wa = (const char*) C.w_contig;
    a.sa = GU_EXPERT;
    a.row_bytes = GU_ROW_BYTES;
    a.ep = nullptr;
    a.jobs = C.dj;
    a.njobs = C.dnjobs;
    a.X = reinterpret_cast<const uint4*>(C.xh);
    a.Y = C.Y;
    a.ldx_u = GU_NIN / 8;
    a.N = GU_NOUT;
    a.K = GU_NIN;
    a.phase = 0;
    a.ldcg = 0;
    a.tk_n = GU_N;   // the grid's y extent (split_launch reads it; nothing else does)
    const char* names[5] = {"m0_notoken", "m1_xload_hfma", "m2_xload_nohfma", "m3_smemx_hfma", "m4_regx_hfma"};
    for (int mode = 0; mode < 5; mode++) {
        auto launch = [&] {
            switch (mode) {
                case 0: wp8::split_launch<0>(a, C.st); break;
                case 1: wp8::split_launch<1>(a, C.st); break;
                case 2: wp8::split_launch<2>(a, C.st); break;
                case 3: wp8::split_launch<3>(a, C.st); break;
                case 4: wp8::split_launch<4>(a, C.st); break;
            }
        };
        for (int i = 0; i < 3; i++) launch();
        check(cudaStreamSynchronize(C.st), "split warm");
        const int buckets = 5, per = 200;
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
        const double med = walls[2];
        std::printf("WP8 MODE=split cell=%s ms=%.4f gb_s=%.2f walls=", names[mode], med, CELL_BYTES / (med * 1e-3) / 1e9);
        for (double w : walls) std::printf("%.4f ", w);
        std::printf("\n");
        std::fflush(stdout);
    }
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "--diag";
    if (mode == "--diag") { print_diag(); return 0; }
    if (mode != "--base" && mode != "--arena" && mode != "--window" && mode != "--wgraph" &&
        mode != "--pressure" && mode != "--mapped" && mode != "--sustain" && mode != "--copymix" && mode != "--split") {
        std::fprintf(stderr, "usage: wp8_probe [--diag|--base|--arena|--window|--wgraph|--pressure|--mapped|--sustain|--copymix|--split]\n");
        return 2;
    }
    Ctx C;
    ctx_init(C);
    if (mode == "--split") { run_split(C); return 0; }
    const char* tag = mode.c_str() + 2;

    if (mode == "--base") {
        base_setup(C);
        set_job_n(C, 0);
        cell("base", "n0", med_ms(C, [&] { gu_once(C, -1, C.st); }));
        set_job_n(C, 1);
        cell("base", "n1", med_ms(C, [&] { gu_once(C, -1, C.st); }));
        return 0;
    }
    if (mode == "--arena") {
        arena_setup(C, false);
        set_job_n(C, 0);
        cell("arena", "n0", med_ms(C, [&] { gu_once(C, -1, C.st); }));
        set_job_n(C, 1);
        cell("arena", "n1", med_ms(C, [&] { gu_once(C, -1, C.st); }));
        return 0;
    }
    if (mode == "--window" || mode == "--wgraph") {
        arena_setup(C, true);
        set_job_n(C, 1);
        // one layer's launch alone (the arena cell, window weights), for reference; also initialises
        // the decode tables (tabs()) eagerly, ahead of any capture
        cell(tag, "layer0", med_ms(C, [&] { gu_once(C, 0, C.st); }));
        const bool graph = mode == "--wgraph";
        const int reps = graph ? 10 : 8;   // eager: 3 warm + 5 timed
        double walls[64];
        int nw = 0;
        if (graph) {
            cudaGraph_t g = nullptr;
            check(cudaStreamBeginCapture(C.st, cudaStreamCaptureModeRelaxed), "begin capture");
            for (int l = 0; l < NL; l++) gu_once(C, l, C.st);
            check(cudaStreamEndCapture(C.st, &g), "end capture");
            check(cudaGraphInstantiate(&C.graph, g, 0), "instantiate");
            check(cudaGraphDestroy(g), "destroy");
            for (int i = 0; i < 3; i++) check(cudaGraphLaunch(C.graph, C.st), "graph warm");
            check(cudaStreamSynchronize(C.st), "graph warm sync");
        }
        for (int r = 0; r < reps; r++) {
            if (graph) {
                check(cudaEventRecord(C.beg, C.st), "beg");
                check(cudaGraphLaunch(C.graph, C.st), "graph launch");
                check(cudaEventRecord(C.end, C.st), "end");
                check(cudaEventSynchronize(C.end), "sync");
                float el = 0;
                check(cudaEventElapsedTime(&el, C.beg, C.end), "elapsed");
                walls[nw++] = el;
            } else {
                auto seq = [&] {
                    for (int l = 0; l < NL; l++) gu_once(C, l, C.st);
                };
                if (r < 3) { seq(); continue; }   // warm
                check(cudaEventRecord(C.beg, C.st), "beg");
                seq();
                check(cudaEventRecord(C.end, C.st), "end");
                check(cudaEventSynchronize(C.end), "sync");
                float el = 0;
                check(cudaEventElapsedTime(&el, C.beg, C.end), "elapsed");
                walls[nw++] = el;
            }
        }
        std::sort(walls, walls + nw);
        const double med = walls[nw / 2];
        std::printf("WP8 MODE=%s cell=window40 reps=%d wall_med=%.3f ms per_launch=%.4f ms gb_s=%.2f walls=", tag, nw, med, med / NL,
                    CELL_BYTES / ((med / NL) * 1e-3) / 1e9);
        for (int r = 0; r < nw; r++) std::printf("%.2f ", walls[r]);
        std::printf("\n");
        std::fflush(stdout);
        return 0;
    }
    if (mode == "--pressure") {
        arena_setup(C, true);
        set_job_n(C, 1);
        // fill VRAM with junk until <= 200 MiB free (the engine run ends at 161-451 MiB free)
        size_t free_b = C.free0, total_b = C.total0;
        const size_t target = size_t(200) << 20;
        while (free_b > target) {
            void* j = nullptr;
            const cudaError_t e = cudaMalloc(&j, size_t(64) << 20);
            if (e != cudaSuccess) { cudaGetLastError(); break; }
            C.junk.push_back(j);
            check(cudaMemGetInfo(&free_b, &total_b), "memgetinfo");
        }
        std::printf("WP8 MODE=pressure junk=%zu x 64MiB free_now=%zuMiB (was %zuMiB)\n", C.junk.size(), free_b >> 20, C.free0 >> 20);
        std::fflush(stdout);
        cell("pressure", "window40_layer0", med_ms(C, [&] { gu_once(C, 0, C.st); }));
        // one 40-launch window under pressure
        const int reps = 3;
        double med = 0;
        {
            std::vector<double> walls(reps);
            for (int r = 0; r < reps; r++) {
                check(cudaEventRecord(C.beg, C.st), "beg");
                for (int l = 0; l < NL; l++) gu_once(C, l, C.st);
                check(cudaEventRecord(C.end, C.st), "end");
                check(cudaEventSynchronize(C.end), "sync");
                float el = 0;
                check(cudaEventElapsedTime(&el, C.beg, C.end), "elapsed");
                walls[r] = el;
            }
            std::sort(walls.begin(), walls.end());
            med = walls[reps / 2];
        }
        std::printf("WP8 MODE=pressure cell=window40 wall_med=%.3f ms per_launch=%.4f ms gb_s=%.2f\n", med, med / NL,
                    CELL_BYTES / ((med / NL) * 1e-3) / 1e9);
        std::fflush(stdout);
        for (void* j : C.junk) cudaFree(j);
        return 0;
    }
    if (mode == "--mapped") {
        mapped_setup(C);
        set_job_n(C, 1);
        cell("mapped", "n1", med_ms(C, [&] { gu_once(C, -1, C.st); }));
        return 0;
    }
    if (mode == "--sustain") {
        base_setup(C);
        set_job_n(C, 1);
        const int buckets = 20, per = 1000;
        for (int i = 0; i < 3; i++) gu_once(C, -1, C.st);   // warm
        check(cudaStreamSynchronize(C.st), "warm sync");
        std::printf("WP8 MODE=sustain series (ms per launch, bucket of %d):\n", per);
        for (int b = 0; b < buckets; b++) {
            check(cudaEventRecord(C.beg, C.st), "beg");
            for (int i = 0; i < per; i++) gu_once(C, -1, C.st);
            check(cudaEventRecord(C.end, C.st), "end");
            check(cudaEventSynchronize(C.end), "sync");
            float el = 0;
            check(cudaEventElapsedTime(&el, C.beg, C.end), "elapsed");
            std::printf("  b%02d ms=%.4f gb_s=%.2f\n", b, el / per, CELL_BYTES / ((el / per) * 1e-3) / 1e9);
            std::fflush(stdout);
        }
        return 0;
    }
    if (mode == "--copymix") {
        arena_setup(C, false);
        set_job_n(C, 1);
        // mapped host sources (the engine's ec.host_gu/host_dn shape) + the arena as the pool.
        // The kernel reads ec.host_gu[g]/ec.host_dn[g] on the device, so the pointer array AND the
        // buffers must be mapped pinned memory.
        for (int e = 0; e < GU_N; e++) {
            check(cudaHostAlloc(&C.mapped_h[e], GU_EXPERT, cudaHostAllocMapped | cudaHostAllocPortable), "alloc mapped src");
            unsigned char* h = (unsigned char*) C.mapped_h[e];
            for (size_t i = 0; i < GU_EXPERT; i++) h[i] = (unsigned char) (0x60u + (i & 0x3Fu));
            check(cudaHostGetDevicePointer(&C.mapped_d[e], C.mapped_h[e], 0), "map src");
        }
        void* arr_h = nullptr;
        check(cudaHostAlloc(&arr_h, 2 * GU_N * sizeof(void*), cudaHostAllocMapped | cudaHostAllocPortable), "alloc src arr");
        for (int e = 0; e < GU_N; e++) {
            ((void**) arr_h)[e] = C.mapped_h[e];
            ((void**) arr_h)[GU_N + e] = C.mapped_h[e];   // host_dn: same buffer (the copy's dn half reads it too)
        }
        C.ec = ExpertCache{};
        C.ec.pool_of[0] = 0;
        C.ec.dn_off[0] = GU_EXPERT;               // gu_stride == dn_off (the launcher's check)
        C.ec.slot_bytes[0] = SLOT_BYTES;          // the arena's slot stride: gu 802816 + dn 450560
        C.ec.s0[0] = 0;
        C.ec.pool[0] = reinterpret_cast<char*>(C.w_arena);
        C.ec.host_gu = reinterpret_cast<const char**>(arr_h);
        C.ec.host_dn = reinterpret_cast<const char**>(arr_h) + GU_N;
        check(cudaMalloc(&C.list_dev, (GU_N + 1) * sizeof(int)), "alloc list");
        int list[GU_N + 1];
        list[0] = GU_N;
        for (int e = 0; e < GU_N; e++) list[1 + e] = e;
        check(cudaMemcpy(C.list_dev, list, (GU_N + 1) * sizeof(int), cudaMemcpyHostToDevice), "copy list");
        check(cudaMalloc(&C.ec.slot_of, NEXP * sizeof(int)), "alloc slot_of");
        std::vector<int> sod(NEXP, -1);
        for (int e = 0; e < GU_N; e++) sod[e] = ARENA8[e];
        check(cudaMemcpy(C.ec.slot_of, sod.data(), NEXP * sizeof(int), cudaMemcpyHostToDevice), "copy slot_of");
        // the engine's T>=3 ordering: fork on st, copy on st3, gu on st beside it, join2 before the phase ends
        auto rep = [&] {
            check(cudaEventRecord(C.fork, C.st), "fork");
            check(cudaStreamWaitEvent(C.st3, C.fork, 0), "st3 wait");
            p100_cache_copy(0, GU_EXPERT, SLOT_BYTES - GU_EXPERT, C.ec, C.list_dev, (void*) C.st3);
            check(cudaEventRecord(C.join2, C.st3), "join2");
            gu_once(C, -1, C.st);
            check(cudaStreamWaitEvent(C.st, C.join2, 0), "st wait join2");
        };
        for (int i = 0; i < 3; i++) rep();
        check(cudaStreamSynchronize(C.st), "warm sync");
        std::vector<double> ts(15);
        for (int r = 0; r < 15; r++) {
            check(cudaEventRecord(C.fork, C.st), "fork");
            check(cudaStreamWaitEvent(C.st3, C.fork, 0), "st3 wait");
            p100_cache_copy(0, GU_EXPERT, SLOT_BYTES - GU_EXPERT, C.ec, C.list_dev, (void*) C.st3);
            check(cudaEventRecord(C.join2, C.st3), "join2");
            check(cudaEventRecord(C.beg, C.st), "beg");
            gu_once(C, -1, C.st);
            check(cudaEventRecord(C.end, C.st), "end");
            check(cudaStreamWaitEvent(C.st, C.join2, 0), "st wait join2");
            check(cudaEventSynchronize(C.end), "sync");
            float el = 0;
            check(cudaEventElapsedTime(&el, C.beg, C.end), "elapsed");
            ts[r] = el;
        }
        std::sort(ts.begin(), ts.end());
        cell("copymix", "gu_under_copy", ts[7]);
        return 0;
    }
    return 0;
}
