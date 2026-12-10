// wp13_probe.cu — WP13 (2026-12-09): FNX_ROWS_F32's evaluation probe. WP8 S9 settled the FFN gu kernel's
// wall at the engine's operating point (T=1, job.n=1): the HFMA2 chain on GP104's slow FP16 pipe is the
// whole 0.37 ms of the 0.452 ms/launch (m0 weights+decode floor = 0.081 ms). This probe measures the two
// escape routes at that exact shape, sustained-style (job.n >= 1 — WP8's warning):
//   --variants  probe-local kernels on the real TY=18 structure (group_load/run_words/grid^sign decode,
//               G=2 lane split, shuffle reduce), T=1 n=8:
//                 v0 hfma2     the engine's chain today (sanity: ~0.50 ms/launch, WP8's m1)
//                 v1 fp32_h2f  fp32 accumulation via __half22float2 unpack + __fmaf_rn (the shipping
//                              candidate's arithmetic, p100_moe_rows.cuh's F32 path)
//                 v2 fp32_bits fp32 accumulation via the integer bit-trick unpack (normals) + the
//                              intrinsic for zero/subnormal — in case H2F.F32.F16 is itself on the slow pipe
//                 v3 dp4a      the sm_61 pack's integer route (their EXPERT.cuh xmad2/xmad4 + PRMT sign
//                              extension, strata-sm61-port.patch:8747-8758): in-kernel grid decode ->
//                              signed-int8 magnitudes via a 16 KB sign LUT (same weight bytes, same grid
//                              loads — only the arithmetic differs) -> __dp4a against PRE-QUANTIZED int8 x
//                              (per-token scale; the quantization pass itself is excluded and costed
//                              separately — in engine it would be a new pass + an accuracy loss)
//                 + a __dp4a signedness self-test cell
//   --sweep     the REAL launcher (p100_moe_rows_phase) for gu IQ3_XXS (TY 18), down IQ3_S (TY 21) and
//               down IQ4_XS (TY 23) at T=1 n=8 — run twice, FNX_ROWS_F32=0 and =1 (rows_f32() is
//               static-once per process, like WP10's FNX_ROWS_GU_G)
//   --acc       accuracy cell: random valid blocks + random fp16 x, the v0/v1/v3 row sums compared on
//               the host (max/RMS relative error) — dp4a's int8-activation cost, measured
// Output convention (one line per cell, greppable):  WP13 MODE=<mode> ...
// Build: scripts\win\wp13_build.bat (nvcc sm_61, mkffn/wp8's recipe + --ptxas-options=-v). Run with no
// engine loaded, under the GPU lock (RULES.md), via scripts\win\wp13_run.ps1.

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
// (same preamble as wp8_probe.cu / probe_ffn.cu, whose builds are proven)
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
// Null here: the kernels' ktime atomics are skipped (same stub WP5's and WP8's probes carry).
namespace fnx {
unsigned long long* ktime_slot(int) { return nullptr; }
}

static void check(cudaError_t e, const char* where) {
    if (e != cudaSuccess) { std::fprintf(stderr, "cuda error %s: %s\n", where, cudaGetErrorString(e)); std::fflush(stderr); std::exit(2); }
}

// the engine's decode shapes (probe_ffn.cu / wp8_probe.cu; they match the engine's window)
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
    void* w = nullptr;
    size_t sa = 0, expert_bytes = 0;
    DW A{};
    // dp4a (v3): pre-quantized int8 x + the per-token scales + the sign LUT
    uint32_t* xq = nullptr;
    float* xs = nullptr;
    uint32_t* lut = nullptr;
};

// valid random blocks: every byte random, but each block's d a finite non-zero fp16 in [2^-6, 2^2)
// (the decode's scale; a zero/subnormal d would make the accuracy cell meaningless). Deterministic seed.
static void fill_blocks(uint32_t ty, size_t nblocks, uint8_t* p, std::mt19937_64& rng) {
    const size_t bb = ty == 18 ? 98 : ty == 21 ? 110 : 136;
    for (size_t b = 0; b < nblocks; ++b) {
        uint8_t* q = p + b * bb;
        for (size_t i = 0; i < bb; ++i) q[i] = (uint8_t) rng();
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
    const size_t nblocks = C.expert_bytes / (S.ty == 18 ? 98 : S.ty == 21 ? 110 : 136) * NJOB;
    // every expert a whole number of blocks? 802816/98 = 8192 ✓, 450560/110 = 4096 ✓, 557056/136 = 4096 ✓
    std::vector<uint8_t> h(nblocks * (S.ty == 18 ? 98 : S.ty == 21 ? 110 : 136));
    fill_blocks(S.ty, nblocks, h.data(), rng);
    check(cudaMalloc(&C.w, h.size()), "alloc weights");
    check(cudaMemcpy(C.w, h.data(), h.size(), cudaMemcpyHostToDevice), "copy weights");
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
    C.A = DW{};
    C.A.n_in = S.n_in; C.A.n_out = S.n_out; C.A.row_bytes = S.row_bytes; C.A.type = (uint32_t) S.ty;
    C.A.p = C.w;
    C.A.ep = nullptr;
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

// ----------------------------------------------------------------------------
// --sweep: the real launcher, the real kernel, the engine's shape. FNX_ROWS_F32 is read by the launcher
// (rows_f32(), static-once) — the runner runs this mode once per flag state.
// ----------------------------------------------------------------------------
static void run_sweep(Ctx& C, const Shape& S) {
    const double bytes = double(NJOB) * double(C.expert_bytes);
    const double ms = med_ms(C, [&] { p100_moe_rows_phase(C.A, C.sa, C.dj, C.dnjobs, NJOB, 1, reinterpret_cast<const uint16_t*>(C.xh), C.Y, 0, (void*) C.st); });
    const char* f32 = std::getenv("FNX_ROWS_F32");
    std::printf("WP13 MODE=sweep ty=%d name=%s f32=%s T=1 n=8 ms=%.4f gb_s=%.2f walls\n", S.ty, S.name, f32 ? f32 : "unset", ms, bytes / (ms * 1e-3) / 1e9);
    std::fflush(stdout);
}

// ----------------------------------------------------------------------------
// --variants / --acc: probe-local kernels on the real TY=18 structure (a named namespace, as WP8's:
// MSVC/nvcc's stub generator reports the engine header's anonymous namespace ambiguously).
// ----------------------------------------------------------------------------
namespace wp13 {

// the dp4a route's inputs, passed beside RowArgs (probe-only wiring; RowArgs' tk_* fields keep their
// engine meanings): xq = the pre-quantized int8 x (per-token scale d = amax/127, q = clamp(round(x/d))),
// xs = the per-token scales, lut = the sign LUT (16 x 256 uint32, k_build_lut)
struct DpqArgs {
    const uint32_t* xq = nullptr;
    const float* xs = nullptr;
    const uint32_t* lut = nullptr;
};

// the fp32 unpack, two ways (MODE 1: the intrinsic; MODE 2: the bit trick + the intrinsic for zero/subnormal)
template <int MODE>
__device__ __forceinline__ float2 u2(uint32_t h2v) {
    if constexpr (MODE == 1) return __half22float2(*reinterpret_cast<const half2*>(&h2v));
    else {
        const uint32_t lo = h2v & 0xffffu, hi = h2v >> 16;
        auto one = [](uint32_t h) {
            const float fast = __uint_as_float(((((h & 0x7fffu) << 13) + 0x38000000u)) | ((h & 0x8000u) << 16));
            return (h & 0x7c00u) ? fast : __half2float(*reinterpret_cast<const __half*>((const unsigned short*) &h));
        };
        return make_float2(one(lo), one(hi));
    }
}

// one run's body: the decode as every mode shares it (run_words + the grid^sign table walk + d0), then the
// token path by MODE. T=1 only (the engine's operating point); s0 the lane's part sum.
template <int MODE, int IB>
__device__ __forceinline__ void run_one(const uint32_t (&W)[kGrW<18>], const uint4* tab, const uint4* xrow, const int run,
                                        const DpqArgs& pq, float& s0) {
    uint32_t rw[RunWords<18>::n];
    run_words<18, IB>(W, rw);
    const uint2* grid = reinterpret_cast<const uint2*>(tab);
    const uint4* sign = tab + 128;
    const uint32_t aux = rw[4];
    const float d0 = h2f(uint16_t(rw[5])) * float(1 + 2 * (int) (aux >> 28)) * 0.25f;
    if constexpr (MODE == 3) {
        // the pack's route: signed-int8 magnitudes via the LUT, __dp4a against the pre-quantized x.
        // Value 8j+m of the run: grid byte qs[2j] (m < 4) or qs[2j+1] (m >= 4) — the same word the fp32
        // modes' o[] halves come from — signed by bit m of ksigns_iq2xs[(aux >> 7j) & 127] (the LUT's comb),
        // against xq word (8j)/4 = 2j (bytes = values 8j..8j+3, little endian).
        const int tok_xq = 0;   // the token's x base is folded into pq.xq by the kernel (one token at T=1)
        int acc = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t S = ksigns_iq2xs[(aux >> (7 * j)) & 127];
            // the LUT is indexed by the grid ROW (the code byte, 0..255) and the 4-bit sign pattern: its
            // entry is that grid row's magnitude word with byte m negated where comb's bit m is set
            acc = __dp4a((int) pq.lut[((S & 15u) << 8) + (rw[j] & 255u)], (int) pq.xq[tok_xq + 8 * run + 2 * j], acc);
            acc = __dp4a((int) pq.lut[(((S >> 4) & 15u) << 8) + (rw[j] >> 8)], (int) pq.xq[tok_xq + 8 * run + 2 * j + 1], acc);
        }
        const float t = __fmul_rn(d0, pq.xs[0]);
        s0 = __fmaf_rn(t, (float) acc, s0);
        return;
    }
    uint4 o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint4 sg = sign[(aux >> (7 * j)) & 127];
        const uint2 g1 = grid[rw[j] & 255], g2 = grid[rw[j] >> 8];
        o[j] = make_uint4(g1.x ^ sg.x, g1.y ^ sg.y, g2.x ^ sg.z, g2.y ^ sg.w);
    }
    if constexpr (MODE == 0) {
        // the engine's HFMA2 chain (today's kernel)
        half2 h = as_half2(0u);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 x = __ldg(xrow + 4 * run + q);
            h = __hfma2(as_half2(o[q].x), as_half2(x.x), h);
            h = __hfma2(as_half2(o[q].y), as_half2(x.y), h);
            h = __hfma2(as_half2(o[q].z), as_half2(x.z), h);
            h = __hfma2(as_half2(o[q].w), as_half2(x.w), h);
        }
        const float2 f = __half22float2(h);
        s0 = __fmaf_rn(d0, f.x + f.y, s0);
    } else {
        // MODE 1/2: the shipping candidate's arithmetic — two fp32 chains as the half2 lanes are (fx the even
        // values, fy the odd ones), one __fmaf_rn a step, the scale once on the sum (p100_moe_rows.cuh's
        // F32 path, pinned): the exact fp16 x fp16 product in fp32, rounded once a step instead of to fp16.
        float fx = 0.0f, fy = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 x = __ldg(xrow + 4 * run + q);
            const float2 w0 = u2<MODE == 2 ? 2 : 1>(o[q].x), w1 = u2<MODE == 2 ? 2 : 1>(o[q].y),
                         w2 = u2<MODE == 2 ? 2 : 1>(o[q].z), w3 = u2<MODE == 2 ? 2 : 1>(o[q].w);
            const float2 u0 = u2<MODE == 2 ? 2 : 1>(x.x), u1 = u2<MODE == 2 ? 2 : 1>(x.y),
                         u2v = u2<MODE == 2 ? 2 : 1>(x.z), u3 = u2<MODE == 2 ? 2 : 1>(x.w);
            fx = __fmaf_rn(w0.x, u0.x, fx);
            fy = __fmaf_rn(w0.y, u0.y, fy);
            fx = __fmaf_rn(w1.x, u1.x, fx);
            fy = __fmaf_rn(w1.y, u1.y, fy);
            fx = __fmaf_rn(w2.x, u2v.x, fx);
            fy = __fmaf_rn(w2.y, u2v.y, fy);
            fx = __fmaf_rn(w3.x, u3.x, fx);
            fy = __fmaf_rn(w3.y, u3.y, fy);
        }
        s0 = __fmaf_rn(d0, fx + fy, s0);
    }
}

template <int MODE>
__global__ void __launch_bounds__(256) k_wp13_rows(RowArgs a, DpqArgs pq) {
    constexpr int GB = 98;   // kGrBytes<18>
    extern __shared__ uint4 tab[];
    const int tid = int(threadIdx.x), ji = int(blockIdx.y);
    if (ji >= *a.njobs) return;
    const Job* const J = a.jobs + ji;
    const int we_i = __ldg(&J->w);
    const int n = min(1, __ldg(&J->n));   // T=1 only
    const Tabs t = a.t;
    stage_tabs<18>(t, tab, tid, 256);
    __syncthreads();
    const int row = int(blockIdx.x) * 128 + tid / 2, part = tid % 2, N = a.N;
    float s0 = 0.0f;
    if (row < N && n > 0) {
        const char* base = a.ep ? a.ep[we_i] : a.wa + size_t(we_i) * a.sa;
        const uint8_t* rowp = reinterpret_cast<const uint8_t*>(base) + size_t(row) * a.row_bytes;
        const int g0 = part * 8 / 2, g1 = (part + 1) * 8 / 2;   // ngr=8, G=2
        const uint4* xrow = a.X + size_t(__ldg(&J->y[0])) * a.ldx_u;
        if constexpr (MODE == 3) {
            // the token's quantized x (one token at T=1): 32 int8 values a run = 8 uint32 words
            pq.xq += size_t(__ldg(&J->y[0])) * (a.K / 4);
            pq.xs += __ldg(&J->y[0]);
        }
        for (int g = g0; g < g1; ++g) {
            uint32_t W[kGrW<18>];
            group_load<18>(rowp + g * GB, int(a.row_bytes) - g * GB, W, false);
            const int r0 = g * 8;
            run_one<MODE, 0>(W, tab, xrow, r0 + 0, pq, s0);
            run_one<MODE, 1>(W, tab, xrow, r0 + 1, pq, s0);
            run_one<MODE, 2>(W, tab, xrow, r0 + 2, pq, s0);
            run_one<MODE, 3>(W, tab, xrow, r0 + 3, pq, s0);
            run_one<MODE, 4>(W, tab, xrow, r0 + 4, pq, s0);
            run_one<MODE, 5>(W, tab, xrow, r0 + 5, pq, s0);
            run_one<MODE, 6>(W, tab, xrow, r0 + 6, pq, s0);
            run_one<MODE, 7>(W, tab, xrow, r0 + 7, pq, s0);
        }
    }
    s0 += __shfl_xor_sync(0xffffffffu, s0, 1);   // the G=2 reduce, as the engine's (TT=1)
    if (row < N && part == 0 && n > 0) a.Y[size_t(__ldg(&J->out[0])) * N + row] = s0;
}

template <int MODE>
void launch(const RowArgs& a, const DpqArgs& pq, cudaStream_t s) {
    const dim3 grid((a.N + 127) / 128, a.tk_n);
    k_wp13_rows<MODE><<<grid, 256, size_t(TabU<18>::n) * 16, s>>>(a, pq);
}

// the __dp4a signedness self-test: 0xFF in the first operand's byte 0 x 1 — -1 if signed, 255 if unsigned
__global__ void k_dp4a_selftest(int* out) {
    out[0] = __dp4a((int) 0x000000FF, (int) 0x00000001, 0);
    out[1] = __dp4a((int) 0x00000001, (int) 0x000000FF, 0);
    out[2] = __dp4a((int) 0xFFFFFFFF, (int) 0x01010101, 0);
}

}  // namespace wp13

// the sign LUT: lut[comb*256 + w] = w's 4 magnitude bytes with byte m negated (two's complement) where
// comb's bit m is set. Magnitudes are 4..62 (iq3xxs_grid), so 0x100 - mag never crosses a byte boundary.
__global__ void k_build_lut(uint32_t* lut) {
    const int comb = blockIdx.x, w = threadIdx.x;
    uint32_t out = 0;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const unsigned mag = (iq3xxs_grid[w] >> (8 * m)) & 255u;
        const unsigned b = (comb >> m) & 1u ? (0x100u - mag) : mag;
        out |= b << (8 * m);
    }
    lut[comb * 256 + w] = out;
}

static void run_variants(Ctx& C, const Shape& S) {
    // the dp4a inputs: pre-quantized x (per-token scale, q8_1-style: d = amax/127, q = round(x/d)) and the LUT
    const size_t xq_bytes = size_t(MAXT) * S.n_in;             // 1 B a value
    const size_t xs_bytes = size_t(MAXT) * sizeof(float);
    std::vector<uint8_t> xqH(size_t(MAXT) * S.n_in);
    std::vector<float> xsH(MAXT);
    {
        const size_t nrow = size_t(MAXT) * S.n_in;
        std::vector<__half> xhH(nrow);
        check(cudaMemcpy(xhH.data(), C.xh, nrow * sizeof(__half), cudaMemcpyDeviceToHost), "read x");
        for (int k = 0; k < MAXT; k++) {
            float amax = 0.f;
            for (int i = 0; i < S.n_in; i++) amax = std::fmax(amax, std::fabs(__half2float(xhH[size_t(k) * S.n_in + i])));
            const float d = amax / 127.0f, id = d != 0.f ? 1.0f / d : 0.f;
            xsH[k] = d;
            for (int i = 0; i < S.n_in; i++) {
                const int q = (int) std::lround(__half2float(xhH[size_t(k) * S.n_in + i]) * id);
                xqH[size_t(k) * S.n_in + i] = (uint8_t) (int8_t) std::clamp(q, -127, 127);
            }
        }
    }
    // wire the dp4a inputs through RowArgs' spare slots (probe-only): tk_stage = the quantized x + the scales,
    // wa = the LUT (the variants' weights come from wa too — so the LUT goes in a separate field: tk_part)
    check(cudaMalloc(&C.xq, xq_bytes + xs_bytes), "alloc xq");
    check(cudaMemcpy(C.xq, xqH.data(), xq_bytes, cudaMemcpyHostToDevice), "copy xq");
    check(cudaMemcpy(reinterpret_cast<uint8_t*>(C.xq) + xq_bytes, xsH.data(), xs_bytes, cudaMemcpyHostToDevice), "copy xs");
    check(cudaMalloc(&C.lut, 16 * 256 * sizeof(uint32_t)), "alloc lut");
    k_build_lut<<<16, 256>>>(C.lut);
    check(cudaDeviceSynchronize(), "build lut");
    check(cudaGetLastError(), "lut launch");

    int* dstk = nullptr;
    check(cudaMalloc(&dstk, 3 * sizeof(int)), "alloc selftest");
    wp13::k_dp4a_selftest<<<1, 1>>>(dstk);
    int st[3];
    check(cudaMemcpy(st, dstk, sizeof(st), cudaMemcpyDeviceToHost), "read selftest");
    check(cudaDeviceSynchronize(), "selftest");
    std::printf("WP13 MODE=variants cell=dp4a_selftest a=0xFFxb=0x01: %d (signed: -1)  b-side: %d  all--1: %d (signed: -4)\n", st[0], st[1], st[2]);
    std::fflush(stdout);

    RowArgs a{};
    a.t = tabs(C.st);
    a.wa = (const char*) C.w;
    a.sa = C.sa;
    a.row_bytes = S.row_bytes;
    a.ep = nullptr;
    a.jobs = C.dj;
    a.njobs = C.dnjobs;
    a.X = reinterpret_cast<const uint4*>(C.xh);
    a.Y = C.Y;
    a.ldx_u = S.n_in / 8;
    a.N = S.n_out;
    a.K = S.n_in;
    a.phase = 0;
    a.ldcg = 0;
    a.tk_n = NJOB;
    wp13::DpqArgs pq;
    pq.xq = reinterpret_cast<const uint32_t*>(C.xq);
    pq.xs = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(C.xq) + xq_bytes);
    pq.lut = C.lut;
    const char* names[4] = {"v0_hfma2", "v1_fp32_h2f", "v2_fp32_bits", "v3_dp4a"};
    const double bytes = double(NJOB) * double(C.expert_bytes);
    for (int mode = 0; mode < 4; mode++) {
        auto launch = [&] {
            switch (mode) {
                case 0: wp13::launch<0>(a, pq, C.st); break;
                case 1: wp13::launch<1>(a, pq, C.st); break;
                case 2: wp13::launch<2>(a, pq, C.st); break;
                case 3: wp13::launch<3>(a, pq, C.st); break;
            }
        };
        const double ms = med_ms(C, launch);
        std::printf("WP13 MODE=variants cell=%s ty=18 T=1 n=8 ms=%.4f gb_s=%.2f\n", names[mode], ms, bytes / (ms * 1e-3) / 1e9);
        std::fflush(stdout);
    }
}

// ----------------------------------------------------------------------------
// --acc: the accuracy cell. Random valid blocks + random fp16 x (deterministic), the three row sums
// (v0 fp16 chain = today's card, v1 fp32 = the candidate, v3 dp4a-int8 = the pack's route) on the same
// weights and x, compared on the host. Indicative — the contract's checks are the engine's greedy parity
// and the mirror's card cross-check (cpu_exact_gpu_test), not this.
// ----------------------------------------------------------------------------
static void run_acc(Ctx& C, const Shape& S) {
    if (S.ty != 18) { std::fprintf(stderr, "--acc runs the gu shape only\n"); std::exit(2); }
    std::mt19937_64 rng(31337);
    // random valid weights (a fresh expert set: NJOB experts), random finite fp16 x
    std::vector<uint8_t> h(size_t(NJOB) * C.expert_bytes);
    fill_blocks(18, h.size() / 98, h.data(), rng);
    check(cudaMemcpy(C.w, h.data(), h.size(), cudaMemcpyHostToDevice), "copy random weights");
    std::vector<__half> xhH(size_t(MAXT) * S.n_in);
    for (auto& v : xhH) {
        // a mix: normals, the odd zero/subnormal, both signs
        const int m = (int) (rng() % 4);
        if (m == 0) v = __float2half(0.0f);
        else if (m == 1) v = __ushort_as_half((unsigned short) (rng() & 0x03FFu));   // subnormal or zero
        else {
            const int e = 8 + (int) (rng() % 12);
            v = __ushort_as_half((unsigned short) ((e << 10) | (rng() & 1023u) | ((rng() & 1) << 15)));
        }
    }
    check(cudaMemcpy(C.xh, xhH.data(), xhH.size() * sizeof(__half), cudaMemcpyHostToDevice), "copy random x");
    // the dp4a inputs for the random x
    std::vector<uint8_t> xqH(size_t(MAXT) * S.n_in);
    std::vector<float> xsH(MAXT);
    for (int k = 0; k < MAXT; k++) {
        float amax = 0.f;
        for (int i = 0; i < S.n_in; i++) amax = std::fmax(amax, std::fabs(__half2float(xhH[size_t(k) * S.n_in + i])));
        const float d = amax / 127.0f, id = d != 0.f ? 1.0f / d : 0.f;
        xsH[k] = d;
        for (int i = 0; i < S.n_in; i++) {
            const int q = (int) std::lround(__half2float(xhH[size_t(k) * S.n_in + i]) * id);
            xqH[size_t(k) * S.n_in + i] = (uint8_t) (int8_t) std::clamp(q, -127, 127);
        }
    }
    check(cudaMalloc(&C.xq, size_t(MAXT) * S.n_in + size_t(MAXT) * sizeof(float)), "alloc xq");
    check(cudaMemcpy(C.xq, xqH.data(), xqH.size(), cudaMemcpyHostToDevice), "copy xq");
    check(cudaMemcpy(reinterpret_cast<uint8_t*>(C.xq) + xqH.size(), xsH.data(), xsH.size() * sizeof(float), cudaMemcpyHostToDevice), "copy xs");
    check(cudaMalloc(&C.lut, 16 * 256 * sizeof(uint32_t)), "alloc lut");
    k_build_lut<<<16, 256>>>(C.lut);
    check(cudaDeviceSynchronize(), "build lut");

    RowArgs a{};
    a.t = tabs(C.st);
    a.wa = (const char*) C.w;
    a.sa = C.sa;
    a.row_bytes = S.row_bytes;
    a.ep = nullptr;
    a.jobs = C.dj;
    a.njobs = C.dnjobs;
    a.X = reinterpret_cast<const uint4*>(C.xh);
    a.Y = C.Y;
    a.ldx_u = S.n_in / 8;
    a.N = S.n_out;
    a.K = S.n_in;
    a.phase = 0;
    a.ldcg = 0;
    a.tk_n = NJOB;
    wp13::DpqArgs pq;
    pq.xq = reinterpret_cast<const uint32_t*>(C.xq);
    pq.xs = reinterpret_cast<const float*>(reinterpret_cast<uint8_t*>(C.xq) + size_t(MAXT) * S.n_in);
    pq.lut = C.lut;

    std::vector<std::vector<float>> Ys(4);
    const int modes[3] = {0, 1, 3};   // v0 fp16 chain (today), v1 fp32 (the candidate), v3 dp4a-int8 (the pack's route)
    for (int mi = 0; mi < 3; mi++) {
        const int mode = modes[mi];
        Ys[mi].assign(size_t(NJOB) * S.n_out, -12345.f);
        check(cudaMemset(C.Y, 0, size_t(NJOB) * S.n_out * sizeof(float)), "clear Y");
        switch (mode) {
            case 0: wp13::launch<0>(a, pq, C.st); break;
            case 1: wp13::launch<1>(a, pq, C.st); break;
            case 3: wp13::launch<3>(a, pq, C.st); break;
        }
        check(cudaStreamSynchronize(C.st), "acc sync");
        check(cudaMemcpy(Ys[mi].data(), C.Y, Ys[mi].size() * sizeof(float), cudaMemcpyDeviceToHost), "read Y");
    }
    auto cmp = [&](const std::vector<float>& A, const std::vector<float>& B, const char* an, const char* bn) {
        double maxr = 0, sum2 = 0;
        long n = 0, flips = 0;
        for (int j = 0; j < NJOB; j++) {
            const float* ya = A.data() + size_t(j) * S.n_out;
            const float* yb = B.data() + size_t(j) * S.n_out;
            // top-1 stability of the row (the gu output's argmax feeds the next kernels)
            int ia = 0, ib = 0;
            for (int i = 1; i < S.n_out; i++) {
                if (ya[i] > ya[ia]) ia = i;
                if (yb[i] > yb[ib]) ib = i;
            }
            if (ia != ib) ++flips;
            for (int i = 0; i < S.n_out; i++) {
                const double d = std::fabs(ya[i] - yb[i]), m = std::fabs(yb[i]);
                if (m > 1e-6) maxr = std::fmax(maxr, d / m);
                sum2 += (d / (m > 1e-6 ? m : 1.0)) * (d / (m > 1e-6 ? m : 1.0));
                ++n;
            }
        }
        std::printf("WP13 MODE=acc cell=%s_vs_%s max_rel=%.3e rms_rel=%.3e top1_flips=%ld/%d values=%ld\n", an, bn, maxr,
                    std::sqrt(sum2 / (double) n), flips, NJOB, n);
        std::fflush(stdout);
    };
    cmp(Ys[0], Ys[1], "v0_hfma2", "v1_fp32");
    cmp(Ys[2], Ys[1], "v3_dp4a", "v1_fp32");
    cmp(Ys[0], Ys[2], "v0_hfma2", "v3_dp4a");
}

int main(int argc, char** argv) {
    std::string mode = argc > 1 ? argv[1] : "--sweep";
    const char* tyenv = std::getenv("WP13_TY");
    const int tyf = tyenv ? std::atoi(tyenv) : 18;
    if (mode == "--sweep") {
        for (const Shape& S : SHAPES)
            if (S.ty == tyf) {
                Ctx C;
                ctx_init(C, S);
                run_sweep(C, S);
                return 0;
            }
        std::fprintf(stderr, "WP13_TY=%d: not one of 18/21/23\n", tyf);
        return 2;
    }
    if (mode == "--variants" || mode == "--acc") {
        Ctx C;
        ctx_init(C, SHAPES[0]);   // the gu shape (TY 18) — what both modes measure
        if (mode == "--variants") run_variants(C, SHAPES[0]);
        else run_acc(C, SHAPES[0]);
        return 0;
    }
    std::fprintf(stderr, "usage: wp13_probe [--sweep (WP13_TY=18|21|23, FNX_ROWS_F32=0|1)] [--variants] [--acc]\n");
    return 2;
}