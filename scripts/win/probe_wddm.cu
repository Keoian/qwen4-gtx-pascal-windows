// probe_wddm.cu — the host<->GPU hand-off shapes the engine's decode mailboxes use, measured on this box.
//
// Why: decode windows on this WDDM machine stall for exactly the 4e9-cycle budget of k_cpu_wait /
// k_dma_wait, once per layer (docs/WINDOWS.md "The WDDM hand-off"). The primitives pass in isolation, so
// each case here reproduces the engine's *shape* and changes one variable.
//
// A spinner case: launch a bounded spin kernel on stream A that waits for a flag in device memory. The
// kernel first writes "I am resident" into page-locked mapped host memory, and the host waits for *that*
// before producing the flag — the readiness edge the first version of this probe lacked, without which the
// write can land before the kernel started and a broken driver still passes. Then a writer sets the flag
// (memop, or kernel; after an optional H2D copy; on the engine's never-synchronized private stream) and we
// time how long stream A takes to finish. saw=no means the flag never reached a kernel that was
// verifiably already spinning — the engine's failure.
//
// Cases 10-13 ask the other half of the question: the engine's host writer only starts when a GPU kernel
// (k_cpu_post / the DMA box writer) has put a seq into its mailbox. If the box will not run two kernels at
// once, a spinner must block its own trigger — and a captured graph may run the spin branch first.
//
// Cases 15-20 change the copy's *source* (the engine reads page-locked expert buffers; a file mapping would be
// pageable) and test cudaHostRegister as a throughput measure. Cases 21-23 send a whole list's worth of
// interleaved copy+memop ops (2n+2, as dma_loop does) instead of one. Cases 24-32 put queued work *behind* the
// wait, eager and captured, into cudaMalloc and cuMemMap destinations, with and without a kick of the writer
// stream — the two variables every earlier case got wrong about a decode window.
//
// What it established, on this box (logs: %TEMP%\opencode\probe_wddm*.log): GPU->host mapped writes are visible
// in ~0.4 ms; a memop is seen by a spinning kernel in 6-20 µs; the engine's exact shape (copy then memop on a
// private never-synchronized stream) lands in ~100 µs from a graph and from a second host thread; pageable
// sources work too and only cost submit time; a flag written by a *second kernel* never arrives, and two kernels
// never run at once — copies and memops do overlap a kernel, kernels do not. The last cases did not reproduce the
// engine's stall; probe_starve.cu is the miniature of the window that followed from that.
//
// Build (no engine rebuild needed; cl.exe must be on PATH, so run it from a vcvars64 prompt — the working
// wrapper is %TEMP%\opencode\ccProbe\mkprobe.bat):
//   nvcc -arch=sm_61 -O2 -std=c++17 -Wno-deprecated-gpu-targets -o probe_wddm.exe probe_wddm.cu -lcuda
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thread>

static const long long SPIN_BUDGET = 4000000000LL;  // the engine's k_cpu_wait/k_dma_wait budget
static const long long TICK_CYCLES = 570000000LL;   // ~300 ms at ~1.9 GHz
static const unsigned WANT = 99u;                   // the value the flag must reach
static const size_t COPY_N = 1u << 20;              // a real 1 MiB H2D, like a stage buffer
static const size_t COPY_MAX_TOTAL = 8u << 20;      // space for the many-copies case

enum : int {                                            // one bit per variable
    DO_COPY       = 1 << 0,   // put an H2D copy in front of the write on the writer stream
    SYNC_WRITER   = 1 << 1,   // cuStreamSynchronize the writer stream right after the write
    QUERY_WRITER  = 1 << 2,   // ... or only cudaStreamQuery it (a cheaper forced submission)
    WRITE_KERNEL  = 1 << 3,   // set the flag with a tiny kernel instead of a memop
    USE_GRAPH     = 1 << 4,   // the spinner is replayed from a captured CUDA graph, like a decode window
    WRITER_THREAD = 1 << 5,   // the writer is a second host thread, like the expert pool / copier thread
    NO_SPIN       = 1 << 6,   // no spinner at all: measures the writer's own cost
    SRC_PAGEABLE  = 1 << 7,   // the H2D source is plain pageable RAM, as ec.host_gu is, not page-locked
    MANY_COPIES   = 1 << 8,   // eight 1 MiB copies before the flag, as a list of experts is
};

// the mapped block's roles (one allocation, four words)
enum : int { MAP_POST = 0, MAP_SPIN = 1, MAP_BYE = 2, MAP_ANSWER = 3 };

__global__ void k_spin(volatile unsigned* word, unsigned want, volatile unsigned* alive, unsigned* out) {
    const long long t0 = clock64();
    *alive = 1u;                       // "resident and spinning" — case 0 proves this direction works
    __threadfence_system();
    unsigned v = 0;
    for (;;) {
        v = *word;
        if (v >= want) break;
        if (clock64() - t0 > SPIN_BUDGET) break;
    }
    out[0] = v >= want ? 1u : 0u;
    out[1] = (unsigned)((clock64() - t0) / 1000);   // kilocycles spent
}
__global__ void k_set(volatile unsigned* word, unsigned v) { *word = v; }
__global__ void k_write_mapped(volatile unsigned* host_word, unsigned v) {
    *host_word = v;
    __threadfence_system();
}
// what k_cpu_post is: a kernel that tells the host "there is work", nothing more
__global__ void k_post(volatile unsigned* hello, volatile unsigned* bye) {
    *hello = 1u;
    __threadfence_system();
    *bye = 1u;
    __threadfence_system();
}
// a kernel that occupies the device for a known time and says so at the end
__global__ void k_tick(long long cycles, volatile unsigned* done_w, volatile unsigned* start_w) {
    const long long t0 = clock64();
    *start_w = 1u;
    __threadfence_system();
    while (clock64() - t0 < cycles) { }
    *done_w = 1u;
    __threadfence_system();
}

static long long us_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
}

struct Bufs {
    unsigned* word = nullptr;     // device flag the spinner waits on
    unsigned* out = nullptr;      // device outcome
    unsigned* dones = nullptr;    // the burst's per-op flags (what gu_done[k]/dn_done[k] are)
    unsigned* map_h = nullptr;    // page-locked mapped host memory (host view)
    unsigned* map_d = nullptr;    // ... (device view)
    void* stage_h = nullptr;      // pinned H2D source
    void* stage_p = nullptr;      // PAGEABLE H2D source: what ec.host_gu actually is (a file mapping)
    void* stage_d = nullptr;      // H2D destination
};

// What the engine's pool/copier thread does on its private stream, timed.
static void writer(const Bufs& B, cudaStream_t cs, int bits, long long* sub_us, long long* sync_us) {
    const auto t0 = std::chrono::steady_clock::now();
    if (bits & DO_COPY) {
        const void* src = (bits & SRC_PAGEABLE) ? B.stage_p : B.stage_h;
        const int reps = (bits & MANY_COPIES) ? 8 : 1;   // a list is several experts, not one
        for (int i = 0; i < reps; i++)
            cudaMemcpyAsync((char*) B.stage_d + (size_t) i * COPY_N, (const char*) src + (size_t) i * COPY_N,
                            COPY_N, cudaMemcpyHostToDevice, cs);
    }
    if (bits & WRITE_KERNEL) k_set<<<1, 1, 0, cs>>>(B.word, WANT);
    else cuStreamWriteValue32((CUstream)cs, (CUdeviceptr)B.word, WANT, 0);
    *sub_us = us_since(t0);
    if (bits & SYNC_WRITER) { cuStreamSynchronize((CUstream)cs); *sync_us = us_since(t0); }
    else if (bits & QUERY_WRITER) { cudaStreamQuery(cs); *sync_us = us_since(t0); }
}

static void reset(const Bufs& B) {
    cudaMemset(B.word, 0, 4);
    cudaMemset(B.out, 0, 8);
    if (B.dones) cudaMemset(B.dones, 0, 256 * sizeof(unsigned));
    for (int i = 0; i < 8; i++) B.map_h[i] = 0;
    cudaDeviceSynchronize();
}

static void run_case(const char* name, int bits, const Bufs& B) {
    cudaStream_t a, cs;
    cudaStreamCreate(&a);                                   // the "window" stream
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);  // the engine's private writer stream
    reset(B);

    cudaGraphExec_t gx = nullptr;
    if (bits & USE_GRAPH) {  // capture the spinner exactly as a decode window would be captured
        cudaStreamBeginCapture(a, cudaStreamCaptureModeThreadLocal);
        k_spin<<<1, 1, 0, a>>>(B.word, WANT, B.map_d + MAP_SPIN, B.out);
        cudaGraph_t g = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(a, &g);
        if (ce != cudaSuccess || cudaGraphInstantiate(&gx, g, 0) != cudaSuccess)
            printf("%-24s CAPTURE FAILED (%s)\n", name, cudaGetErrorString(ce));
        if (g) cudaGraphDestroy(g);
    }

    long long alive_us = -1;
    auto t_alive0 = std::chrono::steady_clock::now();
    if (!(bits & NO_SPIN)) {
        if (gx) cudaGraphLaunch(gx, a);
        else k_spin<<<1, 1, 0, a>>>(B.word, WANT, B.map_d + MAP_SPIN, B.out);
        t_alive0 = std::chrono::steady_clock::now();
        for (;;) {  // do not write the flag until the kernel is verifiably resident
            if (B.map_h[MAP_SPIN]) { alive_us = us_since(t_alive0); break; }
            if (us_since(t_alive0) > 2000000) break;
        }
    }

    long long sub_us = -1, sync_us = -1;
    if (bits & WRITER_THREAD) {
        std::thread w([&] { cudaSetDevice(0); writer(B, cs, bits, &sub_us, &sync_us); });
        w.join();
    } else {
        writer(B, cs, bits, &sub_us, &sync_us);
    }
    const auto tw = std::chrono::steady_clock::now();
    cudaStreamSynchronize(a);
    const long long done_us = us_since(tw);

    unsigned hout[2] = {0u, 0u};
    cudaMemcpy(hout, B.out, 8, cudaMemcpyDeviceToHost);
    if (bits & NO_SPIN)
        printf("%-24s submit=%lld us  writerSync=%lld us  (no spinner)\n", name, sub_us, sync_us);
    else
        printf("%-24s resident after %lld us  submit=%lld us  writerSync=%lld us  saw=%s  "
               "spin ran %u kcyc  flag->stream done %lld us\n",
               name, alive_us, sub_us, sync_us, hout[0] ? "YES" : "NO ", hout[1], done_us);
    fflush(stdout);

    if (gx) cudaGraphExecDestroy(gx);
    cudaStreamDestroy(a);
    cudaStreamDestroy(cs);
}

// 10-13: can a kernel that posts work to the host run at all while another kernel spins for the answer?
// serial=false puts the post on a second stream (the engine's b.st3 fork); true keeps it ahead of the
// spinner in one stream (what FNX_CPU_POST_RR does). use_graph captures the pair, like a decode window.
static void run_pair(const char* name, bool use_graph, bool serial, const Bufs& B) {
    cudaStream_t a, a3, cs;
    cudaStreamCreate(&a);
    cudaStreamCreateWithFlags(&a3, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    reset(B);

    cudaEvent_t fork, join;
    cudaEventCreateWithFlags(&fork, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&join, cudaEventDisableTiming);

    auto build = [&](void* st_post, void* st_spin) {   // the same shape captured or run live
        if (!serial) {
            cudaEventRecord(fork, a);
            cudaStreamWaitEvent(a3, fork, 0);
            k_post<<<1, 256, 0, a3>>>(B.map_d + MAP_POST, B.map_d + MAP_BYE);
            k_spin<<<1, 1, 0, a>>>(B.word, WANT, B.map_d + MAP_SPIN, B.out);
            cudaEventRecord(join, a3);
            cudaStreamWaitEvent(a, join, 0);
        } else {
            (void) st_post; (void) st_spin;
            k_post<<<1, 256, 0, a>>>(B.map_d + MAP_POST, B.map_d + MAP_BYE);
            k_spin<<<1, 1, 0, a>>>(B.word, WANT, B.map_d + MAP_SPIN, B.out);
        }
    };

    cudaGraphExec_t gx = nullptr;
    if (use_graph) {
        cudaStreamBeginCapture(a, cudaStreamCaptureModeThreadLocal);
        build(nullptr, nullptr);
        cudaGraph_t g = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(a, &g);
        if (ce != cudaSuccess || cudaGraphInstantiate(&gx, g, 0) != cudaSuccess)
            printf("%-24s CAPTURE FAILED (%s)\n", name, cudaGetErrorString(ce));
        if (g) cudaGraphDestroy(g);
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (gx) cudaGraphLaunch(gx, a);
    else build(a3, a);

    // The host is the pool thread here: it cannot know there is work until k_post's write appears.
    long long post_us = -1, spin_us = -1;
    for (;;) {
        if (post_us < 0 && B.map_h[MAP_POST]) post_us = us_since(t0);
        if (spin_us < 0 && B.map_h[MAP_SPIN]) spin_us = us_since(t0);
        if (post_us >= 0 || us_since(t0) > 300000) break;   // give the post 300 ms, then act anyway
    }
    if (post_us >= 0) cuStreamWriteValue32((CUstream)cs, (CUdeviceptr)B.word, WANT, 0);  // "rows are ready"
    const auto tw = std::chrono::steady_clock::now();
    cudaStreamSynchronize(a);
    const long long done_us = us_since(tw);
    bool late_post = false;
    if (post_us < 0) {  // never seen while the window ran: catch it now, so the report says when it came
        for (long long g = 0; g < 2000000 && !B.map_h[MAP_POST]; g++) { }
        if (B.map_h[MAP_POST]) { post_us = us_since(t0); late_post = true; }
    }

    unsigned hout[2] = {0u, 0u};
    cudaMemcpy(hout, B.out, 8, cudaMemcpyDeviceToHost);
    printf("%-24s post seen after %lld us%s  spinner resident after %lld us  post done seen %s  "
           "saw=%s  spin ran %u kcyc  stream done %lld us\n",
           name, post_us, late_post ? " (ONLY after the spinner timed out)" : "", spin_us,
           B.map_h[MAP_BYE] ? "yes" : "NO", hout[0] ? "YES" : "NO ", hout[1], done_us);
    fflush(stdout);

    if (gx) cudaGraphExecDestroy(gx);
    cudaEventDestroy(fork);
    cudaEventDestroy(join);
    cudaStreamDestroy(a);
    cudaStreamDestroy(a3);
    cudaStreamDestroy(cs);
}

// 21-25: how many interleaved copy+memop ops still land while a kernel spins, and whether the destination
// being a VMM (cuMemMap) range — what the expert arena is, and what the probe above never used — changes it.
// The engine's copier issues 2n copies interleaved with 2n+2 memops per list (p100_dma.cuh:254-262, n up to
// DMA_MAX); every case above issued one. If a burst stalls where one copy did not, the mechanism is the
// driver's per-stream op handling, and the fix is to batch (Strata's docs/BATCHED_DMA.md does exactly that).
static void run_burst(const char* name, int n, const char* src, CUdeviceptr dst, const Bufs& B) {
    cudaStream_t a, cs;
    cudaStreamCreate(&a);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    reset(B);

    const auto tl = std::chrono::steady_clock::now();
    k_spin<<<1, 1, 0, a>>>(B.word, WANT, B.map_d + MAP_SPIN, B.out);
    long long alive_us = -1;
    for (;;) {
        if (B.map_h[MAP_SPIN]) { alive_us = us_since(tl); break; }
        if (us_since(tl) > 2000000) break;
    }
    const auto t0 = std::chrono::steady_clock::now();
    CUresult first_err = CUDA_SUCCESS;
    for (int k = 0; k < n; ++k) {   // the engine's shape: a copy, then a memop naming it, per expert
        const cudaError_t ce =
            cudaMemcpyAsync((void*) (dst + (size_t) k * COPY_N), src + (size_t) k * COPY_N, COPY_N, cudaMemcpyHostToDevice, cs);
        const CUresult cr = cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) (B.dones + k), WANT, 0);
        if (ce != cudaSuccess && first_err == CUDA_SUCCESS) first_err = CUDA_ERROR_INVALID_VALUE;
        if (cr != CUDA_SUCCESS && first_err == CUDA_SUCCESS) first_err = cr;
    }
    const CUresult rf = cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) B.word, WANT, 0);
    const long long submit_us = us_since(t0);
    const auto tw = std::chrono::steady_clock::now();
    cudaStreamSynchronize(a);
    const long long done_us = us_since(tw);

    unsigned hout[2] = {0u, 0u};
    cudaMemcpy(hout, B.out, 8, cudaMemcpyDeviceToHost);
    const double mib = (double) n * COPY_N / (1024.0 * 1024.0);
    printf("%-24s n=%-3d %5.1f MiB  resident after %lld us  submitted in %lld us (%.1f MiB/s host-side)  "
           "first error %d  flag write %d  saw=%s  flag->stream done %lld us\n",
           name, n, mib, alive_us, submit_us, submit_us > 0 ? mib * 1e6 / submit_us : 0.0, (int) first_err, (int) rf,
           hout[0] ? "YES" : "NO ", done_us);
    fflush(stdout);
    cudaStreamDestroy(a);
    cudaStreamDestroy(cs);
}

// 21-30: the two things every case above got wrong about the engine, measured. (a) The engine's copier issues
// 2n copies interleaved with 2n+2 memops per list (p100_dma.cuh:254-262, n up to DMA_MAX ~ 64), not one.
// (b) The engine's wait kernel is NOT the last thing in its stream: a decode window has thousands of kernels
// queued behind it, so the window's stream is continuously busy. Both streams here are NonBlocking, as the
// engine's are (b.st at engine.cu:217, c->cs at p100_dma.cuh:322 — all default priority: FNX_PRIO is off).
// With work pending behind the spinner there are only two possible outcomes: the writer's batch is serviced
// concurrently (saw=YES, microseconds) or it is not (saw=NO after the full budget, and the flag lands only
// once the window's queue drains) — which is what the engine's trace shows.
__global__ void k_wait_answer(volatile unsigned* word, unsigned want, volatile unsigned* alive,
                              volatile unsigned* answered, unsigned* out) {
    const long long t0 = clock64();
    *alive = 1u;
    __threadfence_system();
    unsigned v = 0;
    for (;;) {
        v = *word;
        if (v >= want) break;
        if (clock64() - t0 > SPIN_BUDGET) break;
    }
    out[0] = v >= want ? 1u : 0u;
    out[1] = (unsigned)((clock64() - t0) / 1000);
    *answered = 1u;                    // so the host can time the answer even with a full queue behind the spinner
    __threadfence_system();
}
__global__ void k_noop() { }

static void run_engine_like(const char* name, int n, int tail, bool graph, bool vmm, const char* src,
                            CUdeviceptr dst, const Bufs& B, int post = 0) {
    cudaStream_t a, cs;
    cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    reset(B);

    // the window: the wait first, then everything queued behind it, as a decode window's graph is. Captured and
    // replayed when graph, because that is how the engine runs a window (engine_common.cu:1061 etc).
    const auto enqueue_window = [&](cudaStream_t s) {
        k_wait_answer<<<1, 1, 0, s>>>(B.word, WANT, B.map_d + MAP_SPIN, B.map_d + MAP_ANSWER, B.out);
        for (int i = 0; i < tail; ++i) k_noop<<<1, 32, 0, s>>>();
    };
    cudaGraphExec_t gx = nullptr;
    if (graph) {
        cudaStreamBeginCapture(a, cudaStreamCaptureModeThreadLocal);
        enqueue_window(a);
        cudaGraph_t g = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(a, &g);
        if (ce != cudaSuccess || cudaGraphInstantiate(&gx, g, 0) != cudaSuccess)
            printf("%-34s CAPTURE FAILED (%s)\n", name, cudaGetErrorString(ce));
        if (g) cudaGraphDestroy(g);
    }

    const auto tl = std::chrono::steady_clock::now();
    if (gx) cudaGraphLaunch(gx, a);
    else enqueue_window(a);
    long long alive_us = -1;
    for (;;) {
        if (B.map_h[MAP_SPIN]) { alive_us = us_since(tl); break; }
        if (us_since(tl) > 2000000) break;
    }
    const auto t0 = std::chrono::steady_clock::now();
    CUresult first_err = CUDA_SUCCESS;
    for (int k = 0; k < n; ++k) {   // the engine's shape: a copy, then a memop naming it, per expert
        const cudaError_t ce =
            cudaMemcpyAsync((void*) (dst + (size_t) k * COPY_N), src + (size_t) k * COPY_N, COPY_N, cudaMemcpyHostToDevice, cs);
        const CUresult cr = cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) (B.dones + k), WANT, 0);
        if (ce != cudaSuccess && first_err == CUDA_SUCCESS) first_err = CUDA_ERROR_INVALID_VALUE;
        if (cr != CUDA_SUCCESS && first_err == CUDA_SUCCESS) first_err = cr;
    }
    const CUresult rf = cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) B.word, WANT, 0);
    const long long submit_us = us_since(t0);
    // the candidate fix, here only against a busy window (cases 4/5 measured it against a quiet one and saw
    // nothing). post=1 is a non-blocking kick, post=2 waits for the batch: the copier can afford neither, so a
    // difference says what the driver needs and the fix is to give it that without stopping the copier.
    if (post == 1) cudaStreamQuery(cs);
    else if (post == 2) cudaStreamSynchronize(cs);
    const long long post_us = us_since(t0);
    long long answer_us = -1;
    for (;;) {  // the window's stream is busy either way: time the answer on the mapped word, not on the stream
        if (B.map_h[MAP_ANSWER]) { answer_us = us_since(t0); break; }
        if (us_since(t0) > 5000000) break;
    }
    // Before touching the window stream: does the writer's own batch drain on its own while the window is
    // queued? If this returns at once, the copy+memop were executed and the wait just never saw the flag.
    cudaStreamSynchronize(cs);
    const long long writer_us = us_since(t0);
    cudaStreamSynchronize(a);
    unsigned hout[2] = {0u, 0u};
    cudaMemcpy(hout, B.out, 8, cudaMemcpyDeviceToHost);

    const double mib = (double) n * COPY_N / (1024.0 * 1024.0);
    const long long window_us = us_since(t0);
    printf("%-34s n=%-3d %5.1f MiB tail=%-5d %-6s resident %lld us  submitted %lld us  post %d in %lld us  err %d/%d  "
           "saw=%-3s  wait exited %lld us  spin %u kcyc  writer drained %lld us  window drained %lld us\n",
           name, n, mib, tail, (graph ? (vmm ? "graph+vmm" : "graph") : (vmm ? "eager+vmm" : "eager")),
           alive_us, submit_us, post, post_us, (int) first_err, (int) rf,
           hout[0] ? "YES" : "NO", answer_us, hout[1], writer_us, window_us);
    fflush(stdout);
    if (gx) cudaGraphExecDestroy(gx);
    cudaStreamDestroy(a);
    cudaStreamDestroy(cs);
}

// the expert arena's kind of memory: cuMemCreate + cuMemAddressReserve + cuMemMap + cuMemSetAccess
static CUdeviceptr vmm_alloc(size_t bytes, CUresult* err = nullptr) {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    size_t gran = 0;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return 0;
    bytes = (bytes + gran - 1) / gran * gran;
    CUmemGenericAllocationHandle h = 0;
    if (cuMemCreate(&h, bytes, &prop, 0) != CUDA_SUCCESS) { if (err) *err = CUDA_ERROR_NOT_SUPPORTED; return 0; }
    CUdeviceptr p = 0;
    if (cuMemAddressReserve(&p, bytes, gran, 0, 0) != CUDA_SUCCESS) { cuMemRelease(h); if (err) *err = CUDA_ERROR_OUT_OF_MEMORY; return 0; }
    if (cuMemMap(p, bytes, 0, h, 0) != CUDA_SUCCESS) { cuMemAddressFree(p, bytes); cuMemRelease(h); if (err) *err = CUDA_ERROR_MAP_FAILED; return 0; }
    CUmemAccessDesc ad = {};
    ad.location = prop.location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemSetAccess(p, bytes, &ad, 1) != CUDA_SUCCESS) { cuMemUnmap(p, bytes); cuMemAddressFree(p, bytes); cuMemRelease(h); if (err) *err = CUDA_ERROR_INVALID_VALUE; return 0; }
    return p;
}

int main() {
    cuInit(0);
    cudaFree(0);
    int concurrent = 0, engines = 0, memops = 0, memops64 = 0, pri_lo = 0, pri_hi = 0;
    cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentKernels, 0);
    cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, 0);
    cuDeviceGetAttribute(&memops, CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1, (CUdevice)0);
    cuDeviceGetAttribute(&memops64, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, (CUdevice)0);
    cudaDeviceGetStreamPriorityRange(&pri_lo, &pri_hi);
    printf("device: concurrentKernels=%d asyncEngineCount=%d streamMemOps=%d/64bit=%d stream priorities=[%d,%d]\n\n",
           concurrent, engines, memops, memops64, pri_lo, pri_hi);

    Bufs B;
    cudaHostAlloc(&B.stage_h, COPY_MAX_TOTAL, cudaHostAllocDefault);
    B.stage_p = malloc(COPY_MAX_TOTAL);  // pageable, like the file-mapped expert copies the engine reads
    cudaHostAlloc(&B.map_h, 64, cudaHostAllocMapped);
    cudaHostGetDevicePointer(&B.map_d, B.map_h, 0);
    cudaMalloc(&B.word, 64);
    cudaMalloc(&B.out, 64);
    cudaMalloc(&B.dones, 256 * sizeof(unsigned));   // the per-op flags a burst writes, like gu_done[]/dn_done[]
    cudaMalloc(&B.stage_d, COPY_MAX_TOTAL);
    for (int i = 0; i < 8; i++) B.map_h[i] = 0;

    // 0. the control that already works: a kernel writing page-locked mapped host memory.
    {
        const auto t0 = std::chrono::steady_clock::now();
        k_write_mapped<<<1, 1>>>(B.map_d, 77);
        long long ns = -1;
        for (;;) {
            if (B.map_h[0] == 77) { ns = us_since(t0); break; }
            if (us_since(t0) > 5000000) break;
        }
        if (ns < 0) printf("%-24s TIMEOUT after 5 s\n", "0 gpu->host mapped");
        else printf("%-24s visible after %lld us\n", "0 gpu->host mapped", ns);
        cudaDeviceSynchronize();
    }

    // 1. the writer's own cost with nothing competing.
    run_case("1 writer alone", NO_SPIN | DO_COPY | SYNC_WRITER, B);
    // 2. does a memop run at all while a kernel spins? (nothing else, empty writer stream)
    run_case("2 spin + memop", 0, B);
    // 3. the engine's shape: H2D then memop on a private stream nobody synchronizes.
    run_case("3 spin + copy+memop", DO_COPY, B);
    // 4. same, but the writer stream is synchronized after the write (candidate fix).
    run_case("4 as 3 + sync writer", DO_COPY | SYNC_WRITER, B);
    // 5. same, but only a non-blocking query is forced (cheaper candidate fix).
    run_case("5 as 3 + query writer", DO_COPY | QUERY_WRITER, B);
    // 6. is it memops specifically, or no concurrent compute at all? flag from a kernel.
    run_case("6 spin + kernel write", WRITE_KERNEL, B);
    // 7. the full engine shape: spinner replayed from a captured graph.
    run_case("7 graph + copy+memop", DO_COPY | USE_GRAPH, B);
    // 8. the full engine shape: writer on a second host thread.
    run_case("8 thread + copy+memop", DO_COPY | WRITER_THREAD, B);
    // 9. graph + second host thread: everything at once.
    run_case("9 graph + thread", DO_COPY | USE_GRAPH | WRITER_THREAD, B);

    // 10. does the box run two kernels at once at all? A ticker holds the device for ~300 ms while a
    // second kernel on another stream tries to report in. No flags, no dependencies: pure concurrency.
    {
        reset(B);
        cudaStream_t s1, s2;
        cudaStreamCreate(&s1);
        cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
        const auto t0 = std::chrono::steady_clock::now();
        k_tick<<<1, 1, 0, s1>>>(TICK_CYCLES, B.map_d + MAP_BYE, B.map_d + MAP_SPIN);
        long long tick_start = -1, hello = -1;
        for (;;) {  // let the ticker be resident, then launch the second kernel and watch for it
            if (tick_start < 0 && B.map_h[MAP_SPIN]) tick_start = us_since(t0);
            if (tick_start >= 0) break;
            if (us_since(t0) > 2000000) break;
        }
        k_post<<<1, 32, 0, s2>>>(B.map_d + MAP_POST, B.map_d + MAP_POST);
        long long bye = -1;
        for (;;) {  // record which of the two reported first, in one loop, so the order is not a race
            if (hello < 0 && B.map_h[MAP_POST]) hello = us_since(t0);
            if (bye < 0 && B.map_h[MAP_BYE]) bye = us_since(t0);
            if ((hello >= 0 && bye >= 0) || us_since(t0) > 2000000) break;
        }
        cudaStreamSynchronize(s1);
        const bool parallel = hello >= 0 && (bye < 0 || hello < bye);   // second one ran while the first lived
        printf("%-24s ticker resident %lld us, reported done %lld us, second kernel reported %lld us "
               "=> kernels %s\n",
               "10 two kernels at once", tick_start, bye, hello,
               hello < 0 ? "NEVER RAN" : (parallel ? "run in PARALLEL" : "are SERIALIZED"));
        fflush(stdout);
        cudaStreamDestroy(s1);
        cudaStreamDestroy(s2);
    }

    // 11-13. the engine's mailbox protocol: a kernel posts work to the host, the host then answers the
    // spinner that is waiting for it. 11 eager on two streams (a fork), 12 the same captured into a graph,
    // 13 with the post ahead of the spinner in one stream (the FNX_CPU_POST_RR shape).
    run_pair("11 fork: post||spin", false, false, B);
    run_pair("12 graph: post||spin", true, false, B);
    run_pair("13 serial: post then spin", false, true, B);
    run_pair("14 graph: post then spin", true, true, B);

    // 15. the engine's real copy source. ec.host_gu[g] points into the mapped GGUF file view (win_compat's
    // MapViewOfFile): pageable. A pageable cudaMemcpyAsync is not asynchronous — the runtime stages it, and on
    // WDDM staging wants the GPU quiet, while the spinner is holding it. If 15 stalls where 3 did not, that is
    // the engine's stall, and it is a host-side bug, not a driver limitation.
    run_case("15 spin + pageable copy", DO_COPY | SRC_PAGEABLE, B);
    run_case("16 spin + 8 pageable", DO_COPY | SRC_PAGEABLE | MANY_COPIES, B);
    // 17. the same bytes, page-locked with cudaHostRegister: the candidate fix, tested against 15 in one run.
    {
        const cudaError_t re = cudaHostRegister(B.stage_p, COPY_MAX_TOTAL, cudaHostRegisterDefault);
        printf("%-24s cudaHostRegister(pageable) -> %s\n", "17 registering source", cudaGetErrorString(re));
        if (re == cudaSuccess) {
            run_case("18 spin + registered", DO_COPY | SRC_PAGEABLE, B);
            run_case("19 spin + 8 registered", DO_COPY | SRC_PAGEABLE | MANY_COPIES, B);
            cudaHostUnregister(B.stage_p);
        }
    }
    // 20. the pinned-source control again, so every comparison above is same-run.
    run_case("20 spin + pinned again", DO_COPY, B);

    // 21-31: the two things every case above got wrong about the engine, measured one at a time. (a) A list is a
    // burst of 2n copies interleaved with 2n+2 memops (p100_dma.cuh:254-262, n up to DMA_MAX), not one. (b) The
    // window's stream is not quiet behind the spinner: a decode window queues kernels after the wait, so the GPU
    // has ordered work pending on that stream for the whole time the host is asked to answer — and the trace
    // shows exactly that: every list timed out while the window ran, then the flags landed in one burst after it.
    // Sources are scattered 1 MiB apart, and the destination is optionally a cuMemMap range, as the expert arena is.
    {
        static const int BURST_MAX = 64;
        char* bsrc = nullptr;
        char* bdst = nullptr;
        const size_t bsz = (size_t) BURST_MAX * COPY_N;
        cudaHostAlloc(&bsrc, bsz, cudaHostAllocDefault);
        cudaMalloc(&bdst, bsz);
        CUresult vmm_err = CUDA_SUCCESS;
        const CUdeviceptr vmm = vmm_alloc(bsz, &vmm_err);
        if (!vmm) {   // cuGetErrorName is the driver API: it writes the name through a pointer, unlike cudaGetErrorString
            const char* en = "?";
            cuGetErrorName(vmm_err, &en);
            printf("%-34s unavailable (%s)\n", "30/31 vmm destination", en);
        }

        // the burst alone, quiet window: does the op count cost the copier thread anything it would not cost the probe?
        run_burst("21 burst n=1 quiet", 1, bsrc, (CUdeviceptr) bdst, B);
        run_burst("22 burst n=16 quiet", 16, bsrc, (CUdeviceptr) bdst, B);
        run_burst("23 burst n=64 quiet", 64, bsrc, (CUdeviceptr) bdst, B);
        // now the queued work behind the wait, at a fixed small burst: this is the discriminator
        run_engine_like("24 quiet window, n=8", 8, 0, false, false, bsrc, (CUdeviceptr) bdst, B);
        run_engine_like("25 tail=50, n=8", 8, 50, false, false, bsrc, (CUdeviceptr) bdst, B);
        run_engine_like("26 tail=500, n=8", 8, 500, false, false, bsrc, (CUdeviceptr) bdst, B);
        run_engine_like("27 tail=500 captured, n=8", 8, 500, true, false, bsrc, (CUdeviceptr) bdst, B);
        run_engine_like("28 tail=500 captured, n=64", 64, 500, true, false, bsrc, (CUdeviceptr) bdst, B);
        if (vmm) {  // the engine's real destination
            run_engine_like("29 tail=500 capt, n=8 vmm", 8, 500, true, true, bsrc, vmm, B);
            run_engine_like("30 tail=500 capt, n=64 vmm", 64, 500, true, true, bsrc, vmm, B);
        }
        // 31: the candidate fix, tested against 28 in the same run — a query/flush of the writer stream after the
        // batch, which is what the engine never does. If this lands and 28 does not, the fix is one call.
        run_engine_like("31 as 28 + query writer", 64, 500, true, false, bsrc, (CUdeviceptr) bdst, B, 1);
        run_engine_like("32 as 28 + sync writer", 64, 500, true, false, bsrc, (CUdeviceptr) bdst, B, 2);
        cudaFree(bdst);
        cudaFreeHost(bsrc);
    }

    return 0;
}
