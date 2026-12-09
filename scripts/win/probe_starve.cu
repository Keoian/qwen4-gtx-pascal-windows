// probe_starve.cu — why the engine's hand-off loses while probe_wddm's identical shape wins.
//
// probe_wddm.cu showed every primitive working: a pinned H2D then a memop on a private stream, from a second host
// thread, inside a captured graph, lands in ~100 us while the GPU runs. The engine stalls anyway. So this file
// builds the window itself and adds, one at a time, every property the real window has that the primitives lacked:
//
//   S1  spinner + copy/memop on a private stream, tail = N real 1 ms kernels queued behind the wait. Does the side
//       stream get service at all while the GPU is doing work? (probe_wddm's noops could not say.)
//   S2  the engine: 40 (post, wait, hold) layers in one captured graph, answered list-by-list by a host copier
//       thread that does what dma_loop does, into a cuMemMap arena. If this reproduced the timeout, the bug would
//       be here in 300 lines instead of the engine's 3k.
//   S3  the candidate fix in the same shape: publish the flag with a plain store into page-locked mapped memory
//       after syncing one's own stream, so nothing depends on a second stream being scheduled mid-window. The wait
//       accepts either route, so the memop stays as the fast path.
//   S4  the same window with a branch inside it (an event fork onto a second stream, joined before the layer ends),
//       which is what the engine's fork2/join2 does (engine.cu:2056-2060); and per=N, which makes a layer N
//       kernels so the graph reaches the real window's size (320, 640 nodes).
//   S5  the same busy device as one instantiated graph replayed, and as the same work launched separately, with a
//       list submitted into it from another host thread — a captured batch vs a chain of launches.
//   S6  8 GiB of cudaHostAllocMapped pinned and faulted before anything else (the engine's expert host copies are
//       ~11 GiB of exactly that), and separately: the copy *source* itself mapped rather than plain pinned.
//   S7  duration: the GPU held by one kernel for 1, 5, 20, 100, 400 ms, and whether a list is admitted inside it.
//   S8  the shape a serving loop is actually in: one graph replayed 3, 10, 40 times back to back with no host
//       sync, its list numbers from a device-side counter (as DmaDev::want is), so the next round is already
//       queued while this one answers.
//
// ALL OF THEM PASS: 1.05-1.75 ms per layer, zero timeouts, including the fully realistic combination
// (engine_shape + mapped_src + pressure_mapped, a 640-node forked graph replayed 40 times). Nothing here
// reproduces the engine's stall. The engine, measured with FNX_DMA_FLUSH, is what settled the mechanism instead —
// see docs/WINDOWS.md "The WDDM hand-off": a batch submitted inside a window took 4.15 s to execute and the same
// bytes between windows took 927 us, and with FNX_DMA_FLUSH=2 the copier's own cudaMemcpyAsync *calls* block for
// the length of a window. That is a property of the real window's own kernels, which no reconstruction here has;
// bisecting it costs a 20-minute engine build per variable, so the work moved to staging ahead of the window.
//
// Modes (any combination): engine_shape | mapped_src | pressure_mapped | pressure_default | s7 | bw. The issue
// shape and the source's allocation are the engine's own; see copier_batch and setup_mode. `bw` measures the
// sustained bus in the engine's chunk shapes and exits - see "What fixing the hand-off can buy" in docs/WINDOWS.md.
//
// Nothing is read from the device while a window is in flight: a host-side cudaMemcpy is itself a submission,
// and the question is what a busy GPU accepts. Each case reports whether its waits timed out (a device-side
// counter, so the answer cannot be a host race) and how long the window took.
//
// Build: the recipe of %TEMP%\opencode\ccProbe\mkprobe.bat (vcvars64, then
//   nvcc -arch=sm_61 -O2 -std=c++17 -Wno-deprecated-gpu-targets -o probe_starve.exe probe_starve.cu -lcuda).
// Run with the GPU idle and no engine loaded: the timings are the result.

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

// 2e8 cycles is ~0.1 s at ~1.9 GHz: four orders above a healthy hand-off (microseconds), a tenth of the
// engine's 4e9, so a stalled 40-layer window costs 4 s instead of 82 s. The ratio is what is measured.
static const long long SPIN_BUDGET = 200000000LL;
static const unsigned WANT = 1000u;                  // seqs start here, so a stale 0 never looks like an answer
static const size_t COPY_N = 1u << 20;               // one expert pair, rounded
static const long long HOLD_CYCLES = 2000000LL;      // ~1 ms per held kernel; the engine's are 10-30 ms
static bool g_interleaved = false;                   // issue like the engine: a memop after every copy
static bool g_mapped_src = false;                    // copy from cudaHostAllocMapped memory, as the engine does
static bool g_s7_only = false;
static bool g_bw_only = false;                       // only the sustained-bandwidth measurement
static bool g_s10_only = false;                      // only the arena-read sweep (S10)
static bool g_s11_only = false;                      // only the demand-rate sweep (S11)
static bool g_s12_only = false;                      // only the rotating-arena sweep (S12)

// the mailbox's roles in one page-locked mapped page (the engine's is DmaBox/CpuBox, same idea)
enum : int { MS_POST = 0, MS_HFLAG = 1 };

static long long us_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
}

// a kernel that occupies the GPU for a known time: what a layer's GU and DOWN passes are, to the scheduler
__global__ void k_hold(long long cycles) {
    const long long t0 = clock64();
    while (clock64() - t0 < cycles) { }
}

// what the engine's per-layer sequence is, in one kernel: post "I want list seq" the way k_router_route posts,
// wait for the flag the way k_dma_wait does (by either route), then hold the GPU the way the layer's kernels do.
// out[0] counts layers reached, out[1] the waits that gave up — both device-side, so the verdict is not a race.
__global__ void k_layer(unsigned seq, long long hold_cycles, volatile unsigned* post, volatile unsigned* vflag,
                        volatile unsigned* hflag, unsigned* out) {
    const unsigned need = WANT + seq;
    if (threadIdx.x == 0) {
        *post = need;
        __threadfence_system();
    }
    __syncthreads();
    const long long t0 = clock64();
    unsigned v = 0, h = 0;
    for (;;) {
        v = *vflag;                       // the cuStreamWriteValue32 route
        h = *hflag;                       // the plain store's route (only S3 writes this one)
        if (v >= need || h >= need) break;
        if (clock64() - t0 > SPIN_BUDGET) break;
    }
    if (threadIdx.x == 0) {
        out[0] += 1u;
        if (v < need && h < need) out[1] += 1u;
        __threadfence_system();
    }
    __syncthreads();
    const long long t1 = clock64();
    while (clock64() - t1 < hold_cycles) { }
}

// The same, but the list number comes from a counter in VRAM that the graph itself increments — which is what the
// engine's k_router_route does with DmaDev::want (moe.cuh:556-559). It is what lets back-to-back rounds of one
// instantiated graph ask for different lists, and it is why no host-side wait can replace the spin.
__global__ void k_layer_seq(long long hold_cycles, volatile unsigned* post, volatile unsigned* vflag,
                            volatile unsigned* hflag, unsigned* out, unsigned* seq_ctr) {
    __shared__ unsigned need_s;
    if (threadIdx.x == 0) need_s = WANT + atomicAdd(seq_ctr, 1u);
    __syncthreads();
    const unsigned need = need_s;
    if (threadIdx.x == 0) {
        *post = need;
        __threadfence_system();
    }
    __syncthreads();
    const long long t0 = clock64();
    unsigned v = 0, h = 0;
    for (;;) {
        v = *vflag;
        h = *hflag;
        if (v >= need || h >= need) break;
        if (clock64() - t0 > SPIN_BUDGET) break;
    }
    if (threadIdx.x == 0) {
        out[0] += 1u;
        if (v < need && h < need) out[1] += 1u;
        __threadfence_system();
    }
    __syncthreads();
    const long long t1 = clock64();
    while (clock64() - t1 < hold_cycles) { }
}

struct P {
    unsigned* vflag = nullptr;   // what DmaDev::flag is: written only by cuStreamWriteValue32
    unsigned* out = nullptr;     // layers reached / timed out
    unsigned* h = nullptr;       // mapped host memory, host view
    unsigned* d = nullptr;       // ... device view
    char* src = nullptr;         // the "experts": page-locked and scattered by 1 MiB, as the real ones are
    CUdeviceptr dst = 0;         // the "expert arena"
    unsigned* acks = nullptr;    // the per-part words the engine's loop writes between the copies (gu_done, dn_done, flag_gu)
    int n_copies = 8;
};

// what dma_loop does for one list (p100_dma.cuh:254-262): the copies, then the list's number in a word in VRAM.
// sync_then_store is S3: publish with a store the driver cannot defer, after waiting for one's own batch.
// The engine's issue shape (p100_dma.cuh:286-295) is not "8 copies then a flag": it interleaves a memop after
// every single copy — gu copy, gu_done[k] write, ..., flag_gu, dn copy, dn_done[k] write, ..., flag. Eight experts
// is therefore 16 copies and 18 memops on one stream. This box reports CAN_USE_STREAM_MEM_OPS as unsupported, so
// each of those writes is something the driver has to emulate, and an emulated write between two copies splits them
// into separate submissions. That is the one difference left between the engine and every case here, which is why
// both shapes are runnable and printed: g_interleaved off is the probe's old behaviour, on is the engine's.
static void copier_batch(const P& p, cudaStream_t cs, unsigned seq, bool sync_then_store) {
    if (g_interleaved) {
        for (int k = 0; k < p.n_copies; ++k) {
            cudaMemcpyAsync((void*) (p.dst + (size_t) k * COPY_N), p.src + (size_t) k * COPY_N, COPY_N,
                            cudaMemcpyHostToDevice, cs);
            cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) &p.acks[k], WANT + seq, 0);       // gu_done[k]
        }
        cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) &p.acks[16], WANT + seq, 0);           // flag_gu
        for (int k = 0; k < p.n_copies; ++k) {
            cudaMemcpyAsync((void*) (p.dst + ((size_t) p.n_copies + k) * COPY_N),
                            p.src + (size_t) k * COPY_N, COPY_N, cudaMemcpyHostToDevice, cs);
            cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) &p.acks[8 + k], WANT + seq, 0);    // dn_done[k]
        }
        cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) p.vflag, WANT + seq, 0);               // flag
    } else {
        for (int k = 0; k < p.n_copies; ++k)
            cudaMemcpyAsync((void*) (p.dst + (size_t) k * COPY_N), p.src + (size_t) k * COPY_N, COPY_N,
                            cudaMemcpyHostToDevice, cs);
        cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) p.vflag, WANT + seq, 0);
    }
    if (sync_then_store) {
        cudaStreamSynchronize(cs);
        p.h[MS_HFLAG] = WANT + seq;
    }
}

static void clean(const P& p) {
    cudaMemset(p.vflag, 0, 4);
    cudaMemset(p.acks, 0, 64);
    cudaMemset(p.out, 0, 64);   // out[2] is the seq counter S8 feeds itself from, so it is part of the state
    memset(p.h, 0, 8 * sizeof(unsigned));
    cudaDeviceSynchronize();
}

// S1: a queue of real kernels behind the wait. The verdict is whether the wait gave up (out[1]): if it did not,
// the side stream's memop executed while the GPU was inside k_hold, which is the property the engine needs.
static void run_s1(const P& p, int tail) {
    cudaStream_t w, cs;
    cudaStreamCreateWithFlags(&w, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    clean(p);

    const auto tl = std::chrono::steady_clock::now();
    k_layer<<<1, 32, 0, w>>>(0u, 0, p.d + MS_POST, p.vflag, p.d + MS_HFLAG, p.out);
    for (int i = 0; i < tail; ++i) k_hold<<<64, 256, 0, w>>>(HOLD_CYCLES);
    long long post_us = -1;
    for (;;) {
        if (p.h[MS_POST]) { post_us = us_since(tl); break; }
        if (us_since(tl) > 2000000) break;
    }
    const auto t0 = std::chrono::steady_clock::now();
    copier_batch(p, cs, 1u, false);
    const long long submit_us = us_since(t0);
    cudaStreamSynchronize(w);                       // no host-side reads while the window runs
    const long long window_us = us_since(t0);
    cudaStreamSynchronize(cs);
    const long long writer_us = us_since(t0);
    unsigned hout[2] = {0u, 0u};
    cudaMemcpy(hout, p.out, 8, cudaMemcpyDeviceToHost);
    printf("S1 tail=%-3d  posted %lld us  batch submitted %lld us  window %6lld us  writer done %6lld us  "
           "wait gave up: %s\n", tail, post_us, submit_us, window_us, writer_us, hout[1] ? "YES" : "no");
    fflush(stdout);
    cudaStreamDestroy(w);
    cudaStreamDestroy(cs);
}

// S2/S3: a whole decode window. graph=true captures it, as the engine does. The copier is a second host thread
// that reads the mailbox and answers every seq it sees, in order, as dma_loop does.
// fork=true adds what a decode window really has and a single chain does not: a branch inside the captured graph,
// opened with an event on a second stream and joined before the layer ends (the engine's fork2/join2 for the
// shared expert and the next layer's guess, engine.cu:2056-2060). A device that will not run two kernels at once
// has to schedule that graph on one hardware queue — and if the driver then never looks at another channel, the
// copier's stream is starved for the whole window, which is exactly what the engine shows.
// per=N is the last variable: a real window is not 40 nodes, it is hundreds (router, publish, wait, the GU pass,
// the SiLU, the down pass, attention, ... per layer). If the side stream stops being serviced as the node count
// grows, the fix is to submit a window in pieces, which costs what the profiler says launches cost: 0.2 ms a round.
static void run_layers(const P& p, int layers, bool graph, bool sync_then_store, bool fork = false, int per = 1) {
    cudaStream_t w, cs, w3;
    cudaStreamCreateWithFlags(&w, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&w3, cudaStreamNonBlocking);
    cudaEvent_t fe, je;
    cudaEventCreateWithFlags(&fe, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&je, cudaEventDisableTiming);
    clean(p);

    const auto enqueue_all = [&](cudaStream_t s) {
        for (int i = 0; i < layers; ++i) {
            if (fork) {                       // the branch: a second stream's work, joined before the layer ends
                cudaEventRecord(fe, s);
                cudaStreamWaitEvent(w3, fe, 0);
                k_hold<<<64, 256, 0, w3>>>(HOLD_CYCLES / 2);
                cudaEventRecord(je, w3);
            }
            for (int k = 0; k < per; ++k)     // a layer is really several kernels: the hold split across them
                k_layer<<<1, 32, 0, s>>>((unsigned) i, HOLD_CYCLES / per,
                                         p.d + MS_POST, p.vflag, p.d + MS_HFLAG, p.out);
            if (fork) cudaStreamWaitEvent(s, je, 0);
        }
    };
    cudaGraphExec_t gx = nullptr;
    if (graph) {
        cudaStreamBeginCapture(w, cudaStreamCaptureModeThreadLocal);
        enqueue_all(w);
        cudaGraph_t g = nullptr;
        if (cudaStreamEndCapture(w, &g) != cudaSuccess || cudaGraphInstantiate(&gx, g, 0) != cudaSuccess)
            printf("S2/S3 CAPTURE FAILED\n");
        if (g) cudaGraphDestroy(g);
    }

    std::atomic<bool> stop{false};
    int answered = 0;
    std::thread copier([&] {
        cudaSetDevice(0);
        unsigned last = 0;
        while (!stop.load()) {
            const unsigned s = p.h[MS_POST];        // the mailbox: no driver call to read it
            if (s > last) {                          // answer the newest list; never outrun the window
                copier_batch(p, cs, s, sync_then_store);
                ++answered;
                last = s;
            }
        }
    });

    const auto t0 = std::chrono::steady_clock::now();
    if (gx) cudaGraphLaunch(gx, w);
    else enqueue_all(w);
    cudaStreamSynchronize(w);
    const long long window_us = us_since(t0);
    stop.store(true);
    copier.join();
    cudaStreamSynchronize(cs);
    unsigned hout[2] = {0u, 0u};
    cudaMemcpy(hout, p.out, 8, cudaMemcpyDeviceToHost);
    printf("%-22s layers=%-3d per=%-2d answered %-3d  window %8lld us  %7.2f ms/layer  waits that gave up: %d  %s\n",
           (graph ? (sync_then_store ? (fork ? "S4 graph+fork store" : "S3 graph store")
                                     : (fork ? "S4 graph+fork memop" : "S2 graph memop"))
                  : (sync_then_store ? (fork ? "S4 eager+fork store" : "S3 eager store")
                                     : (fork ? "S4 eager+fork memop" : "S2 eager memop"))),
           layers, per, answered, window_us, (double) window_us / 1000.0 / layers, (int) hout[1],
           hout[1] ? "STALLS" : "clean");
    fflush(stdout);
    if (gx) cudaGraphExecDestroy(gx);
    cudaEventDestroy(fe);
    cudaEventDestroy(je);
    cudaStreamDestroy(w3);
    cudaStreamDestroy(w);
    cudaStreamDestroy(cs);
}

// S5: does a *submitted graph* exclude everything else on this box? The engine's trace says the copier's own
// cudaMemcpyAsync blocks for the whole window (issued in 4119958 us, while the same call costs 2 ms between
// windows), yet probe_wddm case 3 and S1 tail=0 accept and execute a mid-window batch in ~100 us while one
// kernel runs. The difference between those two is a big captured batch versus a single launch. So: hold the GPU
// for M x 1 ms, once as a graph and once as M separate launches, and from a second host thread time (a) how long
// the copy+memop calls block and (b) whether they finish before the window does.
// If the graph admits nothing and the eager chain does, the Windows fix is to stop capturing decode windows:
// the profiler says a round costs 0.2 ms in launches, so capture buys almost nothing here and costs the hand-off.
static void run_s5(const P& p, int m, bool graph, const char* name) {
    cudaStream_t w, cs;
    cudaStreamCreateWithFlags(&w, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);

    const auto enqueue_hold = [&](cudaStream_t s) {
        for (int i = 0; i < m; ++i) k_hold<<<64, 256, 0, s>>>(HOLD_CYCLES);
    };
    cudaGraphExec_t gx = nullptr;
    if (graph) {
        clean(p);
        cudaStreamBeginCapture(w, cudaStreamCaptureModeThreadLocal);
        enqueue_hold(w);
        cudaGraph_t g = nullptr;
        if (cudaStreamEndCapture(w, &g) != cudaSuccess || cudaGraphInstantiate(&gx, g, 0) != cudaSuccess)
            printf("%s CAPTURE FAILED\n", name);
        if (g) cudaGraphDestroy(g);
    }

    // three rounds on the same instantiated graph, as the engine replays one per token
    for (int rep = 0; rep < 3; ++rep) {
        clean(p);
        const auto t0 = std::chrono::steady_clock::now();
        if (gx) cudaGraphLaunch(gx, w);
        else enqueue_hold(w);
        long long at_call = -1, call_us = -1, done_at = -1;
        std::thread t([&] {
            cudaSetDevice(0);
            at_call = us_since(t0);
            const auto b0 = std::chrono::steady_clock::now();
            copier_batch(p, cs, 1u, false);                       // the engine's list: 8 copies then the flag
            call_us = us_since(b0);
            cudaStreamSynchronize(cs);                             // ... and when the device actually did them
            done_at = us_since(t0);
        });
        t.join();
        cudaStreamSynchronize(w);
        const long long window_at = us_since(t0);
        printf("%-24s rep=%d m=%-3d %-6s side calls blocked %7lld us (began %7lld), batch done %7lld, window to "
               " %7lld  %s\n",
               name, rep, m, graph ? "graph" : "eager", call_us, at_call, done_at, window_at,
               done_at >= 0 && done_at < window_at ? "SERVICED mid-window" : "NOT serviced until the end");
        fflush(stdout);
    }
    if (gx) cudaGraphExecDestroy(gx);
    cudaStreamDestroy(w);
    cudaStreamDestroy(cs);
}

// S6: the one thing every case above lacks and the engine has in bulk: ~11 GiB of page-locked MAPPED host memory
// (model.cpp:357 allocates the experts' host copies with cudaHostAllocMapped; the file is 16 GiB and the 1070
// keeps ~5 GiB of it resident, so the rest is pinned-and-mapped RAM). On WDDM, mapped system memory is tracked in
// the GPU's page tables, and a large mapped footprint is exactly the kind of thing that makes a driver validate
// pages against a busy device instead of accepting a copy. So: pin a big pool before anything else, fault every
// page in, and let the normal cases run on top of it. Measured that way it changed nothing — every case passed
// with 8 GiB mapped and with 8 GiB pinned unmapped — so the pinning and the mapping are both ruled out.
//
// Modes, in any combination on the command line:
//   engine_shape         issue like the engine (a memop after every copy) instead of one trailing flag write
//   pressure_mapped      pin 8 GiB of cudaHostAllocMapped first, as the engine's expert host copies are
//   pressure_default     pin the same bytes without the device mapping, to tell mapping from pinning
//   s7                   run only the duration sweep
//   s10                  run only the arena-read sweep: does a copy land while compute reads the same allocation
//   s11                  run only the demand sweep: how many GB/s of H2D a continuously-fed window can actually get
static void setup_mode(int argc, char** argv) {
    const char* pressure = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "engine_shape")) g_interleaved = true;
        else if (!strcmp(argv[i], "mapped_src")) g_mapped_src = true;
        else if (!strcmp(argv[i], "s7")) g_s7_only = true;
        else if (!strcmp(argv[i], "bw")) g_bw_only = true;
        else if (!strcmp(argv[i], "s10")) g_s10_only = true;
        else if (!strcmp(argv[i], "s11")) g_s11_only = true;
        else if (!strcmp(argv[i], "s12")) g_s12_only = true;
        else if (!strcmp(argv[i], "pressure_mapped") || !strcmp(argv[i], "pressure_default")) pressure = argv[i];
    }
    printf("copier issue shape: %s\ncopy source: %s\n",
           g_interleaved ? "the engine's (a memop after every copy)" : "one trailing flag write",
           g_mapped_src ? "cudaHostAllocMapped (device-mapped, as the engine's expert copies are)" : "plain pinned");
    if (!pressure) return;
    const bool mapped = !strcmp(pressure, "pressure_mapped");
    void* big = nullptr;
    const size_t bytes = size_t(8) << 30;
    const auto t0 = std::chrono::steady_clock::now();
    const cudaError_t e = cudaHostAlloc(&big, bytes, mapped ? cudaHostAllocMapped : cudaHostAllocDefault);
    printf("S6 pinning 8 GiB %-8s -> %s", mapped ? "Mapped" : "Default", cudaGetErrorString(e));
    fflush(stdout);
    if (e != cudaSuccess) { printf("\n"); return; }
    memset(big, 0x5a, bytes);                       // fault every page in: an untouched reservation proves nothing
    printf(", touched in %lld us\n\n", us_since(t0));
    fflush(stdout);
}

// S7: the last variable every case above lacks — DURATION. All the kernels so far run ~1 ms and the side stream is
// serviced, so WDDM clearly can insert a batch between two kernels. The engine's wait kernel instead spins for
// seconds, and its submit calls block for exactly as long as one window. So: hold the GPU for one kernel of N ms
// and, from another host thread, time how long the engine's list takes to (a) get through the API and (b) actually
// run. If the answer changes at some N, the mechanism is that this driver only admits other channels' work at a
// kernel boundary — which means a spin-wait kernel cannot be answered by a host submission, it can only be answered
// by work the device was already holding. That is the trap the engine is in, and no amount of flushing fixes it.
static void run_s7(const P& p, long long ms) {
    cudaStream_t w, cs;
    cudaStreamCreateWithFlags(&w, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    clean(p);
    const auto t0 = std::chrono::steady_clock::now();
    k_hold<<<64, 256, 0, w>>>(HOLD_CYCLES * ms);
    long long call_us = -1, done_us = -1, side_us = -1;
    std::thread t([&] {
        cudaSetDevice(0);
        const auto b0 = std::chrono::steady_clock::now();
        copier_batch(p, cs, 1u, false);                       // the engine's list: 8 copies then the flag memop
        call_us = us_since(b0);
        cudaStreamSynchronize(cs);
        done_us = us_since(t0);
        const auto b1 = std::chrono::steady_clock::now();     // and a plain kernel on the same private stream
        k_hold<<<1, 32, 0, cs>>>(1000LL);
        cudaStreamSynchronize(cs);
        side_us = us_since(b1);
    });
    t.join();
    // The window's real end: without this sync the measurement below would only report when the *copier* finished,
    // and every row would read "not admitted" because nothing had waited for the long kernel.
    const auto sync_w = std::chrono::steady_clock::now();
    cudaStreamSynchronize(w);
    const long long long_end_us = us_since(t0);
    const long long copier_us = std::chrono::duration_cast<std::chrono::microseconds>(sync_w - t0).count();
    printf("S7 hold %-4lld ms      long kernel ran %8lld us; the copier finished at %8lld: its API calls blocked "
           "%7lld us, device work done at %8lld, a side kernel launch %7lld us  %s\n",
           ms, long_end_us, copier_us, call_us, done_us, side_us,
           done_us < long_end_us - 2000 ? "SERVICED mid-kernel" : "NOT admitted until the kernel ended");
    fflush(stdout);
    cudaStreamDestroy(w);
    cudaStreamDestroy(cs);
}

// S8: keep the window stream continuously fed, as a serving decode loop does. Every case above launches ONE window
// and then synchronizes, so the device's queue empties between rounds — and a driver that looks at other channels
// when it assembles a batch will always find a gap. The engine never does that: it launches the next round's graph
// (and the MTP draft's) before the current one finishes, so the same stream's submissions merge into one long
// device-side schedule and a side channel may never get looked at until the feeding stops.
// back=1 launches one graph and waits (the shape S2 already proved clean); back=3 and back=10 launch that many
// graphs back to back with no host sync between them. If the timeouts appear as soon as the feeding is continuous,
// the mechanism is found — and it is not the copier, the mailbox or the memops, it is that the window must be
// interruptible: the fix is to end the queue at a known point (a window per launch, and the host waits for it)
// or to stage ahead of it.
static void run_s8(const P& p, int layers, int back, const char* name) {
    cudaStream_t w, cs;
    cudaStreamCreateWithFlags(&w, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    clean(p);
    cudaGraphExec_t gx = nullptr;
    cudaStreamBeginCapture(w, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < layers; ++i)
        k_layer_seq<<<1, 32, 0, w>>>(HOLD_CYCLES, p.d + MS_POST, p.vflag, p.d + MS_HFLAG, p.out, p.out + 2);
    cudaGraph_t g = nullptr;
    if (cudaStreamEndCapture(w, &g) != cudaSuccess || cudaGraphInstantiate(&gx, g, 0) != cudaSuccess)
        printf("%s CAPTURE FAILED\n", name);
    if (g) cudaGraphDestroy(g);
    // One instantiated graph replayed `back` times, its list numbers from the device-side counter: rounds ask for
    // different lists, so nothing about the second round is easier than the first.
    std::atomic<bool> stop{false};
    int answered = 0;
    std::thread copier([&] {
        cudaSetDevice(0);
        unsigned seen = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const unsigned s = p.h[MS_POST];
            if (s >= WANT && s != seen) { seen = s; copier_batch(p, cs, s - WANT, false); ++answered; }
        }
    });
    const auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < back; ++b) cudaGraphLaunch(gx, w);       // no sync between them: this is the point
    cudaStreamSynchronize(w);
    const long long window_us = us_since(t0);
    stop = true;
    copier.join();
    unsigned hout[2] = {};
    cudaMemcpy(hout, p.out, 8, cudaMemcpyDeviceToHost);
    printf("%-24s rounds=%-3d layers=%-3d answered %-4d  %8lld us total  %7.3f ms/layer  waits that gave up: %-4d %s\n",
           name, back, layers, answered, window_us, (double) window_us / 1000.0 / (layers * back), (int) hout[1],
           hout[1] ? "STALLS" : "clean");
    fflush(stdout);
    if (gx) cudaGraphExecDestroy(gx);
    cudaStreamDestroy(w);
    cudaStreamDestroy(cs);
}

// S10: the one variable the miniature has never had — the compute stream READING THE ALLOCATION the copies write.
// The engine's expert arena is a single reservation (cuMemCreate + cuMemMap) that the FFN reads every layer while
// the copier is filling other slots of it for the next one. Under WDDM the driver tracks memory per allocation, so
// a host->device copy into a reservation the GPU is actively reading can reasonably wait for the reader: that would
// hold the channel for exactly one window, as measured, while every case above — which copies into a buffer no
// kernel ever touches — passed. To keep this from being a mere duration test again, the same read volume runs
// against the copy destination and against an unrelated buffer of the same size: the only difference between the two
// rows is whether the bytes land where the compute is reading.
__global__ void k_read(const unsigned* a, size_t words, int reps, unsigned* out) {
    unsigned s = 0;
    for (int r = 0; r < reps; ++r)
        for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < words; i += gridDim.x * blockDim.x)
            s += __ldcg(a + i);                       // ldcg: through L2, not L1, as a weight stream read is
    if (s == 0xdeadbeefu) atomicAdd(out + 3, s);      // keeps every load live; never true in practice
}

static void run_s10(const P& p0, int layers, int back, long long hold_ms, int reps, bool read_dst, int n_copies,
                    const char* name) {
    // n_copies is the point of S11: what one list asks the bus for, as a fraction of the 12.6 GB/s the BW case
    // measured. The engine's list is 8 experts = 9.6 MB inside a layer whose FFN takes 0.8 ms, i.e. a demand of
    // ~12 GB/s: saturation. Every case before S11 copied 16 MB into a window of ~3 ms, under half the bus, which is
    // why they passed and why "the miniature never fails" was not yet an explanation.
    P p = p0;
    p.n_copies = n_copies;
    cudaStream_t w, cs;
    cudaStreamCreateWithFlags(&w, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    clean(p);
    const size_t bytes = (size_t) 16 * COPY_N;        // the probe's whole arena, as one layer's FFN reads its pool
    const size_t words = bytes / 4;
    unsigned* other = nullptr;
    if (cudaMalloc((void**) &other, bytes) != cudaSuccess || cudaMemset(other, 0x5a, bytes) != cudaSuccess) {
        printf("%s alloc failed (%s)\n", name, cudaGetErrorString(cudaGetLastError()));
        return;
    }
    const unsigned* rd = read_dst ? reinterpret_cast<const unsigned*>(p.dst) : other;
    cudaGraphExec_t gx = nullptr;
    cudaStreamBeginCapture(w, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < layers; ++i) {
        // The hold stands for the layer's non-FFN work so the window has the engine's length; the read is what puts
        // the compute's footprint on the arena the copies are landing in.
        k_layer_seq<<<1, 32, 0, w>>>(HOLD_CYCLES * hold_ms, p.d + MS_POST, p.vflag, p.d + MS_HFLAG, p.out, p.out + 2);
        if (reps > 0) k_read<<<1024, 256, 0, w>>>(rd, words, reps, p.out);
    }
    cudaGraph_t g = nullptr;
    if (cudaStreamEndCapture(w, &g) != cudaSuccess || cudaGraphInstantiate(&gx, g, 0) != cudaSuccess)
        printf("%s CAPTURE FAILED\n", name);
    if (g) cudaGraphDestroy(g);
    std::atomic<bool> stop{false};
    int answered = 0;
    std::thread copier([&] {
        cudaSetDevice(0);
        unsigned seen = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const unsigned s = p.h[MS_POST];
            if (s >= WANT && s != seen) { seen = s; copier_batch(p, cs, s - WANT, false); ++answered; }
        }
    });
    const auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < back; ++b) cudaGraphLaunch(gx, w);
    cudaStreamSynchronize(w);
    const long long window_us = us_since(t0);
    stop = true;
    copier.join();
    unsigned hout[2] = {};
    cudaMemcpy(hout, p.out, 8, cudaMemcpyDeviceToHost);
    // What the window asked the bus at the rate the window actually ran — if every wait was answered, that is also
    // what the device delivered. Compare against the 12.6 GB/s of the BW case: a row that stalls below that figure
    // says the ceiling *while computing* is lower than the idle one, which is the number the design has been missing.
    const double mb_list = 2.0 * n_copies * COPY_N / 1048576.0;
    const double ms_layer = (double) window_us / 1000.0 / (layers * back);
    printf("%-32s list %5.1f MB hold %-2lldms reads %3dMB/lay %7.3f ms/layer %5.1f GB/s asked answered %-4d gave up %-4d %s\n",
           name, mb_list, hold_ms, int(bytes / 1048576ull * reps), ms_layer,
           ms_layer > 0 ? mb_list / (ms_layer * 1024.0) : 0.0, answered, (int) hout[1],
           hout[1] ? "STALLS" : "clean");
    fflush(stdout);
    if (gx) cudaGraphExecDestroy(gx);
    cudaStreamDestroy(w);
    cudaStreamDestroy(cs);
    cudaFree(other);
}

// S12: the last structural difference between the engine and this file. Every case above copies into the SAME eight
// slots: the probe's arena is 16 MiB and its write footprint never changes. The engine's does, every list —
// cache_plan hands out any of ~320-970 slots from a ~1 GiB pool (moe.cuh:176-184 sets ec.ep_gu[g] to the slot's
// address), so the destination address of every cudaMemcpyAsync is new, in a reservation 60x the probe's. Under WDDM
// the driver owns the GPU's page tables and moves residency per allocation, so a stream of copies into never-before-
// touched pages of a large reservation is a fundamentally different request from a copy into the same page again.
// The four rows separate that from the read side, which S10/S11 already cleared: destination fixed or rotating, and
// the window's read linear or a scattered gather over the same 1 GiB (what an FFN that reads 8 arbitrary expert
// rows actually is). The engine is the fourth row.
__global__ void k_gather(const char* base, size_t span, int chunks, unsigned* out) {
    // One 64 KB chunk per block, at a position derived only from the block index: an arbitrary-slot read, not a
    // streaming one. splitmix64 so successive layers touch different slots, as successive rounds' experts do.
    unsigned long long s = (unsigned long long) blockIdx.x * 0x9E3779B97F4A7C15ull + span;
    s ^= s >> 30; s *= 0xBF58476D1CE4E5B9ull; s ^= s >> 27; s *= 0x94D049BB133111EBull; s ^= s >> 31;
    const size_t at = (size_t) (s % (span / (64u << 10))) * (64u << 10);
    const float4* p = reinterpret_cast<const float4*>(base + at);
    float4 a = {0.f, 0.f, 0.f, 0.f};
    for (int i = threadIdx.x; i < (64 << 10) / 16; i += blockDim.x) {
        const float4 v = __ldcg(p + i);
        a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
    }
    if (a.x + a.y + a.z + a.w == 1234.5f) atomicAdd(out + 3, (unsigned) chunks);
}

static void copier_batch_at(const P& p, cudaStream_t cs, unsigned seq, size_t dst_at) {
    // The engine's issue shape, but with the whole list landing at dst_at inside a large reservation: gu halves
    // first, dn halves after, exactly p100_dma.cuh:286-295.
    for (int k = 0; k < p.n_copies; ++k) {
        cudaMemcpyAsync((void*) (p.dst + dst_at + (size_t) k * COPY_N), p.src + (size_t) k * COPY_N, COPY_N,
                        cudaMemcpyHostToDevice, cs);
        cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) &p.acks[k], WANT + seq, 0);
    }
    cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) &p.acks[16], WANT + seq, 0);
    for (int k = 0; k < p.n_copies; ++k) {
        cudaMemcpyAsync((void*) (p.dst + dst_at + ((size_t) p.n_copies + k) * COPY_N), p.src + (size_t) k * COPY_N,
                        COPY_N, cudaMemcpyHostToDevice, cs);
        cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) &p.acks[8 + k], WANT + seq, 0);
    }
    cuStreamWriteValue32((CUstream) cs, (CUdeviceptr) p.vflag, WANT + seq, 0);
}

static void run_s12(const P& p0, int layers, int back, size_t span, bool rotate, int gathers, int n_copies,
                    const char* name) {
    P p = p0;
    p.n_copies = n_copies;
    cudaStream_t w, cs;
    cudaStreamCreateWithFlags(&w, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    clean(p);
    // A reservation of `span` bytes, mapped as the engine's arena is: cuMemCreate of one handle, one cuMemMap.
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    size_t gran = 0;
    cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    const size_t bytes = (span + gran - 1) / gran * gran;
    CUmemGenericAllocationHandle vh = 0;
    CUdeviceptr vp = 0;
    bool ok = cuMemCreate(&vh, bytes, &prop, 0) == CUDA_SUCCESS && cuMemAddressReserve(&vp, bytes, gran, 0, 0) == CUDA_SUCCESS
          && cuMemMap(vp, bytes, 0, vh, 0) == CUDA_SUCCESS;
    if (ok) {
        CUmemAccessDesc ad = {};
        ad.location = prop.location;
        ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        ok = cuMemSetAccess(vp, bytes, &ad, 1) == CUDA_SUCCESS;
    }
    if (!ok) { printf("%s arena of %zu MiB failed (%s)\n", name, bytes >> 20, cudaGetErrorString(cudaGetLastError())); return; }
    cudaMemset((void*) vp, 0x5a, bytes);            // first touch, outside the measured window
    p.dst = vp;
    cudaGraphExec_t gx = nullptr;
    cudaStreamBeginCapture(w, cudaStreamCaptureModeThreadLocal);
    for (int i = 0; i < layers; ++i) {
        k_layer_seq<<<1, 32, 0, w>>>(0LL, p.d + MS_POST, p.vflag, p.d + MS_HFLAG, p.out, p.out + 2);
        // The engine's FFN reads ~10 MB of expert rows per layer, from arbitrary slots, at ~12 GB/s. 160 blocks x
        // 64 KB is 10 MB per launch; `gathers` is the volume, the offsets make it a gather rather than a stream.
        for (int r = 0; r < gathers; ++r) k_gather<<<160, 256, 0, w>>>((const char*) vp, bytes, 160, p.out);
    }
    cudaGraph_t g = nullptr;
    if (cudaStreamEndCapture(w, &g) != cudaSuccess || cudaGraphInstantiate(&gx, g, 0) != cudaSuccess)
        printf("%s CAPTURE FAILED\n", name);
    if (g) cudaGraphDestroy(g);
    std::atomic<bool> stop{false};
    int answered = 0;
    std::thread copier([&] {
        cudaSetDevice(0);
        unsigned seen = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            const unsigned s = p.h[MS_POST];
            if (s >= WANT && s != seen) {
                seen = s;
                // A slot of the reservation per list, from a counter the device itself advanced: successive lists
                // never repeat an address until the pool wraps, as cache_plan's do.
                const size_t slot_bytes = (size_t) 2 * p.n_copies * COPY_N;
                const size_t at = rotate ? (size_t) (seen - WANT) % (bytes / slot_bytes) * slot_bytes : 0;
                copier_batch_at(p, cs, s - WANT, at);
                ++answered;
            }
        }
    });
    const auto t0 = std::chrono::steady_clock::now();
    for (int b = 0; b < back; ++b) cudaGraphLaunch(gx, w);
    cudaStreamSynchronize(w);
    const long long window_us = us_since(t0);
    stop = true;
    copier.join();
    unsigned hout[2] = {};
    cudaMemcpy(hout, p.out, 8, cudaMemcpyDeviceToHost);
    const double mb_list = 2.0 * n_copies * COPY_N / 1048576.0;
    const double ms_layer = (double) window_us / 1000.0 / (layers * back);
    printf("%-30s arena %4zu MiB dest %-8s read %-8s list %4.1f MB %7.3f ms/layer %5.1f GB/s answered %-4d gave up %-4d %s\n",
           name, bytes >> 20, rotate ? "rotating" : "fixed", gathers ? "gather" : "linear", mb_list, ms_layer,
           ms_layer > 0 ? mb_list / ms_layer : 0.0, answered, (int) hout[1], hout[1] ? "STALLS" : "clean");
    fflush(stdout);
    if (gx) cudaGraphExecDestroy(gx);
    cuMemUnmap(vp, bytes);
    cuMemAddressFree(vp, bytes);
    cuMemRelease(vh);
    cudaStreamDestroy(w);
    cudaStreamDestroy(cs);
}

// BW: the number the whole strategy turns on. The trace says a decode round stages ~40 lists x ~7 experts x
// 1.25 MB = ~350 MB of expert bytes per token, so the question is not only whether the hand-off can be made to
// work, but whether the bus could carry that at 40 tok/s - it would need ~14 GB/s sustained. Measure the ceiling
// in both chunk shapes: 8 MiB (the pure bus) and the engine's own expert pair (802816 and 450560 B), each with the
// device idle and each while a 400 ms kernel runs on another stream, since overlapping the copies with compute is
// the whole point of the DMA design. If the sustained figure is well under 14 GB/s, the bar is out of reach for
// this model file at this residency whatever the hand-off does - and the work belongs on the bytes, not the queue.
static void run_bw(const char* name, size_t chunk, size_t total) {
    // A source bigger than any cache and with distinct bytes, as the expert pool is: reusing one small buffer would
    // measure the cache, not the bus. The destination is one chunk, written over and over, because the engine's
    // arena is small and its slots are reused - the write path is not what varies.
    void* src = nullptr;
    void* dst = nullptr;
    const size_t src_bytes = 256u << 20;
    if (cudaHostAlloc(&src, src_bytes, cudaHostAllocDefault) != cudaSuccess ||
        cudaMalloc(&dst, chunk) != cudaSuccess) {
        printf("BW %-12s alloc failed (%s)\n", name, cudaGetErrorString(cudaGetLastError()));
        return;
    }
    memset(src, 0x5a, src_bytes);
    cudaStream_t w, cs;
    cudaStreamCreateWithFlags(&w, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    const auto one = [&](void) {
        const auto t0 = std::chrono::steady_clock::now();
        size_t done = 0;
        while (done < total) {
            const size_t at = done % src_bytes;
            cudaMemcpyAsync(dst, (const char*) src + at, chunk, cudaMemcpyHostToDevice, cs);
            done += chunk;
        }
        cudaStreamSynchronize(cs);
        return us_since(t0);
    };
    one();                                                                 // warm the path
    const long long idle_us = one();
    k_hold<<<64, 256, 0, w>>>(HOLD_CYCLES * 400);                          // busy device, copies on another stream
    const long long busy_us = one();
    cudaStreamSynchronize(w);
    printf("BW %-12s chunk %6.2f MiB, %3zu MiB streamed: idle %8lld us = %6.2f GB/s | under a 400 ms kernel "
           "%8lld us = %6.2f GB/s\n",
           name, chunk / 1048576.0, total >> 20, idle_us, (double) total / 1e9 / (idle_us / 1e6),
           busy_us, (double) total / 1e9 / (busy_us / 1e6));
    fflush(stdout);
    cudaStreamDestroy(w);
    cudaStreamDestroy(cs);
    cudaFreeHost(src);
    cudaFree(dst);
}

int main(int argc, char** argv) {
    setup_mode(argc, argv);
    cuInit(0);
    cudaFree(0);
    int concurrent = 0, engines = 0;
    cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentKernels, 0);
    cudaDeviceGetAttribute(&engines, cudaDevAttrAsyncEngineCount, 0);
    printf("device: concurrentKernels=%d asyncEngineCount=%d  spin budget %lld cycles (~0.1 s)\n", concurrent,
           engines, SPIN_BUDGET);

    P p;
    static const int NMAX = 16;                     // the engine's shape writes gu and dn to separate halves
    // The expert host copies the engine stages from are allocated with cudaHostAllocMapped | Portable
    // (model.cpp:357), so the address handed to cudaMemcpyAsync is a device-mapped one. Every case above copied
    // from cudaHostAllocDefault instead. If a mapped source makes the driver defer the copy to a scheduling
    // boundary while the device is busy, that is the whole mechanism - and the fix is to allocate the host copies
    // unmapped, because the DMA path never reads them from the device; only FNX_P100_DMA=0 does.
    cudaHostAlloc(&p.src, (size_t) NMAX * COPY_N,
                  g_mapped_src ? (cudaHostAllocMapped | cudaHostAllocPortable) : cudaHostAllocDefault);
    if (g_mapped_src) {
        void* sp = nullptr;
        cudaHostGetDevicePointer(&sp, p.src, 0);
        printf("copy source: cudaHostAllocMapped (%s)\n", sp == p.src ? "same VA" : "separate VA");
    }
    cudaHostAlloc(&p.h, 64, cudaHostAllocMapped);
    cudaHostGetDevicePointer(&p.d, p.h, 0);
    cudaMalloc(&p.vflag, 64);
    cudaMalloc(&p.acks, 64);
    cudaMalloc(&p.out, 64);
    {   // the destination is the expert arena's kind of memory: cuMemCreate + cuMemMap, not cudaMalloc
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        size_t gran = 0;
        cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        const size_t bytes = ((size_t) NMAX * COPY_N + gran - 1) / gran * gran;
        CUmemGenericAllocationHandle vh = 0;
        CUdeviceptr vp = 0;
        const bool ok = cuMemCreate(&vh, bytes, &prop, 0) == CUDA_SUCCESS
                     && cuMemAddressReserve(&vp, bytes, gran, 0, 0) == CUDA_SUCCESS
                     && cuMemMap(vp, bytes, 0, vh, 0) == CUDA_SUCCESS;
        if (ok) {
            CUmemAccessDesc ad = {};
            ad.location = prop.location;
            ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            p.dst = cuMemSetAccess(vp, bytes, &ad, 1) == CUDA_SUCCESS ? vp : 0;
        }
        if (!p.dst) cudaMalloc((void**) &p.dst, bytes);
        printf("expert destination: %s\n\n", p.dst ? "cuMemMap arena" : "cudaMalloc fallback");
    }

    // BW: the sustained bus, in the engine's own chunk shapes. Asked for with `probe_starve.exe bw`.
    if (g_bw_only) {
        run_bw("8 MiB", 8u << 20, 512u << 20);
        run_bw("expert gu", 802816, 512u << 20);
        run_bw("expert pair", 802816 + 450560, 512u << 20);
        return 0;
    }

    // S10: matched pairs — same window, same read volume, the only difference being whether the compute reads the
    // arena the copies land in. The engine's shape is 40 layers of ~1 ms with 8 experts (10 MB) staged per layer.
    if (g_s10_only) {
        run_s10(p, 40, 3, 1, 0, false, 8, "S10 no read (S8 control)");
        run_s10(p, 40, 3, 1, 1, false, 8, "S10 read other  16MB/layer");
        run_s10(p, 40, 3, 1, 1, true, 8, "S10 read ARENA  16MB/layer");
        run_s10(p, 40, 3, 1, 4, false, 8, "S10 read other  64MB/layer");
        run_s10(p, 40, 3, 1, 4, true, 8, "S10 read ARENA  64MB/layer");
        run_s10(p, 40, 3, 0, 4, false, 8, "S10 read other  64MB no hold");
        run_s10(p, 40, 3, 0, 4, true, 8, "S10 read ARENA  64MB no hold");
        return 0;
    }

    // S11: the demand sweep. S10 proved the window can read the arena the copies land in; what no case above varied
    // is how many bytes a list asks for. The engine's list is 8 experts (9.6 MB) per layer whose FFN takes 0.8 ms —
    // ~12 GB/s, the bus at full rate — so the question was never asked: at what demand does this box's side stream
    // stop keeping up? The FFN here is the arena read (reps 2 ≈ 0.9 ms of it, as measured), the list is 2, 4, 8 or
    // 16 MB. A row that stalls at or under the idle 12.6 GB/s makes the engine's stall arithmetic: a queue that is
    // exactly saturated never drains, so every wait times out and the lag grows forever, with no driver mystery in
    // it at all. The second sweep is the same bytes with the compute removed, to tell bus limit from contention.
    // S12: the engine's addressing pattern, which no case above had — a ~1 GiB arena, a different slot for every
    // list, and the window reading scattered rows out of that same arena. The rows separate the two halves so a
    // stall names one of them: rotating destinations (the copy side) or scattered reads (the compute side).
    if (g_s12_only) {
        const size_t big = size_t(1) << 30;
        run_s12(p, 40, 3, 16u << 20, false, 0, 5, "S12 16MiB fixed");
        run_s12(p, 40, 3, big, false, 0, 5, "S12 1GiB fixed");
        run_s12(p, 40, 3, big, true, 0, 5, "S12 1GiB ROTATING");
        run_s12(p, 40, 3, 16u << 20, false, 1, 5, "S12 16MiB + gather");
        run_s12(p, 40, 3, big, false, 1, 5, "S12 1GiB fixed + gather");
        run_s12(p, 40, 3, big, true, 1, 5, "S12 1GiB ROT + gather");
        return 0;
    }

    if (g_s11_only) {
        for (int nc : {1, 2, 4, 8}) run_s10(p, 40, 3, 0, 2, true, nc, "S11 ffn-like list");
        for (int nc : {1, 2, 4, 8}) run_s10(p, 40, 3, 0, 0, true, nc, "S11 idle window list");
        return 0;
    }

    // S7: the duration sweep, before anything else can pollute the state. This is the case that decides whether a
    // spinning wait kernel can be answered by a host submission at all on this box.
    for (long long ms : {1LL, 5LL, 20LL, 100LL, 400LL}) run_s7(p, ms);
    printf("\n");
    if (g_s7_only) return 0;

    // S8: the one structural thing a single window cannot show — the next round already queued. This is what a
    // serving decode loop is, and the flag's one-window lag in the engine is what it would look like.
    run_s8(p, 40, 1, "S8 fed 1x");
    run_s8(p, 40, 3, "S8 fed 3x");
    run_s8(p, 40, 10, "S8 fed 10x");
    run_s8(p, 8, 40, "S8 fed 40x short");
    printf("\n");

    // S1: does a private stream get service at all while the GPU runs a real kernel, and with a queue of them?
    for (int tail : {0, 1, 2, 5, 20}) run_s1(p, tail);

    // S5: the same busy device as one captured batch and as the same work in separate launches, with a list
    // submitted into it from another host thread. This is the difference the engine has and every case above lacks.
    run_s5(p, 40, false, "S5 eager 40x1ms");
    run_s5(p, 40, true, "S5 graph 40x1ms");
    run_s5(p, 1, true, "S5 graph 1x1ms");

    // S2: the whole window, eager and captured, answered by memops — the engine. Then S3, answered by a store.
    run_layers(p, 40, false, false);
    run_layers(p, 40, true, false);
    run_layers(p, 40, false, true);
    run_layers(p, 40, true, true);

    // S4: the same windows with a branch inside them, which is what a decode window actually is. Repeated, because
    // the failures seen so far were rare and this one has to be reliable to explain an engine that never works.
    for (int rep = 0; rep < 3; ++rep) {
        run_layers(p, 40, false, false, true);
        run_layers(p, 40, true, false, true);
    }
    run_layers(p, 40, true, true, true);   // and the store route against the forked window

    // S4b: the node count. A real decode window is hundreds of captured kernels, not 40, and a driver that builds a
    // device-side schedule per graph may stop interleaving other channels once that schedule is big. Same 40 ms of
    // holds per window, split 8 and 16 ways per layer; these rows print as S2/S4 with per=8 and per=16.
    run_layers(p, 40, true, false, false, 8);
    run_layers(p, 40, true, false, false, 16);
    run_layers(p, 40, true, false, true, 8);

    // the controls: a window with no work in it and a window with none of the above, so a stall in the rows
    // above cannot be blamed on the harness itself
    printf("\n");
    run_layers(p, 5, true, true);
    run_layers(p, 40, true, false);

    cudaFreeHost(p.src);
    cudaFreeHost(p.h);
    return 0;
}
