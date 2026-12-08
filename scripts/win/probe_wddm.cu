// probe_wddm.cu: the two hand-off directions the engine's mailboxes live on, on this box:
//   1. GPU kernel writes page-locked mapped host memory (+ __threadfence_system) -> does the host see it?
//   2. host cuStreamWriteValue32 (stream memory op) -> does a spinning kernel see it?
// Each direction gets the engine's own timeout shape (4e9 cycles) plus a wall-clock report.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <chrono>
#include <thread>

__global__ void k_write_host(volatile unsigned* host_word, unsigned seq) {
    *host_word = seq;
    __threadfence_system();
}

__global__ void k_spin_dev(volatile unsigned* dev_word, unsigned want, unsigned* outcome) {
    const long long t0 = clock64();
    unsigned v = 0;
    for (;;) {
        v = *dev_word;
        if (v >= want) break;
        if (clock64() - t0 > 4000000000LL) break;
    }
    *outcome = v >= want ? 1u : 0u;
}

__global__ void k_touch(unsigned* p) { *p = 0; }

int main() {
    cuInit(0);
    cudaFree(0);
    // ---- direction 1: GPU kernel -> page-locked mapped host memory
    unsigned* h = nullptr;
    cudaHostAlloc(&h, 64, cudaHostAllocMapped);
    *h = 0;
    unsigned* d = nullptr;
    cudaHostGetDevicePointer(&d, h, 0);
    {
        const auto t0 = std::chrono::steady_clock::now();
        k_write_host<<<1, 1>>>(d, 77);
        long long ns = -1;
        for (;;) {
            if (*h == 77) {
                ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                break;
            }
            if (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() > 5000) break;
        }
        if (ns < 0) printf("dir1 GPU->host mapped write: TIMEOUT after 5 s\n");
        else printf("dir1 GPU->host mapped write: visible after %lld us (launch+spin)\n", ns / 1000);
        cudaDeviceSynchronize();
    }
    // ---- direction 2: host cuStreamWriteValue32 -> a spinning kernel on the device word
    {
        unsigned* dw = nullptr;
        cudaMalloc(&dw, 64);
        unsigned* out = nullptr;
        cudaMalloc(&out, 64);
        cudaMemset(dw, 0, 64);
        cudaStream_t s;
        cudaStreamCreate(&s);
        const auto t0 = std::chrono::steady_clock::now();
        k_spin_dev<<<1, 1, 0, s>>>(dw, 99, out);          // spins up to 4e9 cycles (~2-3 s)
        const auto t1 = std::chrono::steady_clock::now();
        CUresult r = cuStreamWriteValue32((CUstream) s, (CUdeviceptr) dw, 99, 0);
        const auto t2 = std::chrono::steady_clock::now();
        // let the kernel run its course, then read the outcome
        cudaStreamSynchronize(s);
        unsigned h_out = 0;
        cudaMemcpy(&h_out, out, 4, cudaMemcpyDeviceToHost);
        const auto t3 = std::chrono::steady_clock::now();
        printf("dir2 cuStreamWriteValue32: cu result %d, spin kernel saw it: %s (write issued %lld us after launch, stream done %lld us later)\n",
               (int) r, h_out ? "yes" : "NO - timed out",
               std::chrono::duration_cast<std::chrono::microseconds>(t2 - t1).count(),
               std::chrono::duration_cast<std::chrono::microseconds>(t3 - t2).count());
        // again, without the racing kernel: pure memop visibility via a second stream's wait
        cudaMemset(dw, 0, 64);
        cudaStream_t s2;
        cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
        const auto t4 = std::chrono::steady_clock::now();
        cuStreamWaitValue32((CUstream) s2, (CUdeviceptr) dw, 5, CU_STREAM_WAIT_VALUE_GEQ);
        cuStreamWriteValue32((CUstream) s, (CUdeviceptr) dw, 5, 0);
        cudaStreamSynchronize(s2);
        const auto t5 = std::chrono::steady_clock::now();
        printf("dir2b WriteValue32 -> WaitValue32 across streams: %lld us\n",
               std::chrono::duration_cast<std::chrono::microseconds>(t5 - t4).count());
    }
    return 0;
}