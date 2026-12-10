// wp17_gemm.cu — WP17 Run C: what does cuBLAS actually run for the prompt path's GEMM shapes on this
// GTX 1070 (GP104, no tensor cores)? The engine's pf_gemm (prefill.cu:564) calls cublasGemmEx with
// f16 inputs, CUBLAS_COMPUTE_32F and CUBLAS_GEMM_DEFAULT_TENSOR_OP; FNX_PF_F16ACC=1 uses COMPUTE_16F.
// This probe measures, per shape: the engine's exact call (ex32), the same without TENSOR_OP (ex32d),
// the f16-accumulate variant (ex16), and cublasSgemm (sgemm — the candidate dense-f32 fix's rate).
// Shapes: the prefill's own (rows = the GEMM's output rows, cols = the input width, C = the chunk's rows),
// fed as argv triples "rows cols C" (ldo = rows, as every pf_gemm call site uses); with no argv, a default
// set covering hc down/up, qkvz, wq, wk/wv, wo, sh_gu, sh_down, router, draft fc at C=512.
// Build: wp17_mk.bat (nvcc sm_61, -lcublas). Run under the GPU lock, no engine loaded. One line per
// (shape, variant): wp17 gemm rows=R cols=K C=C variant=V ms=M gfs=G  (G = 2*R*C*K/M in GFLOP/s).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <algorithm>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "cuda %s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s = (x); if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublas %s: %d\n", #x, (int) s); exit(1); } } while (0)

static float bench(cublasHandle_t h, int rows, int C, int cols, int variant, const void* W, const void* X, void* out32, void* out16) {
    const float one = 1.0f, zero = 0.0f;
    const __half one_h = __float2half(1.0f), zero_h = __float2half(0.0f);
    auto call = [&]() {
        switch (variant) {
            case 0: // the engine's pf_gemm default: f16 in, f32 acc, TENSOR_OP algo
                CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, out32,
                                CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                break;
            case 1: // same, no TENSOR_OP preference
                CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero, out32,
                                CUDA_R_32F, rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                break;
            case 2: // FNX_PF_F16ACC=1's shape: f16 in, f16 acc, TENSOR_OP
                CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one_h, W, CUDA_R_16F, cols, X, CUDA_R_16F, cols, &zero_h, out16,
                                CUDA_R_16F, rows, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                break;
            default: // cublasSgemm: the dense-f32 candidate's rate (f32 in/out)
                CB(cublasSgemm(h, CUBLAS_OP_T, CUBLAS_OP_N, rows, C, cols, &one, (const float*) W, cols, (const float*) X, cols, &zero,
                               (float*) out32, rows));
                break;
        }
    };
    for (int i = 0; i < 3; ++i) call();   // warm (first use also pays cuBLAS's lazy kernel load)
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    const int n = 10;
    std::vector<float> ms(n);
    for (int i = 0; i < n; ++i) {
        CK(cudaEventRecord(a));
        call();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        CK(cudaEventElapsedTime(&ms[i], a, b));
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    // the median of the 10
    for (int i = 1; i < n; ++i)
        for (int j = i; j > 0 && ms[j] < ms[j - 1]; --j) std::swap(ms[j], ms[j - 1]);
    return ms[n / 2];
}

int main(int argc, char** argv) {
    // shapes: rows cols C triples — the prompt path's own (prefill.cu call sites), C = 512 (the bench prompt)
    std::vector<int> shp;   // rows, cols, C triples
    std::vector<std::string> names;
    if (argc >= 4) {
        for (int i = 1; i + 2 < argc; i += 3) {
            shp.push_back(atoi(argv[i]));
            shp.push_back(atoi(argv[i + 1]));
            shp.push_back(atoi(argv[i + 2]));
            names.push_back("s" + std::to_string(shp.size()));
        }
    } else {
        // the default set: hc down/up, qkvz (guess — FNX_PF_GEMM_LOG gives the exact rows), wq, wk, wo,
        // sh_gu, sh_down, router (f32 anyway), draft fc_emb/fc_hid. ldo = rows, as every pf_gemm site uses.
        const int D0[][3] = {
            {256, 8192, 512}, {8192, 256, 512}, {4608, 2048, 512}, {8192, 2048, 512}, {512, 2048, 512},
            {2048, 4096, 512}, {1024, 2048, 512}, {2048, 512, 512}, {257, 2048, 512}, {2048, 2048, 512},
            {2048, 2048, 2048},
        };
        const char* nm[] = {"hc_down", "hc_up", "qkvz_guess", "wq", "wk_wv", "wo_ssm_out", "sh_gu", "sh_down", "router_f32", "draft_fc_emb", "draft_fc_hid"};
        for (int i = 0; i < 11; ++i) {
            shp.push_back(D0[i][0]);
            shp.push_back(D0[i][1]);
            shp.push_back(D0[i][2]);
            names.push_back(nm[i]);
        }
        std::fprintf(stderr, "wp17 gemm: default shapes (names approximate; the engine's FNX_PF_GEMM_LOG gives the exact ones)\n");
    }
    cublasHandle_t h;
    CB(cublasCreate(&h));
    const char* vn[4] = {"ex32", "ex32d", "ex16", "sgemm"};
    for (size_t i = 0; i + 2 < shp.size(); i += 3) {
        const int rows = shp[i], cols = shp[i + 1], C = shp[i + 2];
        if (rows <= 0 || cols <= 0 || C <= 0) continue;
        void *W16, *X16, *o32, *o16, *W32, *X32;
        CK(cudaMalloc(&W16, (size_t) rows * cols * 2));
        CK(cudaMalloc(&X16, (size_t) C * cols * 2));
        CK(cudaMalloc(&o32, (size_t) rows * C * 4));
        CK(cudaMalloc(&o16, (size_t) rows * C * 2));
        CK(cudaMalloc(&W32, (size_t) rows * cols * 4));
        CK(cudaMalloc(&X32, (size_t) C * cols * 4));
        CK(cudaMemset(W16, 0x3c, (size_t) rows * cols * 2));   // a nonzero pattern, so no kernel skips on zeros
        CK(cudaMemset(X16, 0x3c, (size_t) C * cols * 2));
        CK(cudaMemset(W32, 0x3d, (size_t) rows * cols * 4));
        CK(cudaMemset(X32, 0x3d, (size_t) C * cols * 4));
        for (int v = 0; v < 4; ++v) {
            const float ms = bench(h, rows, C, cols, v, v == 3 ? W32 : W16, v == 3 ? X32 : X16, o32, o16);
            const double gfs = 2.0 * rows * (double) C * cols / (ms * 1e6);
            std::printf("wp17 gemm name=%s rows=%d cols=%d C=%d variant=%s ms=%.3f gfs=%.1f\n", names[i / 3].c_str(), rows, cols, C, vn[v], ms, gfs);
        }
        std::fflush(stdout);
        CK(cudaFree(W16)); CK(cudaFree(X16)); CK(cudaFree(o32)); CK(cudaFree(o16)); CK(cudaFree(W32)); CK(cudaFree(X32));
    }
    CB(cublasDestroy(h));
    return 0;
}