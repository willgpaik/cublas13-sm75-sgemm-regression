// sgemm_algo.cu
// FP32 GEMM (n x n x n) through cublasGemmEx: default heuristic vs ALGO0..ALGO23.
// Explicit algorithms only take effect on sm_75 and older (GTX 1660 Super is sm_75).
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#include <cublas_v2.h>

static double run(cublasHandle_t h, int n, const float* A, const float* B, float* C,
                  cublasGemmAlgo_t algo, int iters, cublasStatus_t* st) {
    const float alpha = 1.0f, beta = 0.0f;
    for (int i = 0; i < 3; i++) {  // warm-up, also checks support
        *st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
                           A, CUDA_R_32F, n, B, CUDA_R_32F, n, &beta,
                           C, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, algo);
        if (*st != CUBLAS_STATUS_SUCCESS) return 0.0;
    }
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    cudaEventRecord(t0);
    for (int i = 0; i < iters; i++)
        cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
                     A, CUDA_R_32F, n, B, CUDA_R_32F, n, &beta,
                     C, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, algo);
    cudaEventRecord(t1);
    cudaEventSynchronize(t1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, t0, t1);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    return 2.0 * n * n * (double)n / (ms / iters * 1e-3) / 1e12;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 4096;
    int iters = 20;
    size_t count = (size_t)n * n;
    std::vector<float> host(count);
    for (size_t i = 0; i < count; i++) host[i] = (float)(i % 17) * 0.01f;

    float *A, *B, *C;
    cudaMalloc(&A, count * sizeof(float));
    cudaMalloc(&B, count * sizeof(float));
    cudaMalloc(&C, count * sizeof(float));
    cudaMemcpy(A, host.data(), count * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(B, host.data(), count * sizeof(float), cudaMemcpyHostToDevice);

    cublasHandle_t h;
    cublasCreate(&h);
    int ver = 0;
    cublasGetVersion(h, &ver);
    printf("cuBLAS %d, n=%d\n", ver, n);

    for (int a = -1; a <= 23; a++) {  // -1 is CUBLAS_GEMM_DEFAULT
        cublasStatus_t st;
        double tf = run(h, n, A, B, C, (cublasGemmAlgo_t)a, iters, &st);
        char name[16];
        if (a < 0) snprintf(name, sizeof name, "DEFAULT");
        else       snprintf(name, sizeof name, "ALGO%d", a);
        if (st != CUBLAS_STATUS_SUCCESS) printf("%-8s not supported (status %d)\n", name, (int)st);
        else                             printf("%-8s %5.2f TFLOPS\n", name, tf);
    }

    #if defined (CUBLAS_VERSION) && (CUBLAS_VERSION >= 130000)
    {
        cublasStatus_t st;
        double tf = run(h, n, A, B, C, CUBLAS_GEMM_AUTOTUNE, iters, &st);
        char name[] = "AUTOTUNE";
        if (st != CUBLAS_STATUS_SUCCESS)
            printf("%-8s not supported (status %d)\n", name, (int)st);
        else
            printf("%-8s %5.2f TFLOPS\n", name, tf);
    }
    #endif

    cublasDestroy(h);
    cudaFree(A); cudaFree(B); cudaFree(C);
    return 0;
}

