# cublas13-sm75-sgemm-regression
Reproducer: cuBLAS 13.x picks a 1.65x slower FP32 GEMM kernel than cuBLAS 12.9.3 on sm_75 (GTX 1660 SUPER). cublasGemmEx algorithm sweep, AUTOTUNE test, Nsight Systems traces.
