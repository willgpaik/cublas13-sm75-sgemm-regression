# gemm_sweep.py
import time, torch
from torch.profiler import profile, ProfilerActivity

#torch.backends.cuda.preferred_blas_library("cublaslt")

def run(m, n, k, trans_b=False, iters=20):
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(n, k, device="cuda").t() if trans_b else torch.randn(k, n, device="cuda")
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    tflops = 2 * m * n * k / ((time.perf_counter() - t0) / iters) / 1e12
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        a @ b
        torch.cuda.synchronize()
    kern = [e.key for e in p.key_averages() if "gemm" in e.key.lower()]
    print(f"{m:5d}x{n:5d}x{k:5d} {'T' if trans_b else 'N'}  {tflops:5.2f} TFLOPS  {kern}")

print(torch.__version__, torch.version.cuda)
for s in (1024, 2048, 4096, 8192):
    run(s, s, s)
run(4096, 8192, 8192, trans_b=True)
