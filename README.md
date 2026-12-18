# cuBLAS 13 picks a slow FP32 GEMM kernel on sm_75 (GTX 1660 SUPER)

**Status (2026-12-18):** NVIDIA confirmed the issue and verified a fix for an upcoming CUDA release (bug 7168359). Results with the fixed release will be added here.

Starting with cuBLAS 13.0.0, `cublasGemmEx` with `CUBLAS_GEMM_DEFAULT` selects `volta_sgemm_32x128_nn` for a 4096 x 4096 x 4096 FP32 GEMM on a GeForce GTX 1660 SUPER (TU116, sm_75). cuBLAS 12.9.3 selects `volta_sgemm_128x128_nn` for the same call. The 128x128 kernel is still in cuBLAS 13 and runs at the same speed when it is requested with `CUBLAS_GEMM_ALGO6`. The regression is in kernel selection, not in the kernels.

- `CUBLAS_GEMM_DEFAULT`: 4.77 TFLOPS on cuBLAS 12.9.3, 2.83 TFLOPS on cuBLAS 13.10.1 (1.69x slower).
- Every cuBLAS 13 release tested is affected: 13.0.0, 13.4.1 and 13.10.1 (latest on PyPI as of 2026-11-30), plus 13.8.0 in an earlier run.
- Explicit algorithms (`CUBLAS_GEMM_ALGO0` to `ALGO23`) give the same results on 12.9.3 and 13.x, within 1.4%.
- `CUBLAS_GEMM_AUTOTUNE` (new in 13.0) does not help. On this GPU it benchmarks only `volta_sgemm_32x128_nn` and a `magma_sgemmEx_kernel`. The 128x128 kernel is not one of its candidates.

- NVIDIA bug: 7168359
- Forum thread: [Link](https://forums.developer.nvidia.com/t/cublas-13-x-picks-volta-sgemm-32x128-for-large-fp32-gemm-on-sm-75-gtx-1660-super-1-7x-slower-than-12-9-3/390561)

## Results

All numbers come from `src/sgemm_algo.cu`: m = n = k = 4096, column-major, `CUBLAS_OP_N` for both inputs, FP32 inputs and output, `CUBLAS_COMPUTE_32F`, 3 warm-up calls, then the mean of 20 timed calls (CUDA events). TFLOPS = 2mnk / time. Raw output for every number is in `results/`.

### Default vs. explicit algorithm

`scripts/run.sh 3`: three back-to-back repeats per version. Mean, with the range in parentheses.

| cuBLAS | Library source | DEFAULT | ALGO6 | AUTOTUNE | DEFAULT / ALGO6 in the same run |
|---|---|---|---|---|---|
| 12.6.4 | container `/usr/local/cuda` | 4.73 (4.68 to 4.77) | 4.76 (4.64 to 4.89) | n/a | 0.97 to 1.01 |
| 12.9.3.13 | PyPI `nvidia-cublas-cu12` | 4.77 (4.66 to 4.89) | 4.72 (4.63 to 4.84) | n/a | 1.01 |
| 13.0.0.19 | PyPI `nvidia-cublas` | 2.85 (2.79 to 2.91) | 4.71 (4.63 to 4.80) | 2.83 (2.78 to 2.89) | 0.60 to 0.61 |
| 13.4.1 | container `/usr/local/cuda` | 2.84 (2.79 to 2.89) | 4.69 (4.61 to 4.78) | 2.83 (2.79 to 2.89) | 0.60 to 0.61 |
| 13.10.1.6 | PyPI `nvidia-cublas` | 2.83 (2.78 to 2.89) | 4.67 (4.60 to 4.75) | 2.81 (2.77 to 2.86) | 0.60 to 0.61 |

The DEFAULT drop from 12.9.3 to 13.10.1 is 40.7%. Within the same repeat, 12.9.3 DEFAULT is 1.68x to 1.69x faster than 13.10.1 DEFAULT.

An earlier run with the cuBLAS 13.8.0 in `pytorch/pytorch:2.15.0-cuda13.4-cudnn9-devel` gave DEFAULT 2.92 and ALGO6 4.83 TFLOPS; its raw output is not in this repository. The bug report quotes means from earlier runs (4.81 and 2.91 TFLOPS, 1.65x); the numbers here come from the files in `results/`.

**Back-to-back repeats get slower.** Compared with the first repeat, every algorithm on every version is on average 2.4% slower in the second repeat and 3.7% slower in the third, most likely because the GPU heats up (clocks and temperature were not logged). This affects all versions alike: the DEFAULT / ALGO6 ratio in the same run stays at 1.00 to 1.01 on cuBLAS 12 and 0.60 to 0.61 on cuBLAS 13.

### All explicit algorithms

Mean of the three repeats.

| algo | 12.9.3 | 13.0.0 | 13.10.1 |
|---|---|---|---|
| DEFAULT | **4.77** | **2.85** | **2.83** |
| ALGO1 | 1.36 | 1.37 | 1.35 |
| ALGO2 | 2.85 | 2.85 | 2.82 |
| ALGO3 | 4.25 | 4.24 | 4.21 |
| ALGO4 | 3.19 | 3.17 | 3.15 |
| ALGO5 | 4.58 | 4.56 | 4.52 |
| ALGO6 | 4.72 | 4.71 | 4.67 |
| ALGO10 | 4.45 | 4.42 | 4.38 |
| ALGO11 | 4.59 | 4.56 | 4.53 |
| ALGO18 | 2.85 | 2.83 | 2.82 |
| ALGO19 | 3.33 | 3.33 | 3.29 |
| ALGO20 | 4.00 | 3.98 | 3.95 |
| AUTOTUNE | n/a | 2.83 | 2.81 |

ALGO0, 7 to 9, 12 to 17 and 21 to 23 return `CUBLAS_STATUS_NOT_SUPPORTED` (15) on every version.

### Kernels (Nsight Systems)

`scripts/nsys.sh`, run right after `run.sh`.

| cuBLAS | algo | GEMM kernel | Median kernel time | TFLOPS |
|---|---|---|---|---|
| 12.9.3 | DEFAULT | `volta_sgemm_128x128_nn` | 29.2 ms | 4.70 |
| 13.10.1 | DEFAULT | `volta_sgemm_32x128_nn` | 48.9 ms | 2.81 |
| 13.10.1 | ALGO6 | `volta_sgemm_128x128_nn` | 29.6 ms | 4.65 |
| 13.10.1 | AUTOTUNE candidate | `magma_sgemmEx_kernel<float, float, float, 0, 0, 6, 3, 5, 3, ...>` | 59.4 ms | 2.31 |

### What AUTOTUNE does on this GPU

GEMM launches from `results/nsys/autotune_131001_gpu_trace.txt` (cuBLAS 13.10.1; the program runs DEFAULT, then AUTOTUNE):

| Launches | Kernel | Gap between launches | Reading |
|---|---|---|---|
| 1 to 23 | `volta_sgemm_32x128_nn` | under 3 us | DEFAULT: 3 warm-up + 20 timed |
| 24 to 28 | `volta_sgemm_32x128_nn` | about 19 us | AUTOTUNE trial, 5 runs |
| 29 to 33 | `magma_sgemmEx_kernel` | about 19 us | AUTOTUNE trial, 5 runs |
| 34 to 56 | `volta_sgemm_32x128_nn` | about 0.5 us | selected kernel: the first call's GEMM, 2 warm-up, 20 timed |

`cuda_api_sum` in `results/nsys/autotune_131001_stats.txt` agrees: the program records 4 CUDA events itself, and 20 more are recorded during the first AUTOTUNE call, which matches 10 timed trials. AUTOTUNE picks the faster of its two candidates correctly. The faster kernels are not in the candidate list.

### Other sizes (PyTorch path, supplementary)

Kernel chosen by `torch.matmul` on FP32 tensors, from the PyTorch profiler (`scripts/gemm_sweep.py`, one run each, raw output in `results/pytorch/`). The exact cuBLAS version inside the torch 2.15.0+cu134 wheel was not recorded.

| m x n x k | torch 2.2.1 (CUDA 12.1) | torch 2.15.0+cu134 (CUDA 13.4) |
|---|---|---|
| 1024 x 1024 x 1024 | 2.46, `volta_sgemm_128x32_nn` | 2.32, `volta_sgemm_32x128_nn` |
| 2048 x 2048 x 2048 | 3.03, `volta_sgemm_128x32_nn` | 2.60, `volta_sgemm_32x128_nn` |
| 4096 x 4096 x 4096 | 4.84, `volta_sgemm_128x128_nn` | 2.91, `volta_sgemm_32x128_nn` |
| 8192 x 8192 x 8192 | 4.65, `volta_sgemm_128x64_nn` | 2.89, `volta_sgemm_32x128_nn` |
| 4096 x 8192 x 8192, B transposed | 2.05, `volta_sgemm_128x64_tn` | 1.92, `volta_sgemm_32x128_tn` |

With cuBLAS 13.x the same 32x128 kernel is chosen at every size. In an earlier run, setting `torch.backends.cuda.preferred_blas_library("cublaslt")` gave the same kernels.

## Environment

- GPU: GeForce GTX 1660 SUPER (TU116, compute capability 7.5, 22 SMs, 6 GB, no Tensor Cores)
- Driver: 620.70.06, open kernel module; `nvidia-smi` reports CUDA UMD 13.5
- Host: HP Envy TE01, Intel Core i7-10700F, 32 GB DDR4-3200
- OS: Rocky Linux 10.2, kernel 6.12.0-211.74.1.el10_2.x86_64
- Apptainer 1.5.5-1.el10_2, run with `apptainer exec --nv --cleanenv`
- Container images:
  - `pytorch/pytorch:2.14.0-cuda12.6-cudnn9-devel`: builds the cuBLAS 12 binary (nvcc V12.6.85); its `/usr/local/cuda` has cuBLAS 12.6.4
  - `pytorch/pytorch:2.14.1-cuda13.2-cudnn9-devel`: builds the cuBLAS 13 binary (nvcc V13.2.86) and runs all tests and Nsight Systems 2025.6.3.541-256337736014v0; its `/usr/local/cuda` has cuBLAS 13.4.1
- Build: `nvcc -O2 -arch=sm_75 sgemm_algo.cu -lcublas`

The full environment record is in `results/env.txt`.

## Reproduce

```bash
# 1. Build one binary per cuBLAS major version (each inside a devel image with that CUDA toolkit)
nvcc -O2 -arch=sm_75 src/sgemm_algo.cu -lcublas -o sgemm_algo_cu12   # CUDA 12 toolkit
nvcc -O2 -arch=sm_75 src/sgemm_algo.cu -lcublas -o sgemm_algo_cu13   # CUDA 13 toolkit

# 2. Put each cuBLAS release in its own directory
pip install --no-deps --target wheels/12.9.3.13 nvidia-cublas-cu12==12.9.3.13
pip install --no-deps --target wheels/13.10.1.6 nvidia-cublas==13.10.1.6

# 3. Run with the wheel's lib directory first on LD_LIBRARY_PATH
LD_LIBRARY_PATH=wheels/12.9.3.13/nvidia/cublas/lib:$LD_LIBRARY_PATH ./sgemm_algo_cu12 4096
LD_LIBRARY_PATH=wheels/13.10.1.6/nvidia/cu13/lib:$LD_LIBRARY_PATH   ./sgemm_algo_cu13 4096
```

Compare the `DEFAULT` line with `ALGO6`. The first output line is `cublasGetVersion()` (for example `cuBLAS 131001` for 13.10.1), which confirms which library was loaded.

`scripts/run.sh [repeats]` does all of this inside the containers for every version in the tables and appends the raw output, including `ldd`, to `results/sgemm/`. Paths are set in `scripts/config.sh`; to reuse images you already have, set `IMG`, for example `IMG=/path/to/sif/dir scripts/run.sh 3`. `scripts/nsys.sh` writes the Nsight Systems reports and stats to `results/nsys/`.

**Why swapping wheels works:** the cuBLAS 12 binary asks for `libcublas.so.12` and the cuBLAS 13 binary asks for `libcublas.so.13`. The loader uses the first file with that name on `LD_LIBRARY_PATH`. If the name is not found in the wheel directory, it falls back to another copy without an error, so every run logs `ldd` and `cublasGetVersion` to make sure the intended library was used. With `apptainer --nv`, prepend to `LD_LIBRARY_PATH` instead of replacing it, because the driver libraries are found through it.

## Ruled out

- **Run-to-run variation:** back-to-back repeats are 3.7% slower on average by the third repeat (5.1% at most for a single value), on every version alike. The regression is a 40.7% drop, and the DEFAULT / ALGO6 ratio within a single run shows it on its own.
- **Wrong library loaded:** every run logs `ldd` and `cublasGetVersion`.
- **PyTorch:** reproduced with direct `cublasGemmEx` calls.
- **Clocks or power:** explicit algorithms run at the same speed on both versions in the same repeat. In earlier PyTorch runs, FP64 GEMM throughput was also the same in both setups (170 to 172 GFLOPS).
- **Container or conda environment:** seen in a conda environment and in the official PyTorch containers.

## Workaround

For code that calls cuBLAS directly on sm_75: pass `CUBLAS_GEMM_ALGO6` (or ALGO3, 5, 10, 11) to `cublasGemmEx`. According to the cuBLAS documentation the `ALGO0` to `ALGO23` values only take effect up to sm_75, so this does not carry over to newer GPUs. ALGO6 was checked at 4096 x 4096 x 4096 only.

For PyTorch I do not know of a setting that changes this. Builds that ship cuBLAS 12.x are not affected.

## Not tested

- Other sm_75 GPUs (T4, RTX 20 series). TU116 has no Tensor Cores; those parts do. Results from them would show whether this is TU116-specific or sm_75-wide.
- Sizes other than 4096 x 4096 x 4096 through the C++ path.
- Transposed layouts through the C++ path.

## Files

```
src/sgemm_algo.cu       DEFAULT, ALGO0 to ALGO23, and AUTOTUNE (built only with cuBLAS 13 headers)
scripts/config.sh       paths shared by the scripts (IMG, W and N can be overridden)
scripts/run.sh          builds both binaries, installs wheels, runs every version, saves raw output
scripts/nsys.sh         Nsight Systems runs: DEFAULT + AUTOTUNE, ALGO6 + AUTOTUNE, 12.9.3 DEFAULT
scripts/gemm_sweep.py   PyTorch path (supplementary)
results/                raw outputs, Nsight Systems reports and environment details
```

## About

Measurements and investigation by Ghanghoon Paik.

## License

MIT
