#!/bin/bash
# run.sh: build sgemm_algo for cuBLAS 12 and 13, then run it against each cuBLAS version.
# Usage: scripts/run.sh [repeats]
# Raw output is appended to results/sgemm/, the environment is written to results/env.txt.

set -euo pipefail
# shellcheck source=scripts/config.sh
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
REPEATS="${1:-1}"
cd "$SRC"

# Container images
[[ -f "$SIF12" ]] || apptainer pull "$SIF12" docker://pytorch/pytorch:2.14.0-cuda12.6-cudnn9-devel
[[ -f "$SIF13" ]] || apptainer pull "$SIF13" docker://pytorch/pytorch:2.14.1-cuda13.2-cudnn9-devel

# Environment record
{
    date -Is
    hostname
    grep PRETTY_NAME /etc/os-release
    uname -r
    lscpu | grep 'Model name'
    nvidia-smi
    nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
    apptainer --version
    apptainer exec --cleanenv -B "$BIND" "$SIF12" nvcc --version | grep release
    apptainer exec --cleanenv -B "$BIND" "$SIF13" nvcc --version | grep release
    apptainer exec --cleanenv -B "$BIND" "$SIF13" nsys --version
} > "$RESULTS/env.txt"

# One binary per cuBLAS major version (libcublas.so.12 / libcublas.so.13)
apptainer exec --cleanenv -B "$BIND" "$SIF12" nvcc -O2 -arch=sm_75 sgemm_algo.cu -lcublas -o sgemm_algo_cu12
apptainer exec --cleanenv -B "$BIND" "$SIF13" nvcc -O2 -arch=sm_75 sgemm_algo.cu -lcublas -o sgemm_algo_cu13

# cuBLAS wheels, one directory per release
[[ -d "$W/12.9.3.13" ]] || python3 -m pip install --no-deps --target "$W/12.9.3.13" nvidia-cublas-cu12==12.9.3.13
[[ -d "$W/13.0.0.19" ]] || python3 -m pip install --no-deps --target "$W/13.0.0.19" nvidia-cublas==13.0.0.19
[[ -d "$W/13.10.1.6" ]] || python3 -m pip install --no-deps --target "$W/13.10.1.6" nvidia-cublas==13.10.1.6

# run <sif> <binary> <output file> [wheel lib dir]
# Without a lib dir, the container's own cuBLAS (/usr/local/cuda) is used.
# The lib dir is prepended to LD_LIBRARY_PATH, never replacing it: --nv puts the driver libraries there.
run() {
    local sif=$1 bin=$2 out=$3 lib=${4:-}
    local gpu
    gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
    {
        echo "### $(date -Is) | $(hostname) | $gpu | $(basename "$sif") | ${lib:-container cuBLAS}"
        apptainer exec --nv --cleanenv -B "$BIND" "$sif" bash -c \
            "cd '$SRC' && export LD_LIBRARY_PATH=${lib:+$lib:}\$LD_LIBRARY_PATH && ldd ./$bin | grep -i cublas && ./$bin $N"
        echo
    } | tee -a "$RESULTS/sgemm/$out"
}

for i in $(seq "$REPEATS"); do
    echo "=== repeat $i of $REPEATS"
    run "$SIF12" sgemm_algo_cu12 cublas-12.6.4_container.txt
    run "$SIF12" sgemm_algo_cu12 cublas-12.9.3_pypi.txt      "$W/12.9.3.13/nvidia/cublas/lib"
    run "$SIF13" sgemm_algo_cu13 cublas-13.0.0_pypi.txt      "$W/13.0.0.19/nvidia/cu13/lib"
    run "$SIF13" sgemm_algo_cu13 cublas-13.4.1_container.txt
    run "$SIF13" sgemm_algo_cu13 cublas-13.10.1_pypi.txt     "$W/13.10.1.6/nvidia/cu13/lib"
    if [[ -f "$SIF134" ]]; then
        run "$SIF134" sgemm_algo_cu13 cublas-13.8.0_container.txt
    fi
done
