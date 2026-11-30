#!/bin/bash
# nsys.sh: which GEMM kernel runs, with Nsight Systems.
#   autotune_131001  cuBLAS 13.10.1, DEFAULT then AUTOTUNE
#   algo6_131001     cuBLAS 13.10.1, ALGO6 then AUTOTUNE
#   default_120903   cuBLAS 12.9.3, DEFAULT only
# Usage: scripts/nsys.sh   (run scripts/run.sh first; it installs the cuBLAS wheels used here)
# Output: results/nsys/<name>.nsys-rep, <name>_stats.txt, autotune_131001_gpu_trace.txt

set -euo pipefail
# shellcheck source=scripts/config.sh
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$SRC"

L13="$W/13.10.1.6/nvidia/cu13/lib"
L12="$W/12.9.3.13/nvidia/cublas/lib"
for d in "$L13" "$L12"; do
    [[ -d "$d" ]] || { echo "missing $d: run scripts/run.sh first" >&2; exit 1; }
done

# Shorter copies of sgemm_algo.cu (only the algorithm loop changes)
sed 's/int a = -1; a <= 23/int a = -1; a <= -1/' sgemm_algo.cu > sgemm_autotune.cu   # DEFAULT, then AUTOTUNE
sed 's/int a = -1; a <= 23/int a = 6; a <= 6/'   sgemm_algo.cu > sgemm_algo6.cu      # ALGO6, then AUTOTUNE
if ! grep -q 'a <= -1' sgemm_autotune.cu || ! grep -q 'a = 6; a <= 6' sgemm_algo6.cu; then
    echo "sed did not change the loop in sgemm_algo.cu" >&2
    exit 1
fi

# build <sif> <source> <binary>
build() {
    apptainer exec --cleanenv -B "$BIND" "$1" nvcc -O2 -arch=sm_75 "$2" -lcublas -o "$3"
}
build "$SIF13" sgemm_autotune.cu sgemm_autotune
build "$SIF13" sgemm_algo6.cu    sgemm_algo6
build "$SIF12" sgemm_autotune.cu sgemm_default_cu12   # cuBLAS 12 headers: the AUTOTUNE block is compiled out

# profile <name> <binary> <wheel lib dir>
# Always runs in SIF13 (it has nsys). The cuBLAS 12 binary still loads libcublas.so.12 from the wheel.
profile() {
    local name=$1 bin=$2 lib=$3
    apptainer exec --nv --cleanenv -B "$BIND" "$SIF13" bash -c \
        "cd '$SRC' && export LD_LIBRARY_PATH=$lib:\$LD_LIBRARY_PATH && \
         nsys profile --trace=cuda --sample=none --cpuctxsw=none --stats=true --force-overwrite=true \
         -o '$RESULTS/nsys/$name' ./$bin $N" | tee "$RESULTS/nsys/${name}_stats.txt"
}
profile autotune_131001 sgemm_autotune     "$L13"
profile algo6_131001    sgemm_algo6        "$L13"
profile default_120903  sgemm_default_cu12 "$L12"

# Launch order in the AUTOTUNE run: GEMM 1 to 23 are DEFAULT, 24 onward are AUTOTUNE
apptainer exec --cleanenv -B "$BIND" "$SIF13" \
    nsys stats --force-export=true --report cuda_gpu_trace "$RESULTS/nsys/autotune_131001.nsys-rep" \
    | grep -iE 'Start \(ns\)|gemm' | grep -vE '^(Generating|Processing) ' \
    > "$RESULTS/nsys/autotune_131001_gpu_trace.txt"

# SQLite exports can be regenerated from the .nsys-rep files
rm -f "$RESULTS"/nsys/*.sqlite
