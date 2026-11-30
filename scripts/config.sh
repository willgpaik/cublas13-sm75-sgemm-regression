# config.sh: paths shared by run.sh and nsys.sh. Sourced, not executed.
# shellcheck shell=bash disable=SC2034  # variables are used by the scripts that source this file
# Override any of IMG, W or N from the environment, for example:
#   IMG=~/scratch/apptainer scripts/run.sh 3

# pwd -P resolves symlinks. A path through a symlink (for example ~/scratch -> /scratch/<user>)
# exists on the host but not inside the container unless the symlink target is bound too.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SRC="$ROOT/src"
RESULTS="$ROOT/results"
IMG="${IMG:-$ROOT/img}"
W="${W:-$ROOT/cublas_wheels}"
mkdir -p "$W"
W="$(cd "$W" && pwd -P)"
N="${N:-4096}"

SIF12="$IMG/pytorch_2.14.0-cuda12.6-cudnn9-devel.sif"    # nvcc 12.6, cuBLAS 12.6.4
SIF13="$IMG/pytorch_2.14.1-cuda13.2-cudnn9-devel.sif"    # nvcc 13.2, cuBLAS 13.4.1, nsys
SIF134="$IMG/pytorch_2.15.0-cuda13.4-cudnn9-devel.sif"   # optional: cuBLAS 13.8.0

# Directories the containers need to see
BIND="$ROOT"
[[ "$W" == "$ROOT"/* ]] || BIND="$BIND,$W"

mkdir -p "$RESULTS/sgemm" "$RESULTS/nsys" "$IMG"
