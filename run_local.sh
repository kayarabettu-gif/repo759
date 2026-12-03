#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mode=${1:---full}
if [[ $# -gt 1 || ( $mode != --smoke && $mode != --full ) ]]; then
    echo 'usage: bash run_local.sh [--smoke|--full]' >&2
    exit 2
fi

mkdir -p logs
run_dir=$(mktemp -d "logs/$(date +%Y%m%d-%H%M%S)-XXXXXX")
mkdir -p "$run_dir/bin"
printf 'Run directory: %s/%s\n' "$PWD" "$run_dir"
exec > >(tee "$run_dir/run.log") 2>&1

date -Is
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv
fi

if [[ -n ${NVCC:-} ]]; then
    compiler=$NVCC
elif command -v nvcc >/dev/null; then
    compiler=$(command -v nvcc)
else
    compiler=/usr/local/cuda/bin/nvcc
fi
if [[ ! -x $compiler ]] && ! command -v "$compiler" >/dev/null; then
    echo 'CUDA compiler nvcc is missing. Set NVCC to its path.' >&2
    exit 127
fi

"$compiler" --version
flags=(-O3 -Xcompiler=-O3,-Wall -Xptxas=-O3 -std=c++17)
if [[ -n ${CUDA_ARCH:-} ]]; then
    flags+=("-arch=$CUDA_ARCH")
fi
set -x
"$compiler" "${flags[@]}" task1.cu matmul.cu -o "$run_dir/bin/task1"
"$compiler" "${flags[@]}" task2.cu reduce.cu -o "$run_dir/bin/task2"
set +x
python3 benchmark.py "$run_dir" "$mode"
