#!/usr/bin/env bash
# Source in Bash from a local copy of the release.
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)" || return 1
cd "$project_dir" || return 1
mkdir -p tmp cache/torch/hub/checkpoints logs runs data/index data/raw data/ready vendor weights results
if test -x "$project_dir/env/bin/python"; then export PATH="$project_dir/env/bin:$PATH"; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$project_dir/code"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TORCH_HOME="$project_dir/cache/torch" HF_HOME="$project_dir/cache/hf"
export XDG_CACHE_HOME="$project_dir/cache" TMPDIR="$project_dir/tmp"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CP_PROTOCOL=2
