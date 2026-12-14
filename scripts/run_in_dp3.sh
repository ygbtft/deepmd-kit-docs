#!/usr/bin/env bash
set -euo pipefail
export CONDA_PREFIX=/home/zhq/miniconda3/envs/dp3-pt
export PATH="$CONDA_PREFIX/bin:$CONDA_PREFIX/targets/x86_64-linux/bin:/usr/lib/wsl/lib:/usr/local/bin:/usr/bin:/bin"
export CUDA_HOME="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_PATH="$CUDA_HOME"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:$CONDA_PREFIX/targets/x86_64-linux/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
exec "$@"
