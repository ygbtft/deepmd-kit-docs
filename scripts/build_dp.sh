#!/usr/bin/env bash
set -euo pipefail

export CONDA_PREFIX=/home/zhq/miniconda3/envs/dp3-pt
export PATH="$CONDA_PREFIX/bin:$CONDA_PREFIX/targets/x86_64-linux/bin:$PATH"
export CUDA_HOME="$CONDA_PREFIX/targets/x86_64-linux"
export CUDA_PATH="$CUDA_HOME"
export CUDAToolkit_ROOT="$CUDA_HOME"
export CUDACXX="$CONDA_PREFIX/bin/nvcc"

if [ -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc" ] && [ -x "$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++" ]; then
  export CC="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc"
  export CXX="$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++"
else
  export CC=/usr/bin/gcc
  export CXX=/usr/bin/g++
fi

export PYTORCH_ROOT="$($CONDA_PREFIX/bin/python -c 'import torch; print(torch.__path__[0])')"
export DP_VARIANT=cuda
export DP_ENABLE_PYTORCH=1
export DP_ENABLE_TENSORFLOW=0
export DP_ENABLE_PADDLE=0
export DP_ENABLE_NATIVE_OPTIMIZATION="${DP_ENABLE_NATIVE_OPTIMIZATION:-0}"
export TORCH_CUDA_ARCH_LIST="8.9"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-3}"
export CMAKE_GENERATOR=Ninja
export CMAKE_ARGS="-DCMAKE_CUDA_COMPILER=$CUDACXX -DCMAKE_CUDA_HOST_COMPILER=$CXX -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME -DCUDA_INCLUDE_DIRS=$CUDA_HOME/include -DCMAKE_CUDA_ARCHITECTURES=89 -DDEEPMD_CUDA_PORTABLE_PTX=OFF"

echo "CC=$CC"
echo "CXX=$CXX"
echo "CUDA_HOME=$CUDA_HOME"
echo "NVCC=$CUDACXX"
echo "PYTORCH_ROOT=$PYTORCH_ROOT"
nvcc --version | tail -n 2

cd ~/deepmd-project/deepmd-kit
rm -rf build_cu126
python -m pip install --no-build-isolation --no-deps -Cbuild-dir=build_cu126 -e . -v
python -c 'import deepmd, deepmd.pt.cxx_op as op; print("deepmd:", deepmd.__version__, "ENABLE_CUSTOMIZED_OP:", op.ENABLE_CUSTOMIZED_OP)'
