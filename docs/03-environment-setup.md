# 实验环境配置、编译构建与一键复现手册

## 1. 硬件与操作系统清单

所有性能基准与正确性测试均在以下统一硬件与软件环境中执行（完整原始导出见 [logs/env_manifest.txt](../logs/env_manifest.txt)）：

| 维度 | 实测配置详情 |
|---|---|
| **主机系统** | Windows 11 + WSL2 (`Ubuntu 24.04.2 LTS`, Linux x86_64) |
| **CPU** | AMD Ryzen 9 7945HX（Zen 4，16 物理核 / 32 线程，双 CCD，L1d 512 KiB，L2 16 MiB，L3 64 MiB [32+32 MiB]，支持 AVX-512/FMA/BF16/VNNI） |
| **内存** | 16 GB DDR5（单通道实测 STREAM Triad 峰值 23.73 GB/s；WSL2 默认配额 7.6 GiB） |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU（Ada Lovelace `sm_89`，24 SM，32.0 MiB L2 Cache，8.00 GiB GDDR6 实测 212.65 GB/s） |
| **GPU 驱动 / CUDA** | Host Driver 617.71 / WSL CUDA UMD 13.4；Conda 工具链 CUDA Toolkit `12.6.85` (`nvcc 12.6`) |
| **Python / PyTorch** | Conda 环境 `dp3-pt`：Python `3.12.16`，PyTorch `2.13.0+cu126`（`CXX11_ABI=True`），Triton `3.7.1`，`vesin` + `vesin-torch` |
| **构建与测试工具** | CMake + Ninja、`x86_64-conda-linux-gnu-g++`、`gtest 1.18`、`pytest 9.2.0`、`ruff`、`matplotlib 3.11.2` |
| **上游代码基线** | `deepmodeling/deepmd-kit` @ `9ae748f204e05bc5c7336667c441e8724e4c70a7` (`v3.2.2.dev20+g9ae748f20`, LGPL-3.0) |

> **磁盘隔离设计**：由于宿主机 `D:\` 盘剩余空间仅约 6.4 GB，所有 Conda 环境、CUDA 构建产物（`build_cu126/`）与模型权重（`~/deepmd-project/runs/`）均置于 WSL2 ext4 文件系统内；资料仓库（`deepmd-kit-docs/`）仅保存轻量化脚本、原始 JSON/TXT 日志、300-DPI 图表、文档、报告与答辩 PPT。

---

## 2. 环境搭建与 CUDA 全量源码编译步骤

### 2.1 创建 Conda 环境与安装依赖

```bash
conda create -y -n dp3-pt python=3.12 pip
conda activate dp3-pt
conda install -y -c conda-forge 'cuda-version=12.6' cuda-toolkit cuda-nvrtc-dev libcufft-dev gtest gxx_linux-64
pip install --index-url https://download.pytorch.org/whl/cu126 "torch>=2.11,<2.14"
pip install vesin vesin-torch cmake ninja pytest ruff matplotlib pandas scipy \
    setuptools-scm hatch-fancy-pypi-readme editables pathspec python-pptx
```

### 2.2 源码可编辑编译（开启 `ENABLE_CUSTOMIZED_OP=True`）

完整编译脚本见 [scripts/build_dp.sh](../scripts/build_dp.sh)，核心配置如下（针对 `sm_89` 架构编译全部 197 个 C++/CUDA/PyTorch 算子目标）：

```bash
export CUDA_HOME="$CONDA_PREFIX/targets/x86_64-linux"
export DP_ENABLE_PYTORCH=1
export DP_VARIANT=cuda
export CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=89 -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME -DCUDA_INCLUDE_DIRS=$CUDA_HOME/include"
pip install --no-build-isolation --no-deps -e ~/deepmd-project/deepmd-kit
```

增量修改 `source/lib/src/tabulate.cc` 或 `source/lib/src/gpu/tabulate.cu` 后，可秒级增量重编并部署至可编辑包目录：

```bash
cd ~/deepmd-project/deepmd-kit
cmake --build build_cu126 -j4
cmake --install build_cu126 --prefix "$(python -c 'import site; print(site.getsitepackages()[0])')"
```

验证自定义 CUDA 算子加载成功：

```bash
python -c "import torch, deepmd.pt; print('CUDA:', torch.cuda.is_available(), 'CUSTOM_OP:', deepmd.pt.ENABLE_CUSTOMIZED_OP)"
# 预期输出: CUDA: True CUSTOM_OP: True
```

---

## 3. 实验脚本索引与一键复现流程

所有实验脚本均归档于 [scripts/](../scripts/)，输出日志一一对应于 [logs/](../logs/)：

| 实验阶段 | 脚本路径 | 原始输出日志 | 说明 |
|---|---|---|---|
| **Stage 0 (CPU Roofline)** | [bench_cpu_roofline.cpp](../scripts/bench_cpu_roofline.cpp) | [cpu_roofline.txt](../logs/cpu_roofline.txt) | STREAM Triad + L1/L2/L3/DRAM 带宽扫描 + AVX-512 FMA 算力标定 |
| **Stage 0 (GPU Roofline)** | [bench_gpu_roofline.py](../scripts/bench_gpu_roofline.py) | [gpu_roofline.txt](../logs/gpu_roofline.txt) | GPU L2/GDDR6 带宽扫描 + FP64/FP32/TF32/FP16/BF16 GEMM 算力标定 |
| **Stage 1–3 (训练/压缩/精度)** | [exp1_train_and_accuracy.py](../scripts/exp1_train_and_accuracy.py) | [exp1_train_accuracy.json](../logs/exp1_train_accuracy.json) | 水体系 `se_e2_a` FP64/Mixed/FP32 训练、`data_3` 测试精度与 5 档步长扫描 |
| **Stage 1–4 (上游基线与剖析)** | [exp2_inference_benchmarks.py](../scripts/exp2_inference_benchmarks.py) | [exp2_stage1_cpu_scaling.json](../logs/exp2_stage1_cpu_scaling.json), [exp2_gpu_vesin_baseline.json](../logs/exp2_gpu_vesin_baseline.json) | CPU 1–32 线程与 `close/spread` 亲和性；GPU 推理基线与 `torch.profiler` |
| **Opt2 (算子微基准)** | [exp3_tabulate_op_bench.py](../scripts/exp3_tabulate_op_bench.py) | [tabulate_op_baseline.json](../logs/tabulate_op_baseline.json), [tabulate_op_opt2.json](../logs/tabulate_op_opt2.json) | `tabulate_fusion_se_a` CPU/CUDA、FP64/FP32 前+反向微基准与校验和对比 |
| **Opt1 (nlist 消融)** | [exp4_ablation_opt1.py](../scripts/exp4_ablation_opt1.py) | [exp4_opt1_nlist_ablation.json](../logs/exp4_opt1_nlist_ablation.json) | `192 → 24,000` 原子消融、步长敏感性与 `pt_expt .pt2` 对比 |
| **Opt3 (幽灵去重消融)** | [exp5_ablation_opt3_vesin.py](../scripts/exp5_ablation_opt3_vesin.py) | [exp5_opt3_vesin_ablation.json](../logs/exp5_opt3_vesin_ablation.json) | 周期幽灵压缩比（8.2×–17.2×）、`.pt2` 与 `pt+vesin` 显存/时延消融 |
| **Opt1+2+3 (全链路压测)** | [exp6_combined_final_benchmark.py](../scripts/exp6_combined_final_benchmark.py) | [exp6_combined_final.json](../logs/exp6_combined_final.json) | 合并分支 GPU/CPU 扩展、`torch.profiler`、数值一致性与 `dp --pt test` 复核 |
| **CPU SIMD ISA 消融** | [exp7_cpu_isa_ablation.cpp](../scripts/exp7_cpu_isa_ablation.cpp) | [exp7_cpu_isa_ablation.json](../logs/exp7_cpu_isa_ablation.json) | SSE2 vs AVX2+FMA vs AVX-512（`-march=native`）在 16 核上的向量化消融 |
| **学术图表生成** | [plot_all_figures.py](../scripts/plot_all_figures.py) | `figures/fig01..fig06.png` | 从上述 JSON/TXT 自动生成全部 6 张 300-DPI 学术图表 |

在核心代码仓库的 `course-project` 分支下，只需执行：

```bash
cd ~/deepmd-project/deepmd-kit
git checkout course-project
/home/zhq/deepmd-project/run_in_dp3.sh bash course_project/reproduce.sh
```
