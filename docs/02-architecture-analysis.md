# DeePMD-kit v3 计算流水线与目标硬件 Roofline 体系结构分析

## 1. 目标单机硬件 Roofline 标定（实测数据）

### 1.1 CPU 侧：AMD Ryzen 9 7945HX（Zen 4，16 物理核 / 32 线程，双 CCD）

通过自主编写的可复现微基准 [bench_cpu_roofline.cpp](../scripts/bench_cpu_roofline.cpp)（`g++ 13.3 -O3 -fopenmp -march=native -mprefer-vector-width=512`，`OMP_PROC_BIND=close OMP_PLACES=cores`，原始日志见 [cpu_roofline.txt](../logs/cpu_roofline.txt)），在 WSL2 Ubuntu 24.04 上测得本机 CPU 真实硬件天花板：

| 层次 / 指标 | 实测值 | 体系结构解读 |
| :--- | :---: | :--- |
| **持续 FP64 峰值（1 核 / 16 核）** | **82.45 / 966.62 GFLOP/s** | Zen 4 双 256-bit FMA 双泵执行 AVX-512，16 核持续接近 **1.0 TFLOPS FP64** |
| **持续 FP32 峰值（1 核 / 16 核）** | **175.23 / 1,468.22 GFLOP/s** | 16 核持续 **1.47 TFLOPS FP32** |
| **L2 Cache 持续带宽（8 MiB 工作集）** | **1,009.34 GB/s** | 每核 1 MiB 私有 L2，16 核合计突破 **1 TB/s** |
| **L3 Cache 持续带宽（24–48 MiB）** | **843.39 → 744.51 GB/s** | 双 CCD 共享 64 MiB L3（32+32 MiB），48 MiB 仍高命中 |
| **DRAM 主存持续带宽（STREAM Triad, 768 MiB）** | **23.73 GB/s（4 核饱和）** | 单通道 DDR5 控制器在 4 线程即饱和；96 MiB 起跌出 L3 出现 **~42.5× 带宽悬崖** |
| **CPU FP64 Roofline 脊点（DRAM / L3）** | **40.7 / 1.30 FLOP/Byte** | 任何未驻留 L2/L3 且算术强度 <40 的双精度算子在 CPU 上均强受限于主存带宽 |

### 1.2 GPU 侧：NVIDIA GeForce RTX 4060 Laptop（Ada Lovelace AD107, `sm_89`）

通过 [bench_gpu_roofline.py](../scripts/bench_gpu_roofline.py)（PyTorch `2.13.0+cu126`，原始日志见 [gpu_roofline.txt](../logs/gpu_roofline.txt)）实测本机 RTX 4060 Laptop 真实硬件天花板：

| 层次 / 指标 | 实测值 | 体系结构解读 |
| :--- | :---: | :--- |
| **SM / 显存 / L2 Cache** | 24 SM，8.00 GiB GDDR6，**32.0 MiB 超大 L2 Cache** | Ada 架构 32 MiB L2 使压缩态五次多项式查找表（~1–16 MB）可**整体常驻 L2 缓存** |
| **L2 Cache 持续带宽（24 MiB 工作集）** | **1,000.14 GB/s** | 突破 **1 TB/s**，与 36 MiB（199.35 GB/s）之间存在 **5.0× L2→GDDR6 带宽悬崖** |
| **GDDR6 显存持续带宽（384 MiB）** | **212.65 GB/s** | 约为本机单通道 DDR5（23.73 GB/s）的 **8.96×** |
| **持续 FP64 峰值（IEEE）** | **222.69 GFLOP/s（0.223 TFLOP/s）** | **核心发现**：受消费级 1:64 限制，RTX 4060 实测 FP64 算力仅为同机 16 核 Zen 4 CPU（**966.62 GFLOP/s**）的 **23.0%（慢 4.34×）**！ |
| **持续 FP32 峰值（IEEE / TF32 Tensor）** | **7.673 / 14.796 TFLOP/s** | 分别是本机 GPU FP64 的 **34.5× / 66.4×**，是 16 核 CPU FP32 的 **5.23× / 10.08×** |
| **持续 FP16 / BF16 Tensor Core 峰值** | **30.723 / 31.203 TFLOP/s** | 混合精度/半精度算力超过 GPU FP64 的 **138×** |
| **GPU Roofline 脊点（GDDR6）** | **FP64: 1.05 FLOP/B**；FP32: 36.1 / TF32: 69.6 FLOP/B | FP64 脊点低至 **1.05 FLOP/B**，导致默认 FP64 下几乎所有非平凡算子都在 GPU 撞死在 FP64 算力屋顶 |

---

## 2. DeePMD-kit v3 核心计算流水线与源码级热点诊断

以经典 DeepPot-SE（`se_e2_a`，水体系 192 原子，`sel=[46, 92]`，`neuron=[25, 50, 100]`，`fitting=[240, 240, 240]`）为例，单步能量 + 原子力 + 维里推理分为四个核心阶段：

1. **Stage A — 邻居表构建与格式化（`nlist` / `fmt_nlist`）**：周期镜像扩展与按类型排序填充至固定 `N_sel=138`。极低算术强度（Memory Latency / Branch Bound）。
2. **Stage B — 环境矩阵与描述符（`prod_env_mat_a` + Embedding Net / `tabulate_fusion_se_a`）**：
   - 未压缩态：对所有 `N_atoms × 138` 邻居对执行 3 层 Embedding MLP，占总 FLOPs 与中间激活显存的 **60%–80%**。
   - 压缩态（`dp compress`）：将 Embedding Net 离散为双步长分段五次多项式查找表，并与 $G^T R$ 归约融合入 `tabulate_fusion_se_a`（`source/lib/src/tabulate.cc` / `source/lib/src/gpu/tabulate.cu`，经 `source/op/pt/tabulate_multi_device.cc` 供 PyTorch 后端调用）。
3. **Stage C — 拟合网络（Fitting Net）**：`[1600→240→240→240→1]` 残差 MLP，仅按 `N_atoms` 批处理，压缩后跃升为主要稠密 GEMM 热点。
4. **Stage D — 力与维里反向传播（`prod_force_a` / `prod_virial_a` 或 `torch.autograd.grad`）**：反向映射至原子坐标；PyTorch Eager 小体系下受 Python 调度与细粒度 kernel launch gap 显著拖累。

## 3. 源码审计发现的真实可优化微架构瓶颈（拟作 Stage 5 与上游 PR 靶点）

对基线提交 `9ae748f2` 的 C++/CUDA 源码审计发现以下直接、可量化、数值等价的底层瓶颈：

1. **`source/lib/src/tabulate.cc` & `source/lib/src/gpu/tabulate.cu`（`#5601` 引入的热路径算力浪费）**：
   - `extrapolated_polynomial5` 在所有正常区间内样本（`extrapolate_delta == 0`，占比 >99.99%）仍无条件计算 `polynomial5_grad`（额外 8 次浮点乘/FMA），白白消耗约 **45%–55%** 的多项式算力！由于 `extrapolate_delta` 对 GPU 整个 Block 一致（**0% Warp Divergence**）且对 CPU 内层 `kk` 循环不变量，跳过零增量梯度计算是 **100% 数值等价**的高收益优化。
   - **CPU 侧 `tabulate.cc`**：单线程 `memset` 位于 `#pragma omp parallel for` 之前（破坏 NUMA/CCD first-touch 且多一次全量写回）；内层 `kk` 循环存在 `unloop` / `enable_se_atten` 分支与未加 `__restrict__` 的内存别名障碍；`tabulate_fusion_se_a_grad_cpu_impl` 将 4 个标量累加器 `dy_dem[em_base + mm]` 写在 `kk` 循环内的全局内存上而非寄存器中，阻碍 AVX-512 向量化。
   - **GPU 侧 `gpu/tabulate.cu`**：`load_polynomial_params` 采用 6 次标量 load 而非 3 次向量化只读缓存 load（`__ldg` + `float2`/`double2`，因 `6*idx` 恒为偶数天然 8/16 字节对齐）；内层 `MTILE` 循环重复执行 `(nnei - breakpoint)` 整型转浮点乘法。
2. **`source/lib/src/prod_env_mat.cc` & `env_mat.cc`（多线程堆分配竞争）**：
   - `#pragma omp for` 逐原子循环内部反复构造/析构 4 个 `std::vector`（外加 2 个死变量 `d_em_r`/`d_em_r_deriv`），在 16 线程并发时造成严重堆分配器锁竞争与多余拷贝；`env_mat.cc` 进一步为每个邻居堆分配 3 元素 `std::vector<double>` 且重复执行可复用 `inr`/`inr2` 的浮点除法。
3. **系统级 NUMA/亲和性机会（上游 Open Issue `#6092`）**：
   - 与课程第 8 讲《UMA/NUMA 与亲和性调度》完全呼应，可作为独立上游 PR 备选。
