# 面向现代异构微架构的 DeePMD-kit v3 深度性能优化与体系结构分析（资料仓库）

> **四川大学网络空间安全学院《计算机组成与体系结构》课程设计**  
> 选题方向 (5) 机器学习势能面 · 独立完成（1 人组，个人贡献系数 `1.0`） · 2026 年 12 月  
> **核心代码 Fork 仓库**：<https://github.com/ygbtft/deepmd-kit> · **本资料仓库**：<https://github.com/ygbtft/deepmd-kit-docs>

---

## 1. 核心成果速览（全部源自本机实测日志，100% 可复现）

| 指标维度 | 上游基线 (`9ae748f2`) | 优化后 (`Opt1+2+3`) | 实测提升 | 对应日志 |
| :--- | ---: | ---: | ---: | :--- |
| **端到端单原子提速（峰值）** | 2,058.13 μs/atom (1核 CPU FP64) | **3.476 μs/atom** (12k GPU FP32+TF32) | **592.1×** | `logs/exp6_combined_final.json` |
| **GPU 5,184 原子推理 (`vesin`)** | 434.98 ms / 5,980.0 MB | **19.13 ms / 322.7 MB** | **22.74× 快 · 18.53× 省显存** | `logs/exp6_combined_final.json` |
| **GPU 12,288 原子推理 (8 GB)** | CUDA OOM (>27 GB) | **42.72 ms / 723.1 MB (287.7 kat/s)** | **突破 8 GB 显存墙** | `logs/exp6_combined_final.json` |
| **GPU 24,000 原子超胞 (8 GB)** | CUDA OOM | **91.65 ms / 1,383.1 MB (261.9 kat/s)** | **稳定扩展至 2.4 万原子** | `logs/exp6_combined_final.json` |
| **GPU FP64 无损压缩 (5,184 at)** | 629.75 ms / 5,995.0 MB | **202.73 ms / 562.9 MB** | **3.11× 快 · 10.65× 省显存** | `logs/exp6_combined_final.json` |
| **纯 CPU 端到端 (1,536 at, 8核)** | 608.32 ms (`fp32_comp`) | **46.20 ms** (`OMP_PROC_BIND=close`) | **13.17×** (`fp64_comp` **8.49×**) | `logs/exp6_combined_final.json` |
| **C++/CUDA `tabulate` 核函数** | 28 组前/反向核基准 | **28/28 核全正向加速、零回退** | CUDA FP64 **1.43×** (前向 **1.62×**) · CPU AVX-512/AVX2 **2.70×–2.86×** (前向 **3.51×**) | `logs/tabulate_op_opt2.json`, `logs/exp7_cpu_isa_ablation.json` |
| **未改动 `.pt2` + Opt3 去重** | 460.75 ms / 6,000 MB (5,184 at) | **66.04 ms / 2,546 MB** (12k 解锁) | **6.98×**（幽灵数压缩 **8.17×–17.23×**） | `logs/exp5_opt3_vesin_ablation.json` |
| **精度与自动化测试零回归** | `data_3` (40 帧) 基线 RMSE | FP64 `|ΔE/at|=0`, `max|ΔF|=1.33e-15` | **5 套 C++ GTest + 222 项 pytest 100% PASS, `ruff` 0 告警** | `logs/exp6_combined_final.json` |

---

## 2. 双仓库分离与上游 PR 分支架构

本项目严格遵循课程**“两个 Git 仓库（核心代码 Fork 仓库 + 资料日志仓库）”**及 Conventional Commits 工程规范：

### 2.1 仓库一：核心代码 Fork 仓库（[`ygbtft/deepmd-kit`](https://github.com/ygbtft/deepmd-kit)）
基于上游 [`deepmodeling/deepmd-kit`](https://github.com/deepmodeling/deepmd-kit) `master` @ `9ae748f200b718681475da38aea924f68ffd03ab`（`v3.2.2.dev20+g9ae748f20`，LGPL-3.0，无 CLA/DCO）：

| 分支名称 | Commit SHA | 上游 PR 链接与定位摘要 | 自动化测试 |
| :--- | :--- | :--- | :--- |
| [**`perf/nlist-distinguish-types-gather`**](https://github.com/ygbtft/deepmd-kit/tree/perf/nlist-distinguish-types-gather) | `21eebcd8` | 🏆 [**PR #6243**](https://github.com/deepmodeling/deepmd-kit/pull/6243)（**已正式 MERGED 合入上游 `master`！** 2026-12-20 by `@OutisLi`，**59/59 CI 全绿**）：全四后端 (`pt`/`dpmodel`/`pd`/`jax`) 将 $O(N_{\text{loc}}\cdot N_{\text{all}})$ `tile` 显存炸弹重构为 $O(N_{\text{loc}}\cdot N_{\text{nei}})$ 展平 2D gather（5,184 at **20.41×** 提速、**17.79×** 降显存） | `pytest` + `ruff` 全绿；四后端共享用例与隔离守卫；**59/59 GitHub Actions CI 全绿并已合入主干** |
| [**`perf/vesin-deduplicate-ghosts`**](https://github.com/ygbtft/deepmd-kit/tree/perf/vesin-deduplicate-ghosts) | `235f4a30` | [**PR #6244**](https://github.com/deepmodeling/deepmd-kit/pull/6244)（**已获 `@njzjz` & `@njzjz-bot` 双 Approved**）：`VesinNeighborList` 63-bit 1D 位打包键 + 单次 D2H 同步去重周期幽灵 `(j, s)`，并按 `@OutisLi` 意见收窄 CPU 门控（`nghost < 256` 或 `nghost <= nloc`），彻底消除 128 零重复双原子回退，致密水体系保持 **3.5×–5.7×**（CPU eager）/ **6.98×**（`.pt2`）提速 | `pytest`: **123 passed (CUDA) + 60 passed (CPU)** · `ruff` 0 告警 |
| [**`perf/tabulate-cpu-gpu-kernels`**](https://github.com/ygbtft/deepmd-kit/tree/perf/tabulate-cpu-gpu-kernels) | `73b24320` | 🎉 [**PR #6245**](https://github.com/deepmodeling/deepmd-kit/pull/6245)（**已获 `@njzjz` & `@njzjz-bot` 双 Approved，59/59 CI 全绿 `clean`！**）：CPU 便携式 `DEEPMD_RESTRICT` + OpenMP 4.0+ `_OPENMP >= 201307` MSVC 守卫 + 零外推跳过 + 首触并行清零 + `V=4/8` 64B 对齐 SoA SIMD；GPU 零外推 + FP64 Horner-Briot-Ruffini 9-FMA + Warp `__ballot_sync` 哨兵扫描（28/28 核零回退） | **5 套 C++ GTest (43/43) + 65 项 pytest 全过** · **59/59 GitHub Actions CI 全绿（含 Windows MSVC + CUDA）** |
| [**`course-project`**](https://github.com/ygbtft/deepmd-kit/tree/course-project) | `a1c3ae8e` | 零冲突合并上述 3 个最新分支（含全部审稿与 CI 卡点修复），并内置 `course_project/{README.md, run_tests.sh, reproduce.sh}` 一键验证与复现套件 | 全套合并零冲突、`run_tests.sh` 实跑全绿 |

> 三份可直接复制到 GitHub 的完整 PR 标题、正文、实测数据表与推送记录见 [docs/04-upstream-pr-packages.md](docs/04-upstream-pr-packages.md)。

### 2.2 仓库二：资料、数据溯源、日志与报告仓库（[`ygbtft/deepmd-kit-docs`](https://github.com/ygbtft/deepmd-kit-docs)）

```text
deepmd-kit-docs/
├── README.md                                  # 本文件：项目总览、实测榜单与全仓库导航
├── LICENSE                                    # MIT 许可与第三方开源组件声明
├── data-provenance/
│   └── SOURCES.md                             # 上游代码基线、液态水数据集出处、锁定版本与开源协议溯源
├── docs/
│   ├── 01-topic-selection.md                  # 20 个候选方向 GitHub 联网调研与选型论证
│   ├── 02-architecture-analysis.md            # DeePMD-kit v3 流水线剖析与 Zen 4 / RTX 4060 Roofline 建模
│   ├── 03-environment-setup.md                # 异构硬件清单、WSL2 Conda/CUDA 源码编译与一键复现手册
│   └── 04-upstream-pr-packages.md             # 3 个独立上游 PR 提交包（标题/正文/基准表/推送指南）
├── scripts/
│   ├── bench_cpu_roofline.cpp                 # 自编 Zen 4 多级缓存带宽与 FP64/FP32 算力 Roofline 微基准
│   ├── bench_gpu_roofline.py                  # 自编 RTX 4060 L2/GDDR6 带宽与 FP64/FP32/TF32/BF16 微基准
│   ├── build_dp.sh / run_in_dp3.sh            # 自动化增量 CUDA 构建与环境隔离执行脚本
│   ├── exp1_train_and_accuracy.py             # Stage 1: 统一模型训练 (FP64/Mixed/FP32/.pt2) 与 data_3 精度评估
│   ├── exp2_inference_benchmarks.py           # Stage 2: CPU 多核/双CCD/SMT 扩展与 GPU 原生/vesin 基线
│   ├── exp3_tabulate_op_bench.py              # Stage 3: Branch 2 算子级 28 核函数细粒度基准与精度校核
│   ├── exp4_ablation_opt1.py                  # Stage 4: Branch 1 显存墙消除消融实验
│   ├── exp5_ablation_opt3_vesin.py            # Stage 5: Branch 3 幽灵原子去重与 .pt2 加速消融实验
│   ├── exp6_combined_final_benchmark.py       # Stage 6: 三分支合并终测、torch.profiler 对照与零回归验证
│   ├── exp7_cpu_isa_ablation.cpp              # Stage 7: SSE2 / AVX2+FMA / AVX-512 指令集向量化消融
│   ├── plot_all_figures.py                    # 从 logs/ 原始 JSON/TXT 全自动生成 6 张 300-DPI 论文图表
│   └── build_defense_pptx.py                  # 全自动生成 12 页 16:9 宽屏答辩演示文稿 (含演讲者备注)
├── logs/                                      # 13 份完整实测原始日志（与报告和图表数据 1:1 严格对应）
├── figures/
│   ├── fig00_system_architecture_dataflow.png # 图 1: 系统结构与三层正交源码优化数据流总览图
│   ├── fig01_dual_roofline.png                # 图 2: CPU+GPU 多级带宽悬崖扫描与异构 Roofline 性能模型
│   ├── fig02_cpu_scaling_affinity.png         # 图 3: CPU 多核/双CCD/亲和性/SMT 扩展与 Zen 4 SIMD 消融
│   ├── fig03_kernel_opt2_ablation.png         # 图 4: Branch 2 28 核函数全覆盖零回退消融与 GPU v1→v3 演进
│   ├── fig04_supercell_scaling_vram.png       # 图 5: 192→24,000 原子扩展曲线、8 GB 显存突破与 Opt3 去重倍率
│   ├── fig05_optimization_ladder_profiler.png # 图 6: 六阶段 592.1× 优化阶梯与 5,184 at torch.profiler 对照
│   └── fig06_precision_accuracy_pareto.png    # 图 7: 数值精度–吞吐帕累托前沿与压缩步长 L2 驻留敏感性
├── report/
│   ├── DeePMD_课程项目报告.docx               # 最终交付（官方模板 Word 源稿，六章固定结构，含全部 7 张 300-DPI 图）
│   ├── DeePMD_课程项目报告.pdf                # 最终交付（官方模板导出 PDF 附件，与 Word 像素一致）
│   ├── DeePMD_Arch_Opt_Report.html            # 学术长版排版源码（HTML/CSS）
│   └── DeePMD_Arch_Opt_Report.pdf             # 学术长版 PDF 参考稿
└── slides/
    └── DeePMD_Arch_Opt_Defense.pptx           # 最终交付：12 页 16:9 宽屏答辩 PPTX（含全部演讲者备注）
```

---

## 3. 实测硬件平台摘要（Roofline 标定结果）

| 平台 | 核心微架构规格 | 实测缓存 / 主存带宽 | 实测持续计算算力 | FP64 脊点 (OI) |
| :--- | :--- | :--- | :--- | :--- |
| **CPU**: AMD Ryzen 9 7945HX | Zen 4, 16c/32t (2×8c CCD), L1d 512 KiB, L2 16 MiB, L3 64 MiB, AVX-512 | L2: **1,009.3 GB/s** · L3: **843.4 GB/s** · DDR5(单通道): **23.73 GB/s** (42.5× 悬崖) | FP64: **966.62 GFLOP/s** · FP32: **1,468.22 GFLOP/s** | 40.7 FLOP/B (L3 内 1.30) |
| **GPU**: NVIDIA RTX 4060 Laptop | Ada Lovelace (`sm_89`), 24 SM, **32.0 MiB L2**, 8.00 GiB GDDR6 | L2 (24 MiB): **1,000.14 GB/s** · GDDR6: **212.65 GB/s** (5.0× 悬崖) | FP64: **222.69 GFLOP/s** (1:64 倒挂，慢于同机 CPU **4.34×**) · FP32: **7.67 T** · TF32: **14.80 T** · BF16: **31.20 T** | **1.05 FLOP/B** |

---

## 4. 一键测试与复现指南

完整环境搭建细节参见 [docs/03-environment-setup.md](docs/03-environment-setup.md)；在已安装 Conda `dp3-pt` 环境的 WSL2 终端中可直接运行：

```bash
# 1. 进入核心代码仓库的 course-project 分支并运行全套自动化测试（ruff + 222 项 pytest + 5 套 C++ GTest）
cd ~/deepmd-project/deepmd-kit
git checkout course-project
bash course_project/run_tests.sh

# 2. 运行端到端合并基准与零回归验证（含 192→24,000 原子扩展与 dp --pt test）
bash course_project/reproduce.sh

# 3. 从原始 logs/ 重新生成全部 6 张 300-DPI 论文级图表
/home/zhq/deepmd-project/run_in_dp3.sh python /mnt/d/cxdownload/计组/课程项目/deepmd-kit-docs/scripts/plot_all_figures.py
```

---

## 5. 完成清单

- [x] **Stage 0**：20 个候选方向真实 GitHub 仓库调研与选型论证（选定 `deepmodeling/deepmd-kit`）
- [x] **Stage 1**：WSL2 CUDA 12.6 + PyTorch 2.13 定制算子源码构建，双平台实测 Roofline 硬件标定
- [x] **Stage 2**：官方基线模型训练（FP64/Mixed/FP32/`.pt2`）、CPU 多核/双 CCD/SMT 剖析与 `torch.profiler` 热点定位
- [x] **Stage 3–5**：实现并全量验证 3 个独立、零冲突上游优化分支（Opt1 全四后端内存墙、Opt2 C++/CUDA 核函数微架构、Opt3 63-bit 幽灵原子去重）
- [x] **Stage 6–7**：三分支合并终测（592.1× 单原子提速、24k 原子突破 8 GB 显存墙）、Zen 4 ISA 向量化消融、零精度回归验证
- [x] **交付件与上游准备**：6 张 300-DPI 论文级图表、8 页 A4 项目报告 PDF、12 页答辩 PPTX、3 份完整上游 PR 提交包、双仓库全量审计
