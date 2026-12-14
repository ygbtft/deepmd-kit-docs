# DeePMD-kit v3 体系结构性能优化与上游贡献 — 课程项目资料仓库

> 四川大学网络空间安全学院《计算机组成与体系结构》课程设计（独立完成，1 人组）

## 仓库定位（双仓库管理规范）

本项目严格遵循课程“两个 Git 仓库”管理规范：

1. **核心仓库（Code & Upstream PR Repo）**：Fork 自 [`deepmodeling/deepmd-kit`](https://github.com/deepmodeling/deepmd-kit)（基线提交 `9ae748f2`），存放源码优化、一键复现脚本、基准测试套件、单元测试以及向上游提交的 Pull Request 分支。
2. **资料仓库（本仓库，Docs & Provenance Repo）**：存放选题调研、体系结构建模分析、环境搭建记录、原始数据来源与许可清单、实验原始日志、论文级图表、项目报告 PDF 与答辩 PPT。

## 目录结构

```text
deepmd-kit-docs/
├── README.md                        # 本文件：项目总览与导航
├── LICENSE                          # 本资料仓库开源许可（MIT + 第三方声明）
├── data-provenance/
│   └── SOURCES.md                   # 原始代码、算例数据集、论文出处、精确版本与许可
├── docs/
│   ├── 01-topic-selection.md        # 20个候选方向GitHub联网调研与选型论证
│   ├── 02-architecture-analysis.md  # DeePMD-kit v3计算流水线与Zen4/RTX4060 Roofline建模
│   ├── 03-environment-setup.md      # 本地硬件清单与WSL2源码编译完整复现手册
│   ├── 04-upstream-pr-log.md        # 上游PR切入点分析、PR链接与Review记录归档
│   └── discussions/                 # 实验决策记录、瓶颈定位笔记与排错日志
├── logs/                            # 实验原始测量数据（JSON/CSV/终端日志）
├── figures/                         # 论文级可视化图表（Roofline、扩展性、帕累托前沿等）
├── report/                          # 项目报告源码与最终导出 PDF
└── slides/                          # 答辩演示文稿 PPTX / PDF
```

## 实验平台硬件摘要

| 组件 | 规格 | 关键体系结构特征 |
| :--- | :--- | :--- |
| **CPU** | AMD Ryzen 9 7945HX | Zen 4，16 物理核 / 32 逻辑线程（双 CCD），L1d 512 KiB / L2 16 MiB / L3 32+32 MiB，**完整 AVX-512（含 FMA/BF16/VNNI）** |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop | Ada Lovelace（AD107, `sm_89`），8 GB GDDR6 VRAM，**24 MB L2 Cache**，FP32/TF32 强，**FP64 仅 1:64** |
| **内存与系统** | 16 GB RAM / Windows 11 + WSL2 Ubuntu 24.04.2 LTS | GCC 13.3.0，NVIDIA Driver 617.71（CUDA UMD 13.4），Miniconda 独立源码编译环境 |

## 项目进展

- [x] 完成 20 个候选方向真实 GitHub 仓库调研与选型确认（选定 `deepmodeling/deepmd-kit`）
- [x] 探测本机硬件与 WSL2 GPU 直通环境，初始化双仓库
- [ ] 完成 DeePMD-kit v3（PyTorch + CUDA 定制算子）源码构建
- [ ] 完成硬件 Roofline 标定、官方基线复现与全栈热点剖析
- [ ] 完成 CPU（AVX-512 / OpenMP / CCD 亲和）+ GPU（精度帕累托 / `dp compress` L2 驻留 / `torch.compile` / 底层源码算子）多层次优化
- [ ] 向上游 `deepmodeling/deepmd-kit` 提交高质量 PR 并跟进 Review
- [ ] 完成全量自动化复现测试、项目报告 PDF 与答辩 PPT
