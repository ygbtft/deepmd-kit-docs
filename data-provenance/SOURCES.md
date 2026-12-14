# 原始代码、数据与模型来源清单（Data & Code Provenance）

> 严格满足课程提交规范要求：所有代码、输入数据、预训练/训练配置均标明准确出处、版本/Commit 与开源许可协议。

## 1. 核心上游软件仓库

| 项目 | 详情 |
| :--- | :--- |
| **仓库名称** | `deepmodeling/deepmd-kit` |
| **官方 URL** | <https://github.com/deepmodeling/deepmd-kit> |
| **基线 Commit** | `9ae748f204e05bc5c7336667c441e8724e4c70a7`（短哈希 `9ae748f2`，2026-12-14 克隆自 `upstream/master`） |
| **开源许可** | **LGPL-3.0-or-later**（见上游仓库 `LICENSE` 文件） |
| **主要引用文献** | J. Zeng et al., *DeePMD-kit v3: A Multiple-Backend Framework for Machine Learning Potentials*, J. Chem. Theory Comput. 2025, 21(9), 4375–4385 (arXiv:2502.19161) |

## 2. 实验算例与原始输入数据集

| 数据集/算例 | 仓库内路径 | 物理体系与规模 | 原始学术出处 | 许可协议 |
| :--- | :--- | :--- | :--- | :--- |
| **液态水标准数据集 (`water`)** | `examples/water/data/{data_0,data_1,data_2,data_3}` | 64 个 $\text{H}_2\text{O}$ 分子（192 原子/帧：64 O + 128 H），周期性边界条件，含坐标、晶胞、能量、原子力、维里标签 | 随 `deepmodeling/deepmd-kit` 官方仓库分发（AIMD PBE0-TS 液态水演示子集；方法源自 L. Zhang et al., *Phys. Rev. Lett.* 2018, 120, 143001 & *NeurIPS* 2018） | LGPL-3.0-or-later（随仓库分发） |
| **DeepPot-SE (`se_e2_a`) 配置** | `examples/water/se_e2_a/input_torch.json`（及 `se_e2_a_mixed_prec`） | `rcut=6.0 Å`, `rcut_smth=0.5 Å`, `sel=[46, 92]`, Embedding `[25, 50, 100]`, Fitting `[240, 240, 240]` | `deepmodeling/deepmd-kit`（基线 `9ae748f2`）；压缩查表方法源自 D. Lu et al., *J. Chem. Theory Comput.* 2022, 18(9), 5559–5567 | LGPL-3.0-or-later |
| **DPA-2 / 现代描述符对照配置** | `examples/water/dpa2/` | 同液态水体系，基于注意力与消息传递的现代原子势架构 | `deepmodeling/deepmd-kit`（基线 `9ae748f2`） | LGPL-3.0-or-later |
| **周期性扩胞压力测试集** | 由 `examples/water/data/data_3` 首帧经整数周期晶格复制生成（$1^3$–$5^3$，192 至 24,000 原子） | 严格保持液态水真实密度与局部化学环境，仅扩展体系原子数用于测试 SM/L2/显存饱和曲线 | 衍生自官方 `examples/water/data/data_3`（生成脚本公开存放于核心仓库与本仓库，100% 确定性可复现） | 同上游 LGPL-3.0-or-later |

## 3. 硬件标定基准工具来源

| 工具/基准 | 用途 | 出处与许可 |
| :--- | :--- | :--- |
| **STREAM Triad（C/OpenMP 微基准）** | 实测 AMD Ryzen 9 7945HX 主存持续带宽（GB/s），构建 CPU Roofline 带宽斜坡 | 算法源自 John D. McCalpin STREAM Benchmark（标准自由许可） |
| **PyTorch / CUDA 显存带宽与计算标定脚本** | 实测 NVIDIA RTX 4060 Laptop GDDR6 有效带宽、24 MB L2 带宽、FP64/FP32/TF32 GEMM 实测算力屋顶 | 本项目自研可复现脚本（MIT License） |

## 4. 关键依赖版本锁定（环境建成后自动更新精确版本号）

> 待 Conda `dp3-pt` 环境与 DeePMD-kit 源码构建完成后，将把 `pip freeze`、`nvcc --version`、`g++ --version`、`nvidia-smi` 完整输出归档至 `logs/env_manifest.txt` 并在此处登记精确版本。
