# 选题调研与方向论证记录

> 调研日期：2026-12-14  
> 课程依据：《计算机组成与体系结构》第 8 讲课程项目要求与评分细则（P90–P99）

## 1. 评分标准拆解

根据课程 PPT 第 97–99 页，评分构成如下（总分 110%，个人项目分封顶 100 分，1 人独立完成系数为 `1.0`）：

| 评分项 | 权重 | 核心要求与胜负手 |
| :--- | :---: | :--- |
| **优化效果** | 35% | 相对各自基线、统一测法；**明文不按题目难度加权** |
| **代码质量与可复现** | 30% | 一键构建/运行脚本、自动化正确性测试、清晰 README |
| **项目报告** | 25% | 背景、方法、数据、结果、深度体系结构分析 |
| **提交规范** | 10% | 双 Git 仓库（Fork 核心仓 + 资料仓）、规范 commit/PR、数据来源/版本/许可 |
| **PR 被上游合并** | **+10%** | 附上游 PR 链接与 Review 记录（直接决定冲刺满格的确定性） |

## 2. 20 个候选方向 GitHub 真实核查摘要

对 5 大类共 20 个候选题目进行了真实 GitHub 仓库、维护活跃度、PR 合并记录与本机硬件适配度（AMD Ryzen 9 7945HX 16c/32t + 16GB RAM + RTX 4060 8GB）的系统核查：

1. **排除“PR 合并几乎无望”的仓库**：
   - `hpcg-benchmark/hpcg`（SpMV）：自 2020 年进入冻结参考实现状态，外部 PR 几乎不合并。
   - `Wan-Video/Wan2.1`：团队已转向 Wan2.2，原仓积压 40+ Open PR 长期停滞；且 1.3B 在 8GB VRAM / 16GB RAM 处于 OOM 边缘。
   - `OpenCFD-IMECH/OpenCFD-{SCU,Comb,EC}`：属课题组代码发布镜像，外部 PR 合并记录接近 0；且 `OpenCFD-SCU` 为 FP64 DNS 求解器，在消费级 RTX 4060（FP64 1:64）上硬件错配且缺多卡环境。
   - `gromacs/gromacs`（GitHub 明确为只读镜像，开发在 GitLab/Gerrit）、`OpenFOAM/OpenFOAM-dev`（非标准 GitHub PR 工作流）、`scipy/scipy`（官方政策严禁核心 C++ 引入 OpenMP）。
2. **排除“本机硬件严重受限或依赖过重”的仓库**：
   - `AlphaFold / OpenFold`（`openfold-3` 要求 ≥32GB RAM + ≥32GB VRAM + 大体量基因库，仅 Linux）。
   - `Qwen-Image`（20B/7B + 多模态编码器内存足迹 ≥13GB，16GB RAM 宿主机严重换页；2.1 权重非商用）。
   - `ABACUS`（重型科学计算 MPI/ELPA/ScaLAPACK 依赖链，16GB 内存下大算例易 OOM，DFT 物理门槛高）。
   - 川大本校系列（`MCPSCU`、`MFPSCU`、`NeighborCal`、`msmpscu`）：`MFPSCU`/`NeighborCal` 公开搜索引擎未检索到明确仓库；`MCPSCU`/`msmpscu` 为 CUDA Fortran（`nvfortran` 仅支持 Linux），历史代码老化且社区外部 PR 极少。
3. **排除“模型权重/文档仓（无底层推理引擎代码）”**：
   - 直接 Fork `QwenLM/Qwen3`、`QwenLM/Qwen3-VL`、`OpenBMB/MiniCPM`、`FunAudioLLM/SenseVoice` 缺乏底层推理算子代码，无法提交硬核性能优化 PR。

## 3. 最终精选 Top 3 对比与决策

| 候选方向 | 真实上游仓库 | PPT 贴题度 | 优化效果与体系结构深度 | 本机复现性 | +10% PR 合并友好度 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 语音小模型 (SenseVoice) | `k2-fsa/sherpa-onnx` | 需说明以推理引擎为上游 | 极高（动态分桶+IoBinding+AVX-512） | 极佳 | 极高 |
| AI 推理与搜索 (KataGo) | `lightvector/KataGo` | 100% 字面对题 | 高（MCTS+CUDA Graph+AVX-512） | 极佳 | 中高（核心审查极严） |
| **深度学习势函数 (DeePMD-kit)** | **`deepmodeling/deepmd-kit`** | **100% 字面对题** | **极高（异构CPU/GPU + 1:64 FP64悬崖剖析 + 精度帕累托 + 查表压缩L2驻留 + 算子/图编译优化）** | **良好（WSL2+Conda+CUDA源码编）** | **极高（DeepModeling社区高频合并，已至 PR #6218，对学生极友好）** |

## 4. 最终选型结论

选定 **题目（五）：`deepmodeling/deepmd-kit`（1 人独立完成）**。核心理由：
- **100% 精确贴合 PPT 原题要求**（“小体系训练/推理，比较 CPU/GPU 与精度”），零口径争议；
- **计算机组成与体系结构研究价值极高**：本机 AMD Ryzen 9 7945HX（Zen 4 16 核，原生 AVX-512 FP64 实测持续峰值 966.6 GFLOP/s）与 NVIDIA RTX 4060 Laptop（Ada Lovelace `sm_89`，32 MiB L2 Cache，TF32 14.80 TFLOP/s 但 FP64 仅 222.7 GFLOP/s 的 1:64 限制）形成极具戏剧性与学术价值的 Roofline 对比；
- **社区高度活跃、PR 合并通道畅通**：克隆上游确认基线 HEAD 为 `9ae748f2`（PR `#6210`，2026-12），持续高频合并 `perf(pt)`、`perf(pt-expt)`、`perf(train)`、`fix(...)` 类 PR，具备扎实冲击 +10% 加分的现实条件。
