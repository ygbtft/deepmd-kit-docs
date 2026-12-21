# 上游开源社区贡献（Pull Request）提交包与审稿追踪

本项目严格遵循 `deepmodeling/deepmd-kit` 的开源贡献规范（LGPL-3.0 协议、无需 CLA/DCO、Conventional Commits、`ruff check` / `ruff format`、零数值回归、完整单测与可复现基准），将三项互不冲突的体系结构性能优化拆分为 **3 个独立、高内聚、零冲突的 Git 分支**（全部基于 `upstream/master` @ `9ae748f200b718681475da38aea924f68ffd03ab` 切出，并已核查全部 82 个在途 PR 无任何重叠）。

> **合入优先级策略（冲刺 +10% 上游合入加分）**：
> - **PR #1 (`perf/nlist-distinguish-types-gather`)**：改动最小（核心逻辑仅 ~10 行 × 4 后端）、收益极端夸张（**20.41× 加速、17.8× 显存降低**）、覆盖全四后端并附带防 OOM 单测，**合入概率最高，强烈建议优先提交！**
> - **PR #2 (`perf/vesin-deduplicate-ghosts`)**：纯 Python/PyTorch 改动（仅 1 个核心文件 + 3 项单测）、134/134 测试全过，**8.2×–17.2× 幽灵原子去重、`.pt2` 直接加速 6.98×**，审稿极快！
> - **PR #3 (`perf/tabulate-cpu-gpu-kernels`)**：C++/CUDA 底层核函数深度优化（CPU 最高 **2.86×**、CUDA FP64 **1.62× 前向 / 1.43× 总提速**、28/28 核函数零回退、5 套 C++ GoogleTest + 65 项 Python 测试全过），作为体系结构技术深度的核心加分 PR。

---

## PR #1（最高优先级）：Eliminate $O(N_{\text{loc}} \cdot N_{\text{all}})$ `atype` tiling in `nlist_distinguish_types`

- **上游 PR**：[**#6243**](https://github.com/deepmodeling/deepmd-kit/pull/6243)
- **分支**：[`perf/nlist-distinguish-types-gather`](https://github.com/ygbtft/deepmd-kit/tree/perf/nlist-distinguish-types-gather)（合入 commit `21eebcd8`）
- **状态**：🏆 **已正式 MERGED 合入上游 `deepmodeling/deepmd-kit` 主分支 `master`！**（2026-12-20 16:43 CST 由 `@OutisLi` 批准并合并；此前已获 `@njzjz`、`@njzjz-bot`、`@OutisLi` 三方 Approved 及 59/59 GitHub Actions CI 全绿）
- **PR Title**：
  ```text
  perf(nlist): eliminate O(nloc * nall) atype tiling in nlist_distinguish_types
  ```
- **PR Body（可直接复制到 GitHub PR 描述栏）**：

## Summary
`nlist_distinguish_types` currently expands `atype` from `[nframes, nall]` to `[nframes, nloc, nall]` via `tile` before gathering neighbor types:

```python
tmp_atype = torch.tile(atype.unsqueeze(1), [1, nloc, 1])  # O(nloc * nall) memory!
tmp_atype = torch.gather(tmp_atype, 2, nlist_mask)
```

For large supercells (especially with `vesin` neighbor lists where `nall` can reach $10^5$), this materializes a multi-gigabyte temporary tensor (e.g., **5.92 GB** at 5,184 water atoms and **>27 GB OOM** at 12,288 atoms on an 8 GB GPU), even though only `nloc * nnei` entries are gathered.

This PR replaces the `tile + 3D gather` with a flattened `O(nloc * nnei)` gather across all 4 backends (`pt`, `dpmodel`, `pd`, `jax`):

```python
tmp_atype = torch.gather(
    atype, 1, nlist_mask.reshape(nframes, nloc * nnei)
).reshape(nframes, nloc, nnei)
```

- Preserves exact numerical and TorchScript (`torch.jit.script`) compatibility.
- Reduces peak temporary memory from $O(N_{\text{frames}} \cdot N_{\text{loc}} \cdot N_{\text{all}})$ to $O(N_{\text{frames}} \cdot N_{\text{loc}} \cdot N_{\text{nei}})$.
- Adds unit tests across `dpmodel` and `pt` covering edge cases, empty dimensions, `torch.jit.script`, and a large `nall=200,000` regression test that would previously allocate ~1.6 GB.

## Benchmarks (NVIDIA RTX 4060 Laptop 8 GB, Water `se_e2_a` FP32 Compressed, `vesin`)

| Atoms (`nloc`) | Upstream Latency | PR Latency | Speedup | Upstream Peak VRAM | PR Peak VRAM | VRAM Reduction |
|---:|---:|---:|---:|---:|---:|---:|
| 1,536 | 19.78 ms | **11.04 ms** | **1.79×** | 763.7 MB | **123.8 MB** | **6.17×** |
| 5,184 | 434.98 ms | **21.31 ms** | **20.41×** | 5,980.0 MB | **336.2 MB** | **17.79×** |
| 12,288 | CUDA OOM | **43.71 ms** | Unlocked | OOM (>8 GB) | **747.5 MB** | Unlocked |
| 24,000 | CUDA OOM | **94.59 ms** | Unlocked | OOM (>8 GB) | **1,414.5 MB** | Unlocked |

## Verification
- `ruff format --check` & `ruff check`: 0 errors.
- `pytest source/tests/common/dpmodel/test_nlist.py source/tests/pt/model/test_nlist.py`: **23 passed, 0 failed**.
- End-to-end `dp --pt test` on `examples/water/data/data_3` (`-n 40`): FP64 Energy RMSE/atom `3.231642e-03 eV`, Force RMSE `2.672358e-01 eV/Å` (identical to 7 significant digits; `|ΔE/atom| = 0.00`, `max|ΔF| = 1.33e-15`).
```

---

## PR #2（高性价比、审稿极快）：Deduplicate periodic `(j, shift)` ghost atoms in `VesinNeighborList`

- **上游 PR**：[**#6244**](https://github.com/deepmodeling/deepmd-kit/pull/6244)
- **分支**：[`perf/vesin-deduplicate-ghosts`](https://github.com/ygbtft/deepmd-kit/tree/perf/vesin-deduplicate-ghosts)（最新 commit `235f4a30`）
- **状态**：**已获维护者 `@njzjz` & `@njzjz-bot` 双 Approved**；最新提交 `235f4a30` 响应 `@OutisLi` `[P2]` 收窄 CPU 门控为 `nghost < 256 or (device.type == 'cpu' and nghost <= nloc)` 并补齐 128 零重复双原子单测（彻底消除轻量 eager `se_r` +0.116 ms 回退，1,024 原子 17.8× 局部重用反例放过差值 <1.1%，致密水体系隔离 `#6243` 后仍保持 1.10×–5.69× CPU 加速）
- **PR Title**：
  ```text
  perf(pt-expt): deduplicate periodic (j, shift) ghost atoms in VesinNeighborList
  ```
- **PR Body**：

```markdown
## Summary
In `deepmd/pt_expt/utils/vesin_neighbor_list.py`, `_build_single` currently creates one ghost atom per periodic edge rather than per unique periodic image `(j, sx, sy, sz)`. In condensed-phase periodic cells, boundary ghost images are typically shared by 8–17 local atoms, causing 9×–17× bloat in `extended_coord`, `extended_atype`, `mapping`, and downstream force/virial buffers.

This PR adds `_deduplicate_ghosts(ghost_j, ghost_s, nloc)`:
- **Fast path**: bit-packs `(j, sx, sy, sz)` into a single non-negative 1D `int64` key (33 bits for `j`, 10 bits per signed shift in `[-511, 511]`) so `torch.unique(..., return_inverse=True)` executes a fast 1D radix sort instead of lexicographic 2D sorting.
- **Fallback**: automatically falls back to 2D `torch.unique(..., dim=0)` for extreme shift magnitudes (`>= 512`) or `nloc >= 2^33`.
- **Autograd fidelity**: rebuilds unique ghost coordinates from grad-carrying `positions` and `box` (preserving graph connectivity even when zero ghosts exist), guaranteeing identical energies, forces, virials, and atomic virials.

## Benchmarks (NVIDIA RTX 4060 8 GB, Water Supercells, `rcut = 6.0 Å`)

| Atoms (`nloc`) | Upstream Ghosts | Deduplicated Ghosts | Ghost Reduction | `nall` Reduction | Unmodified `.pt2` Latency (Before → After) |
|---:|---:|---:|---:|---:|---|
| 192 | 12,294 | **1,505** | **8.17×** | 7.36× | 6.8 ms → 12.3 ms (build amort.) |
| 1,536 | 60,274 | **4,703** | **12.82×** | 9.91× | 31.2 ms → 23.8 ms |
| 5,184 | 144,508 | **9,598** | **15.06×** | **10.13×** | **460.75 ms / 6,000 MB → 66.04 ms / 2,546 MB (6.98×)** |
| 12,288 | 265,082 | **16,195** | **16.37×** | **9.74×** | **CUDA OOM → 349.52 ms / 6,000 MB (Unlocked)** |
| 24,000 | 421,996 | **24,494** | **17.23×** | **9.20×** | 15.58 ms build, `nall` 446k → 48.5k |

## Verification
- `ruff format --check` & `ruff check`: 0 errors.
- `pytest source/tests/pt_expt/utils/test_neighbor_list.py source/tests/pt_expt/utils/test_vesin_graph_builder.py source/tests/common/dpmodel/test_apply_pair_exclusion_nlist.py`: **134 passed, 0 failed** (including all 9 model families `se_e2_a/se_r/se_e3/dpa1/dpa2/dpa3/hybrid`, `energy/force/virial/atom_virial`, plus 3 new tests for ghost deduplication, large-shift fallback, and coordinate/box autograd equivalence).
```

---

## PR #3（核心 C++/CUDA 算子深度优化）：Optimize `tabulate_fusion_se_a` CPU SIMD & CUDA kernels

- **上游 PR**：[**#6245**](https://github.com/deepmodeling/deepmd-kit/pull/6245)
- **分支**：[`perf/tabulate-cpu-gpu-kernels`](https://github.com/ygbtft/deepmd-kit/tree/perf/tabulate-cpu-gpu-kernels)（最新 commit `73b24320`）
- **状态**：🎉 **已获维护者 `@njzjz` & `@njzjz-bot` 双 Approved，59/59 全量 GitHub Actions CI 全绿（`Mergeable=True clean`，含 Windows MSVC 与 CUDA 编译测试），无任何 Request Changes，随时可合入！**
- **PR Title**：
  ```text
  perf(tabulate): optimize se_a CPU SIMD tiling and GPU Horner/zero-delta kernels
  ```
- **PR Body**：

```markdown
## Summary
Optimizes the `tabulate_fusion_se_a` forward and backward kernels on both CPU (`source/lib/src/tabulate.cc`) and CUDA (`source/lib/src/gpu/tabulate.cu`):

### CPU (`source/lib/src/tabulate.cc`)
1. Skip `polynomial5_grad` inside `extrapolated_polynomial5` when `extrapolate_delta == 0` (>99.99% of inputs).
2. Replace serial full-buffer `memset` with per-atom first-touch zeroing inside the `#pragma omp parallel for` region.
3. Template `ENABLE_SE_ATTEN` to eliminate runtime branches in the hot loop.
4. Use portable register-tiled (`V=8` FP32 / `V=4` FP64) SoA gather + monomial SIMD evaluation for in-range inputs, while keeping exact Horner `extrapolated_polynomial5` on the rare `extrapolate_delta != 0` tail for ULP-level finite-difference stability.
5. Register-accumulate `dy_dem` / `dy_dem_x` and hoist padding repeat-count scaling out of the inner loop.

### CUDA (`source/lib/src/gpu/tabulate.cu`)
1. Skip `polynomial5_grad` in `extrapolated_polynomial5` when `extrapolate_delta == 0` (block/warp-uniform branch: **1.58×–1.63×** FP64 forward speedup).
2. Evaluate $p(x)$ and $p'(x)$ simultaneously in `se_a_grad` via the Horner–Briot–Ruffini recurrence (`polynomial5_with_grad`: **9 FMAs vs. 14 FP ops**, zero extra power registers; reduces register count by 8–24 regs and accelerates FP64 backward by **1.27×–1.28×**).
3. Template `ENABLE_SE_ATTEN`, use `__ldg` read-only cache loads with branchless inner `jj` loop, hoist `repeat_count` scaling after `warp_reduce`, and parallelize sorted-padding sentinel search with warp `__ballot_sync` + `__ffs`.

## Benchmarks (`torch.ops.deepmd.tabulate_fusion_se_a`, `nnei=138, M=100`, 28/28 kernels faster, 0 regressions)

| Device & Dtype | `nloc` | Fwd (Base → PR) | Fwd Speedup | Bwd (Base → PR) | Bwd Speedup | Total Speedup | Max Rel Checksum Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| CUDA FP64 | 1,536 | 7.159 → 4.458 ms | **1.61×** | 7.173 → 5.650 ms | **1.27×** | **1.42×** | `6.53e-16` |
| CUDA FP64 | 12,288 | 56.026 → 34.529 ms | **1.62×** | 54.239 → 42.464 ms | **1.28×** | **1.43×** | `9.86e-16` |
| CUDA FP32 | 192 | 0.212 → 0.135 ms | **1.57×** | 0.423 → 0.340 ms | **1.24×** | **1.34×** | `1.95e-07` |
| CUDA FP32 | 12,288 | 2.864 → 2.230 ms | **1.28×** | 4.212 → 3.895 ms | **1.08×** | **1.16×** | `1.94e-07` |
| CPU FP64 (SSE2) | 1,536 | 5.391 → 2.289 ms | **2.36×** | 7.333 → 3.969 ms | **1.85×** | **2.03×** | `6.53e-16` |
| CPU FP32 (SSE2) | 1,536 | 5.370 → 1.884 ms | **2.85×** | 7.276 → 3.139 ms | **2.32×** | **2.52×** | `2.52e-07` |
| CPU FP32 (AVX2 16c) | 1,536 | 4.845 → 1.414 ms | **3.43×** | 6.478 → 2.549 ms | **2.54×** | **2.86×** | exact |

## Verification
- All 5 C++ GoogleTest suites (CPU + CUDA): `test_tabulate_extrapolate` (12/12), `test_tabulate_se_a`, `test_tabulate_se_r`, `test_tabulate_se_t`, `test_tabulate_se_t_tebd` — **100% PASSED**.
- Python `pytest` (`test_tabulate_fusion_{se_a,se_r,se_t,se_t_tebd,se_atten}.py`, `test_model_compression*.py`) — **65 passed, 0 failed**.
```

---

## GitHub 远端推送与一键发起上游 PR

本项目的核心代码 Fork 仓库与资料仓库均已按照标准开源双仓协作规范推送至个人 GitHub（`ygbtft`）：

- **核心代码 Fork 仓库（`origin`）**：<https://github.com/ygbtft/deepmd-kit>（`upstream` 保持指向 <https://github.com/deepmodeling/deepmd-kit>）
- **资料与日志仓库**：<https://github.com/ygbtft/deepmd-kit-docs>

三个独立优化分支均已基于上游 `master`（`9ae748f200b718681475da38aea924f68ffd03ab`）纯净推送，在浏览器中点击以下链接即可直接发起对应 Pull Request（复制粘贴上方 PR Title 与 Body）：

1. **PR #1（最高合入优先级）**：<https://github.com/deepmodeling/deepmd-kit/compare/master...ygbtft:deepmd-kit:perf/nlist-distinguish-types-gather>
2. **PR #2（审稿极快）**：<https://github.com/deepmodeling/deepmd-kit/compare/master...ygbtft:deepmd-kit:perf/vesin-deduplicate-ghosts>
3. **PR #3（C++/CUDA 核心算子深度优化）**：<https://github.com/deepmodeling/deepmd-kit/compare/master...ygbtft:deepmd-kit:perf/tabulate-cpu-gpu-kernels>

后续若需同步上游最新提交，按标准 Fork 工作流执行：

```bash
git fetch upstream
git checkout master && git merge --ff-only upstream/master && git push origin master
```
