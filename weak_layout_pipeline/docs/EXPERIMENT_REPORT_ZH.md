# Weak-Layout Adaptive Quad Meshing：实现与实验报告

## 1. 报告范围

本报告记录 2026-09-05 在远程服务器 `/mnt/data2/trimesh2quad` 中完成的
weak-layout adaptive quad meshing pipeline，包括实现范围、算法流程、实验配置、
Model4 消融结果、失败与回滚情况，以及当前结论的适用边界。

本次新增源码位于：

```text
/mnt/data2/trimesh2quad/weak_layout_pipeline
```

完整实验输出位于：

```text
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_adaptive
```

现有 `neurcross/`、`structural_graph/` 和 `backend/` 被作为冻结 baseline，实验期间
没有修改这些目录中的文件。

## 2. 目标与设计原则

本次工作的目标是在不重新提取或重新筛选结构线的前提下，把现有 NeurCross
方向场和已经选定的 `selected_structural_graph.json` 接入一套新的四边形网格流程：

```text
Triangle Mesh
+ NeurCross PD1/PD2
+ selected_structural_graph.json
        ↓
Direction Field Audit
        ↓
Structural Line Role Classification
        ↓
Adaptive Scalar Size Field
        ↓
Role-aware Adaptive MIQ
        ↓
QEx
        ↓
Surface-constrained Structural Fitting
        ↓
Final Quad Mesh
```

核心设计原则如下：

- 保留旧 MIQ 的 combing、mismatch、singularity、seamless 和 integer constraints；
- 只在 combed frame 上施加逐面相对密度；
- 只有 `hard_feature` 进入 MIQ hard features；
- 通过严格全局预算归一化，避免 adaptive 方法无约束地增加总面数；
- fitting 只作为保守后处理，质量不改善时自动回滚；
- 保存命令、输入 hash、二进制 hash、stdout、stderr 和评价结果，保证可复现性。

## 3. 实现模块

### 3.1 Direction Field

相关文件：

```text
direction_field/adapter.py
direction_field/compatibility.py
direction_field/reconcile.py
```

Field adapter 检查：

- PD1/PD2 行数是否与 OBJ face order 一致；
- 每个方向是否有限且非零；
- 方向是否位于对应三角形切平面；
- PD1/PD2 是否单位化和正交；
- 四向对称表示是否有效。

每条 semantic structural arc 与 cross field 的误差使用：

\[
e(t)=\min\bigl(\angle(t,\pm PD1),\angle(t,\pm PD2)\bigr),
\]

因此角度范围为 `[0°, 45°]`。输出包含 mean、median、P95、max、preferred
branch、branch consistency 和低对齐区间。

可选 `local-reconcile` 模式在结构线二环窄带内使用四向复数表示
`z_f=exp(i4θ_f)`，联合原始场保持项、跨面平滑项和结构线引导项做局部协调。

### 3.2 Structural Line Roles

相关文件：

```text
structural_lines/roles.py
```

现有 semantic arcs 被划分为：

- `hard_feature`：mandatory/sharp geometry arcs，进入 MIQ hard features；
- `soft_structure`：非 sharp geometry arcs，不作为刚性 MIQ 约束；
- `field_guide`：field-derived arcs，只用于尺寸、方向评价和可选拟合。

Model4 的实际输入有 40 条 selected arcs，全部属于 mandatory geometry，最终导出
109 条唯一 hard-feature mesh edges。该模型没有真实的 `soft_structure` 或
`field_guide`，这限制了当前实验对三角色设计的验证范围。

### 3.3 Adaptive Scalar Size Field

相关文件：

```text
size_field/adaptive.py
```

逐输入三角面定义目标边长 `h_f` 和相对密度：

\[
\rho_f=\frac{h_0}{h_f}.
\]

其中 `ρ>1` 表示局部加密，`ρ<1` 表示局部变稀。原始 log-density 为：

\[
s_f^{raw}=\alpha_GG_f+\alpha_SS_f+\alpha_JJ_f+\alpha_FF_f+s_f^{spacing}.
\]

信号来源：

- `G`：normal variation、dihedral、curvature proxy 和局部几何尺度；
- `S`：到各类结构线的 face-dual geodesic distance 和局部 arc density；
- `J`：junction 和多 arc 邻域；
- `F`：transport 后的四向变化、快速方向变化和 graph-field 误差；
- `s_spacing`：两个不同 semantic arc 之间的局部间距约束。

随后在 `s=logρ` 上求解面积加权稀疏平滑问题：

\[
\min_s \sum_f A_f(s_f-s_f^{raw})^2
+\lambda\sum_{(f,g)}w_{fg}(s_f-s_g)^2.
\]

平滑后执行 density clamp、相邻面 gradation 限制，并通过单调二分平移满足：

\[
\sum_f A_f\rho_f^2=\sum_f A_f.
\]

这个等式意味着 adaptive size field 保持给定 uniform baseline 的连续全局密度
预算，只重新分配密度。

冻结参数为：

| 参数 | 数值 |
|---|---:|
| `alpha_geometry` | 0.45 |
| `alpha_structure` | 0.55 |
| `alpha_junction` | 0.35 |
| `alpha_field` | 0.30 |
| smoothing lambda | 0.30 |
| `rho_min` / `rho_max` | 0.55 / 1.80 |
| 最大相邻 density ratio | 1.35 |
| hard / soft / guide decay | 0.06 / 0.10 / 0.14 bbox |
| 不同 arcs 间最少 quad 层数 | 3 |

### 3.4 Adaptive MIQ Backend

相关文件：

```text
backend/run_weak_layout_miq.cpp
backend/build_backend.sh
backend/runner.py
```

新后端先用单位方向完成 combing、mismatch、singularity 和 seam topology，然后对
combed frame 逐面缩放：

```cpp
X1c.row(f) *= rho[f];
X2c.row(f) *= rho[f];
```

再进入 MIQ。这样不会为了尺寸变化重新定义 seamless 和 integer topology。
QEx 继续调用冻结的 `backend/src/backend/full_miq/run_qex_from_miq`。

### 3.5 Structural Fitting

相关文件：

```text
pipeline/fitting.py
```

fitting 首先在输出 quad edge graph 上为结构弧寻找连续 edge chain，然后优化结构
距离、field alignment、目标尺寸、quad quality 和 Laplacian smoothness。每轮更新后
把顶点重新投影到输入三角网格表面。

候选结果只有在拓扑有效、表面误差不增大、Jacobian/planarity 不明显恶化且结构
对齐改善时才会被接受，否则恢复 `quad_pre_fit.obj`。

## 4. gsize 与自适应尺寸的关系

当前 pipeline 有两层尺度：

1. `gsize` 决定全局基准分辨率；
2. `ρ_f` 决定每个位置相对于该基准的局部加密或变稀。

本次 Model4 的 `gsize=38` 不是 adaptive size field 自动求出的，而是显式记录在
`configs/models.json` 中。它继承自 2026-09-04 structural-graph 实验的最终
Model4 配置；对应 uniform quad baseline 也是该实验的 gsize38 输出。

选择它的直接原因是 uniform-equivalence 实验要求新旧后端使用相同 PD1/PD2、
hard edges 和 gsize。不过，它不等于“最小面数的最优 gsize”，也不适合在不说明
分辨率差异的情况下直接与历史 gsize30 结果比较。

Model4 使用的基础尺寸为：

```text
h0 = 0.07954344907469806
```

它来自相同模型、相同 gsize38 uniform quad mesh 的有效边长 robust median。
M5 的密度范围为：

| 统计量 | `ρ` | 近似局部有效 gsize `38ρ` |
|---|---:|---:|
| min | 0.5500 | 20.9 |
| median | 0.7276 | 27.6 |
| max | 1.7010 | 64.6 |

虽然多数区域变粗，但少量区域显著加密；面积加权 `ρ²` 预算仍严格等于 uniform
gsize38 的预算。

### 4.1 面数混杂

历史结果的实际面数为：

| 结果 | gsize | 四边形数 |
|---|---:|---:|
| 旧 selected final | 30 | 801 |
| 旧 sharp30 | 30 | 806 |
| 旧 field-only | 30 | 901 |
| 2026-09-04 最终 uniform | 38 | 1338 |
| 本次 M0 uniform | 38 | 1338 |
| 本次 M5 adaptive | 38 | 1273 |

从 gsize30 到 gsize38，旧 sharp30 的面数从 806 增加到 1338，增加约 66%。这与
`(38/30)^2≈1.60` 的尺度规律基本一致。因此，任何“本次结果优于早期 gsize30”
的结论都受到总面数差异的明显混杂。

当前可以成立的结论是：M5 相对同为 gsize38 的 M0，在四边形数更少的情况下改善
了部分指标。当前不能成立的结论是：M5 已经在相同面数下全面优于旧 gsize30。

## 5. 实验定义

### 5.1 Baselines

- B0：旧 MIQ/QEx，field-only，uniform；
- B1：旧 MIQ/QEx，selected graph 全部 hard，uniform；
- U0：新后端，`ρ=1`，legacy-all-hard，用于验证新后端的 uniform equivalence。

### 5.2 Model4 消融

所有 M0–M6 都读取结构图，并把 Model4 的 109 条 hard-feature edges 送入 MIQ：

| 配置 | 尺寸模式 | 额外阶段 |
|---|---|---|
| M0 | uniform | role-aware hard constraints |
| M1 | geometry-only | 无 |
| M2 | structure-only | 无 |
| M3 | field-only | graph-field 误差可间接进入 field signal |
| M4 | full adaptive | 无 |
| M5 | full adaptive | local field reconciliation |
| M6 | full adaptive | safe structural fitting |

因此 M0 不是“完全不使用结构线”的 baseline。完全没有结构硬约束的是 B0。

## 6. 验证结果

### 6.1 Baseline 完整性

开始时记录了 baseline 目录中 299 个文件的 SHA256。结束验证结果为：

```text
unchanged: true
changed: 0
missing: 0
added: 0
verified: 299 / 299
```

服务器根目录的 `.git` 是空目录，因此 `git status`、`git rev-parse HEAD` 和
`git diff --stat` 分别失败并返回 128、128、129；这一环境事实已被原样记录，
不能把它解释为存在一个有效 root commit。

### 6.2 自动测试

```text
17 passed in 1.06 s
```

测试覆盖 field order/tangent frame、四向误差、角色分类、hard-feature 导出、
density 有限性、预算归一化、gradation、不同 arc spacing、确定性、uniform 后端
等价、合成尺寸响应、结构匹配连续性、fitting rollback 和最终成功门。

### 6.3 Uniform Equivalence

U0 相对 B1：

- density 全部严格为 1；
- mismatch、seams、singularities 和 FUV 一致；
- UV 最大绝对差 `4.97e-14`；
- QEx topology 一致；
- vertex permutation 后几何 connectivity 一致；
- 最近点最大距离 `1.45e-12`；
- 两者均为 1340 vertices、1338 pure quads、closed、connected、manifold、Euler=2。

该结果说明新 backend 在 `ρ=1` 时能够退化为旧 backend，而不是通过改变基本
MIQ topology 获得结果。

### 6.4 合成尺寸响应

在 closed cube 上构造 piecewise density 后：

```text
low-rho region median edge  = 0.1391705984
high-rho region median edge = 0.1156044804
ratio                       = 0.8306674
```

高 density 区域实际产生了更短的输出 quad edges，验证逐面 density 被 backend
实际使用。

## 7. Model4 消融结果

所有结果均满足 pure quad、closed、connected、edge manifold 和 vertex manifold。

| 配置 | Quads | Surface P95 | Surface max | Planarity P95 | SJ P05 | Size Spearman | Field mean (°) | Hard align P95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| M0 | 1338 | 3.585e-4 | 3.718e-3 | 0.06184 | 0.8247 | n/a | 7.332 | 0.01250 |
| M1 | 1329 | 4.157e-4 | 3.722e-3 | 0.06015 | 0.8046 | 0.4118 | 7.571 | 0.01135 |
| M2 | 1199 | 4.673e-4 | 2.968e-3 | 0.06740 | 0.8113 | 0.7232 | 7.901 | 0.01126 |
| M3 | 1326 | 3.865e-4 | 3.659e-3 | 0.06419 | 0.8177 | 0.4178 | 7.156 | 0.01228 |
| M4 | 1199 | 4.623e-4 | 2.958e-3 | 0.07085 | 0.8107 | 0.6713 | 7.974 | 0.01129 |
| M5 | 1273 | 4.148e-4 | 2.416e-3 | 0.07113 | 0.8464 | 0.7206 | 6.889 | 0.01130 |
| M6 | 1199 | 4.623e-4 | 2.958e-3 | 0.07085 | 0.8107 | 0.6713 | 7.974 | 0.01129 |

相对 M0，M5：

- quad count 减少约 4.9%；
- surface max 减少约 35.0%；
- scaled Jacobian P05 提高约 2.6%；
- field mean angle 减少约 6.0%；
- hard alignment P95 减少约 9.6%；
- seam entries 从 118 减少到 114；
- surface P95 增加约 15.7%；
- planarity P95 增加约 15.0%。

所以 M5 是一个有明确 trade-off 的方案，而不是所有指标全面占优。若更重视最坏
表面误差、低分位 Jacobian 和方向/结构对齐，M5 是本轮较好的执行模式；若更重视
planarity P95，则 M0/M1 更好。

## 8. Boundary/Structural Fitting 结果

M6 的 fitting 正常执行，并非程序崩溃：

- 40 条结构弧中匹配 38 条；
- structure、field、size、quality、smooth 五类目标都被执行；
- 候选结果的最大表面误差增大；
- structural alignment 没有改善；
- 触发 rollback；
- 最终 M6 与 pre-fit M4 结果相同。

相关文件：

```text
model4_ablation/M6/fitting/quad_pre_fit.obj
model4_ablation/M6/fitting/quad_fit_candidate.obj
model4_ablation/M6/fitting/quad_final.obj
```

这属于优化候选未通过验收，而不是 fitting 阶段未运行。

## 9. Baseline 与全模型结果

| 配置 | Success | Quads | Surface P95 | Surface max | Planarity P95 | SJ P05 |
|---|---:|---:|---:|---:|---:|---:|
| A0 / B0 old field-only | false | 1406 | 2.996e-3 | 1.272e-2 | 0.21209 | 0.9283 |
| A1 / B1 old all-hard | true | 1338 | 3.609e-4 | 3.718e-3 | 0.06184 | 0.8247 |
| A2 / M0 new uniform | true | 1338 | 3.585e-4 | 3.718e-3 | 0.06184 | 0.8247 |
| A3 / M4 new adaptive | true | 1199 | 4.623e-4 | 2.958e-3 | 0.07085 | 0.8107 |
| A4 / M6 adaptive+fit | true | 1199 | 4.623e-4 | 2.958e-3 | 0.07085 | 0.8107 |

服务器中共有 8 个候选 mesh，但只有 Model4 同时具有 mesh、PD1/PD2、已经筛选的
`selected_structural_graph.json` 和 gsize。任务明确禁止重新提取或重新筛选结构线，
因此本轮全模型实验的 eligible model count 只有 1。

不能据此声称 pipeline 已经验证了跨模型泛化性。

## 10. 失败与限制

本轮没有 process-level failure，但存在以下质量门或实验设计限制：

- B0/A0 的 surface P95 和 max 超出阈值；
- balanced 和 strong 参数实验的 surface max 超过 `1e-2`，未被冻结；
- M6 fitting candidate 未改善结构对齐并增大 surface max，已回滚；
- Model4 没有 soft/guide 真实样本，三角色行为只在单元测试中覆盖；
- 只有一个 eligible 模型，缺少跨模型统计；
- gsize38 与历史 gsize30 的比较受面数差异混杂；
- 当前没有自动寻找“满足质量门槛的最小 gsize”的外层优化。

## 11. 建议的后续实验

为了判断提升究竟来自结构、adaptive size 还是更高面数，建议增加：

1. 固定 gsize30，运行无结构 uniform、hard-only uniform、full adaptive、reconcile；
2. 调整各方法 gsize，使最终 quad count 匹配到约 806，再公平比较；
3. 在 gsize 24/30/38/48 上绘制质量—面数 Pareto curve；
4. 实现 outer-loop gsize search：在满足 surface、structure、Jacobian 和 planarity
   阈值的方案中最小化 quad count；
5. 获得其他模型的已审核 selected graph 后，再运行冻结参数的全模型实验；
6. 改进 fitting 的 chain matching 和受约束更新，使候选能在不增加 surface error 的
   条件下真正改善结构对齐。

## 12. 复现与关键路径

构建和测试：

```bash
cd /mnt/data2/trimesh2quad
export PYTHONPATH="$PWD"
bash weak_layout_pipeline/backend/build_backend.sh
PYTHONPATH="$PWD" .venv/bin/pytest -q weak_layout_pipeline/tests
```

完整重跑：

```bash
bash weak_layout_pipeline/scripts/run_all.sh \
  research_runs/2026-09-05_weak_layout_adaptive_replay
```

关键结果：

```text
最佳 trade-off M5:
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_adaptive/model4_ablation/M5/backend/quad.obj

消融总表:
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_adaptive/model4_ablation.csv

全模型表:
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_adaptive/all_models.csv

uniform equivalence:
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_adaptive/uniform_equivalence.json

完整命令:
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_adaptive/commands.sh
```

关键 SHA256：

| Artifact | SHA256 |
|---|---|
| new adaptive MIQ binary | `8d3a7a84c4f6ddd509ee2ed7a5c72c9cbd8bb26466de81f3a4bab867162bd86c` |
| adaptive MIQ C++ source | `a589a447950dce94300f879b8e2ad0ef72a567d1744b68b55e1ea834cb94a5b7` |
| frozen legacy MIQ binary | `8aaaebc980a04f14ac626eaadf0a0c5d76c3a8b50b0eea989078d73d6bd7e3b5` |
| frozen QEx binary | `e2dadc38d871d41ec964297ae980d345dd6a4a3e0099ea51b7e91877f098f25d` |

## 13. 当前结论

本次工作已经验证：

- 新 backend 在 uniform density 下能复现旧 MIQ/QEx；
- 逐面 density 能真实改变输出局部 quad 尺寸；
- 在相同 gsize38 基准下，adaptive/reconciliation 能以略少的面数改善部分最坏误差、
  Jacobian 和方向/结构对齐指标；
- fitting 的质量保护和回滚机制有效。

本次工作尚未验证：

- 在相同最终面数下全面优于旧 gsize30；
- soft structure 和 field guide 在真实模型上的收益；
- 跨模型泛化；
- 自动最小化总面数的 gsize 优化。

因此，这一版适合作为新的独立研究分支和后续对照实验基础，但不应被描述为已经
完成所有公平性和泛化验证的最终生产版本。

## 14. 2026-09-06 一体化升级

本节记录分支 `feature/weak-layout-adaptive-pipeline` 在初版实验之后的接口升级。
初版主入口要求调用者提供现成 `selected_structural_graph.json` 和固定 `gsize`，
因此没有把仓库中最新的 Structural Graph 生成模块和外层 gsize 优化连入默认流程。

新入口只需要：

```text
triangle OBJ + raw F x 6 field + adaptive MIQ/QEx executables
```

内部顺序为：

```text
field adapter
→ current geometry extraction（默认 permissive）
→ field completion
→ whole-arc sparsification
→ role classification
→ full per-face adaptive size field
→ density-aware MIQ + QEx
→ quality-gated automatic gsize search
→ final/quad.obj
```

这里不再把旧式 uniform-MIQ graph selection 作为前置门槛。原因是该 selector 的
后端接口不接收 `face_density.txt`，会在完整 adaptive backend 有机会测试之前拒绝
候选图。生成后的稀疏图改由完整的尺寸场后端及最终 UV、拓扑、surface、quality、
field 和 structure 门槛共同验收。旧固定输入方式仍保留，仅用于历史复现。

### 14.1 model_tri_test 端到端烟雾测试

测试没有传入已有 graph，也没有传入 gsize。结果：

| 项目 | 结果 |
|---|---:|
| geometry preset | permissive |
| 新生成 geometry arcs | 39 |
| 新生成 field arcs | 0 |
| sparsified arcs | 39 |
| 自动 seed gsize | 34 |
| 实际尝试 | 12, 16, 18, 19, 20 |
| 自动选择 | 19 |
| final quad count | 320 |
| pure quad / closed / connected / manifold | 全部通过 |
| scaled Jacobian P05 | 0.940258 |
| planarity P95 | 0.000396 |

所选 attempt 的 backend artifact manifest 明确记录了本次生成的
`size_field/face_density.txt` 路径、SHA256 和文件大小，证明 density 实际作为 MIQ
输入，而不是只在 Python 侧计算后丢弃。

服务器验证目录：

```text
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_multimodel_regenerated/integration_branch_latest_model_tri_test_v2
```

最终网格：

```text
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_multimodel_regenerated/integration_branch_latest_model_tri_test_v2/final/quad.obj
```
