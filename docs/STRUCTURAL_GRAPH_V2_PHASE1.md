# Structural Graph v2 第一阶段

日期：2026-08-29

## 实现范围

本阶段只修改 Structural Graph Python 流程；没有修改 NeurCross 训练算法或 backend C++ 核心。

- `diagnostics/graph.py` 统一处理 geometry、complete 和 selected graph，输出整图拓扑、运行证据以及逐 arc 的几何、置信度、preset 支持、评分和决策理由。
- `workflows/prefilter.py` 以 whole arc 为唯一删除原子，抑制无稳定证据的 geometry singleton、低置信 field fragment、微小独立分量、高阶 junction 和过量 cycle。
- `workflows/sparsify.py` 提供原子发布的可审计稀疏化 bundle；输入 graph 和原始 arc 均保留。
- selection 在 MIQ 前应用相同预筛，并用指数批量删除加二分细化替代常见失败路径中的逐 arc 线性扫描；报告实际 MIQ 调用次数。
- geometry primitive fitting 删除一个与首个 normal seed 重复的初始化方向，并记录各阶段耗时与 fitting 调用统计。

默认拓扑预算是最大 degree 3、最多 `max(32, floor(0.18 * mesh_edge_count))` 条边、最多 `max(8, floor(0.05 * mesh_vertex_count))` 个独立 cycle。它们按网格规模计算，不包含 model4 arc ID、边或顶点特例。

## 统一诊断

`diagnose-graph` 和 `sparsify` 生成：

- `graph_diagnostics.json`：patch/arc/unique edge、edge ratio、singleton、connected components、degree histogram、degree >= 4、maximum degree、cycle rank、总结构长度、geometry/field arc 和 runtime/call counts。
- `arc_diagnostics.json`：edge count、绝对和 bbox 归一化长度、两侧 patch 面积、最小 patch 面积占比、二面角 mean/P95/max、confidence、preset support、source、closed、endpoint degree、singleton、structural score、保留状态和具体理由。
- `summary.md`：便于人工审计的摘要；稀疏化 bundle 同时列出输入和输出拓扑。

## model4 基线与结果

输入为 226 vertices、448 triangles、672 unique edges。修改前测试为 `101 passed`；实现后远端全量测试为 `109 passed`（最终复核命令见下节）。所有实验位于：

```text
/mnt/data2/trimesh2quad/research_runs/2026-08-29_structural_graph_v2_phase1/
```

| graph | patches | arcs | edges | singleton arcs | edge ratio | components | cycle rank | max degree | degree >= 4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| strict | 106 | 198 | 202 | 194 (97.98%) | 30.06% | 2 | 105 | 6 | 85 |
| balanced | 36 | 66 | 131 | 54 (81.82%) | 19.49% | 3 | 35 | 5 | 26 |
| permissive | 6 | 5 | 79 | 0 | 11.76% | 5 | 5 | 2 | 0 |
| complete | 106 | 209 | 239 | 194 (92.82%) | 35.57% | 1 | 115 | 6 | 88 |
| static sparse | 106 | 104 | 114 | 99 | 16.96% | 2 | 11 | 3 | 0 |
| MIQ selected | 106 | 85 | 95 | 80 (94.12%) | 14.14% | 3 | 7 | 3 | 0 |

静态预筛拒绝 105 arcs：71 条不稳定单边 geometry fragment、25 条 degree-budget 冲突、9 条 cycle-budget 冲突。它把 candidate edge 数减少 52.3%，消除了 degree >= 4 junction，并把 cycle rank 从 115 降到 11。这里 singleton 比例仍高，因此不能单看比例；保留的 singleton 必须有稳定证据且受全图拓扑预算约束。

geometry sweep 的 strict/balanced/permissive 计数与基线一致。strict 主耗时由 19.449 s 降为 13.291 s，减少 31.7%；新诊断记录 272 次 primitive fitting、41 次 nonlinear fitting、354 次 primitive candidate evaluation。balanced 和 permissive 复用同一次 sweep cache，分别耗时 0.0106 s 和 0.0045 s。

## backend 结果

旧 complete graph 以 hard features 输入、`gsize=30` 时被 Gate1 拒绝：200 个新增 zero-area UV faces、56 个 near-zero faces、22 个 orientation flips，因此没有授权 QEx。这在新的基线目录中重新复现，未修改旧失败产物。

新流程先静态预筛，再用 11 次 MIQ evaluation（总选择流程 3.511 s）从 104 arcs / 114 edges 选出 85 arcs / 95 edges。MIQ 兼容性删除后执行第二次 whole-arc coherence cleanup，移除 3 个孤立单边分量和 2 个两边短分量（共 7 arcs），再重新通过 MIQ gate。最终三个分量分别含 59、26、10 条边，不再存在单边、两边或孤立三角形分量。最终 MIQ diagnostics 为 zero=0、near-zero=0、flip=0，归一化 UV area P01 为 0.604。

实际 QEx 退出码为 0，生成 835 vertices / 833 quads。精确 Gate2 结果是单一连通、闭合、可定向、无非流形边/点、无退化或重复面、Euler characteristic 2 的纯四边形网格。Gate3 的 symmetric surface p95 为 `1.403e-3`，max 为 `1.404e-2`，均未通过冻结的 `1e-3 / 1e-2` 阈值。因此 `all_gates_passed=false`，原因是表面质量门，不是 MIQ 或 QEx 崩溃。

## 复现实验入口

```bash
cd /mnt/data2/trimesh2quad/structural_graph

python -m structural_pipeline sparsify \
  --mesh /mnt/data2/trimesh2quad/data/model4_tri.obj \
  --graph /path/to/complete_structural_graph.json \
  --output /mnt/data2/trimesh2quad/research_runs/<new_run>/sparse

python -m structural_pipeline select \
  --mesh /mnt/data2/trimesh2quad/data/model4_tri.obj \
  --pd1 /path/to/PD1.txt --pd2 /path/to/PD2.txt \
  --graph /mnt/data2/trimesh2quad/research_runs/<new_run>/sparse/sparsified_structural_graph.json \
  --output /mnt/data2/trimesh2quad/research_runs/<new_run>/selected \
  --miq-executable ../backend/src/backend/full_miq/run_miq_from_field_full \
  --near-zero-threshold 1e-5 --gsize 30

python tests/run_pytest.py -q
```

QEx 在当前服务器上需要把包含 `libOpenMeshCore.so.9.0` 的目录加入运行时动态库路径；精确 Gate2/3 还需要带 Python libigl 的环境。这属于运行环境要求，实验记录分别保存 executable hash、完整 argv、stdout/stderr 和 gate JSON。
