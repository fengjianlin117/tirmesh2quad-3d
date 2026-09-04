# Structural Graph v2 性能与候选规模改造

日期：2026-09-04（Asia/Shanghai）

本轮只修改 Structural Graph Python 流程及实验脚本，没有修改 NeurCross 训练算法、MIQ/QEx C++ 核心或正式输入。完整、不可覆盖的运行证据位于：

```text
/mnt/data2/trimesh2quad/research_runs/2026-09-04_structural_graph_v2_performance/
```

## 结论

model4 的 geometry cold wall time 从 `19.03 s` 降到 `0.53 s`，加速 `35.9x`；geometry + field completion cold wall time从 `20.03 s` 降到 `1.22 s`，加速 `16.4x`。非线性 primitive fit 从 41 次降到 1 次（`-97.6%`）。MIQ 搜索由 11 次降到 3 次（`-72.7%`），最终三档验证另执行 6 次 MIQ，并且只执行 1 次 QEx。

质量没有被性能目标替代。最终采用 `gsize=38`，相邻验证档为 `30/38/48`，三档均为 zero=0、near-zero=0、flip=0。QEx 输出 1340 vertices / 1338 quads，闭合、单连通、可定向、无非流形、无退化或重复面，Euler characteristic 为 2。冻结 surface gate 的 symmetric P95 为 `3.715e-4`、max 为 `4.772e-3`，均通过 `1e-3 / 1e-2` 阈值；99 条 30° sharp features 全部对齐。

## Profiling 方法与旧瓶颈

旧代码在修改前保存了源码 SHA256，并对同一个 model4 输入执行 cold cProfile、`/usr/bin/time -v` 和第二次 OS-cache run。新流程另用 `tracemalloc`、cProfile、`/usr/bin/time -v` 和 operation counters 测量；cold cache 目录为空，warm run 复用同一个 versioned cache。

旧 geometry profile 共 11,461,051 次 Python 调用、18.943 s。排除 CLI 包装层后最耗时的三个逻辑函数是：

1. `fit_best_primitive`：18.329 s cumulative；
2. `fit_cone`：10.118 s cumulative；
3. `fit_cylinder`：9.447 s cumulative。

这些累计时间相互嵌套。旧 `_validity_controlled_merge` 本身为 7.161 s，且在 merge round 中重复建立区域映射、扫描 mesh edges 和重新计算候选；三套 preset 又完整重复 segmentation。旧流程因此近似为：

```text
3 * [merge_rounds * O(E) + candidate_pairs * (plane + cylinder + cone nonlinear fit)]
```

Field profile 的旧默认 tracer 调用 168 次（56 ports × 3 penalties），`_lifted_dijkstra` 累计 0.354 s，并为 label 携带完整 visited history。旧 selection 从较大的候选图做 backward/coherence 试探，model4 使用 11 次 MIQ evaluation。

## Geometry 改造

### Superfaces

`geometry/superfaces.py` 通过局部 face adjacency 做一次 region growing。判据组合内部二面角、法向变化、曲率变化、累计面积/总面积、直径/bbox diagonal 和 mandatory sharp edge；规模控制不依赖固定 triangle count 或 hop count。每个 face 只被正常加入一次，构造目标为 `O(F + E)`。

Invalid coarse region 现在按既有 superfaces 拆分，再在 RAG 上合并，不再退回 triangle singleton。最终仍无法由 plane/cylinder/cone 支持的连通残片作为精确 mesh-backed `freeform` region 发布，不递归碎裂，也不伪造 primitive 参数。输出保留 face→superface→fit patch→structural region 映射。

### 增量 RAG 与 versioned heap

`geometry/region_graph.py` 一次扫描 mesh edges 构建 Region Adjacency Graph。节点持有可组合的 area、centroid、second moment/covariance、normal statistics、bbox、curvature summary、bounded deterministic samples 和 version；边持有 boundary edges、长度、dihedral 与 salience 统计。

`geometry/merge_queue.py` 使用稳定 priority queue。entry 包含左右 region、各自 version、objective 与 tie breaker；stale entry 在 pop 时丢弃。合并后只组合 A/B 的统计和它们到直接邻居的 boundary statistics，只重算局部候选。新主路径的 full mesh-edge scans 固定为 5 次，不随 merge 数增长。

新的近似复杂度为：

```text
O(F + E) superfaces
+ O(E) RAG construction
+ O((R + B) log R) local heap updates
+ small bounded proxy/exact fitting cost
```

### Coarse-to-fine fitting cascade

Region sufficient statistics可近似 O(1) 合并。候选依次经过 mandatory sharp、normal/curvature discontinuity、primitive compatibility 和 lower-bound rejection，再执行 covariance plane proxy。平面以足够 margin 通过时不会调用 cylinder/cone；只有 curved evidence 足够时才选一个 plausible curved primitive，并只在临界或最终发布前 exact refine。

采样量是配置项：`proxy_fit_samples=96`、`exact_fit_samples=512`。model4 cold run 的 cheap fits 为 69、exact plane fits 为 66、cylinder nonlinear fit 为 1、cone nonlinear fit 为 0、least-squares total nfev 为 56。旧流程有 41 次非线性 fit，新流程减少 97.6%。

### 单一 hierarchy 与 boundary publication

生产默认 `--geometry-mode fast`，只构建一套 hierarchy；`--geometry-mode audit` 才额外运行多 preset 对照。boundary persistence 来自统一 hierarchy，不再通过三次完整 segmentation 获得。

Region-pair boundary 先聚合 length、dihedral、primitive transition、persistence、curvature 与 utility，再分类为 mandatory/optional/rejected。只有 mandatory 和预算内高价值 optional 才进入 trace。追踪后合并 degree-2 chains，并用 Booth minimal rotation 在线性时间 canonicalize closed loops。候选预算由 semantic nodes、structural regions 和 mandatory arcs 决定，不按 face/edge 固定比例截断；mandatory 永不因预算被删除。

model4 的 30° sharp 判据是质量验证后确定的通用几何配置。45° 试验虽得到合法拓扑，但 feature alignment 仅 77.78%；30° 配置使 99/99 sharp features 对齐，同时 primary selection 只需 3 次 MIQ。这个选择遵循质量优先级，而非追求更小图。

## Field tracing 改造

默认 `--trace-engine astar` 使用标准单标签 `best_cost[state] + parent[state] + finalized state`，不保存每条路径的 visited frozenset。旧实现保留为 `--trace-engine legacy`，仅用于回归。

`_LiftedTransitionCache` 复用 incident edge/face、vertex face transport、lifted transition 和 region-state 信息。semantic targets 只包含 singularities、geometry arc endpoints、degree != 2 junctions、closed-loop anchors 与显式 attachment anchors；不会把结构线上每个细分顶点当作 target。KD-tree 到最近 target 的 Euclidean 距离提供 admissible heuristic。

路径搜索先用归一化物理 cost bound；只有高价值且未解决的 port 扩大一次。Persistence 先跑 nominal，明显失败立即拒绝；通过者再跑第二 penalty，前两次一致且 margin 明确时跳过第三次。默认 `summary` 只保留统计、hash、端点、质量、决策理由和 selected path；`full` 才保存完整 rejected/debug path。

model4 有 56 ports，实际 A* 调用 88 次，即每 port 平均 `1.57` 次。总扩展 838 states，单次平均 `9.52`、最大 192，queue peak 216；第二 penalty 10 次，第三 penalty 2 次，46 个 port 在 nominal 后提前拒绝。旧流程固定 168 次搜索、第三 penalty 56 次，因此搜索次数减少 47.6%，第三次搜索减少 96.4%。

旧源码没有 state-expansion counter；cProfile 中旧 heap pop 为 552，只能作为代理，不能诚实声称达到“expanded states 减少 80%”。新 semantic targets 更少，剩余合法目标更远，所以每次搜索较长；这是当前主要的 Field 复杂度改进空间。尽管如此，field cold wall time 从 1.00 s 降至 0.69 s。

Near-duplicate 检测在 endpoint semantic pair、region pair、shared edge、spatial corridor 和 length range bucket 内比较。model4 理论 36 对，实际比较 12 对，产生 0 个 duplicate clusters，避免全量 `O(C²)`。

## MIQ selection 与缓存

`workflows/forward_selection.py` 先验证全部 hard mandatory geometry arcs，再按 utility 排序 optional arcs；静态 conflict graph 使用 shared edge、junction capacity、duplicate/cycle/constraint-density 等证据构造 non-conflicting batches。失败 batch 递归二分，最终图单独完整验证，不假设 MIQ 单调。

搜索阶段只用 primary gsize。最终 selected graph 才在 `0.8x/1.0x/1.25x` 验证，本次以 38 为 primary，整数档为 30/38/48；QEx 只对 primary 最终图运行一次。

MIQ cache key 包含 mesh hash、PD1/PD2 hash、hard-edge-set hash、gsize、backend config、schema 和 code version。geometry/field persistent cache同样包含 mesh/field/config/schema/code identity，并以 atomic rename 写入。geometry cold cache 2 misses、2 writes、19,632 bytes；warm run 2 hits、0 misses、hit ratio 1.0。selection warm run复用 2 个候选 MIQ 结果，只重新执行无 feature reference，wall time从约 0.96 s 降到 0.17 s。

## Old / SGv2 对照

| 指标 | Old | SGv2 | 变化 |
|---|---:|---:|---:|
| Geometry cold runtime | 19.03 s | 0.53 s | 35.9x faster |
| Complete SG cold runtime | 20.03 s | 1.22 s | 16.4x faster |
| Peak RSS | 70,376 KiB | 66,032 KiB | -6.2% |
| Full mesh-edge scans | legacy 未计数、每轮重复 | 5 | 不再随 merge rounds 增长 |
| Nonlinear cylinder+cone fits | 41 | 1 | -97.6% |
| Nonlinear cone fits | legacy 未分项 | 0 | — |
| Total least-squares nfev | legacy 未计数 | 56 | — |
| Field states expanded | legacy 无计数（552 heap-pop proxy） | 838 | 不可直接比较 |
| Third-penalty traces | 56 | 2 | -96.4% |
| Raw/complete semantic arcs | 209（旧 strict complete） | 61 | -70.8% |
| Pre-MIQ arcs | 104 | 44 | -57.7% |
| Pre-MIQ mesh edges | 114 | 127 | +11.4% |
| Final selected arcs | 85 | 40 | -52.9% |
| Final selected mesh edges | 95 | 109 | +14.7% |
| MIQ search calls | 11 | 3 | -72.7% |
| Final multi-gsize MIQ calls | 未分层 | 6 | 仅 finalist |
| QEx calls | 1 | 1 | unchanged |
| Reference recall | reference | 97.65% | -2.35 pp |
| Feature alignment | 97.18% | 100.00% | +2.82 pp |
| Planarity P95 / mean | 0.025503 / 0.005028 | 0.015995 / 0.002591 | improved |
| Scaled Jacobian mean / P05 | 0.934875 / 0.711632 | 0.945863 / 0.733474 | improved |

Pre-MIQ edge 数为 127，比约 100–120 的软目标高 7；其中 109 条属于最终 mandatory-dominant graph。为保持 97.65% reference recall 和 100% feature alignment，没有硬截断这些边。Optional single-edge arc 数为 0，ordinary degree>=4 节点为 0。最终 cycle rank 为 14，略高于约 10 的软目标，同样来自不可按预算删除的 sharp mandatory structure。

## 分辨率缩放

三档输入由 deterministic midpoint subdivision 产生，只写入本次 run 的 `inputs/`，没有修改正式输入。mesh edge chain 随细分变长是正常现象，语义数量保持不变。

| model | faces low/med/high | superfaces | patches | semantic arcs | arc mesh edges | fitted p |
|---|---|---|---|---|---|---:|
| model4 | 448 / 1792 / 7168 | 67 / 107 / 101 | 26 / 26 / 26 | 52 / 52 / 52 | 121 / 242 / 484 | 0.668 |
| cylinder CAD | 64 / 256 / 1024 | 44 / 76 / 76 | 18 / 18 / 18 | 48 / 48 / 48 | 48 / 96 / 192 | 0.516 |

两组 geometry scaling exponent 均低于 1.3，semantic arc count 没有随 face count 增长。没有分辨率匹配的 learned field，因此 scaling CSV 中 field/selection 列明确留空，没有伪造完整 SG scaling 数据。

## 十二个验收问题

1. 原流程最耗时的三个函数：`fit_best_primitive`、`fit_cone`、`fit_cylinder`（累计时间嵌套）。
2. 主要时间来自候选规模驱动的重复非线性拟合和三 preset 重复工作；selection 阶段则来自 MIQ 子进程调用。原始 F 本身不是 model4 的唯一主因。
3. Geometry 不再每轮 merge 扫描全部边；cold operation counter 固定记录 5 次全边扫描，RAG merge 只更新局部邻居。
4. Invalid region 不再从 single triangles 重建，而是从已有 superfaces 开始；unsupported residue 保持 mesh-backed freeform。
5. fast 模式不再完整重复三 preset；audit 模式才允许额外对照。
6. 每个 field port 平均执行 1.57 次 A* path search。
7. 单次 trace 平均扩展 9.52 states，最大 192。
8. raw old strict complete 209 arcs 到新 pre-MIQ 44 arcs，减少 78.9%；若以新 complete 61 为分母，pre-MIQ 减少 27.9%。
9. primary search MIQ calls 从 11 降到 3，减少 72.7%；最终三档验证另有固定 6 次 candidate/reference MIQ。
10. 没有以质量换速度：reference recall 97.65%，feature alignment 从 97.18% 提升到 100%，planarity 和 scaled Jacobian 均改善，全部最终 gate 通过。
11. 不再快速增长：model4 16x face refinement 仍为 52 semantic arcs；cylinder 16x refinement仍为 48 arcs。
12. 剩余瓶颈是少量 exact nonlinear fit、较远 semantic target 的 A* trace、外部 MIQ 进程启动，以及 mandatory sharp structure造成的 pre-MIQ edge floor。更大模型仍应重点 profile field target heuristic 与 persistent transition cache 粒度。

## 测试与证据

新增 `tests/test_performance_v2.py` 中要求的 20 个 operation-count 测试。Linux 远端全套结果为 `130 passed in 12.53s`。Windows 本地的纯 Python geometry/field/performance 相关测试通过；完整 gate 测试依赖 Linux libigl 和 POSIX 可执行文件，以远端全套结果为准。

核心证据文件：

```text
performance_baseline.json / .csv / .md
performance_after.json / .csv
performance_comparison.md
geometry_profile.pstats
field_profile.pstats
selection_profile.json
scaling_results.csv / .md
operation_counters.json
cache_report.md
final/final_validation/final_validation.json
final/final_validation/evaluate_3d.json
```
