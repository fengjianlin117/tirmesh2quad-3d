# Structural Graph 全算法流程

本文描述当前 Structural Graph v2 从三角网格与四向场输入，到 geometry graph、complete graph、MIQ-compatible selected graph，以及最终 MIQ/QEx 验证的完整生产流程。

## 2026-09-04 重构效果

本轮重构没有改变公开 graph/field/backend 文件契约，重点是把已经验证过的实现收敛成单一路径：

- OBJ 只解析一次；`core.io.Mesh` 是唯一网格表示，旧 `core.mesh` 仅保留薄兼容别名，不再有第二套解析与拓扑实现；
- field trace 只保留单标签 lifted-state A*，删除旧多标签 tracer 和运行时切换；
- MIQ whole-arc selection 只保留 mandatory-first forward batch 算法，删除旧的反向逐批删边算法和基于 `__module__` 的隐式分发；
- geometry、field 和 initialization 输出统一使用同一个 no-replace 原子目录发布器；
- 删除没有仓内调用方的 NeurCross OCN/U-Net 原型和重复 MIQ/QEx Python 提取脚本，quadrangulation 统一由 `backend/` 负责；
- 修复 batch 到达最大拆分深度时只记录第一个失败 arc 的遗漏，现在每个候选都必然进入 selected 或 rejected；
- 删除未生效的 `max_pair_trials` 参数，减少“配置看似有效、实际不参与算法”的误导。

重构后本地完整回归为 123 passed、1 skipped；其余 7 项是 Windows 缺少 libigl、POSIX process-group/symlink 权限和直接执行 shell 脚本造成的既知环境差异，需以服务器 Linux 回归为最终结果。实验数据、模型权重和运行产物继续放在仓库外，不参与代码发布，也不会在没有明确范围时被批量删除。

## 1. 总体流程

```mermaid
flowchart TD
    A[Triangle OBJ] --> B[网格审计与拓扑构造]
    B --> C[Superface region growing]
    C --> D[Coarse regions]
    D --> E[Primitive fit cascade]
    E --> F[增量 RAG + versioned merge heap]
    F --> G[单一 merge hierarchy]
    G --> H[Region-pair boundary scoring]
    H --> I[Mandatory / Optional / Rejected]
    I --> J[Boundary tracing + arc compression]
    J --> K[Geometry Structural Graph]

    L[NeurCross F x 6 field] --> M[方向场归一化与奇点审计]
    K --> N[Semantic targets]
    M --> O[Separatrix ports 与 cheap prescore]
    N --> O
    O --> P[Cached lifted-state A*]
    P --> Q[Adaptive persistence]
    Q --> R[Conflict + duplicate filtering]
    R --> S[Complete Structural Graph]
    K --> S

    S --> T[Whole-arc static prefilter]
    T --> U[Mandatory-first forward batch MIQ]
    U --> V[Selected Structural Graph]
    V --> W[0.8x / 1.0x / 1.25x MIQ]
    W --> X[Primary graph 单次 QEx]
    X --> Y[Topology / Surface / Quality gates]
```

选择和删除的最小单位始终是完整 semantic arc，不是任意拆散的 mesh edge。只有最终 `selected_structural_graph.json` 的 edge union 才能作为 backend hard features。

## 2. 输入契约与公共拓扑

### 2.1 Triangle mesh

输入 OBJ 必须是确定面序的三角网格。Field completion 默认要求闭合、可定向、二流形。加载时一次性构造：

- face normals、areas、centers；
- unique edges 和 edge→incident faces；
- face adjacency；
- vertex→faces、vertex→edges；
- edge length、dihedral、bbox diagonal；
- mesh SHA256。

所有发布的结构边必须是真实 mesh edges，graph 的 vertex/face count、face order 和 index base 必须与输入一致。

### 2.2 Cross field

NeurCross 输入为每个 face 两个三维方向，即 `F x 6`。Adapter 检查两个方向均非零、有限、相切、正交，并满足 `beta = face_normal × alpha` 的约定；它们分别归一化但不会被静默投影或替换。适配结果可输出 `PD1.txt` 和 `PD2.txt`。

## 3. Geometry Structural Graph

入口：

```python
extract_geometry_graph(mesh, preset="balanced", geometry_mode="fast")
```

### 3.1 Resolution-aware superfaces

算法从最小未分配 face id 开始局部 region growing。相邻 face 只有同时满足以下条件才加入：

1. 不跨越 mandatory sharp edge；
2. 内部 dihedral、normal variation 和 curvature jump 合法；
3. 累计面积不超过总表面积的配置比例；
4. 累计直径不超过 bbox diagonal 的配置比例。

默认关键值为：

```text
target area / total area  = 0.0125
maximum area / total area = 0.0600
maximum diameter / bbox   = 0.40
mandatory sharp angle     = 30 degrees
```

规模控制不使用固定 triangle count 或 hop count。每个 face 只被正常接纳一次，构造复杂度为 `O(F + E)`。输出保留 `face → superface → fit patch → structural region` 的映射。

### 3.2 Coarse regions 与 invalid split

初始 region 由 seed-dihedral segmentation 产生。每个 coarse region 先尝试 primitive cascade。若无法合法拟合，不再拆成 single triangles，而是映射到已有 superfaces，并以 superface 为合并原子。

最终仍不能由 plane/cylinder/cone 表达的连通残片作为精确 mesh-backed `freeform` region 发布。这样既不递归碎裂，也不伪造解析 primitive 参数。

### 3.3 可组合的 region statistics

每个 region 保存：

```text
total area
area-weighted centroid
second moment / covariance
normal mean / normal second moment
bbox min/max
curvature summary
deterministic bounded samples
primitive proxy
region version
```

合并 `A`、`B` 时，面积、质心和二阶矩按面积权重组合，bbox 取 union，sample 做确定性有界降采样。Cheap merge estimate 因此不需要重新遍历 `faces(A ∪ B)`。

### 3.4 Coarse-to-fine primitive fitting

候选依次执行：

```text
mandatory-sharp rejection
  -> normal/curvature cheap rejection
  -> primitive-type compatibility
  -> covariance plane proxy
  -> exact plane fit（必要时）
  -> curved plausibility classifier
  -> cylinder 或 cone bounded fit
  -> exact nonlinear refinement（仅临界/最终候选）
```

Plane proxy 以充分 margin 通过后，不再运行 cylinder/cone。Plane 不合适时才根据 normal variation 和 curvature 判断 cylinder、cone 或 unsupported，并且一次只拟合一个 plausible curved type。

两级采样均可配置：

```text
proxy_fit_samples = 96
exact_fit_samples = 512
```

Primitive 合法性同时检查 normalized RMS 和 normal P95 error。

### 3.5 一次性 Region Adjacency Graph

RAG 只通过一次 mesh-edge scan 构建：

```text
node = region id + faces + sufficient statistics + proxy + version
edge = region pair + boundary edges + length + dihedral/curvature/salience
```

两个 region 合并后，与邻居 `N` 的边界按下式组合：

```text
boundary(A ∪ B, N) = boundary(A, N) ∪ boundary(B, N)
```

不会在每轮重建全长 `face_to_region`、重扫 `mesh.edge_faces` 或重算全部邻接。

### 3.6 Versioned priority queue

合法 merge candidate 进入稳定 heap：

```text
(objective_delta,
 left_region_id,
 right_region_id,
 left_version,
 right_version,
 stable_tie_breaker)
```

Pop 后，version 不匹配或已不相邻的 entry 作为 stale 丢弃。成功合并时只组合相关节点和边界统计，并为新 region 及其直接邻居重新入队。近似复杂度为：

```text
O(E) + O((R + B) log R) + bounded expensive-fit cost
```

### 3.7 单一 merge hierarchy

生产默认 `--geometry-mode fast`，只构建一套 fine-to-coarse hierarchy。Boundary 记录其消失阈值、存续层级和 persistence；strict/balanced/permissive 尽量解释为同一 hierarchy 的不同 cut。

只有 `--geometry-mode audit` 才允许额外执行 preset 对照，生产路径不重复三套完整 segmentation。

### 3.8 Boundary early filtering

最终 regions 确定后，先在 region-pair 层聚合 boundary length、mean/max/P95 dihedral、merge loss、primitive transition、curvature jump、persistence 和 utility，再分类：

- `mandatory`：真实 sharp structure，不能被 optional budget 删除；
- `optional`：具有足够 salience、persistence 或 primitive-transition 证据；
- `rejected`：弱、孤立或低 persistence，不进入 edge tracing。

### 3.9 Boundary tracing 与 arc compression

只对 mandatory 和预算内 optional boundary 追踪：

1. 构造 boundary-edge 子图；
2. 从 degree != 2 的 semantic endpoints 开始；
3. 将 degree=2 连续 chain 合并为一条 arc；
4. 剩余全 degree=2 分量成为 closed loops；
5. 合并连续、同语义、低转角 chains；
6. 删除完全包含的重复表示；
7. 合并 close junctions；
8. Closed loop 使用 Booth minimal rotation 做 `O(L)` canonicalization。

Optional budget 基于 structural regions、semantic nodes、mandatory arcs 和拓扑复杂度，不按原始 face/edge 数的固定比例硬截断。它先保留全部 mandatory，再按 utility 和 endpoint coverage 选择 optional。

### 3.10 Geometry 输出

```text
geometry_structural_graph.json
geometry_candidate_edges.txt
geometry_arcs.obj
face_patch_ids.txt
```

Patch 保存 face support、surface type、primitive parameters、fit errors 和面积。Arc 保存完整 mesh-edge chain、端点、相邻 patches、constraint、confidence 和 boundary evidence。

## 4. Geometry initialization（可选）

Geometry graph 可以为 NeurCross 生成初始四向场：从合法 primitive patch 提取局部主方向，沿连接做一致 transport，再通过 harmonic/connection-weighted 求解传播到其他 faces，输出满足 `F x 6` 契约的 initialization field。它只服务于训练初始化，不替代训练后的 field，也不是 MIQ hard-feature selection。

## 5. Field Graph Completion

入口：

```python
complete_field_graph(mesh, field, geometry_graph, config=TraceConfig(...))
```

### 5.1 Cross transport 与奇点审计

每个 face 的两条方向形成四个等价 branches。跨共享 edge 时，算法用 proper minimal rotation 对齐相邻 face normals，再确定 transported branch；相同 vertex/face/branch transport 会缓存。

围绕每个 mesh vertex 按拓扑顺序运输 branch，累积 quarter-turn mismatch，得到 mod-4 residue 和 rounding margin：

- residue 1/3 可以产生 separatrix ports；
- residue 2 仅作 termination target 和诊断，不产生 ports；
- backend singularity artifact 如存在，会参与一致性审计。

### 5.2 Ports 与 cheap prescore

每个 port 记录 source/next vertex、support face、branch、structural region、initial alignment、rounding margin，以及是否与已有 mandatory direction 重复。

Prescore 综合 singularity stability、rounding margin、initial alignment、region size、local coherence、target availability 和 mandatory-direction duplication。无 semantic target 或明显无价值的重复方向可在 path search 前拒绝，且必须记录原因。

### 5.3 Semantic targets

目标仅包括：

```text
singularities
geometry arc endpoints
degree != 2 semantic junctions
少量 closed-loop anchors
显式 attachment anchors
```

结构线内部普通 degree-2 mesh vertices 不作为 target。因此细分只增加单条 arc 内的 mesh-edge 数，不会线性增加 target 或 semantic arc 数。

### 5.4 Lifted-state graph 与缓存

A* 的物理状态由 directed mesh edge、support face、transported branch 和 structural region 决定。Transition 必须保证 edge/face incidence、branch transport、region crossing 和 geometry constraints 合法，且 step cost 非负。

复用的缓存包括：

```text
incident_edge_faces_cache
vertex_face_transport_cache
lifted_transition_cache
region_state_graph_cache
semantic target heuristic cache
```

### 5.5 单标签 A*

生产只保留单标签 A* tracer。每个 state 只保存：

```text
best_cost[state]
parent[state]
hop_count[state]
alignment_error[state]
finalized state
```

不保存每个 label 的完整 visited-vertex frozenset。Open trace 的正权最短路由由 finalized state 保证。旧多标签 tracer 及其运行时分支已经在等价回归验证后删除，避免同一问题维护两套实现。

代价为 edge length 乘以 alignment/turning penalty。KD-tree 到最近 semantic target 的 Euclidean distance是不超过真实路径长度的 admissible heuristic。

### 5.6 Progressive physical bound

首次搜索的 cost bound 为 `initial_max_normalized_path_cost × bbox_diagonal`。若高 prescore port 仍未解决，只扩大一次 `progressive_widening_factor`；再次失败即拒绝。`max_hops` 和 `max_states` 只是安全上限。

### 5.7 Adaptive persistence

每个 port 不再固定运行三次：

1. 运行 nominal penalty；
2. 无路径或质量差则立即拒绝；
3. Nominal 合格才运行第二 penalty；
4. 前两条 endpoint 一致且 edge-overlap margin 明确，则跳过第三次；
5. Endpoint 不一致、overlap 临界或配置明确要求时，才运行第三 penalty；
6. 按 endpoint agreement、edge Jaccard 和 minimum persistence 选择代表 trace。

所有跳过、失败和拒绝均保留 reason。

### 5.8 合法性、冲突与 duplicate filtering

候选 field trace 必须满足 minimum edge count、首次 semantic target termination、geometry-overlap、persistence、alignment 和 confidence 条件，并且不能与已接受 arc 共享非法 edge 或在普通顶点相交。

Near-duplicate 检测只在 endpoint pair、region pair、shared-edge inverted index、spatial corridor 和 length-range buckets 内比较，不执行全量 `O(C²)` 比较。

### 5.9 Complete graph

```text
complete arcs  = geometry arcs ∪ accepted field arcs
complete edges = union(mesh-edge chain of complete arcs)
```

Field completion 不删除 geometry arcs。输出：

```text
complete_structural_graph.json
complete_candidate_edges.txt
complete_graph.obj
field_arcs.json
```

默认 `--diagnostic-level summary` 只保存统计、hash、端点、质量、decision/reason 和 selected paths；`full` 才保存所有 rejected penalty paths 和 queue/debug 数据。

## 6. Whole-arc 静态预筛

Complete graph 在调用 MIQ 前按完整 arc 筛选：

1. 全部 hard mandatory arcs 进入 mandatory set；
2. Optional arcs 计算 structural utility；
3. 删除低 confidence field fragments；
4. 删除缺少 preset/persistence 支持的 geometry fragments；
5. 抑制 micro-patches、孤立小分量和 near duplicates；
6. 应用普通 junction degree、cycle rank 和 edge budgets；
7. 保留主要 components、semantic endpoint coverage 和 mandatory connectivity。

预算不能覆盖 mandatory 约束。每条 arc 都发布 score、decision 和具体 rejection reason。

## 7. Mandatory-first Forward Batch MIQ Selection

入口：

```python
run_selection(mesh, graph, PD1, PD2, output, MIQConfig(...))
```

### 7.1 Reference 与 mandatory baseline

先在 primary gsize 下运行一次没有外部 features 的 MIQ，得到 reference UV diagnostics。随后只加入 hard mandatory geometry arcs：

- 通过：作为 forward selection 初始图；
- 自动检测 mandatory 冲突：只有显式记录 `auto_mandatory_conflict` 后才允许降级；
- 用户指定或真实 hard feature 不能静默删除；
- mandatory-only 失败时不继续添加 optional。

### 7.2 Static conflict graph

预构造 `arc→faces/vertices/edges` 以及反向索引。Cheap conflict evidence包括 shared edge、illegal crossing、高阶 junction、小 cycle、near duplicate、same field port、endpoint capacity 和 local constraint density。互不冲突的 optional arcs 被分到同一 batch。

### 7.3 Forward batch addition

Optional arcs 按 utility 降序处理：

```text
batch passes MIQ -> 接受整批
batch fails MIQ  -> 确定性二分并递归定位冲突 arcs
```

算法不从 raw complete graph 做逐 arc leave-one-out。结束后只允许对已选中的小 optional set 做 bounded cleanup，并对最终 set 单独再跑一次 primary MIQ，避免依赖 MIQ 单调性假设。

### 7.4 Gate 1、预算与缓存

Candidate 相对 reference 检查 MIQ return code、新增 zero/near-zero UV faces、global/local orientation flips 和 normalized UV area quantiles。

默认预算：

```text
soft_miq_call_budget  = 15
hard_miq_call_warning = 20
max_batch_split_depth = 6
```

MIQ cache key 包含 mesh hash、PD1/PD2 hash、hard-edge-set hash、gsize、backend config、schema 和 code version。相同 graph state 不会重复调用 backend。

### 7.5 Selected graph 输出

```text
selected_structural_graph.json
selected_hard_edges.txt
compatibility_report.json
compatibility_iterations.jsonl
rejected_arcs.json
cache_report.json / .md
```

## 8. Final multi-gsize 与 QEx

搜索阶段只用 primary gsize。唯一最终图验证：

```text
round(0.8 × primary)
primary
round(1.25 × primary)
```

每档分别运行 no-feature reference MIQ、selected-edge candidate MIQ 和 Gate 1。只有 primary candidate 通过后才执行一次 QEx。

### 8.1 Gate 2：拓扑

检查全四边形、degenerate/duplicate/repeated-vertex faces、self edges、manifold edges/vertices、orientation、components、boundary loops、closedness 和 Euler characteristic。

### 8.2 Gate 3：表面

将 quads 固定三角化，双向计算 input→output 和 output→input 距离，以 input bbox diagonal 归一化。P95 使用 deterministic area samples；max population还包含顶点、边中点和面中心。冻结阈值为：

```text
symmetric P95 / bbox <= 1e-3
symmetric max / bbox <= 1e-2
```

### 8.3 Quad quality

额外报告 planarity mean/P95/max、scaled Jacobian min/P05/mean、invalid corners/faces、feature alignment 和 quad/vertex 数。流程明确区分进程成功、拓扑合法、表面合法和网格质量；返回码 0 不能替代科学验证。

## 9. Persistent cache 与诊断

`PersistentCache` 使用 versioned key、临时文件和 atomic rename。Identity至少包含 mesh SHA256、field SHA256（适用时）、相关 config、schema 和 code version。主要 namespace 为 superfaces/segmentations、field completion 派生结果和 MIQ edge-set evaluations。

Cold run 必须使用空 cache；warm run复用同一目录。报告 hits、misses、writes、hit ratio、entry count 和 disk bytes。

Operation counters覆盖：region/superface/merge 数、RAG heap、full-edge scans、cheap/exact/nonlinear fits 与 nfev、boundary rejection、semantic arcs、ports、A* traces/states/queue、transition hits、duplicate comparisons、pre-MIQ candidates、MIQ calls/cache hits 和 QEx calls。性能测试以这些确定性操作数为主要断言，wall time 只作实验记录。

## 10. 总体复杂度

令 `F/E/R/B/P/S/C/M` 分别表示 faces、mesh edges、regions、RAG boundaries、ports、每次可达 lifted states、semantic candidates 和实际 MIQ evaluations：

```text
Mesh/topology       O(F + E)
Superfaces          O(F + E)
RAG construction    O(E)
Incremental merges  O((R + B) log R)
Primitive fitting   bounded candidates × bounded samples
Boundary tracing    O(published boundary edges)
Field A*            O(actual searches × S log S)
Duplicate detection O(C + bucket-local comparisons)
Static prefilter    O(C + candidate edge incidences)
MIQ selection       O(M × backend cost), M 有预算
Final validation    固定 6 次 MIQ + 1 次 QEx
```

它消除了旧流程中的三套完整 segmentation、merge rounds × 全边扫描、每候选同时拟合三种 primitive、每 port 固定三次 history-label 搜索、全量 `O(C²)` duplicate matching、raw leave-one-out MIQ，以及每个中间状态的 multi-gsize/QEx。

## 11. 本次修改得到的实际效果

所有结果均来自同一台远端服务器、同一个 model4 输入。输入包含 226 vertices、448 triangles 和 672 unique mesh edges。旧代码在修改前完成 cold profiling 并保存源码 SHA256；新代码分别测量 cold run、warm-cache run、operation counters、三分辨率 scaling 和最终 MIQ/QEx 输出。

完整实验目录：

```text
/mnt/data2/trimesh2quad/research_runs/2026-09-04_structural_graph_v2_performance/
```

### 11.1 性能变化

| 指标 | 修改前 | 修改后 | 变化 |
|---|---:|---:|---:|
| Geometry cold wall time | 19.03 s | 0.53 s | 35.9x faster |
| Geometry warm wall time | 13.90 s | 0.35 s | 39.7x faster |
| Geometry + Field cold wall time | 20.03 s | 1.22 s | 16.4x faster |
| Field cold wall time | 1.00 s | 0.69 s | 31.0% faster |
| Peak RSS | 70,376 KiB | 66,032 KiB | -6.2% |
| Nonlinear primitive fits | 41 | 1 | -97.6% |
| Third-penalty traces | 56 | 2 | -96.4% |
| MIQ search calls | 11 | 3 | -72.7% |
| Selection cold time | 3.51 s | 0.96 s | 3.7x faster |
| Selection warm-cache time | — | 0.17 s | 2 cache hits |

旧 geometry profile 中最耗时的三个逻辑函数是 `fit_best_primitive`、`fit_cone` 和 `fit_cylinder`。新 fit cascade 将 41 次非线性拟合减少到 1 次；cold run 只产生 56 次 least-squares nfev。

Geometry cold operation counters：

```text
initial regions              26
invalid initial regions      15
superfaces                   67
accepted region merges       25
RAG candidates               219
RAG heap pushes / pops       43 / 43
RAG stale entries            18
full mesh-edge scans         5
cheap fits                   69
exact plane fits             66
nonlinear cylinder fits      1
nonlinear cone fits          0
least-squares total nfev     56
primitive cache hits/misses  82 / 69
```

Geometry 不再按 merge round 扫描全网格；5 次全边扫描来自固定的构造和发布阶段，不随 merge 数量增长。

### 11.2 Geometry 和候选规模

| 图阶段 | 修改前 | 修改后 |
|---|---:|---:|
| Geometry patches | 36 | 26 |
| Geometry semantic arcs | 66 | 52 |
| Geometry mesh edges | 131 | 121 |
| Complete semantic arcs | 209（旧 strict complete） | 61 |
| Pre-MIQ arcs | 104 | 44 |
| Pre-MIQ mesh edges | 114 | 127 |
| Final selected arcs | 85 | 40 |
| Final selected mesh edges | 95 | 109 |
| Candidate/final arc ratio | 1.22 | 1.10 |

新 complete graph 的 61 条 arcs 由 52 条 geometry arcs 和 9 条 field arcs 组成。静态预筛将其降为 44 条 pre-MIQ arcs；forward selection 最终保留 40 条 arcs。

Pre-MIQ edge 数 127 比约 100–120 的软目标高 7，但其中 109 条来自最终 mandatory-dominant graph。为了保留真实 sharp structure，没有用硬截断删除这些边。最终 ordinary degree≥4 节点为 0；cycle rank 为 14，略高于约 10 的软目标，同样没有以删除 mandatory arcs 的方式强行达标。Optional single-edge arc 数为 0。

### 11.3 Field tracing 效果

model4 共审计出 16 个 singularities 和 56 个 ports：

```text
实际 A* calls             88
平均 calls / port         1.57
nominal trace attempts    76（含一次 progressive retry）
second penalty traces     10
third penalty traces      2
nominal 后提前拒绝         46 ports
total expanded states     838
average states / A*       9.52
maximum states / A*       192
maximum queue size        216
transition cache hits     2064
```

旧流程对 56 个 ports 固定运行 168 次搜索。新流程实际运行 88 次，减少 47.6%；第三 penalty 从 56 次降到 2 次。

旧代码没有 state-expansion counter，cProfile 只能得到 552 次 heap-pop proxy；它与新 `AStar_states_expanded` 的定义并不完全相同，因此不能宣称 expanded states 达到了减少 80% 的软目标。新 semantic targets 更少但更远，剩余 trace 单次可能更长，这是当前 Field 阶段仍可继续优化的部分。

Near-duplicate 的理论全量比较为 36 对，bucket filtering 后实际只比较 12 对，没有发现 duplicate cluster。

### 11.4 持久缓存效果

Geometry cache cold run 为 2 misses、2 writes，warm run 为 2 hits、0 misses，hit ratio 为 1.0。缓存磁盘占用如下：

```text
geometry cache    19,632 bytes
field cache       69,095 bytes
MIQ cache          8,335 bytes
total             97,062 bytes
```

Selection warm run 命中 2 个候选 MIQ 结果，只重新执行无 external features 的 reference，运行时间从约 0.96 s 降到 0.17 s。

### 11.5 分辨率缩放效果

三档输入通过 deterministic midpoint subdivision 生成，只保存在实验目录中，没有修改正式输入。

| 模型 | Faces low/medium/high | Superfaces | Patches | Semantic arcs | Arc mesh edges | Geometry 指数 p |
|---|---|---|---|---|---|---:|
| model4 | 448 / 1792 / 7168 | 67 / 107 / 101 | 26 / 26 / 26 | 52 / 52 / 52 | 121 / 242 / 484 | 0.668 |
| Cylinder CAD | 64 / 256 / 1024 | 44 / 76 / 76 | 18 / 18 / 18 | 48 / 48 / 48 | 48 / 96 / 192 | 0.516 |

两组 geometry scaling exponent 均低于 1.3。面数增加 16 倍时，单条物理结构线包含的 mesh edges 正常增加，但 patches 和 semantic arc count 完全稳定，没有随三角形数量线性增长。

### 11.6 Reference coverage 与最终网格质量

最终 selected graph 与人工验证的 85-edge reference 比较：

```text
reference edges             85
covered reference edges     83
reference recall            97.65%
selected mesh edges         109
ordinary degree >= 4 nodes  0
```

最终选择采用 primary `gsize=38`。相邻三档为 30、38、48，三档 MIQ 均满足：

```text
return code       0
zero UV faces     0
near-zero faces   0
orientation flips 0
```

最终只运行一次 QEx，得到：

```text
output vertices   1340
output quads      1338
triangles         0
closed            true
connected         true
manifold          true
Euler             2
degenerate faces  0
duplicate faces   0
```

表面与质量对照：

| 指标 | 旧结果 | 修改后 | 结论 |
|---|---:|---:|---|
| Sharp-feature alignment | 97.18% | 100.00% | improved |
| Surface symmetric P95 / bbox | 1.403e-3 | 3.715e-4 | improved，且通过 1e-3 |
| Surface symmetric max / bbox | 1.404e-2 | 4.772e-3 | improved，且通过 1e-2 |
| Planarity P95 | 0.025503 | 0.015995 | improved |
| Planarity mean | 0.005028 | 0.002591 | improved |
| Scaled Jacobian mean | 0.934875 | 0.945863 | improved |
| Scaled Jacobian P05 | 0.711632 | 0.733474 | improved |

修改过程中曾验证 45° sharp threshold：它虽然得到拓扑合法的 QEx 输出，但 30° feature alignment 只有 77.78%。最终采用通用的 30° mandatory-sharp 配置后，99/99 sharp features 全部对齐，surface、planarity 和 scaled Jacobian 也优于旧结果。这一选择遵循“科学有效性和结构覆盖优先于更小候选图”的原则。

### 11.7 测试结果

新增了 20 个针对算法复杂度和候选规模的测试，主要断言 operation counts，而不是不稳定的极短 wall time。远端 Linux 完整测试结果：

```text
130 passed in 12.53s
```

完整性能说明和原始对照表另见 `docs/STRUCTURAL_GRAPH_V2_PERFORMANCE.md`。

## 12. 推荐 CLI 顺序

```bash
cd structural_graph

python -m structural_pipeline geometry \
  --mesh input.obj --preset balanced --geometry-mode fast \
  --cache-dir /path/to/run/cache --output /path/to/run/geometry

python -m structural_pipeline complete \
  --mesh input.obj --field cross_field.txt \
  --geometry-graph /path/to/run/geometry/geometry_structural_graph.json \
  --alignment-penalties 1 4 16 \
  --diagnostic-level summary --cache-dir /path/to/run/cache \
  --output /path/to/run/complete

python -m structural_pipeline select \
  --mesh input.obj --pd1 PD1.txt --pd2 PD2.txt \
  --graph /path/to/run/complete/complete_structural_graph.json \
  --miq-executable /path/to/run_miq_from_field_full \
  --near-zero-threshold 1e-5 --gsize <primary-gsize> \
  --cache-dir /path/to/run/cache --output /path/to/run/selection

python -m structural_pipeline validate-final \
  --mesh input.obj --pd1 PD1.txt --pd2 PD2.txt \
  --graph /path/to/run/selection/selected_structural_graph.json \
  --miq-executable /path/to/run_miq_from_field_full \
  --qex-executable /path/to/run_qex_from_miq \
  --near-zero-threshold 1e-5 --gsize <primary-gsize> \
  --surface-p95-threshold 1e-3 --surface-max-threshold 1e-2 \
  --cache-dir /path/to/run/cache --output /path/to/run/final_validation
```

所有输出目录必须不存在，以防覆盖已有实验。实际性能、model4 数值和缩放验证见 `docs/STRUCTURAL_GRAPH_V2_PERFORMANCE.md`。
