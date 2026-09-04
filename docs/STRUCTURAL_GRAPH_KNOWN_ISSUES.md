# Structural Graph：当前已知问题

## 结论

当前自动 Structural Graph 可以生成格式合法、完全落在真实网格边上的 graph，但尚不能保证这些边适合作为 MIQ hard features。主要风险是 geometry segmentation 过细，而候选边在跳过 selection 时被无条件并入后端约束。

因此，当前的 `complete_candidate_edges.txt` 应视为“候选结构图”，不能直接视为经过验证的最终结构线集合。

## 生成机制中的风险点

1. geometry graph 先按二面角过分片，再对区域拟合 plane/cylinder/cone。
2. 不同 patch 之间的所有真实网格边都会进入 geometry candidate graph。
3. 跨 `strict`、`balanced`、`permissive` 的稳定性和拟合余量只用于计算 confidence，不自动删除低 confidence arc。
4. field completion 从 residue-1/3 奇点追踪稳定 separatrix，然后与 geometry edges 做集合并集；它不会替换错误的 geometry edges。
5. 如果跳过 whole-arc selection，所有 candidate edges 都会成为 hard features。

## model4 失败案例（2026-08-28）

输入网格：226 vertices、448 triangles、672 unique mesh edges。

| 项目 | 自动 full graph | 已验证的人工/组合 graph |
|---|---:|---:|
| geometry edges | 202 | 85 |
| field completion 新增边 | 37 | 0（该对照文件已组合完成） |
| 送入后端的边 | 239 | 85 |
| 占原网格边比例 | 35.6% | 12.6% |
| degree >= 4 的 graph 顶点 | 88 | 0 |
| cycle rank | 115 | 7 |
| 面侧 hard features | 478 | 170 |

自动 graph 的 239 条边包含了已验证 graph 的全部 85 条边，但额外增加了 154 条边。问题不是缺少正确主干，而是额外约束过多且拓扑复杂。

geometry 阶段使用 `strict` 预设后：

- 58 个初始区域中有 36 个拟合失败并被拆分；
- 最终得到 106 个 patch，全部拟合为小平面；
- 生成 198 条 geometry arc，其中 194 条只有一条网格边；
- `strict/balanced/permissive` 分别产生 202/131/79 条边。

这表明 graph 很大一部分来自过分片产生的短 patch boundary，而不是稳定的宏观结构线。

## 后端表现

旧后端实验中，自动 239-edge graph 作为 hard features 时：

- `gsize=30/50/80`：MIQ 结束，但 QEx 报告退化 UV 三角形，输出 0 vertices / 0 quads；
- 日志反复出现 `Logic error: Traced into degenerate triangle (a cap).`；
- `gsize=120`：QEx 返回 0，但只输出 18 vertices、13 quads、1236-byte OBJ；
- 该小网格非闭合，存在 8 条边界边，feature alignment 为 `0/99`，并包含翻转或非正四边形。

`gsize=120` 是“进程成功、结果失败”的典型案例，不能记为恢复成功。

相同 model4 使用 85-edge graph 和 `gsize=30` 时得到 844 个闭合纯四边形，feature alignment 为 97.18%；不提供结构边时得到 901 个纯四边形。这说明可选结构约束本身可以工作，主要问题集中在自动 graph 的内容和密度。

## 当前使用原则

- 每个模型都保留“不提供结构边”的方向场基线。
- `gsize` 按模型自适应；增大 gsize 可以作为 QEx 诊断手段，但不能替代质量验收。
- 自动 graph 在传给后端前运行 whole-arc selection，或至少按置信度、arc 长度、junction degree、cycle 和 MIQ UV 兼容性筛选。
- 同时跑 `strict/balanced/permissive`，不要默认 strict 是最佳 graph。
- 只有同时通过 UV、拓扑、几何质量和结构线对齐检查，才将后端尝试标记为成功。

## 待改进方向

1. 将 geometry confidence 从记录字段变成实际选择依据。
2. 抑制单边 arc 和由微小平面 patch 产生的内部边界。
3. 对高阶 junction、短环和高 cycle-rank 子图设置拓扑正则或预算。
4. 在发布 complete graph 前运行 MIQ-only UV compatibility gate。
5. 将“命令成功”和“科学上有效的 quad mesh”拆成两个独立状态。

## v2 第一阶段状态（2026-08-29）

上述 1–5 中与候选图密度和 MIQ/QEx 消费有关的部分已实现第一版：统一诊断、whole-arc 静态预筛、拓扑预算、批量 MIQ 兼容性搜索和选择后的 coherence cleanup。model4 的自动图从 239 条候选边降至 114 条静态候选边，最终选出 95 条 MIQ-compatible 边；最终三个分量含 59、26、10 条边，不再有单边、两边或孤立三角形分量。`gsize=30` 下 QEx 返回 835 vertices / 833 closed pure quads，精确拓扑 Gate2 通过。

这不等同于全部科学质量门禁通过：当前结果的 symmetric surface p95 为 `1.403e-3`，max 为 `1.404e-2`，超过冻结的 `1e-3 / 1e-2` 阈值。因而本阶段结论是“已解决过密导致的 MIQ/QEx 崩溃并得到拓扑合法输出”，不是“model4 自动图已达到最终质量”。完整审计见 [`STRUCTURAL_GRAPH_V2_PHASE1.md`](STRUCTURAL_GRAPH_V2_PHASE1.md)。
