# TriMesh2Quad 3D 交接

> 更新时间：2026-09-03（Asia/Shanghai）
> 后端现行契约：方向场为必需输入，结构边为可选输入；只有提供非空结构边时才启用 hard features。旧实验名称和路径中的 `mode2/mode3` 仅是历史标识。

## 当前状态

- 三模块 monorepo：`neurcross/`、`structural_graph/`、`backend/`。
- NeurCross 来源：geometry-initialization `contract_v2`，提交 `5732efd04a39b5b55418bdaff69a51882cacd540`。
- Backend 来源：`backend-rewrite`，提交 `8f313b97b38457142474e75798ea897d491c7d49`。
- 后端现已删除模式分发、自动尖锐边检测及两个旧运行脚本，统一入口为 `backend/scripts/run_backend.sh`。
- `gsize` 仍由每个模型显式选择，统一入口和 Structural Graph CLI 均不提供固定默认值。
- Structural Graph 当前测试：110 passed。
- NeurCross geometry initialization 测试：32 passed。
- 完整本机交接：`D:\NeurCross\handover.md`。
- 详细问题数据：`STRUCTURAL_GRAPH_KNOWN_ISSUES.md`。

## model4 核心证据

model4 有 226 vertices、448 triangles、672 unique mesh edges。

- strict geometry graph：106 个全平面 patch、198 arcs、202 edges。
- 198 条 arc 中 194 条只有一条网格边，说明发生严重过分片。
- field completion 接受 11 条 arcs、增加 37 条边，complete graph 共 239 条边。
- 已验证 graph 只有 85 条边，并且这 85 条全部是自动 geometry graph 的子集。
- 自动 graph 多出 154 条边，产生 478 个 face-local hard features；已验证 graph 只有 170 个。
- 自动 graph 在 `gsize=30/50/80` 下 QEx 因 degenerate UV triangles 失败。
- `gsize=120` 虽返回 0，但只有 18 vertices、13 quads、1236 bytes，非闭合且 feature alignment 为 0%，属于假成功。
- 85-edge graph + `gsize=30`：844 个闭合纯四边形，feature alignment 97.18%。
- 不提供结构边 + `gsize=30`：901 个纯四边形。

根因集中在 geometry graph：strict 将模型拆成大量小 patch，所有 patch boundary 都成为 candidate；confidence 只记录不筛选。field completion 只与 geometry edges 求并集，无法移除错误边。跳过 whole-arc selection 后，全部 candidate 会成为 hard features。

## 下一步

1. 保留现有 model4 graph 和 backend 输出为失败基线，不覆盖。
2. 给 arc 和全图补齐可审计诊断：长度、patch 面积、confidence、preset support、degree、junction、cycle rank、edge ratio。
3. 比较 strict/balanced/permissive，不默认 strict。
4. 以 whole arc 为选择原子，将 confidence/preset stability 真正用于 selection。
5. 检查并强化 `structural_pipeline/workflows/selection.py` 的 MIQ compatibility gate。
6. 后端只消费 selected graph 导出的可选结构边，不直接消费未经筛选的 complete graph。
7. 区分程序返回成功与科学上有效的 quad mesh，拒绝 0/极小网格、退化 UV、错误边界、翻转和 0% alignment。
8. model4 修复后对其他模型回归，禁止为单模型硬编码。

## 验收

- 从 `gsize=30` 开始，自适应尝试但不以增大 gsize 替代质量检查。
- 输出数量级合理、pure quad、拓扑有效；闭合输入应无边界。
- UV 不退化，3D quality 和 surface deviation 不显著劣于 85-edge graph。
- feature alignment 应接近 97.18%，不能只看 MIQ/QEx 返回码。
- 修改必须保持 Structural Graph 全套测试通过，并增加 oversegmentation 和 false-success 回归测试。

## 关键远程文件

```text
# 自动 graph
/mnt/data2/trimesh2quad/research_runs/2026-08-28_remaining_six_full_graph_mode3/jobs/model4_tri/geometry/geometry_structural_graph.json
/mnt/data2/trimesh2quad/research_runs/2026-08-28_remaining_six_full_graph_mode3/jobs/model4_tri/complete_graph/complete_structural_graph.json
/mnt/data2/trimesh2quad/research_runs/2026-08-28_remaining_six_full_graph_mode3/jobs/model4_tri/complete_graph/complete_candidate_edges.txt

# 已验证 graph
/mnt/data2/trimesh2quad/research_runs/2026-08-28_model4_combined_v0_plus_arc3_mode3_adaptive/input/combined_v0_plus_arc3_edges.txt

# 错误 1KB 网格
/mnt/data2/trimesh2quad/research_runs/2026-08-28_remaining_six_full_graph_mode3/jobs/model4_tri/backend_attempts/gsize_120/quad.obj
```
