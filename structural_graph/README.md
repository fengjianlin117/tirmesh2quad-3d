# Structural Graph

本目录只保存 Structural Graph 的实现代码和测试，不保存训练输出、后端输出或实验日志。

> **当前限制：** 自动生成的 graph 是候选图，不保证可直接作为 mode3 hard features。`strict` 分片可能产生大量单边 arc；如果跳过 whole-arc selection，低置信度边也会全部进入后端。model4 的具体失败数据见仓库根目录的 [`docs/STRUCTURAL_GRAPH_KNOWN_ISSUES.md`](../docs/STRUCTURAL_GRAPH_KNOWN_ISSUES.md)。

## 目录

```text
structural_graph/
├── structural_pipeline/   # Structural Graph 生成、筛选及评价实现
│   ├── core/              # 网格与文件格式
│   ├── geometry/          # 几何 Structural Graph
│   ├── initialization/    # FXC/方向场的几何初值
│   ├── field/             # 从方向场生成并补全图
│   ├── evaluation/        # UV、拓扑和表面误差评价
│   ├── workflows/         # 调用独立 backend 的流程
│   ├── experiments/       # 实验编排代码（不存实验结果）
│   ├── tools/             # 构建辅助代码
│   └── cli.py             # 命令行入口
└── tests/                 # 单元及流程测试
```

运行产生的 JSON、OBJ、日志和计时结果应写入源码仓库之外，例如：

```text
/path/to/research_runs/
```

本模块不内嵌 C++ backend。调用后端时显式传入同一仓库中的可执行文件，例如：

```text
../backend/src/backend/full_miq/run_miq_from_field_full
../backend/src/backend/full_miq/run_qex_from_miq
```

## 入口

```bash
cd structural_graph
python -m structural_pipeline --help
```

测试：

```bash
cd structural_graph
python tests/run_pytest.py -q
```

## 模块边界

- 方向场训练：`../neurcross/`
- Structural Graph：本目录
- MIQ/QEx 后端：`../backend/`
- 输入网格和所有运行产物：放在源码仓库之外

## 重要语义

- `geometry_candidate_edges.txt` 是所有 geometry patch boundary 的并集，不等于已经筛选的结构线。
- `complete_candidate_edges.txt` 是 geometry edges 与接受的 field arcs 的并集；field completion 不会删除 geometry edges。
- confidence 当前是证据字段。只有运行 selection 或显式应用筛选策略后，才应把边作为 mode3 hard features。
