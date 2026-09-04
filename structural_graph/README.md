# Structural Graph

本目录只保存 Structural Graph 的实现代码和测试，不保存训练输出、后端输出或实验日志。

> **当前限制：** 自动生成的 graph 是候选图，不保证可直接作为后端 hard features。`strict` 分片可能产生大量单边 arc；如果跳过 whole-arc selection，低置信度边也会全部进入后端。model4 的具体失败数据见仓库根目录的 [`docs/STRUCTURAL_GRAPH_KNOWN_ISSUES.md`](../docs/STRUCTURAL_GRAPH_KNOWN_ISSUES.md)。

## 目录

```text
structural_graph/
├── structural_pipeline/   # Structural Graph 生成、筛选及评价实现
│   ├── core/              # 网格与文件格式
│   ├── geometry/          # 几何 Structural Graph
│   ├── initialization/    # FXC/方向场的几何初值
│   ├── field/             # 从方向场生成并补全图
│   ├── diagnostics/       # geometry/complete/selected 统一诊断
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
- confidence 当前是证据字段。只有运行 selection 或显式应用筛选策略后，才应把边作为后端 hard features。

## v2 稀疏化与选择

先对完整候选图做静态诊断和 whole-arc 稀疏化：

```bash
python -m structural_pipeline diagnose-graph \
  --mesh input.obj \
  --graph complete_structural_graph.json \
  --output /path/to/research_runs/diagnostics

python -m structural_pipeline sparsify \
  --mesh input.obj \
  --graph complete_structural_graph.json \
  --output /path/to/research_runs/sparse
```

`sparsify` 仅以完整 arc 为原子，按多 preset 支持、field confidence、微小 patch、junction degree、edge/cycle budget 和零散小分量规则筛选。输出保留输入快照、原始 arc 属性、逐 arc 分数与拒绝理由；`sparsified_structural_graph.json` 仍是 candidate schema，因为它尚未通过 MIQ 验证。

随后运行兼容性选择，只有成功输出的 `selected_structural_graph.json` 才可作为后端 hard features：

```bash
python -m structural_pipeline select \
  --mesh input.obj --pd1 PD1.txt --pd2 PD2.txt \
  --graph /path/to/research_runs/sparse/sparsified_structural_graph.json \
  --output /path/to/research_runs/selected \
  --miq-executable ../backend/src/backend/full_miq/run_miq_from_field_full \
  --near-zero-threshold 1e-5 --gsize 30
```

统一诊断输出包括 `graph_diagnostics.json`、`arc_diagnostics.json` 和 `summary.md`。静态稀疏化还输出 `sparsification_report.json`、`rejected_arcs.json` 和稀疏候选边文件。默认阈值、算法边界和 model4 实验结果见 [`docs/STRUCTURAL_GRAPH_V2_PHASE1.md`](../docs/STRUCTURAL_GRAPH_V2_PHASE1.md)。
