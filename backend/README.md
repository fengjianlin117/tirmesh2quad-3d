# TriMesh2Quad 3D Backend

后端只有一个运行入口：三角网格和每面方向场是必需输入，结构边是可选输入。未提供结构边时 MIQ 只使用方向场；提供非空结构边时，这些边才会被展开为 face-local hard features。

```text
triangle OBJ + PD1/PD2 + model-adaptive gsize + optional structural edges
  -> MIQ -> QEx -> 3D evaluation
```

## 目录

```text
backend/
├── scripts/
│   ├── run_backend.sh                         # 唯一运行入口
│   ├── build_miq_qex_backend.sh               # 编译原生程序
│   └── validate_and_export_structural_graph.py
├── src/
│   ├── backend/full_miq/                      # MIQ/QEx 源码与二进制
│   └── eval/evaluate_3d.py
└── third_party/README.md
```

## 运行

仅使用方向场：

```bash
bash scripts/run_backend.sh \
  --mesh /path/to/input.obj \
  --pd1 /path/to/PD1.txt \
  --pd2 /path/to/PD2.txt \
  --out /path/to/output \
  --gsize <model-adaptive-gsize>
```

额外使用结构线只需增加 `--edges`：

```bash
bash scripts/run_backend.sh \
  --mesh /path/to/input.obj \
  --pd1 /path/to/PD1.txt \
  --pd2 /path/to/PD2.txt \
  --edges /path/to/selected_structural_edges.txt \
  --out /path/to/output \
  --gsize <model-adaptive-gsize>
```

`gsize` 保持显式必填，以便上游按模型尺度和复杂度自适应选择，禁止把单个示例值固定到所有模型。结构边文件每行是一个 0-based 无向顶点对 `u v`，必须是输入三角网格中的真实边且不能重复。空结构边文件与未提供结构边具有相同计算语义。

入口会依次执行结构边验证（如果提供）、MIQ、QEx 和 3D 评价。输出目录必须不存在，以防覆盖既有实验。

## 直接调用 MIQ

```bash
run_miq_from_field_full input.obj PD1.txt PD2.txt output_prefix gsize [structural_edges.txt]
```

该协议没有模式参数。可选文件中没有有效边时只运行方向场路径；有结构边时自动启用 hard features。后端不再自行检测尖锐边。

## 构建

```bash
export MIQ_BACKEND_ROOT=/path/to/backend_validation_linux
bash scripts/build_miq_qex_backend.sh
```

依赖说明见 [third_party/README.md](third_party/README.md)。

## 成功判定

MIQ/QEx 返回码为 0 只代表进程结束。仍需检查 `quad.obj` 的规模、纯 quad 和流形拓扑、UV 退化、scaled Jacobian、表面偏差以及提供结构线时的 feature alignment。极小输出或十几个 quad 不视为成功。
