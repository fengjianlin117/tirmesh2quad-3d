# Trimesh2Quad 3D Backend

独立维护的 3D 方向场 → 全四边形网格后端，与 2D pipeline 分离，
避免和 `trimesh2quad_clean` 的 2D 边界拟合流程混淆。

输入：三角网格 + 每面方向场 `PD1.txt` / `PD2.txt`

输出：全四边形网格 `quad.obj`

## 目录结构

```text
trimesh2quad_3d_backend/
├── README.md
├── docs/
│   └── 3d_backend_handover.md       # 交接文档与实验记录
├── scripts/
│   ├── build_miq_qex_backend.sh     # 编译 MIQ/QEx 后端
│   └── run_miq_qex_backend.sh       # 方向场 -> quad 一键运行
│   ├── run_structural_graph_backend.sh  # Structural Graph -> quad 一键运行
│   └── validate_and_export_structural_graph.py  # 结构图验证与导出
├── src/
│   ├── backend/full_miq/            # C++ 源码 + 预编译二进制
│   └── eval/evaluate_3d.py          # 3D 质量评估
└── third_party/
    └── README.md                    # libigl/libQEx/CoMISo 依赖说明
```

## 快速使用

预编译二进制已包含在本目录中，可以直接运行：

```bash
bash scripts/run_miq_qex_backend.sh \
    /path/to/input.obj \
    /path/to/PD1.txt \
    /path/to/PD2.txt \
    /tmp/quad_out 16
```

脚本默认配置为 feature-aware：

```text
mode=3 feature_angle_deg=41 miq_iter=0 planarize=0
```

无图基线必须显式传入 `mode=2`。`gsize` 需要按模型自适应选择，不能把示例中的 `16` 当作统一参数。

手动指定完整参数：

```bash
bash scripts/run_miq_qex_backend.sh \
    /path/to/input.obj PD1.txt PD2.txt /tmp/quad_out 16 \
    3 41 0 0 0 0.02 50
```

## 3D 质量评估

```bash
python3 src/eval/evaluate_3d.py \
    /path/to/input.obj /tmp/quad_out/quad.obj /tmp/quad_out/eval3d.json \
    --feature-angle 30
```

报告包含 3D 平面度、3D scaled Jacobian、特征边对齐、拓扑和表面偏差。

## 从源码重新编译

需要本机存在 libigl、libQEx、CoMISo，并设置：

```bash
export MIQ_BACKEND_ROOT=/path/to/backend_validation_linux
bash scripts/build_miq_qex_backend.sh
```

详细说明见 `docs/3d_backend_handover.md` 和 `third_party/README.md`。

## Structural Graph 接入

本版本支持把上游 Structural Graph 编译后的边文件接入 MIQ hard features：

```bash
bash scripts/run_structural_graph_backend.sh \
    --mesh /path/to/model4_tri.obj \
    --pd1 /path/to/PD1.txt \
    --pd2 /path/to/PD2.txt \
    --edges /path/to/combined_feature_edges.txt \
    --out /tmp/structural_out \
    --gsize 16 --mode 3 --feature-angle 41 --miq-iter 0
```

执行流程：

```text
structural edges -> Python 验证 -> resolved edge file
-> MIQ 外部边 hard features -> QEx -> evaluate_3d.py
```

外部边文件格式为 0-based 无向顶点对：

```text
u v
```

后端会严格验证顶点编号、真实网格边、重复边，并将每条结构边展开为
incident face 的 `(face_id, local_edge_id)` hard feature。当前 vendored MIQ
的 `hardFeatures` 数据契约是 face-id/local-edge-id，不是直接 vertex-pair。

没有传入外部边文件时，后端保持原有 `igl::sharp_edges` 自动检测行为。

## 成功判定

MIQ/QEx 返回码为 0 只代表进程结束。必须继续检查 `quad.obj` 的顶点/面数量、纯 quad 和流形拓扑、UV 退化、3D scaled Jacobian、表面偏差及 feature alignment。极小 OBJ 或十几个 quad 的输出应视为失败，而不是通过增大 `gsize` 后的恢复成功。
