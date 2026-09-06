# TriMesh2Quad 3D

本仓库将当前研究流程的三个代码模块放在同一个版本中：NeurCross 生成面四向场，Structural Graph 从几何与方向场构造结构约束，Backend 使用 MIQ/QEx 生成并评价四边形网格。

> 当前状态：研究代码。`weak_layout_pipeline` 的最新入口已将当前 Structural Graph 生成、逐面自适应尺寸场、density-aware MIQ 和自动 gsize 搜索连成完整流程；旧的固定 graph/gsize 入口仅用于复现实验。命令返回成功仍不能替代最终质量门检查。

## 仓库结构

```text
.
├── neurcross/          # 三角网格 -> 每面 F x 6 四向场
├── structural_graph/  # 几何图、Z4 初值、场线补图、筛选和评价
├── backend/           # MIQ/QEx C++ 后端、运行脚本和 3D 质量评价
├── weak_layout_pipeline/ # 新图生成 + 尺寸场 + 自动 gsize + adaptive MIQ
└── docs/              # 跨模块接口、复现信息和已知问题
```

三个模块的来源快照记录在 [VERSION_SNAPSHOT.md](docs/VERSION_SNAPSHOT.md)。数据集、训练日志、模型权重、编译目录和实验产物不进入 Git。

Structural Graph 的当前完整算法、唯一生产路径和 2026-09-04 精简效果见 [STRUCTURAL_GRAPH_ALGORITHM.md](docs/STRUCTURAL_GRAPH_ALGORITHM.md)。

下一阶段的开发入口和 model4 修复验收计划见 [HANDOVER.md](docs/HANDOVER.md)。

## 完整数据流

```text
triangle OBJ
  -> geometry structural graph
  -> geometry-driven Z4 cross-field initialization
  -> NeurCross training
  -> final F x 6 cross field
  -> singularity audit + field separatrix tracing
  -> complete structural graph
  -> optional whole-arc selection
  -> backend with selected hard features -> QEx -> quad OBJ

triangle OBJ + F x 6 cross field
  -> fresh Structural Graph -> adaptive size field
  -> automatic gsize search -> density-aware MIQ -> QEx -> quad OBJ
```

当前一体化命令及输出契约见
[`weak_layout_pipeline/README.md`](weak_layout_pipeline/README.md)。

## 模块职责和接口

| 模块 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `neurcross` | triangle OBJ、可选 geometry initialization | 每面 `alpha beta`，即 `F x 6` cross field | 支持 geometry angle initialization、自动收敛停止和研究检查点 |
| `structural_graph` | triangle OBJ、cross field | versioned graph JSON、0-based 网格边对、PD1/PD2 | graph edge 必须是输入三角网格的真实边 |
| `backend` | triangle OBJ、PD1、PD2、`gsize`、可选结构边 | `quad.obj`、MIQ/QEx 日志、3D 评价 JSON | 无结构边时只用方向场；有结构边时自动加入 hard features |

关键文件契约：

- NeurCross field：OBJ 面顺序下的 `F x 6` 浮点矩阵，每行是两个世界坐标方向。
- `PD1.txt` / `PD2.txt`：每面一个三维方向。
- structural edge file：每行 `u v`，0-based、无向、必须对应真实三角网格边。
- graph JSON：保存 patch、ordered arc、confidence、奇点和追踪证据；后端实际消费的是导出的 edge file。

## 环境

- Linux、NVIDIA GPU、CUDA
- NeurCross 原始环境：Python 3.7、CUDA 11.7、PyTorch 1.13.1
- Structural Graph：Python、NumPy、SciPy；测试使用 pytest
- Backend：C++ 编译器、CMake、libigl、CoMISo、libQEx、OpenMesh

第三方库不复制进本仓库，backend 的依赖位置和构建方式见 [backend/third_party/README.md](backend/third_party/README.md)。NeurCross 保留原项目许可证与引用信息。

## 运行流程

以下命令中的路径均需替换为实际绝对路径，并建议把所有输出写到源码仓库之外。

### 1. 生成 geometry graph 和 NeurCross 初值

```bash
cd structural_graph
python -m structural_pipeline geometry \
  --mesh /path/to/input.obj \
  --preset strict \
  --output /path/to/run/geometry

python -m structural_pipeline geo-init \
  --mesh /path/to/input.obj \
  --geometry-graph /path/to/run/geometry/geometry_structural_graph.json \
  --connection-weight 100 \
  --output /path/to/run/geometry_init
```

`strict` 是当前实验使用的预设，不代表所有模型的推荐参数。对表面噪声或三角剖分较碎的模型，应同时检查 `balanced` 和 `permissive`。

### 2. 训练 NeurCross

```bash
cd neurcross/quad_mesh
python train_quad_mesh.py \
  --data_path /path/to/input.obj \
  --logdir /path/to/run/training \
  --angle_init geometry \
  --geometry_init_file /path/to/run/geometry_init/geometry_init.json \
  --auto_min_steps 1500 \
  --auto_check_interval 250
```

正式 field 位于对应训练目录的：

```text
convergence_stop/final_post_update_eval_cross_field.txt
```

更多训练参数见 `neurcross/quad_mesh/quad_mesh_args.py`。

### 3. 补全 Structural Graph 并转换方向场

```bash
cd structural_graph
python -m structural_pipeline complete \
  --mesh /path/to/input.obj \
  --field /path/to/final_post_update_eval_cross_field.txt \
  --geometry-graph /path/to/run/geometry/geometry_structural_graph.json \
  --alignment-penalties 1 4 16 \
  --output /path/to/run/complete_graph

python -m structural_pipeline adapt-field \
  --mesh /path/to/input.obj \
  --field /path/to/final_post_update_eval_cross_field.txt \
  --output /path/to/run/pd
```

`complete_candidate_edges.txt` 是 geometry edges 与通过稳定性检查的 field arcs 的并集。
旧 uniform 后端实验仍需先做 whole-arc selection；新的 adaptive 一体化入口先做
whole-arc sparsification，再由实际读取尺寸场的 MIQ/QEx 和完整质量门联合验收，避免
使用看不到 density 的旧 selector 提前否决候选图。

### 4. 运行统一后端

不提供结构边时，后端仅使用方向场：

```bash
cd backend
bash scripts/run_backend.sh \
  --mesh /path/to/input.obj \
  --pd1 /path/to/PD1.txt \
  --pd2 /path/to/PD2.txt \
  --out /path/to/run/field_only \
  --gsize <model-adaptive-gsize>
```

需要结构约束时，仅增加可选的 `--edges`：

```bash
cd backend
bash scripts/run_backend.sh \
  --mesh /path/to/input.obj \
  --pd1 /path/to/PD1.txt \
  --pd2 /path/to/PD2.txt \
  --edges /path/to/selected_candidate_edges.txt \
  --out /path/to/run/with_structure \
  --gsize <model-adaptive-gsize>
```

`gsize` 必须按模型尺度和复杂度自适应选择，不能对所有模型使用同一个固定值。后端只在收到非空结构边文件时展开 hard features，不再自动检测尖锐边，也没有模式参数。结构边数量和拓扑会直接决定 MIQ 是否过约束。

## 结果验收

后端进程返回码为 0 只表示程序结束，不能证明网格有效。至少检查：

- `quad.obj` 的顶点数、面数和文件大小是否合理；
- 是否为纯 quad、流形、符合预期的闭合/边界拓扑；
- QEx 日志是否包含 `degenerate triangle`、cap 或 traced-to-point；
- UV 是否存在翻转或零面积面；
- 3D scaled Jacobian、平面度、表面偏差和 feature alignment。

```bash
python backend/src/eval/evaluate_3d.py \
  /path/to/input.obj \
  /path/to/quad.obj \
  /path/to/eval3d.json \
  --feature-angle 30
```

## 测试

```bash
cd structural_graph
python tests/run_pytest.py -q
```

NeurCross 的 geometry initialization 契约测试位于 `neurcross/tests/`。Backend 需要在配置好原生依赖的 Linux 环境中重新构建和运行。
