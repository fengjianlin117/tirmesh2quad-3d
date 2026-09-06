# TriMesh2Quad 3D 新会话交接

> 更新时间：2026-09-06（Asia/Shanghai）

## 1. 项目背景

本项目研究如何把 triangle mesh 转换为结构感知 quad mesh。NeurCross 提供逐面
四向场，Structural Graph 从几何和场中提取语义结构弧，weak-layout pipeline
构造局部尺寸场，adaptive MIQ/QEx 最终生成和验收四边形网格。

当前代码源是：

```text
GitHub: https://github.com/fengjianlin117/tirmesh2quad-3d.git
branch: feature/weak-layout-adaptive-pipeline
pipeline implementation: 4db07ce8d410fe01ea912289c5ebbbc842a00dcc
checkout: use the latest HEAD of the branch
main:   b1c828ed514c210632163de9cd6d62140588159f
```

feature 分支的初版只能读取外部 `selected_structural_graph.json`，并要求手工指定
`gsize`。现在默认生成模式已经解决这三个接口缺口：

1. 调用仓库当前 Structural Graph 模块现场生成图；
2. 将 `face_density.txt` 明确传给 adaptive MIQ；
3. 根据模型面数建立搜索区间，再通过完整质量门自动确定 gsize。

## 2. 当前端到端架构

```text
triangle OBJ
+ raw field (F x 6, OBJ face order)
        ↓
field adapter → PD1.txt / PD2.txt
        ↓
Structural Graph
  permissive geometry（默认）
  → complete field arcs
  → sparsify whole arcs
        ↓
Weak-layout
  field audit / optional local reconcile
  → role classification
  → adaptive scalar size field
        ↓
automatic gsize search
  每个候选都重新构造 h0、rho 和 face_density.txt
        ↓
density-aware MIQ → QEx → strict evaluation gates
        ↓
final/quad.obj
```

角色语义：

- `hard_feature`：进入 MIQ hard features，也参与尺寸场和 fitting；
- `soft_structure`：影响尺寸场、局部场协调和 fitting，不作为刚性 MIQ 约束；
- `field_guide`：影响尺寸场和方向评价，不要求逐输入边重合。

尺寸场约定：

```text
rho_f = h0 / h_f
rho > 1  局部更密
rho < 1  局部更稀
```

adaptive 后端的实际接口为：

```text
run_weak_layout_miq mesh.obj PD1.txt PD2.txt face_density.txt output_prefix gsize [hard_edges.txt]
```

不要再用 legacy uniform selector 的失败直接否决新版 pipeline，因为该 selector 不读取
尺寸场。当前流程在 whole-arc sparsify 后直接运行完整 density-aware backend，并用
UV、拓扑、表面误差、scaled Jacobian、planarity、场对齐和结构覆盖共同判定。

## 3. 仓库和服务器目录

仓库模块：

```text
neurcross/                 cross-field 训练/推理
structural_graph/          当前结构图生成模块
weak_layout_pipeline/      一体化 adaptive pipeline
weak_layout_pipeline/backend/run_weak_layout_miq.cpp
backend/                   legacy MIQ、QEx 和评价工具
```

服务器：

```text
登录:       zym@10.8.176.167:48888
工程根目录: /mnt/data2/trimesh2quad
Python:     /mnt/data2/trimesh2quad/.venv/bin/python
数据:       /mnt/data2/trimesh2quad/data
实验:       /mnt/data2/trimesh2quad/research_runs
adaptive MIQ:
  /mnt/data2/trimesh2quad/weak_layout_pipeline/backend/run_weak_layout_miq
QEx:
  /mnt/data2/trimesh2quad/backend/src/backend/full_miq/run_qex_from_miq
```

GitHub 是代码发布源。服务器根目录主要承担数据、环境、依赖和实验运行，其中历史
`.git` 元数据不完整；不要在这里执行破坏性的 reset/clean，也不要删除
`research_runs/`、大写历史目录 `NeurCross/` 或其他用户输出。

## 4. 如何连接服务器

本机 SSH 私钥：

```text
C:\Users\lenovo\.ssh\neurcross_server_ed25519
```

PowerShell：

```powershell
ssh -p 48888 `
  -i C:\Users\lenovo\.ssh\neurcross_server_ed25519 `
  zym@10.8.176.167
```

MobaXterm：

1. 打开 `D:\Mobaxterm\MobaXterm\MobaXterm.exe`；
2. 新建 SSH Session；
3. Remote host=`10.8.176.167`，username=`zym`，port=`48888`；
4. Advanced SSH settings 中启用 private key；
5. 选择 `C:\Users\lenovo\.ssh\neurcross_server_ed25519`。

直接打开连接标签：

```powershell
& 'D:\Mobaxterm\MobaXterm\MobaXterm.exe' -newtab `
  'ssh -p 48888 -i /drives/c/Users/lenovo/.ssh/neurcross_server_ed25519 zym@10.8.176.167'
```

首次或主机密钥提示时核对：

```text
ED25519 SHA256:LRyYUCLHf8ffZMCggkPN04hZBeycmMgmLHDyos8xqU4
```

若提示无路由，先在 PowerShell 查看当前 WLAN 配置：

```powershell
Get-NetIPConfiguration
Get-NetRoute -DestinationPrefix 10.8.176.167/32 -ErrorAction SilentlyContinue
```

需要临时路由时，在管理员 PowerShell 中使用当前实际接口和网关：

```powershell
New-NetRoute `
  -DestinationPrefix '10.8.176.167/32' `
  -InterfaceAlias '<当前 WLAN 接口名>' `
  -NextHop '<当前 WLAN 网关>' `
  -PolicyStore ActiveStore
```

不要复用历史记录中的 `172.16.x.x` 本地地址；网络切换后该地址可能已经变化。

## 5. 新会话的起点

登录后先确认环境，不做写操作：

```bash
cd /mnt/data2/trimesh2quad
pwd
nvidia-smi
ps -eo pid,user,etime,pcpu,pmem,cmd | head
git status --short --branch
```

最新 pipeline 的入口：

```bash
export PYTHONPATH=/path/to/feature-branch-checkout
/mnt/data2/trimesh2quad/.venv/bin/python \
  -m weak_layout_pipeline.pipeline.cli \
  --mesh /mnt/data2/trimesh2quad/data/<model>.obj \
  --field /path/to/<model>_cross_field.txt \
  --geometry-preset permissive \
  --miq /mnt/data2/trimesh2quad/weak_layout_pipeline/backend/run_weak_layout_miq \
  --qex /mnt/data2/trimesh2quad/backend/src/backend/full_miq/run_qex_from_miq \
  --out /mnt/data2/trimesh2quad/research_runs/<new-run-name>
```

不要向该命令提供旧 graph 或固定 gsize。输出目录必须预先不存在，所有尝试和失败
证据都应保留。

## 6. 已验证状态

最新端到端烟雾测试：

```text
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_multimodel_regenerated/integration_branch_latest_model_tri_test_v2
```

该测试只输入 mesh 和 raw field：

- permissive 模块重新生成 39 条稀疏结构弧；
- 自动尝试 gsize `12、16、18、19、20`；
- 自动选择 `gsize=19`；
- 输出 320 个纯四边形面；
- 闭合、连通、edge/vertex manifold；
- scaled Jacobian P05=`0.940258`；
- planarity P95=`0.000396`。

最终文件：

```text
.../integration_branch_latest_model_tri_test_v2/final/quad.obj
```

验证记录：Structural Graph `132 passed`；weak-layout `18 passed, 3 skipped`。三个跳过
项依赖外部 baseline/backend 实验环境，不是普通单元测试失败。

## 7. 必须保持的约束

- 不使用旧 complete/selected graph 冒充新模块输出；
- 不把 MIQ/QEx return code 0 当作最终成功；
- 不把更大 gsize/更多面数误写成算法质量提升；
- 不覆盖已有实验目录；
- 不修改或强推 `main`；
- 不提交私钥、模型权重、数据集、编译产物或 `research_runs/`。
