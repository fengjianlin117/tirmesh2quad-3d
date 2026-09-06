# TriMesh2Quad 3D

TriMesh2Quad 3D 是一套从三角网格生成结构感知四边形网格的研究工程。项目不是
单纯调用一次 MIQ，而是把四向场、结构图、局部尺寸场、参数化和最终质量检查连接
成一条可审计的 pipeline。

当前继续开发应使用：

```text
repository: https://github.com/fengjianlin117/tirmesh2quad-3d.git
branch:     feature/weak-layout-adaptive-pipeline
checkout:   use the latest HEAD of the branch
```

`main` 仍是稳定基线，不应在后续实验中直接修改。

## 项目背景

输入通常包含一个闭合 triangle OBJ 和与 OBJ 面顺序一致的 NeurCross `F x 6`
四向场。每行的前后三个数分别表示两个正交切向方向。目标是输出纯四边形网格，
同时尽量保持：

- 原三角网格表面；
- 尖锐几何特征和语义结构线；
- 四向场方向；
- 合理且平滑变化的局部单元尺寸；
- 闭合、连通、流形、无退化和良好的 scaled Jacobian/planarity。

旧版 weak-layout 入口要求外部提供已筛选图，随后又演变为自动搜索 `gsize` 的
三角色启发式尺寸场。当前默认方法不再搜索分辨率，而是在固定方向场和显式
`target-quads/gsize` 下联合选择可实现的 weak-layout arcs 并求约束尺寸场。旧入口
只为历史复现和消融保留。

## 当前架构

```text
triangle OBJ + raw NeurCross F x 6 field
  │
  ├─ structural_graph/
  │    geometry extraction
  │    → field-arc completion
  │    → whole-arc sparsification
  │
  ├─ weak_layout_pipeline/
  │    逐 arc geometry / persistence / field evidence
  │    → mandatory-first 初选
  │    → 约束 log-density 尺寸场
  │    → 一次 size-realizability 重选与最终尺寸场
  │
  └─ adaptive backend
       face_density.txt → density-aware MIQ
       → QEx
       → signed quality 和分类型严格门
       → 必要时仅一次保守 fallback
       → final/quad.obj
```

模块职责：

| 模块 | 作用 |
|---|---|
| `neurcross/` | GPU 上训练或推理得到逐面 `F x 6` cross field |
| `structural_graph/` | 从 mesh 与 field 生成 geometry/field arcs，并按整条 arc 稀疏化 |
| `weak_layout_pipeline/` | 逐 arc evidence、两轮 graph selection、约束尺寸场、后端与评价 |
| `weak_layout_pipeline/backend/` | 读取 `face_density.txt` 的 adaptive MIQ |
| `backend/` | 冻结的 legacy MIQ/QEx、评价工具和第三方后端接口 |

选择阶段不调用 MIQ。最终选中的 mandatory/optional arcs 全部作为 hard edges 进入
一次 MIQ/QEx；只有失败时才允许删除一条最低 utility 的冲突 optional arc 再调用
一次。自动 gsize、三角色、local reconcile 与 fitting 均不在默认主路径。

详细入口和输出结构见
[`weak_layout_pipeline/README.md`](weak_layout_pipeline/README.md)，当前 joint 实现、验证和
正式实验交接见 [`docs/HANDOVER.md`](docs/HANDOVER.md)。旧 adaptive 三角色流程的历史
报告仍保留在
[`weak_layout_pipeline/docs/EXPERIMENT_REPORT_ZH.md`](weak_layout_pipeline/docs/EXPERIMENT_REPORT_ZH.md)。

## 服务器

```text
host:        10.8.176.167
port:        48888
user:        zym
server root: /mnt/data2/trimesh2quad
data:        /mnt/data2/trimesh2quad/data
experiments: /mnt/data2/trimesh2quad/research_runs
```

Windows 上已经配置的私钥路径：

```text
C:\Users\lenovo\.ssh\neurcross_server_ed25519
```

PowerShell 连接：

```powershell
ssh -p 48888 `
  -i C:\Users\lenovo\.ssh\neurcross_server_ed25519 `
  zym@10.8.176.167
```

MobaXterm 图形界面配置：

1. `Session` → `SSH`；
2. Remote host 填 `10.8.176.167`；
3. 勾选 `Specify username`，填写 `zym`；
4. Port 填 `48888`；
5. `Advanced SSH settings` → `Use private key`，选择上述 ED25519 私钥；
6. 连接后进入 `/mnt/data2/trimesh2quad`。

也可以从 PowerShell 直接让本机 MobaXterm 新建连接标签：

```powershell
& 'D:\Mobaxterm\MobaXterm\MobaXterm.exe' -newtab `
  'ssh -p 48888 -i /drives/c/Users/lenovo/.ssh/neurcross_server_ed25519 zym@10.8.176.167'
```

服务器 ED25519 主机指纹应为：

```text
SHA256:LRyYUCLHf8ffZMCggkPN04hZBeycmMgmLHDyos8xqU4
```

如果网络没有到 `10.8.176.167` 的路由，先检查当前 WLAN 地址和网关，再由管理员
PowerShell 添加只针对 `10.8.176.167/32` 的临时路由；不要照抄旧的本地 IP 或网关。
私钥只能保留在本机，不得复制到仓库或实验报告。

## 新会话从哪里开始

连接服务器后先执行只读检查：

```bash
cd /mnt/data2/trimesh2quad
pwd
nvidia-smi
git status --short --branch
```

服务器根目录保留数据、环境、第三方依赖和历史实验，但其中的 `.git` 不能当作可靠
发布源。代码发布以 GitHub feature 分支为准；不要在服务器根目录直接覆盖用户数据。

以下是旧自动 gsize 流程的历史验证，仅用于回归比较，不再代表默认方法：

```text
/mnt/data2/trimesh2quad/research_runs/2026-09-05_weak_layout_multimodel_regenerated/integration_branch_latest_model_tri_test_v2
```

最终网格：

```text
.../integration_branch_latest_model_tri_test_v2/final/quad.obj
```

该验证自动选择 `gsize=19`，输出 320 个闭合、连通、纯四边形且流形的面。
