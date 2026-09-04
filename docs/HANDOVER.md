# TriMesh2Quad 3D 交接

> 更新时间：2026-09-04（Asia/Shanghai）

## 当前生产路径

```text
triangle OBJ
  -> NeurCross：逐面 F x 6 四向场
  -> Structural Graph：geometry graph + field completion + whole-arc selection
  -> Backend：MIQ 参数化 -> QEx 提取 -> 3D/拓扑质量门
```

后端只有一个公开入口 `backend/scripts/run_backend.sh`。方向场、输出目录和模型自适应 `gsize` 必填；selected structural edge file 是可选输入。没有非空结构边时不启用 hard features，也不再自动检测尖锐边。

完整算法和本轮精简说明见 [STRUCTURAL_GRAPH_ALGORITHM.md](STRUCTURAL_GRAPH_ALGORITHM.md)。

## 2026-09-04 重构状态

- `core.io.Mesh` 和 `load_triangle_obj` 是唯一网格实现；`core.mesh` 只保留历史名称的薄兼容别名。
- field completion 只保留单标签 lifted-state A*，不再运行时切换 legacy tracer。
- whole-arc selection 只保留 mandatory-first forward batch 算法，不再隐式切换到旧反向删除器。
- geometry、field、initialization 统一使用同一个 no-replace 原子输出目录实现。
- 删除无仓内调用方的 NeurCross OCN/U-Net 原型、重复 MIQ/QEx Python 提取脚本和误提交的 UI 状态文件。
- 修复 batch 达到最大拆分深度时遗漏 rejected arcs 的记账错误，并删除从未生效的 `max_pair_trials` 配置。
- 重构提交 `fdf57c9`：39 files changed，284 insertions，2712 deletions，净减少 2428 行。

接口 schema、OBJ 面序、F x 6 field、PD1/PD2、0-based structural edges 和后端参数契约均保持不变。研究运行器仍隔离在 `structural_pipeline/experiments/`，没有并入生产算法；数据集、checkpoint、训练日志和实验产物不进入 Git。

## 验证结果

服务器 Linux 环境（2026-09-04）：

```text
Structural Graph: 132 passed in 12.09s
NeurCross:        32 passed, 1 third-party deprecation warning in 3.47s
Backend:          run_backend.sh bash syntax check passed
Static checks:    structural_graph/backend/neurcross pyflakes clean
```

Windows 本地完整回归中 124 项逻辑测试通过；其余 7 项依赖 Linux process group、symlink 权限、libigl 或直接执行 shell script，以服务器完整回归为准。

## 代码与服务器

```text
GitHub:     https://github.com/fengjianlin117/tirmesh2quad-3d
本地:       D:\NeurCross\.codex_publish\tirmesh2quad-3d
服务器:     zym@10.8.176.167:48888
部署根目录: /mnt/data2/trimesh2quad
```

服务器根 `.git` 是不完整历史目录，`backend/.git` 也是旧仓库遗留元数据，二者都不能作为 monorepo 发布源。GitHub `main` 是唯一代码基线；服务器使用 `git archive` 覆盖代码文件，保留 `data/`、`research_runs/`、环境和第三方依赖。

服务器同时存在 `neurcross/` 和历史目录 `NeurCross/`。当前 monorepo 发布目标是小写 `neurcross/`；大写目录可能含历史训练资产，未确认前不要删除。

连接时优先在管理员 PowerShell 中为 `10.8.176.167/32` 添加指向 WLAN 的临时路由。当前终端无法提升权限时，可只对单次 SSH/SCP 绑定 WLAN 源地址：

```powershell
ssh -o BatchMode=yes `
  -o BindAddress=172.16.40.72 `
  -p 48888 `
  -i C:\Users\lenovo\.ssh\neurcross_server_ed25519 `
  zym@10.8.176.167
```

实测 ED25519 主机指纹：`SHA256:LRyYUCLHf8ffZMCggkPN04hZBeycmMgmLHDyos8xqU4`。

## 维护约束

- 生产实现必须保持单一路径；新策略用显式依赖注入测试，不用 monkeypatch 元数据做运行时分发。
- structural arc 是选择和删除的最小单位，只有 selected graph 的 edge union 可送入后端。
- 进程返回 0 不是科学有效性结论；必须继续检查拓扑、UV、表面偏差、scaled Jacobian 和 feature alignment。
- 输出目录必须预先不存在；不得覆盖已有实验结果。
- 不要把同名实验目录视为可删数据。清理服务器产物前必须先明确路径、日期范围和保留策略。
