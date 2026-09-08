# TriMesh2Quad 3D 新会话交接

> 更新时间：2026-09-08（Asia/Shanghai）

## 0. 仓库组织约定

仓库根目录现在以 `README.md` 和 `docs/README.md` 为统一入口；架构、开发检查及三端
同步规则分别收敛到 `docs/ARCHITECTURE.md`、`docs/DEVELOPMENT.md` 和
`docs/OPERATIONS.md`。默认 joint 编排仍由 `pipeline/joint.py` 负责，但 backend 单次
尝试和实验元数据已分别归入 `pipeline/attempts.py`、`pipeline/reporting.py`，算法行为和
既有输出契约不变。

本地唯一发布检出仍为：

```text
D:\NeurCross\.codex_publish\tirmesh2quad-3d
```

外层 `D:\NeurCross` 是含未提交训练修改及松散实验产物的旧 NeurCross 工作树，不得
作为 monorepo 发布源，也不得为“整理目录”而执行 clean/reset。服务器同样只整理代码
镜像和新增干净检出，不移动或删除 `data/`、`research_runs/`、环境、权重及历史目录。

本轮代码与仓库结构整理提交为：

```text
922a91a9ac8f1ee61cc62bb38add35745c6561e2
```

服务器干净验证检出为：

```text
/mnt/data2/trimesh2quad/research_runs/source_checkouts/2026-09-08_repo_922a91a_bundle
```

该检出从仓库根目录统一运行三套测试，结果为 `199 passed, 3 skipped`；随后
`compileall` 以及三个 shell 入口语法检查全部通过。唯一 warning 是 timm 的第三方
导入弃用提示。

## 1. 当前发布状态

```text
GitHub: https://github.com/fengjianlin117/tirmesh2quad-3d.git
branch: feature/weak-layout-adaptive-pipeline
joint 实现与正式实验 commit: ea88a456909fa0367ebb1f4767becac91d595d44
main: b1c828ed514c210632163de9cd6d62140588159f
```

GitHub feature 分支是代码发布源。`main`、原始 NeurCross、旧 Structural Graph、旧
MIQ/QEx baseline 和历史实验均保留；不要强推 `main`，也不要覆盖服务器已有输出。

服务器上的干净、可复现实验检出为：

```text
/mnt/data2/trimesh2quad/research_runs/source_checkouts/2026-09-06_joint_ea88a45_bundle
```

该检出来自保留在同目录的 `ea88a45.bundle`，分支正确、dirty=false。服务器直接访问
GitHub 曾不稳定，因此后续若需冻结新提交，优先使用新的 bundle 和新的检出目录。

## 2. 默认算法

```text
triangle OBJ + fixed raw F x 6 direction field
  -> geometry/field whole-arc candidates
  -> per-arc geometry, persistence and field evidence
  -> mandatory-first initial selection z0
  -> constrained log-density solve u0
  -> one capacity/corridor realizability update z1
  -> final constrained log-density solve u1
  -> density-aware MIQ + frozen QEx once
  -> at most one conflicting-optional-arc fallback
  -> signed, category-specific evaluation gates
```

方向场全程固定。Structural graph 是稀疏 weak layout，不要求闭合分块。`geometry` 和
`field` 只表示 evidence source；选择状态只有 `mandatory` 和 `optional`。Mandatory
包括显式用户边界、开放边界，以及长、跨尺度稳定的真实尖锐结构。其余 geometry
arc 和 field arc 均为 optional。

geometry v2 先 trace 独立 arc，再逐 arc 计算长度加权 mean/P90 dihedral、sharp-length
fraction、preset persistence、primitive transition 和 normalized length；不再把一个
patch-pair 的 `max_angle` 传播给所有 arc。

Optional utility 为 geometry quality、persistence、四向场误差和尺寸可实现性的组合。
选择满足 whole-arc、degree、edge/cycle budget、无非法交叉、无重复或非流形边、
corridor capacity 等约束。Mandatory 永不删除。选中的 mandatory 和 optional 全部写入
同一个 backend hard-edge 文件；选择阶段不调用 MIQ。

尺寸变量为：

```text
u_f = log(rho_f)
h_f = h0 * exp(-u_f)
```

基础场只用曲率估计，不可靠时回退 uniform；不再读取输入三角网格边长作为目标尺度，
也不再使用 field、junction 或三角色距离衰减信号。求解器对 area base、dual
smoothness 和选中 arc 的整数容量残差做 5 次稀疏线性化/投影，同时严格满足预算、
bounds 和 gradation。第一次求解返回所有可行迭代中容量残差最小者；第二次从 `u0`
出发完成固定 5 次联合目标迭代，以保证最终 graph 对 `u1` 有实际反馈。

## 3. 主要源码

新增核心模块：

```text
weak_layout_pipeline/pipeline/joint.py
weak_layout_pipeline/structural_lines/evidence.py
weak_layout_pipeline/structural_lines/selection.py
weak_layout_pipeline/size_field/constrained.py
weak_layout_pipeline/scripts/run_joint_experiments.py
weak_layout_pipeline/scripts/make_retriangulation_case.py
weak_layout_pipeline/tests/test_joint.py
```

重要修改：

```text
structural_graph/structural_pipeline/geometry/graph.py
structural_graph/structural_pipeline/field/graph.py
structural_graph/structural_pipeline/workflows/prefilter.py
weak_layout_pipeline/pipeline/generated.py
weak_layout_pipeline/pipeline/cli.py
weak_layout_pipeline/pipeline/evaluate.py
weak_layout_pipeline/configs/default.json
weak_layout_pipeline/configs/legacy_adaptive.json
weak_layout_pipeline/docs/{SIZE_FIELD,WEAK_LAYOUT_METHOD}.md
```

`evaluate.py` 现在使用相对最近源面法向的 signed scaled Jacobian，能检测 inverted/
concave quad；structure coverage 使用到连续 polyline segment 的距离；size fidelity
比较实际 quad edge scale 和局部 target size；失败分为 topology、surface、UV、
structure、field、quality 和 evaluation exception。

## 4. 默认入口

必须显式给定 `--target-quads` 或 `--gsize`，二者选一。默认路径不做 resolution search。

```bash
cd /mnt/data2/trimesh2quad/research_runs/source_checkouts/2026-09-06_joint_ea88a45_bundle
export PYTHONPATH="$PWD:$PWD/structural_graph"

/mnt/data2/trimesh2quad/.venv/bin/python \
  -m weak_layout_pipeline.pipeline.cli \
  --mesh /mnt/data2/trimesh2quad/data/<model>.obj \
  --field /path/to/<model>_cross_field.txt \
  --target-quads 400 \
  --miq /mnt/data2/trimesh2quad/weak_layout_pipeline/backend/run_weak_layout_miq \
  --qex /mnt/data2/trimesh2quad/backend/src/backend/full_miq/run_qex_from_miq \
  --out /mnt/data2/trimesh2quad/research_runs/<new-run-name>
```

输出目录必须预先不存在。默认 CLI 只需 mesh、fixed field、显式分辨率、MIQ、QEx 和
输出目录；核心数值控制集中在 `JointConfig` 与 `configs/default.json`。

## 5. 降级为 legacy/ablation 的功能

以下内容没有删除，但已移出默认方法：

- `pipeline/auto_gsize.py` 和 `scripts/search_gsize.py`；
- `hard_feature / soft_structure / field_guide` 三角色系统；
- `G + S + J + F` 启发式密度公式；
- `local-reconcile`、fitting；
- `geometry-only / structure-only / field-only` size modes；
- 多 geometry preset 的默认暴露。

旧自动搜索必须显式加 `--legacy-auto-gsize`。旧固定输入形式
`--pd1 --pd2 --graph --gsize` 继续可用。旧尺寸配置已移到
`weak_layout_pipeline/configs/legacy_adaptive.json`。

## 6. 不可变输出契约

每个 joint/formal run 至少保存：

```text
config.json                 git_state.json
environment.json            input_manifest.json
commands.sh                 pipeline_report.json
arc_evidence.json           initial_selection.json
final_selection.json        size_field/{initial,final}/
backend/                    metrics.json
runtime.json                failures.json
visualizations/             summary.md
stdout.log                  stderr.log
```

报告含完整 arc evidence、mandatory 原因、两轮选择、拒绝原因、容量/整数目标/残差、
两轮尺寸场变化、后端 argv/返回码/调用次数、fallback、输入/配置/输出哈希和分类型失败。
服务器的追加索引为：

```text
/mnt/data2/trimesh2quad/research_runs/EXPERIMENT_INDEX.csv
```

当前有 97 行（表头 + 三轮各 32 个正式 run）。不得修改或删除旧行。

## 7. 测试状态

算法 commit `ea88a456...` 上的最终结果：

```text
Windows/local:
  python -m pytest weak_layout_pipeline/tests -q
  35 passed, 3 skipped

  python -m mypy --follow-imports=skip --ignore-missing-imports <7 core files>
  Success: no issues found

  black --check <new/core files>
  passed

Linux/server clean checkout:
  structural_graph/tests/run_pytest.py structural_graph/tests -q
  132 passed

  python -m pytest weak_layout_pipeline/tests -q
  35 passed, 3 skipped

  python -m compileall -q weak_layout_pipeline structural_graph/structural_pipeline
  passed
```

服务器 venv 没有 mypy，因此静态检查在本地同一提交完成。Windows 的 Structural Graph
全量测试为 124 passed、1 skipped、7 个平台/依赖失败；失败项依赖 POSIX 进程组、
symlink 权限、shell 脚本或 libigl，Linux 干净检出的 132 项全部通过。

新增测试覆盖逐 arc mandatory、mandatory 不删除、field error utility、budget/bounds/
gradation、容量残差、corridor 冲突拒绝、确定性、0 field arc、后端调用上限、signed
Jacobian、连续 segment 距离、全部 selected arc 进入 hard-edge，以及 selection 改变后
带 `initial_u` 的最终尺寸场必须改变。

## 8. 正式实验

最终 suite：

```text
/mnt/data2/trimesh2quad/research_runs/suites/2026-09-06_joint_graph_size_e2077064
```

冻结 manifest：

```text
/mnt/data2/trimesh2quad/research_runs/manifests/2026-09-06_joint_0d56090.json
SHA256 e77ffd1dc7ebebbec186d53ec3e98385e7287e94d4a6f56948d3371b53aab802
```

32 个 run 均使用相同 fixed field、显式 target/gsize 和同一 MIQ/QEx，没有自动搜索。
B0=field+uniform+no graph，B1=field+initial graph+uniform，B2=field+initial graph+
constrained size，Ours=两轮 graph selection+constrained size。

方法成功率：

| Method | 严格门通过 |
|---|---:|
| B0 | 0/8 |
| B1 | 0/8 |
| B2 | 1/8 |
| Ours | 1/8 |

Ours 全量结果：

| Model | Target | z0 -> z1 (mandatory+optional) | Quads | signed SJ min / P05 | 结果 |
|---|---:|---|---:|---|---|
| model4_tri | 676 | 32+0 -> 32+0 | 582 | -0.0553 / 0.7257 | surface, quality fail |
| model4_tri | 900 | 32+0 -> 32+0 | 806 | -0.0381 / 0.7717 | quality fail |
| model4_tri | 1156 | 32+0 -> 32+0 | 1039 | -0.0412 / 0.7464 | quality fail |
| model4_retriangulated | 900 | 22+0 -> 22+0 | 792 | -0.1112 / 0.6933 | topology, surface, UV, quality fail |
| model_tri_test | 256 | 39+0 -> 39+0 | 175 | 0.7141 / 0.9695 | surface, UV, structure fail |
| model_tri_test | 320 | 39+0 -> 39+0 | 342 | 0 / 0.9686 | quality fail |
| model_tri_test | 400 | 39+0 -> 39+0 | 411 | 0.6545 / 0.9666 | success |
| model_tri | 1024 | 64+19 -> 64+0 | 115 | -0.9941 / 0.9999 | topology, surface, UV, structure, quality fail |

完整同分辨率、匹配面数和 Pareto 数据分别在 `same_resolution.csv`、
`matched_quad_count.csv` 和 `pareto.csv`。结果不能证明 Ours 全面优于 B2：多数小模型
没有 optional arc 被保留，Ours 与 B2 很接近；唯一 Ours 成功案例
`model_tri_test@400` 也是 B2 成功案例。Ours 相对 B0 常明显降低 planarity 和 surface
error，但严格 signed quality 或其他门仍会否决输出。

完整性审计：32/32 run 文件契约齐全，32/32 git state 为该 commit 且 dirty=false；
8/8 Ours 的最终 hard-edge 文件与 selection 完全一致；8/8 backend_calls=1，均未触发
fallback；第一次尺寸求解容量平均残差 7 个下降、1 个持平且从未增加；8/8 最终密度
相对初始密度非零变化，`rho_linf` 范围约 0.00172–0.13972；预算相对误差约为机器
精度，最大邻面密度比不超过 1.35。

## 9. 重三角化、field arc 和历史案例

重三角化输入保存在：

```text
/mnt/data2/trimesh2quad/research_runs/2026-09-06_model4_retriangulation_input_0d56090
```

它在二面角不超过 5 度的范围内确定性翻转 172 条对角线，并通过最近参考面后切向投影/
定向 frame 重建转移 fixed field。原 model4@900 与重三角化版本的 Ours 结果分别为：

```text
selected arcs: 32 vs 22
field arc candidates: 1 vs 3
quad count: 806 vs 792
failure: quality vs topology+surface+UV+quality
```

因此当前输入三角化不变性测试是负结果。它也满足“至少一个确实生成 field arc 的
模型”：原 model4 有 1 条，重三角化版本有 3 条。

历史 Arc3/Arc4 的精确独立 arc ID 映射在旧记录中不存在，不能诚实断言“Arc3 被保留、
Arc4 被拒绝”。当前 model4 hard edges 与历史 85-edge 成功 artifact 重合 77 条
（90.588%），与 239-edge 失败 complete graph 重合 97 条（40.586%）。详细缺失边和输入
哈希在 suite 的 `historical_arc3_arc4.json`；此项结论为不充分/负面，不得补造 ID。

## 10. 当前限制和下一步

- 正式 suite 只有 2/32 通过全部严格门，后端 inverted quad 仍是主要失败源；
- 7/8 Ours 案例最终只含 mandatory arcs，当前数据对 optional 选择收益支撑不足；
- final size solve 为图依赖的固定 5 次联合目标迭代，容量残差允许小幅回升；保证只适用
  于第一次从 geometry base 开始的容量求解，不应跨不同 selection 比较残差；
- 重三角化不变性未达到，geometry tracing/mandatory 稳定性仍需改进；
- `model_tri2_test` 曾产生约 1422 条 hard edges，MIQ 超过 30 分钟，说明候选/mandatory
  数量过大时仍有可扩展性问题；调试证据保留在
  `/mnt/data2/trimesh2quad/research_runs/debug/2026-09-06_joint_pipeline_debug_b7f2`；
- fallback 的单元测试和控制流已覆盖，但本轮真实运行没有触发，因此仍缺真实冲突
  optional arc 的 fallback 成功案例；
- 精确 Arc3/Arc4 身份映射缺失，需从历史生成过程恢复，而不是依据边重合猜测。

下一步最值得做的是减少平滑区域被判为 mandatory 的 arcs，并在一个含多个可取舍
optional/field arcs 的中型模型上冻结 Arc ID，单独验证 selection、容量和一次 fallback，
而不是扩大 gsize 搜索或增加 MIQ trial。

## 11. 服务器连接与安全边界

```text
host: 10.8.176.167
port: 48888
user: zym
private key: C:\Users\lenovo\.ssh\neurcross_server_ed25519
server root: /mnt/data2/trimesh2quad
Python: /mnt/data2/trimesh2quad/.venv/bin/python
```

PowerShell：

```powershell
ssh -p 48888 `
  -i C:\Users\lenovo\.ssh\neurcross_server_ed25519 `
  zym@10.8.176.167
```

服务器根目录的历史 `.git` 不完整。登录后先只读检查 `pwd`、`nvidia-smi`、`ps` 和
`git status`。不要 reset/clean 服务器根目录，不要删除 `research_runs/`、大写历史目录
`NeurCross/`、数据、权重、编译产物或其他用户实验。
