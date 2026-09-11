# 阶段 1–4 完成情况与结论

> 更新时间：2026-09-11　　分支：`feature/miq-safe-coarse-layout`（基于 `feature/weak-layout-adaptive-pipeline` @906ecbd4）
> 依据：`trimesh2quad_research_goal_and_todo(1).md` §阶段 1–4

## 0. 一句话

阶段 1–4 的代码与验收项**全部关闭**，但其中**三条验收项判定为不成立**，且暴露了一个
与论文叙事相反的分工。**这些负面结论是实测结论，不是未完成的工作。**

## 1. 验收项逐条结论

| 阶段 | 验收项 | 结论 |
|---|---|---|
| 1 | macro 弧是连续、简单、无重复的真实 mesh-edge chain | ✅ |
| 1 | child arcs 与 macro 的 edge union 完全一致 | ✅ |
| 1 | 同一输入重复运行得到相同结果与排序 | ✅ |
| 1 | **重三角化后 macro 比 atomic 更稳定** | ❌ **不成立**（见 §2.3） |
| 1 | 候选数不随面数线性增长 | ✅ |
| 2 | probe 能区分 baseline 与加入候选弧后的变化 | ✅（oracle 口径） |
| 2 | 对已知 harmful 弧能发现风险 | ✅（quad 层退化） |
| 2 | 对 helpful 弧不产生虚假退化结论 | ✅（oracle 口径；**ρ 判据口径不成立**） |
| 2 | 所有阈值进入配置，不散落为不可追踪常量 | ✅ 全部在 `AdmissionConfig` / `OracleAdmissionConfig` / `ClosureConfig` 三个 dataclass 里（`min_margin`、`max_selected`、`max_lattice_size` 等）；`admission.py` 的模块注释明写这条约定 |
| 3 | 选中集合 ≤ 4 条，0 条也合法 | ✅ |
| 3 | 所有接受/拒绝都有可解释的数值原因 | ✅ |
| 3 | 不再因自动 sharp 标记绕过安全门 | ✅ |
| 3 | 最终集合相对成功 baseline 不新增退化 | ✅（口径为 quad 层 `sj_min`；UV 层口径不适用） |
| 3 | 算法在相同输入下完全确定 | ✅ 后端逐位可复现（同配置两次跑 `sj_min` 逐位一致；整条流水线的 `quad.obj` sha256 一致）；有确定性单测 |
| 3 | **整数闭合 `C(Γ)n = d`**（*任务项，非验收项*） | ⚠️ **实现完成，但不能当准入判据**（见 §2.2） |
| 4 | 输出密度为有限正数、满足 bounds/gradation/预算 | ✅ |
| 4 | **尺寸变化能被 MIQ 输出的局部 quad scale 感知** | ⚠️ model4 可勾；model_tri **不可评估**（见 §2.4） |
| 4 | 不能靠提高全局分辨率单独获得鲁棒性提升 | ✅ **实测支持**：gsize 31（909 quads）的 `sj_min`=−0.121 比 gsize 30（876）的 −0.033 **更差**，提高分辨率并不单调变好；但见 §2.5 的反面 |
| 4 | 尺寸更新后完整 selected set 仍通过安全门 | ⚠️ **机制上通过，且 oracle 口径下环路已闭合**（accepted trial 的 `sj_min` 与最终 `metrics.json` 逐位相同）。但该门本身只判"相对 baseline 不退化"，不是质量保证 |

## 2. 四个必须知道的结论

### 2.1 两个机制都在起作用：**尺寸场一致为正，弧的贡献小且不稳**

B3 与 Ours 使用**完全相同的那批入选弧**，只差尺寸场是否空间化。**gsize 30 上**：

| 配置 | 弧 | 尺寸场 | model4 `sj_min` | model4 平面度 | model_tri `sj_min` | model_tri 平面度 |
|---|---|---|---:|---:|---:|---:|
| B0 | 无 | uniform | −0.0323 | 0.2890 | −0.9749 | 0.3337 |
| B3 | 同 Ours | uniform | −0.0330 | 0.2360 | −0.9703 | 0.2180 |
| Ours | 同 Ours | 空间 | **−0.0249** | 0.2097 | **−0.3551** | 0.3945 |

⚠️ **复查更正**：我原先据此写的「准入的弧对 `sj_min` 贡献 ≈ 0」是**过度概括**——
那只在 gsize 30 成立。补跑邻近 gsize（每个 gsize 完整流水线跑、用各自选出的弧集）：

| gsize | B0 | B3（同弧 uniform） | Ours（同弧 空间场） | **弧增益** | **尺寸场增益** |
|---|---:|---:|---:|---:|---:|
| **A**（29.6 ≈ 29.8） | −0.0323 | −0.0303 | −0.0290 | **+0.0020** | +0.0013 |
| **B**（30.0） | −0.0323 | −0.0330 | −0.0249 | −0.0008 | **+0.0081** |

⚠️ 有效配置**只有 2 个**：gsize 29.6 与 29.8 落到同一套整数网格（B0 都是 865 quads），
只是重复采样。**尺寸场的增益两个配置都为正**；**弧的增益小且符号不稳**（+、−），
在配置 A 上反而**大于**尺寸场。所以正确说法是「两个机制都在起作用、
尺寸场更稳定」，而不是「弧的贡献≈0」。

但弧**显著改善平面度**。**两个机制针对不同失效模式，不应排成 primary/secondary。**

限定：model_tri 只测了 gsize 30；model_tri 上尺寸场把平面度弄差了；三者都未通过全部评价门。

### 2.2 整数闭合是**尺寸调和条件**，不是准入判据

论文 §3.2 的 `C(Γ)n = d` 已完整实现（含绕数 `d` 的 Stokes 累加）。但格点只有
`{floor(r_a), ceil(r_a)}` 两个**连续剩余类**，所以单条自闭合弧可解 ⟺ `d ∈ {f, f+1} (mod 4)`，
而 `f` 随密度漂移——model4 上三条合理密度的结论互相矛盾；补做 model_tri 后，**两个网格共 6 条自闭合弧 6/6 全部翻转**。它正是论文 Eq. (6) 里
`n_a` 与 `r_a` 耦合那一项的位置。`MiqSafeConfig.require_closure` **默认 False（只报告）**。

### 2.3 macro-arc 聚合**没有**带来重三角化鲁棒性

在真正改变顶点集合的强扰动下（删/挪走 63–72% 原顶点、摧毁 97–98% 原边），
**2 网格 × 2 扰动强度共 4 组，macro 的稳定性无一优于 atomic**（弧数倍数一致更大）。
机理：碎片化网格上合并门被接缝挡住。

**并且「空间位置更稳定」这半个说法结构上不可测**：macro 弧的边并集与 atomic **完全相同**，
两者占同一片点集，差别只在"怎么切成弧"。因此论文里的 macro 聚合只应按
**可解释性 / 少量性**陈述，不要声称重三角化鲁棒性。

### 2.4 尺寸感知只在 model4 上可评估

model4：三分位中位边长 0.10929 → 0.10069 → 0.09963（落差 0.00965，spearman 0.444），
uniform 对照落差 0.00514 → 尺寸场确有额外空间响应，**但约一半是几何/后端自身的背景倾向**。

model_tri：调和后 rho 近乎恒定（245 条边里 163 条落在 0.008 宽区间），三分位分不开，
此时各箱中位边长的差异**不跟着 rho 走**。`scripts/size_response.py` 因此加了
`regions_well_separated` 守卫，参考 rho 铺不开时 `responds` 一律为 `False`。

### 2.5 ⚠️ 一条重限定：gsize 本身是最大的单一杠杆

审查时加密采样（同批弧 + uniform 尺寸场，只改 gsize）发现：**`sj_min` 对 gsize 是
分段常数**（整数网格离散化），在 gsize 29–30 之间摆动 **0.0284**——是尺寸场效应
（0.0081）的 **3.5 倍**。29.0–29.3 落在另一支整数解（−0.059/−0.060）。

- **它加强了 §2.1**：B0/B3 都坐在 −0.032~−0.033 的**稳定平台**上（29.6/29.8/30.0 三点一致），
  而 Ours 的 −0.0249 **跳出了该平台**，不是 gsize 抖动。
- **但也意味着**：任何单 gsize 比较都必须附这条限定。§2.1 的结论在 gsize 30 上成立，
  但**选中一个好的 gsize 本身**比本文研究的两套机制影响更大。

## 3. 本分支的代码改动

新增：
- `structural_lines/admission.py`：`corner_map` / `loop_holonomy` / `is_closed_chain` /
  `arc_interval_counts` / `load_mismatch` / `cycle_closure`（整数闭合）；
  `backend_regression` / `rollback_last_accepted`（回滚判据与语义，三处共用）
- `scripts/size_response.py`：尺寸感应的配对对照（B0/B3 消融）
- `scripts/make_strong_retriangulation_case.py` + `strong_retriangulation_stability.py`：
  改变顶点集合的强扰动重网格化与 A/B 稳定性驱动

修复：
- **既有 bug**：miq-safe 的回滚分支取 `miq_safe_initial["admission"]`，而该返回值只有
  `selection`/`audit`/`macro_graph` → 一触发就 `KeyError`。已修并补测试（**反向验证过**：
  退回修复即失败）。
- `miq_safe.py` 删掉 334 行重复死代码（881 → 547 行；此后接入整数闭合等又增至 642 行），
  其中一份 `select_miq_safe_arcs`
  引用了未定义变量、靠后一份同名定义遮蔽。
- 环的游走未确定化导致 `d` 在 `d`/`−d` 间摇摆、闭合判定随存储顺序翻转。

新增测试 57 个（含此前**零覆盖**的 miq-safe 回滚路径、闭合门，以及 `size_response_metrics`）。
全仓 **282 passed, 3 skipped**。

## 4. ⚠️ 后端二进制：请在自己的服务器上重建

本分支**没有**改动仓库里的后端二进制——`backend/src/backend/full_miq/` 下的
`run_qex_from_miq` 与 `run_miq_from_field_full` 已回退为上游版本，与你手上的一致。

原因：开发机上 OpenMesh 是 **9.0**，而仓库自带的 `run_qex_from_miq` 需要
`libOpenMeshCore.so.11.0`，在开发机上跑不起来，所以当时本地重编过。实测确认：

```
上游版 ldd -> libOpenMeshCore.so.11.0 => not found
本地版 ldd -> libOpenMeshCore.so.9.0
```

把本地重编版推上去，等于交给你一个**在你服务器上跑不起来的二进制**，所以回退了。

**你需要做的**：本分支新增了 `weak_layout_pipeline/backend/run_miq_probe.cpp`
（阶段 2 的解析 probe），无论如何都要重建一次。构建脚本都在分支里：

```bash
LIBIGL_ROOT=<libigl> COMISO_ROOT=<CoMISo> bash weak_layout_pipeline/backend/build_backend.sh
LIBIGL_ROOT=<libigl> COMISO_ROOT=<CoMISo> bash weak_layout_pipeline/backend/build_probe.sh
```

⚠️ **libigl 必须锁 v2.5.0**（含 comiso/miq）；新版 libigl main 已移除 comiso/miq，重编会失败。
另注：`build_backend.sh` 原版接受 `COMISO_ROOT` 却只用于源文件路径、没加进 `-I`，
导致 `<CoMISo/Config/config.hh>` 解析失败——本分支已修（`7f6ea27`）。

## 5. 怎么跑

```bash
cd /root/code/tirmesh2quad-3d
export PYTHONPATH="$PWD:$PWD/structural_graph"

# miq-safe 方法（macro 弧 + oracle 试跑准入），输出目录必须不存在
python -m weak_layout_pipeline.pipeline.cli \
  --mesh /root/code/data/model4_tri.obj \
  --field /root/code/eight_mesh_output/model4_tri/save_crossField/model4_tri_iter_9999.txt \
  --gsize 30 --method miq-safe-coarse-layout \
  --probe weak_layout_pipeline/backend/run_miq_probe \
  --miq  weak_layout_pipeline/backend/run_weak_layout_miq \
  --qex  backend/src/backend/full_miq/run_qex_from_miq \
  --out <新目录> --timeout 1800

# 尺寸感应配对对照（对已有 run 复算，确定性可复现）
python -m weak_layout_pipeline.scripts.size_response --run <run 目录> --out <json>

pytest -q structural_graph/tests weak_layout_pipeline/tests
```

## 6. 证据在哪

原始运行产物与逐阶段报告按仓库约定**不入库**，在仓库外：

**逐阶段报告**
- `research_runs/pilot/阶段1_报告.md`（§8 强扰动复核、§8.6 独立复核记录）
- `research_runs/pilot/阶段3_报告.md`（§5 整数闭合、§5.3b 跨网格复核、§8 回滚去重）
- `research_runs/pilot/阶段4_报告.md`（§7 尺寸感应配对对照与消融、§7.2b 跨 gsize 更正、§7.3b gsize 敏感性）

**原始数据（JSON）**
| 文件 | 对应结论 |
|---|---|
| `closure_density_dependence.json` | §2.2 整数闭合随密度翻转（6/6） |
| `size_response.json` / `size_response_modeltri.json` | §2.1 / §2.4（两个网格的 B0/B3/Ours） |
| `size_response_g29.6.json` / `size_response_g29.8.json` | §2.1 跨 gsize 复核 |
| `ablation_by_gsize.json` | §2.1 的 2 个有效配置汇总 |
| `strong_retriangulation.json` | §2.3 强扰动重三角化 |
| `gsize_sensitivity_uniform.json` | §2.5 gsize 敏感性 |
| `criterion_survey.json` / `criterion_model4_deltas.json` | 准入判据的跨网格复核 |

**其余**
- `/root/code/工作纪要_阶段1-4.md`（工作记录：做了什么、没做到、我犯过的错与更正）
- `/root/code/论文修订说明_Backend_Aware_Scaffolds.md`（给论文作者的逐节修订建议）
- 各次实现的完整 run 目录：`model4_closure_wired/`、`modeltri_closure_wired/`、`model4_ours_g29.6/`、`model4_ours_g29.8/`

## 7. 未做

- 论文正文尚未按修订说明修改（**论文由前端/论文作者负责**，本机只有 PDF、无源文件）
- §2 的三个负面结论目前是**单 gsize、单次配置**（后端确定性，不是噪声，但仍是 n=1 的配置），
  要写成统计结论需要扩样本
- model2/5/7 的 baseline `sj_min ≈ −1.0`，不在准入判据的适用域内，需另找 gsize 或先修 baseline
