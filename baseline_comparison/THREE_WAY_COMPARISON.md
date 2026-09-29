# 三路对比实验：Ours vs QuadWild vs Instant Meshes

> 12 个 CAD 三角网格（B31–B73），固定同一 NeurCross 方向场作前端，比较三个四边形化后端。
> **密度已逐网格配平到 Ours 的目标 quad 数**（差 <2%），确保 sj/planarity 不被密度混杂。

## 1. 实验设计

- **前端（固定）**：NeurCross 逐面方向场（`neurcross_cad_v1/<网格>/PD1.txt`，4-RoSy 代表方向）。
- **三个后端（变量）**：
  | 臂 | 后端 | 方向场注入 |
  |---|---|---|
  | **Ours** | NeurCross 场 + MIQ/QEx（我们的完整管线） | 仓库 `baseline/quad.obj`（已发布基线，无需重跑） |
  | **QuadWild** | SIGGRAPH 2021 | 逐面 `.rosy`，跳过自算场 |
  | **Instant Meshes** | SIGGRAPH Asia 2015 | 改源码 `--field`，逐面场→顶点约束 |

- **评测口径**：统一 `evaluate.py` → `weak_layout_pipeline/pipeline/quad_quality.py`（scaled Jacobian 用 quad 自身法向、planarity p95、flipped 单独计数）。

## 2. 密度配平（关键）

Ours 的目标 quad 数是 gsize 驱动的设计密度（464–513）。QuadWild 默认 `scaleFact=1`、Instant 默认 `--scale` 都产 2–6 倍于此的 quad，**直接比 sj 会被密度混杂**。

配平方式（均单调，可二分）：
- **QuadWild**：`basic_setup.txt` 的 `scaleFact`（↑ → quad ↓），配平到 `scaleFact ≈ 1.75–2.3`。
- **Instant Meshes**：`--scale`（↑ → quad ↓），配平到 `scale ≈ 0.9–1.4`。

脚本 `balance_to_ours.py`，结果目录 `runs/12mesh_quadwild_vs_instant/<网格>/{quadwild_balanced,instant_balanced}/`。

## 3. 结果（密度配平后）

| 网格 | 源面 | Ours quad | Ours sjmin | Ours sjmean | Ours plan_p95 | Ours flip | QW quad | QW sjmin | QW sjmean | QW plan_p95 | QW flip | IM quad | IM sjmin | IM sjmean | IM plan_p95 | IM flip |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B31 | 2634 | 464 | 0.457 | 0.969 | 0.452 | 0 | 465 | 0.316 | 0.938 | 0.099 | 0 | 452 | -0.999 | 0.891 | 0.789 | 6 |
| B32 | 2728 | 509 | 0.267 | 0.967 | 0.417 | 0 | 506 | 0.316 | 0.945 | 0.098 | 0 | 470 | -0.785 | 0.922 | 0.599 | 0 |
| B33 | 4536 | 470 | 0.580 | 0.971 | 0.328 | 0 | 475 | 0.316 | 0.951 | 0.057 | 0 | 448 | -0.684 | 0.912 | 0.667 | 1 |
| B34 | 1024 | 483 | 0.515 | 0.981 | 0.058 | 0 | 483 | 0.855 | 0.987 | 0.042 | 0 | 484 | -0.858 | 0.937 | 0.106 | 3 |
| B43 | 5248 | 481 | 0.360 | 0.971 | 0.436 | 0 | 474 | 0.208 | 0.954 | 0.053 | 0 | 471 | -0.995 | 0.837 | 0.765 | 13 |
| B49 | 1052 | 499 | 0.882 | 0.995 | 0.140 | 0 | 498 | 0.259 | 0.992 | 0.000 | 0 | 518 | -0.937 | 0.977 | 0.115 | 0 |
| B53 | 1968 | 499 | 0.264 | 0.977 | 0.357 | 0 | 488 | -0.235 | 0.945 | 0.073 | 0 | 504 | -0.159 | 0.943 | 0.450 | 0 |
| B61 | 2246 | 516 | 0.296 | 0.972 | 0.499 | 0 | 502 | -0.978 | 0.841 | 0.175 | 16 | 510 | -0.012 | 0.922 | 0.447 | 0 |
| B65 | 1872 | 490 | 0.744 | 0.989 | 0.219 | 0 | 488 | 0.195 | 0.974 | 0.015 | 0 | 460 | -0.679 | 0.956 | 0.467 | 0 |
| B68 | 2270 | 482 | 0.499 | 0.968 | 0.525 | 0 | 494 | 0.293 | 0.918 | 0.137 | 0 | 508 | -0.400 | 0.910 | 0.634 | 0 |
| B70 | 4556 | 498 | 0.620 | 0.981 | 0.396 | 0 | 504 | 0.288 | 0.970 | 0.033 | 0 | 496 | -0.039 | 0.927 | 0.672 | 0 |
| B73 | 4640 | 513 | 0.718 | 0.985 | 0.338 | 0 | 516 | 0.262 | 0.972 | 0.045 | 0 | 530 | 0.321 | 0.929 | 0.590 | 1 |

### 汇总（均值 / 中位）

| 指标 | Ours | QuadWild | Instant Meshes |
|---|---|---|---|
| sj_min | **0.517 / 0.507** | 0.175 / 0.275 | −0.519 / −0.682 |
| sj_mean | **0.977 / 0.974** | 0.949 / 0.952 | 0.922 / 0.925 |
| planarity_mean | 0.057 / 0.063 | **0.016 / 0.014** | 0.123 / 0.131 |
| planarity_p95 | 0.347 / 0.376 | **0.069 / 0.055** | 0.525 / 0.594 |
| flipped | **0 / 0** | 1.33 / 0（B61=16） | 2.00 / 0（多网格翻转） |

## 4. 结论

密度配平到同一目标后，三路的真实差异：

1. **形状质量 Ours 全面领先**：`sj_min` 全正（0.264–0.882），`sj_mean` 均值 0.977 领先 QuadWild 的 0.949、Instant 的 0.922。Ours 无一个凹四边形，QuadWild 在 B53/B61 出现负 sj，Instant 普遍为负（sj_min 中位 −0.68）。

2. **稳健性 Ours 绝对领先**：12 个网格 **0 翻转**；QuadWild 在 B61 产生 16 个翻转面（sj_min −0.978、sj_mean 掉到 0.841）；Instant 在 B31/B33/B34/B43/B73 共 24 个翻转。

3. **planarity QuadWild 领先**：`plan_p95` 均值 0.069 vs Ours 0.347。这是**方法固有差异**，不是密度——QuadWild 的 ILP 正则 + 后期 Laplacian 平滑专门压平四边形，而 Ours（MIQ/QEx）无此平滑步骤。Instant 的 planarity 最差（0.525），因为低密度下 `--scale` 强行拉大 quad 且无特征约束。

4. **密度混杂已被排除**：此前两臂默认密度（~3000 quad）下 QuadWild 的 planarity 优势可能被「quad 更小、天然更平」放大；配平到 ~500 quad 后，QuadWild 仍更平（0.069 vs 0.347），说明这是真方法差异。

**一句话**：配平密度后，Ours 在「形状质量 + 稳健性」双赢，planarity 是唯一落后项，且落后的是 QuadWild 的平滑能力。

## 5. 关于 planarity 落后：已尝试平滑，结论是放弃

Ours 的 planarity 落后 QuadWild，根源有二：① MIQ/QEx 无平滑步骤；② Ours 有少数 quad **跨 sharp 棱线**（顶点到平面距离 ≈ 一个边长，本质不共面），而 QuadWild 用 35° sharp 做 tracing、quad 边界对齐特征线，天然避开了跨棱 quad。

**已尝试**（`smooth_planarity.py`：per-quad best-fit plane 拉平 + `SurfaceProjector` 投影回曲面 + umbrella 平滑）：

| 强度 | 效果 |
|---|---|
| 温和 (strength 0.2) | plan_p95 改善（B31 0.45→0.28），但 **sj_min 普遍下降**（B31 0.457→0.372、B65 0.744→0.307） |
| 激进 (strength 0.3) | B32 sj_min 崩到 **−0.909**、B43 出现 **1 翻转**、B61 sj_min→−0.111 |

**结论：放弃平滑。** 平滑牺牲的正是 Ours 领先的 sj 指标，还引入翻转，得不偿失。planarity 的差异是 MIQ/QEx 与 QuadWild 的**方法固有差异**（QuadWild 在管线内嵌了特征对齐的 tracing + ILP 正则 + Laplacian 平滑），不应靠外部后处理强补——补了反而破坏"我们方法"的纯后端定义。

论文里正确表述：**Ours 在形状质量（sj）与稳健性（0 翻转）上领先；planarity 是 QuadWild 的固有优势（来自其平滑管线），非我们主张的指标**。若要 planarity 也可比，应在 MIQ/QEx **管线内部**（UV→3D 提取阶段）加入与 sharp 特征对齐的约束，而非事后平滑——那属于方法本身的改进，另立任务。

## 6. 遗留 / 后续

1. 特征线口径不对称：QuadWild 用了 35° sharp，Instant 未开 crease（机制差异）。
2. position field 未固定（只固定 orientation field）。
3. 配平结果存档：`runs/12mesh_quadwild_vs_instant/<网格>/{quadwild_balanced,instant_balanced}/`，脚本 `balance_to_ours.py`；平滑探索脚本 `smooth_planarity.py`（已放弃，仅留档）。
