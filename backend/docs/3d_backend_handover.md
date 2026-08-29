# 3D Quad Mesh 后端交接文档

日期：2026-08-05  
项目：trimesh2quad 3D 方向场 → 全四边形网格后端优化  
GitHub 仓库：继续作为 2D 项目封存，3D 后端工作在本机 `3d-neurcross` 分支/本地目录进行。

---

## 1. 当前目标

让 3D 网格的 NeurCross 方向场通过 MIQ + QEx 生成**高质量、形状保真、全四边形网格**。

当前最需要解决的问题：

> MIQ/QEx 输出虽然全是 quad、拓扑干净，但 quad 跨过尖锐折痕后严重翘曲，导致肉眼效果不理想。

---

## 2. 已经验证的结论

### 2.1 方向场已经够好

| 方向场 | 平均相邻面偏差 | P95 | 中位数 |
|---|---:|---:|---:|
| model4_tri_iter_9999.txt | 6.55° | 63.6° | 0.00033° |
| model4_refined1_iter_2999.txt | 3.28° | 20.5° | 0.00043° |

细分 1792 面后重新训练的方向场明显更平滑，高偏差区域占比也下降了。

结论：不要再盲目追加训练步数。

### 2.2 后端输出拓扑是干净的

- 全部是 quad，0 个三角形
- 0 非流形边
- 0 边界边
- 输出顶点精确落在输入三角面上

### 2.3 当前最优配置

| 配置 | quad 数 | SJ_min | 弦误差 max |
|---|---:|---:|---:|
| 细分网格 + 新方向场 + gsize=16 | 255 | 0.752 | 3.14% |

最新 feature-aware 默认配置与 3D 指标见第 6 节。

---

## 3. 原瓶颈（2026-08-05 前基线）

后端仍存在两个关键问题：

### 3.1 没有特征线处理（已解决）

输入 `model4_tri.obj`：

```text
内部边总数 : 672
折痕 >30°  : 99
折痕 >45°  : 63
折痕 >60°  : 61
```

当前 MIQ/QEx 没有沿尖锐折痕切割，也没有 feature-aware 参数化，quad 会直接跨越折痕。

### 3.2 quad 翘曲严重

| 输出 | 平均不平面度 | P95 | 最大 | 不平面度 >5% 的 quad |
|---|---:|---:|---:|---:|
| 原网格 gsize=16 | 7.85% | 40.9% | 80.7% | 96 / 257 |
| 细分网格 + 新场 gsize=16 | 7.32% | 33.3% | 99.0% | 85 / 255 |

不平面度是相对 quad 平均边长的比例。最大接近 99%，说明存在严重翘曲的 quad。

---

## 4. 关键路径

```text
原始三角网格:
/mnt/d/【批量下载】专业赛道第二题讲解视频等/我的资源/专业赛道第二题附件/附件/train/3d/model4_tri.obj

平面 1-to-4 细分网格:
/tmp/model4_refined1.obj
(898 顶点, 1792 三角形)

方向场文件:
/mnt/c/Users/lenovo/Desktop/model4_tri_iter_9999.txt
/mnt/c/Users/lenovo/Desktop/model4_refined1_iter_2999.txt

本地后端:
/home/lenovo/projects/trimesh2quad_clean/src/backend/full_miq/
/home/lenovo/projects/trimesh2quad_clean/scripts/run_miq_qex_backend.sh

当前最好输出:
/tmp/model4_refined1_iter2999_g16/quad.obj

已复制但效果更差的第三方 pipeline:
/home/lenovo/projects/neurcross_pipeline_copy/
```

运行命令：

```bash
bash scripts/run_miq_qex_backend.sh \
  /tmp/model4_refined1.obj \
  /tmp/model4_field_refined1_iter2999/PD1.txt \
  /tmp/model4_field_refined1_iter2999/PD2.txt \
  /tmp/model4_refined1_iter2999_g16 16 3 41 0

python3 src/eval/evaluate_3d.py \
  /tmp/model4_refined1.obj \
  /tmp/model4_refined1_iter2999_g16/quad.obj \
  /tmp/model4_refined1_iter2999_g16/eval3d.json \
  --feature-angle 30
```

---

## 5. 下一步计划

按优先级：

1. 检测输入网格尖锐特征边（dihedral angle）。
2. 沿尖锐边切割网格，再做 MIQ/QEx。
3. 或使用 feature-aware 参数化，让 quad 边贴合折痕。
4. 后端输出后做 quad planarization / 局部修复。
5. 如果能拿到真实高模，用实际几何重网格，而不是平面 1-to-4 细分。

---

## 6. 已完成（2026-08-05）

### 6.1 特征边检测与 feature-aware MIQ

`src/backend/full_miq/run_miq_from_field_full.cpp` 已接入
`igl::sharp_edges`，新增模式：

| mode | 行为 |
|---|---|
| 3 | 尖锐边作为 MIQ hard feature，推荐 |
| 4 | hard feature + 特征边注入 seam |
| 5 | 仅特征边注入 seam |

默认参数已调整为：

```text
mode=3 feature_angle_deg=41 miq_iter=0 direct_round=0 planarize=0
```

`miq_iter` 默认为 0，避免 hard feature 下 MIQ stiffening 迭代过慢；
`feature_angle_deg=41` 是 model4 细分网格上“全 quad、无边界、特征对齐高”的折中点。

### 6.2 3D 专用评估

新增 `src/eval/evaluate_3d.py`，输出 3D 平面度、3D scaled Jacobian、
特征边对齐、流形/边界拓扑和表面偏差。3D 后端不要再依赖 `src/eval/run_eval.py`，
那个评估器是按 XY 平面 2D 网格设计的。

### 6.3 model4 细分网格对比（gsize=16）

| 指标 | 旧后端 mode=2 | 新默认 mode=3 |
|---|---:|---:|
| quad 数 | 255 | 253 |
| 平面度 mean | 7.70% | 2.37% |
| 平面度 P95 | 36.55% | 9.00% |
| 平面度 max | 83.07% | 51.35% |
| 平面度 >5% | 85 | 30 |
| 特征边对齐（严格） | 10.10% | 47.98% |
| 3D SJ min | 0.4063 | 0.2394 |
| 3D SJ mean | 0.9579 | 0.9273 |
| 表面偏差 max | 9e-13 | 9e-13 |
| 边界/非流形 | 0 | 0 |

新输出顶点仍精确落在输入三角面上；平面度大项从 85 个降到 30 个，
特征边对齐提升约 4.8 倍。

### 6.4 planarization 结论

`run_qex_from_miq` 已支持可选 planarize，但默认关闭：

```bash
src/backend/full_miq/run_qex_from_miq input.obj prefix quad.obj 1 0.02 50
```

soft planarize（threshold=0.02）能把平面度压到 mean 0.59%、max 5.65%，
但会把顶点拉离输入表面（max 偏差约 2.1e-2），并且特征对齐降到 65.7%。
若比赛/需求要求“顶点落在输入三角面上”，不要开 planarize。

---

## 7. 新会话提示词

```text
继续 trimesh2quad 的 3D 后端优化任务。

当前状态：
- NeurCross 方向场已验证，细分 1792 面后的方向场平滑度更好
- 我们的 MIQ+QEx 后端输出全 quad、封闭、无非流形
- 已实现尖锐特征边检测 + hard feature MIQ（mode=3，默认 angle=41、iter=0）
- model4 默认输出：平面度 P95 9.0%、特征对齐 47.98%、仍全 quad/封闭/表面贴合
- 剩余问题：P95 仍有 9%，个别 quad 平面度 max 51%，SJ min 0.2394

待解决问题：
- 进一步压低非平面 quad，同时不破坏表面贴合
- 尝试真实高模/更细方向场下的 feature-aware 参数化
- 视需求决定是否使用 planarize（会离开输入表面）
- 让 3D quad 网格在折痕处保持形状

详细交接文档见 docs/3d_backend_handover.md
```
