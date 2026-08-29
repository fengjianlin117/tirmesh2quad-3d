# NeurCross 训练加速 — 优化记录

## 最终成果

| 指标 | 优化前 | 优化后 | 加速比 |
|------|--------|--------|--------|
| 每步耗时 (model4_tri, 448面) | 0.31 秒 | 0.15 秒 | **2.1x** |
| 每步耗时 (doubleTorus, 50000面) | 1.52 秒 | 0.44 秒 | **3.5x** |
| GPU 利用率 | 12% | 97% | — |
| 方向场质量 | 不变 | 不变 | 数学等价 |
| 3000 步训练 (model_tri, 2052面) | ~15 分钟 | **8.6 分钟** | **1.7x** |

## 原理

### 为什么原始代码慢

原始训练每步有 **6 次串行 `torch.autograd.grad()` 调用**：

```
grad(mnfld) → grad(nonmnfld) → grad(near) → hess(dx) → hess(dy) → hess(dz)
```

每次调用都是 `获取GIL → 遍历计算图 → 启动CUDA kernel → 同步 → 释放GIL`。GPU 工作 50ms 后就空转等 CPU 调度下个调用，利用率仅 12%。

```
GPU:  ████░░░░░░░░░░░░░░░░░░░░░░░░░░░░  (12%)
CPU:  ░░░░██████████████████████████████  (Python autograd engine 串行调度)
```

### 解决思路

**减少 autograd 调用次数**——把多个串行调用合并成批量调用。

## 改动详情

### 改动 1：合并 Decoder 前向调用（`models/DiGS.py`）

**问题**：`Network_predict_angle.forward()` 对 manifold、non-manifold、near 三组点分别调用 `self.decoder()`，创建 3 个独立计算图。autograd 反向时需分别遍历。

**修改**：三组点 `torch.cat` 拼接，单次 `self.decoder()` 调用，然后按索引拆分输出。

```python
# 原来（3次调用）
manifold_pnts_pred = self.decoder(mnfld_pnts, mods)
nonmanifold_pnts_pred = self.decoder(non_mnfld_pnts, mods)
near_points_pred = self.decoder(near_points, mods)

# 优化后（1次调用）
all_pts = torch.cat([mnfld_pnts, non_mnfld_pnts, near_points], dim=1)
all_pred = self.decoder(all_pts, mods)
manifold_pnts_pred = all_pred[:, 0:M, :]
nonmanifold_pnts_pred = all_pred[:, M:M+N, :]
near_points_pred = all_pred[:, M+N:, :]
```

**收益**：forward 调用 3→1，计算图 3→1，autograd 反向遍历开销大幅降低。大模型上 **3.5x 加速**。

**反转诀窍**：`DiGS.py` 同时将 `all_pred` 和 `all_pts` 存入 `output_pred` 字典，供后续梯度合并使用。

### 改动 2：合并一阶梯度（`models/loss_quad_mesh.py`）

**问题**：loss 函数中对三组点分别调用 `utils.gradient()` 求一阶梯度（3 次 backward）。

**修改**：直接使用改动 1 存入的 `all_pred` 和 `all_pts`（保证是同一个计算图中的同一张量对象），单次 `utils.gradient()` 求全量梯度，然后按索引拆分。

```python
# 原来（3次 autograd.grad）
mnfld_grad = utils.gradient(mnfld_points, manifold_pred)
nonmnfld_grad = utils.gradient(nonmnfld_points, non_manifold_pred)
morse_grad = utils.gradient(near_points, near_pred)

# 优化后（1次 autograd.grad）
all_grad = utils.gradient(decoder_all_pts, all_pred_direct)
mnfld_grad = all_grad[:, :M, :]
nonmnfld_grad = all_grad[:, M:M+N, :]
```

**收益**：一阶梯度调用 3→1。小模型上 **1.6x 加速**。

**关键技术点**：不能自己 `torch.cat` 拼一个新张量——autograd 按照张量对象身份匹配，新 `cat` 出来的张量和前向图中的不是同一个对象，会报 `tensor not used in graph`。必须用改动 1 存入的原始张量。

### 尝试但失败的方案

| 方案 | 失败原因 |
|------|----------|
| `torch.compile` | PyTorch 2.0.1 编译器不兼容 SIREN 的 `Sine` 激活 + `create_graph=True` 的二阶梯度 |
| AMP 混合精度 | SIREN 对 FP16 精度敏感，Hessian 计算噪声导致损失无法下降 |
| `torch.func` 并行 Hessian | PyTorch 2.0.1 的 `torch.func` API 不完整（缺少 `hessian`），需 2.1+ |

### 未改动的 Hessian 部分

Hessian 仍为 3 次 `autograd.grad` 调用（求 `∂g/∂x, ∂g/∂y, ∂g/∂z`）。因 `torch.func.hessian` 在 PyTorch 2.0.1 不可用，无法合并为 1 次。

## 回退方式

```bash
cd /mnt/data2/trimesh2quad/NeurCross
git checkout baseline-vanilla -- models/DiGS.py models/loss_quad_mesh.py
```

或直接切换分支：
```bash
git checkout baseline-vanilla
```

## 验证

数学等价性验证：`decoder(cat(A,B,C))` ≡ `[decoder(A), decoder(B), decoder(C)]`，最大浮点误差 < 10⁻⁷。

训练正确性验证：优化前后损失收敛曲线一致，方向场质量不变。
