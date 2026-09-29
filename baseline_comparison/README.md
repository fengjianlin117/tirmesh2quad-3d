# baseline_comparison — 固定方向场，对比三种四边形化后端

把 **同一份逐面方向场（NeurCross）** 固定住，分别送进三个后端，比较产出四边形网格的质量。
本目录是 `tirmesh2quad-3d` 的一支独立实验代码（分支 `feature/baseline-backends`）。

## 三条臂

| 臂 | 方向场 | 后端 | 说明 |
|---|---|---|---|
| **Ours** | NeurCross | MIQ + QEx（本仓库 `weak_layout_pipeline`） | `adapt-field → MIQ → QEx` 完整管线 |
| **QuadWild** | NeurCross（转 `.rosy`） | QuadWild（SIGGRAPH 2021），**HiGHS 版** | 跳过自算场，只做 tracing / patch / 四边形提取 |
| **Instant Meshes** | NeurCross（注入 `--field`） | Instant Meshes（SIGGRAPH Asia 2015） | 改源码把逐面场转成顶点约束 |

`Ours` 与 `QuadWild`/`Instant` 之间**只差后端**；三臂共用同一份场，所以对比**只隔离后端差异**。

## 目录结构

```
baseline_comparison/
├── converters/                 # 场格式转换（PD1/6列 → .rosy/.sharp，含离线校验）
│   ├── pd1_to_rosy.py          #   PD1 (4列) → QuadWild .rosy
│   ├── field6_to_rosy.py       #   6列 (α β) → QuadWild .rosy
│   ├── dihedral_to_sharp.py    #   二面角 → QuadWild .sharp
│   └── verify_inputs.py        #   按 QuadWild 解析器规则离线校验
├── evaluate.py                 # 评测封装 → quad_quality.py（scaled Jacobian/planarity/flip）
├── protocol.py                 # freeze/run 两段式驱动（哈希完整性 + 失败记录）
├── balance_to_ours.py          # 三路密度配平（QuadWild scaleFact / Instant --scale → Ours 目标 quad 数）
├── smooth_planarity.py         # 事后平滑实验（已裁定不采用，见 THREE_WAY_COMPARISON.md）
├── run_12mesh_comparison.sh    # 12 个 B* 网格的三臂对比入口
├── smoke_ours.sh               # Ours 臂冒烟测试
├── quadwild-highs-src/         # QuadWild，Gurobi→HiGHS 移植（无许可依赖）
└── instant-meshes-src/         # Instant Meshes，加 --field 面场注入
```

结果目录 `runs/`、`validation/`、`tmp_bal/`、HiGHS 构建 `highs-src/`、以及未跑通的 Gurobi 原版
`quadwild-src/` **不入库**（见 `.gitignore`）。

## 两个后端的改动（相对上游，逐文件）

### QuadWild — `quadwild-highs-src/`（上游 `nicopietroni/quadwild`）

原版硬依赖 Gurobi（`qr_ilp.cpp` 1067 行、109 处 GRB 调用，无自由替代；`qr_ilp.h` 无条件
`#include <gurobi_c++.h>`）。本机账户无 Gurobi 许可，故把求解器移植到 **HiGHS**（MIT）。

| 文件 | 改动 |
|---|---|
| `libs/quadretopology/quadretopology/includes/qr_ilp.cpp` | Gurobi API → HiGHS API（整段重写） |
| `libs/quadretopology/quadretopology/includes/qr_ilp.h` | `#include <gurobi_c++.h>` → HiGHS 头 |
| `libs/libs.pri` | `GUROBI_*` 链接 → `HIGHS_PATH` + `-lhighs` |
| `quadwild/quadwild.pro` | 注释 `CONFIG += FINAL_RELEASE`（去掉 `-DNDEBUG`，保留 `.rosy` 面数 assert） |

⚠️ **HiGHS v1.8.0 不支持 MIQP**，`LEASTSQUARES`（二次 isometry 项）被线性化为 ABS；
`alpha=0.01` 时 isometry 只占 1% 权重，影响可忽略。

⚠️ `libs/libs.pri` 里的 `HIGHS_PATH` 是**本机绝对路径**，构建前改成你自己的 HiGHS 安装位置
（需含 `include/highs` 与 `lib/libhighs.so`）。

### Instant Meshes — `instant-meshes-src/`（上游 `wjakob/instant-meshes`）

Instant Meshes 原生 `--rosy` 是整数对称阶数、不是文件，不能注入外部场。改 3 处加 `--field`：

| 文件 | 改动 |
|---|---|
| `src/main.cpp` | 加 `--field <file>` 参数 |
| `src/batch.h` / `src/batch.cpp` | `batch_process` 加 `field` 参数；新增 `read_face_field()`（读 PD1）与 `inject_face_field()`（面场→顶点约束，复用 `compat_orientation_extrinsic_4` 做 4-RoSy 对齐平均） |
| `src/subdivide.h` / `src/subdivide.cpp` | 加 `face_field` 参数，细分时把父面方向传播给子面 |

> **最大的坑**：Instant Meshes 对粗网格先 subdivide，**面索引会被重排+新增**。若注入用原始面索引读
> PD1、在细分后注入，方向场会错位。正确做法：**细分前读面场，细分时随 `face_field` 传播，细分后注入**。

## 依赖获取

两个后端的第三方库分两类：

**1. git submodule**（声明在各自 `.gitmodules`，不入库，`git submodule update --init` 拉取）：

- QuadWild：`libs/vcglib`、`libs/xfield_tracer`
- Instant Meshes：`ext/{nanogui,pcg32,dset,tbb,pss}`

⚠️ Instant Meshes 的子模块**必须用锁定 commit**（nanogui 锁 `2a61f03c`，其 eigen 为
`libigl/eigen@c34a9130`、glfw 为 `wjakob/glfw@0ff30d6`）。master 的 nanogui API 不兼容，会报
`set_property TARGET bin2c` 错。

**2. 树内 vendored 库**（已随本目录提交，上游就放在树内、无 submodule）：

- QuadWild：`libs/{CoMISo,eigen,glew,libigl,quadretopology}`

**3. HiGHS**（QuadWild 的求解器依赖，本机在 `highs-src/install/`，不入库）：自行从
[HiGHS](https://github.com/ERGO-Code/HiGHS) 构建，或指向已有安装。

## 构建

### QuadWild（HiGHS 版）

```bash
# 先改 libs/libs.pri 里的 HIGHS_PATH 指向你的 HiGHS 安装
# qmake 来自 conda（本机：conda create -n qwbuild -c conda-forge qt-main），避免 apt 依赖破损
cd quadwild-highs-src/quadwild
qmake quadwild.pro && make -j"$(nproc)"
# 产出 ./quadwild（约 4.4MB，无 Gurobi 依赖）
```

运行时需让系统 `libstdc++`（GLIBCXX 3.4.33）优先于 conda 的，否则报 `GLIBCXX_3.4.30 not found`：

```bash
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:<HIGHS>/lib:${LD_LIBRARY_PATH:-}"
```

### Instant Meshes

```bash
cd instant-meshes-src
git submodule update --init --recursive   # 锁定 commit
cmake . -DGLFW_BUILD_WAYLAND=OFF -DGLFW_BUILD_X11=ON   # 缺 xkbcommon 时关 Wayland
make -j"$(nproc)"
# 产出 ./Instant Meshes（二进制名带空格）
```

## 场格式

- 输入：NeurCross 逐面场，每行 `面索引 dx dy dz`（4-RoSy 代表方向，单位切向），行数 = 源网格面数。
- QuadWild 吃 `.rosy`：`converters/pd1_to_rosy.py` 转出（文件名**必须以 `.rosy` 结尾**，否则静默走完整重网格）。
- Instant 吃 `--field`：直接读 PD1。

## 运行（12 个 B* 网格示例）

```bash
./run_12mesh_comparison.sh
```

配平三路密度（必要，否则 sj_min 不可比）：

```bash
python balance_to_ours.py ...
```

## 评测口径

`evaluate.py` → `tirmesh2quad-3d/weak_layout_pipeline/pipeline/quad_quality.py`：

- `scaled_jacobian_min` / `_mean`（形状质量，越大越好；<0 有翻转/退化 quad）
- `planarity_p95`（平面度 95 分位，越小越平）
- `flipped_quad_count`（翻转数）

## 结果

- 12 个干净 CAD 网格（密度配平）三路对比：`THREE_WAY_COMPARISON.md`。
- 999 个机械件三角网格（默认密度）三后端对比：仓库外 `experiment_999/` 及
  `三后端对比实验总结.md`（见仓库外 `/mnt/data2/zzzhelper/wx/code/`）。

**一句话结论**：固定 NeurCross 场下，Ours（MIQ/QEx）在形状质量（sj）与稳健性上领先
QuadWild 与 Instant Meshes，唯一落后 planarity（方法固有：MIQ/QEx 无平滑、少数 quad 跨 sharp 棱线）。
