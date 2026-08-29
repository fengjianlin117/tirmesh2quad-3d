# Version snapshot

本次 monorepo 快照整理于 2026-08-29，来源如下。

| 模块 | 来源 | 快照 |
|---|---|---|
| NeurCross | 实验实际使用的 `contract_v2/NeurCross` 工作树 | `5732efd04a39b5b55418bdaff69a51882cacd540` |
| Structural Graph | `/mnt/data2/trimesh2quad/structural_graph` 当前运行目录 | 无独立 Git 历史；按文件快照导入 |
| Backend | 独立 backend 仓库的 `backend-rewrite` 分支 | `8f313b97b38457142474e75798ea897d491c7d49` |

NeurCross 基于上游 [QiuJieDong/NeurCross](https://github.com/QiuJieDong/NeurCross)，本仓库保留其许可证、论文引用和原 README。Backend 的 libigl、CoMISo、libQEx、OpenMesh 依赖没有复制进本仓库。

本快照刻意不包含：

- 输入模型和数据集；
- 训练检查点、方向场输出和日志；
- MIQ/QEx 实验输出；
- Python cache 和本地虚拟环境；
- 第三方依赖源码及其构建目录。

