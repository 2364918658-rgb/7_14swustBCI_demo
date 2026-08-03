# 02 — Wang2016 离线复现：SCCA/FBSCCA 正确率-窗长曲线

**What to build:** 离线分析脚本，在 Wang2016 数据集（40 目标、8~15.8 Hz、0.2 Hz 间隔）上用 metabci 已有的 SCCA（主线）与 FBSCCA（对照）做频率识别，输出正确率-识别窗口曲线（窗长 1~5 s），复现论文图 4.12 的分析。含运行环境准备（conda 环境可导入 metabci）与数据集联网下载（约 2 GB+）。先小批量受试者跑通再全量。

**Blocked by:** None — can start immediately

**Status:** ready-for-agent

- [ ] 运行环境可导入 metabci，Wang2016 数据集下载并可加载
- [ ] 脚本输出 SCCA 与 FBSCCA 在 1~5 s 窗长下的正确率对比
- [ ] 2 s 窗 SCCA 正确率 ≥ 70%
- [ ] 正确率随窗长增加而上升，趋势对齐论文图 4.12
- [ ] 结果以图表形式保存，可复现
