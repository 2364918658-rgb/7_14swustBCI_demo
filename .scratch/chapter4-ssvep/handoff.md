# Handoff — MetaBCI 复现陈小刚论文第 4 章（采样正弦编码 SSVEP-BCI）

日期：2026-08-03

## 当前状态

项目：`MetaBCI-master-1`（SSVEP 脑-机接口研究，EEGO 采集设备）。
已完成 `/grill-with-docs` → `/to-spec` → `/to-tickets` 全流程，规格与工单已发布并提交推送。

**下一步：按工单逐个 `/implement`，当前 frontier 是工单 01、02、03（无阻塞）。**

## 关键工件（直接读取，内容不重复于此）

- **规格**：`<repo>/.scratch/chapter4-ssvep/spec.md`（四步交付、离线先行、15 条 user stories、三个测试接缝、三档验收标准、Out of Scope）
- **工单**：`<repo>/.scratch/chapter4-ssvep/issues/01~06-*.md`（依赖：01/02/03 并行 → 04 → 05 → 06；01 内有"现状背景"补充，说明现有 `_sine_gray_value` 的连续时间实现为何必须替换）
- **术语表**：`<repo>/CONTEXT.md`（16 个统一术语：采样正弦编码、目标、识别窗口、CCA、FBSCCA、Wang2016、EEGO 等——写代码/工单/讨论必须用这套词汇）
- **工程技能配置**：`<repo>/docs/agents/*.md`（本地 markdown issue tracker，`.scratch/` 约定）
- **已推送**：commit `c3a5eb3`，分支 `docs/update-readme` @ `github.com/1656351159/metabci`（用户 fork；原 remote `2364918658-rgb/7_14swustBCI_demo` 无推送权限，用 `fork` remote）

## 用户环境要点

- **用户打算转到 Windows 机器继续开发**（本次会话最后明确）。Windows 接手命令和注意事项见推送后的会话记录；Windows 装库用 `py -m pip`。
- Mac 端：无 conda；系统/homebrew Python 均无 mne/PyQt5/metabci；有 `uv`。Wang2016 数据集**未下载**（~/mne_data 只有 alexeeg）。首次实例化 `Wang2016()` 会联网下载约 2 GB+。
- 论文参考文件（陈小刚、杨晨学位论文 PDF）在用户微信收藏目录，不在仓库内；陈小刚论文第 4 章（PDF 51~67 页）已通读，关键参数已萃取进 spec，一般无需重读。

## 代码现状（重要）

- 现有 8 目标在线流程：`timeflux_eego-master/ssvep_paradigm_online(1).py`（PyQt5，整数频率 8~15 Hz，连续时间正弦，慢节奏状态机）+ `ssvep_online_analyzer.py`（FBSCCA，1.5 s 滑窗多数投票）+ `eego_record.py`（eego SDK 直连）。**保持不动**，第 4 章复现全部新建文件。
- metabci 已有 `SCCA`/`FBSCCA` 实现（`metabci/brainda/algorithms/decomposition/cca.py`）——工单 02/03 复用，不重写 CCA 数学。
- 现有 `_sine_gray_value` 用 `time.perf_counter()` 而非帧序号 n 驱动——0.2 Hz 间隔下不可接受，是工单 01/04 要修的核心（详见工单 01 现状背景）。
- 数据源抽象 `EegoSource`/`SimulatedSource` 保留不改。

## 验收标准（已定，勿擅自放松）

离线 2 s 窗 SCCA ≥ 70% 且趋势对齐论文图 4.12；模拟源 > 95%；实机 2 s 窗 ≥ 80%（不达标先切 3 s 窗，仍不达标记录数据排查，不擅自拉大频率间隔）。

## 建议技能（suggested skills）

1. **`/implement`** — 主任务：从 `.scratch/chapter4-ssvep/issues/` 取 frontier 工单（01、02、03）逐张实现；每张工单一个干净会话，完工后更新工单 Status 并跑 `/code-review`。
2. **`/diagnosing-bugs`** — 实机正确率不达标或 pipeline 跑不通时。
3. **`/code-review`** — 每张工单提交前对 diff 做 Standards + Spec 双轴审查。
4. **`/domain-modeling`** — 实现中出现新术语或术语漂移时更新 `CONTEXT.md`。

## 用户偏好

默认中文、简洁直接、少套话；报告偏好 Markdown 表格/编号；动手前先读工单和 spec，不重新访谈。
