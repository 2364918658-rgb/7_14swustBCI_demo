# ADR-0002：EEGLAB 导出内容级移植而非 git merge

## Status

Accepted

## Context

2026-08-06/07，队友（GitHub `2364918658-rgb`）在独立的 `8_3` 仓库实现了 EEGLAB `.set`/`.fdt` 导出，包含：

- `eeglab_set_exporter.py`：写 `.fdt` 数据文件与 `.set` MATLAB 头文件；
- 在 `viewer.py` 的 `EEGRecorder` 中集成导出，依赖 scipy 作为硬依赖；
- 测试文件 `tests/test_eeglab_set_exporter.py`。

本仓库 `ch4/05-eego-online` 分支与 `8_3` 仓库没有共同 git 祖先，直接 `git merge` 会带入大量无关历史且无法自动合并。用户当前分支已有 `events.csv` 记录机制（队友基底尚未该机制），移植时必须保留并叠加 EEGLAB 增量，不能替换。

## Decision

采用**内容级移植**：把队友模块与测试按本仓库结构重新落盘，viewer 集成点手工合并，**不做 git merge**。

移植差异点：

1. scipy 不作为项目硬依赖。`eeglab_set_exporter.py` 内部做 `ImportError` 守卫：`savemat = None` 时 `write_eeglab_set` 抛出含 "SciPy" 的 `RuntimeError`；viewer 正常 import 导出模块，scipy 缺失不影响 CSV/events/fdt 采集。
2. 导出失败写独立的 `eeglab_error` 字段，不污染 `recording_status` 与 `error`。
3. 保留本仓库现有的 `("data", samples, label)` 队列格式与 `events.csv` 双分支，label 迁移推导只在数据分支叠加。
4. metadata 保留 `event_file` 字段，新增 `eeglab_set_file` / `eeglab_fdt_file` / `eeglab_storage` / `eeglab_data_layout` / `eeglab_data_precision` / `eeglab_import`，不保留队友冗余的 `eeglab_data_file`。

## Consequences

- 新增文件：`timeflux_eego-master/eeglab_set_exporter.py`。
- 修改文件：`timeflux_eego-master/eego_online_viewer.py`（`EEGRecorder` 集成导出）、`timeflux_eego-master/test/test_eeglab_set_exporter.py`（移植测试）。
- 新增依赖：运行时可选 SciPy；CI/开发环境已有 SciPy。
- 记录目录下同时存在 `eeg.csv`、`events.csv`、`metadata.json`、`eeglab_data.set`、`eeglab_data.fdt`。
- paradigm_label 201~208 的刺激段起止由 label 迁移推导进 `.set` 事件，无需额外接入范式事件。
