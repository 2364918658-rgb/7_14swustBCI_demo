# MetaBCI 项目协作说明

> 本文件供在本仓库中工作的 Codex/开发者使用。开始任务前先阅读本文件；涉及具体模块时，再阅读对应源码和就近文档，不要只依赖本说明。
>
> 最近一次项目审阅：2026-08-06。

## 1. 项目定位

本仓库以开源脑机接口平台 **MetaBCI** 为主体，并加入了一套面向 **ANT Neuro eego64** 的实时 EEG 采集、显示、范式、在线分析与 CSV 导出程序。

MetaBCI 版本为 `0.2.0`，许可证为 GPL-2.0，主要包含三部分：

- `metabci.brainda`：公开数据集读取、EEG 预处理、范式抽取和解码算法。
- `metabci.brainflow`：在线 EEG 数据接入及工作进程框架，支持 NeuroScan、Curry8、Neuracle、LSL 等接口。
- `metabci.brainstim`：基于 PsychoPy 的 SSVEP、P300、MI、AVEP、SSAVEP 刺激范式。

用户当前重点使用的是 `timeflux_eego-master/` 下的 eego64 定制系统，而不是 MetaBCI 原始演示程序。

## 2. 重要目录与入口

```text
MetaBCI-master/
├── metabci/                         # MetaBCI Python 包
│   ├── brainda/                     # 数据集、范式、算法、工具
│   ├── brainflow/                   # 在线采集框架
│   └── brainstim/                   # 刺激呈现
├── demos/                           # 离线/在线算法与范式示例
├── tests/                           # 目前仅有少量基础测试
├── docs/                            # Sphinx 文档
├── timeflux_eego-master/            # eego SDK 封装及本项目定制 GUI
├── pyproject.toml                   # MetaBCI 包配置，依赖和版本的主要依据
├── requirements.txt                 # 完整功能依赖
└── environment.yml                  # Conda 环境示例
```

关键文件：

- `timeflux_eego-master/eego_online_viewer.py`：当前主要 GUI 入口，集成通道选择、实时波形、信号质量、显示滤波、注意力估计、SSVEP/MI 范式、录制和导出。
- `timeflux_eego-master/eego_record.py`：直接调用 eego SDK 的采集驱动 `EegoDriver`，也提供独立的 PKL 录制函数。
- `timeflux_eego-master/ssvep_online_analyzer.py`：滑动窗口在线 SSVEP 识别，优先使用 MetaBCI FBSCCA，必要时回退到谐波功率法。
- `timeflux_eego-master/attention_estimator.py`：基于单通道 FPZ 的实验性注意力指标。
- `timeflux_eego-master/ssvep_paradigm_online(1).py`：较早的独立 SSVEP 范式程序；它与集成 GUI 的频率配置不同。
- `timeflux_eego-master/timeflux_eego/nodes/driver.py`：原始 Timeflux 节点实现；当前集成 GUI 并不通过这个节点采集。
- `timeflux_eego-master/eego/`：pybind11/C++ eego SDK 封装以及 Windows 32/64 位 SDK DLL、LIB。

## 3. 当前主要运行流程

推荐从仓库根目录运行：

```powershell
cd D:\MetaBCI-master\timeflux_eego-master
python eego_online_viewer.py
```

主 GUI 的流程如下：

1. 选择通道、采样率、参考量程和数据源。
2. 数据源可选择真实 `eego64` 或本地模拟 EEG。
3. `AcquisitionWorker` 在 Qt 工作线程中持续读取数据。
4. 数据统一为二维 NumPy 数组，形状为 `样本数 × 已选物理通道数`，单位为 `µV`。
5. 原始数据送入录制器和在线分析；显示滤波只作用于界面波形，不应改写录制的原始数据。
6. GUI 可启动集成 SSVEP 范式或左右手运动想象范式，并把范式状态写入虚拟标签通道。

默认通道方案：

- SSVEP 枕区：`PZ, PO5, PO3, POZ, PO4, PO6, O1, OZ, O2`。
- MI 中央区：`C3, CZ, C4`。
- 注意力估计：需要 `FPZ`。
- 完整电极表定义在 `eego_online_viewer.py` 的 `CHANNELS_64` 中。

## 4. SSVEP 与注意力分析

集成 GUI 的 8 个 SSVEP 目标频率为：

```text
8.0, 8.8889, 10.0, 10.9091, 12.0, 13.3333, 14.1176, 15.0 Hz
```

目标符号为 `A-H`。闪烁使用随高精度计时器计算的正弦亮度，不要求目标频率必须是显示器刷新率的整数分频。

`OnlineSSVEPAnalyzer` 的主要行为：

- 使用最近一段滑动窗口数据。
- 默认重采样目标不超过 256 Hz。
- 去除 50 Hz 和条件允许时的 100 Hz 工频。
- 首选 MetaBCI `FBSCCA`，由 CCA 正弦/余弦参考信号完成无训练识别。
- MetaBCI 后端不可用且调用方允许时，回退到 NumPy 谐波功率识别。

注意：独立文件 `ssvep_paradigm_online(1).py` 使用整数频率 `8-15 Hz`，不要与集成 GUI 的频率表混淆。

`SingleChannelAttentionEstimator` 使用 FPZ 的 beta 相对 theta+alpha 功率并结合动态基线，输出 0-100 的粗略指标。它不是临床验证模型，不能写成医学结论。

## 5. 录制与导出格式

`EEGRecorder` 在后台线程写盘，避免阻塞采集。停止录制后，程序让用户选择目标目录，并导出一个时间戳文件夹。每次记录包含：

### `eeg.csv`

保留完整信息的原始 CSV，首行为表头：

```text
sample_index,time_s,<物理通道...>,paradigm_label
```

- 每行代表一个采样点。
- EEG 数值单位为 `µV`。
- `sample_index` 从 0 开始。
- `time_s = sample_index / sampling_rate_hz`。

### `eeglab_data.csv`

供 EEGLAB 通过 ASCII/文本方式导入的纯数值矩阵：

- 无表头。
- 行是采样点，列是通道。
- 列顺序为全部已选物理 EEG 通道，最后一列为 `paradigm_label`。
- 文件本身不包含采样率；导入 EEGLAB 时必须使用 `metadata.json` 中的 `sampling_rate_hz`。
- 导入后应把最后一列作为事件/标签通道处理，而不是普通 EEG 电极。

### `metadata.json`

记录数据来源、采样率、单位、物理/虚拟通道、参考量程、样本数、时长、丢样统计和 EEGLAB 导入提示。分析导出数据时，应优先读取此文件，不要猜测采样率或通道顺序。

### 标签编码

- `0`：休息或非训练阶段。
- `201-208`：SSVEP 刺激目标 1-8。
- `401`：左手运动想象。
- `402`：右手运动想象。

项目已经取消独立的 `events.csv`；事件信息由每个采样点末列的 `paradigm_label` 表示。修改录制逻辑时，必须保持 `eeg.csv`、`eeglab_data.csv` 和 `metadata.json` 三者的通道顺序、标签含义和样本数一致。

## 6. eego64 硬件与 SDK 约束

- Windows SDK DLL 位于 `timeflux_eego-master/eego/windows/{32bit,64bit}/eego-SDK.dll`。
- `eego.sdk.default_dll()` 会依据操作系统和 Python 进程位数选择 DLL。
- Python 包还需要编译生成 `eego.glue` 的 pybind11 扩展；仅存在 DLL 和 C++ 源码不等于 Python 已可导入。
- 真实采集前必须确认：放大器已开机、USB/驱动正常、Python 位数与 SDK DLL 一致、`eego.glue` 可导入、设备支持所选采样率与量程。
- `EegoDriver` 会验证设备支持的采样率，并按通道掩码打开参考/双极流。
- SDK 原始数据中的 EEG 值按伏读取，GUI 数据源乘以 `1e6` 转为微伏。
- 不连接硬件时，优先用 GUI 的模拟数据模式测试界面、滤波、范式和导出。

不要声称真实硬件采集“已通过”，除非实际连接设备完成启动、持续读数、停止和文件导出测试。

## 7. MetaBCI 包能力

`metabci.brainda.datasets` 包含多种 MI、SSVEP、P300/其他公开数据集适配器，例如 Physionet、BNCI、AlexMI、Cho2017、Munich2009、Nakanishi2015、Tsinghua/Wang2016、BETA 等。数据通常通过 MNE 表示，下载工具位于 `metabci/brainda/utils/download.py`。

算法主要位于 `metabci/brainda/algorithms/`：

- `decomposition/`：CCA/FBSCCA、TRCA、TDCA、DSP、CSP/FBCSP、SSCOR 等。
- `manifold/`：黎曼几何、MDRM、切空间、对齐、RPA。
- `deep_learning/`：EEGNet、ShallowNet、Deep4Net、ConvCA、GuneyNet、预训练。
- `transfer_learning/`：SAME、LST、MEKT。
- `dynamic_stopping/`：Bayes、CE、LDA 动态停止。
- `feature_analysis/`：时域、频域、时频分析。

`demos/` 中很多脚本会下载公开数据或依赖本地 CNT 数据，不能把“脚本存在”视为“可离线直接运行”。

## 8. 安装与依赖

以 `pyproject.toml` 为包配置的主要依据：

```powershell
# 完整开发安装
python -m pip install -e ".[all,dev,docs]"

# 仅 MetaBCI 数据与算法
python -m pip install -e ".[brainda]"

# 运行基础测试
python -m pytest -q
```

MetaBCI 声明支持 Python `>=3.9`。`environment.yml` 仍写有 `python>=3.8`，两者存在不一致；新增环境应遵循 `pyproject.toml`，除非专门验证旧版本兼容性。

eego 定制 GUI 还直接使用 `PyQt5`，可选使用 `opencv-python`，并依赖 NumPy、SciPy；这些并未完整写入 `timeflux_eego-master/setup.py`。硬件封装的构建依赖 pybind11 和 C++ 编译工具链。

## 9. 测试、检查与当前状态

修改后按改动范围选择验证：

```powershell
# Python 语法检查
python -m compileall -q metabci timeflux_eego-master demos tests

# 单元测试
python -m pytest -q

# MetaBCI 静态检查（CI 使用的规则）
flake8 metabci --per-file-ignores="__init__.py:F401" --extend-ignore=E203,W605 --max-line-length=127
mypy metabci --ignore-missing-imports

# GUI 冒烟测试（无硬件时选“模拟数据”）
cd timeflux_eego-master
python eego_online_viewer.py
```

2026-08-06 在当前 `D:\anaconda\python.exe`（Python 3.12.7）审阅时：

- `numpy 1.26.4`、`scipy 1.13.1` 和 `PyQt5` 可用。
- 全项目 `compileall` 通过，仅出现已有文档字符串转义警告。
- `pytest` 在收集阶段因缺少 `mne` 失败，不能记为测试通过。
- 从源码目录导入 `eego` 时缺少已编译的 `eego.glue` 扩展，因此当前终端解释器不能直接连接硬件。

这些是带日期的本机环境快照，后续任务应重新检查，不能永久假定仍然成立。

## 10. 修改原则

- 优先修改当前实际入口 `timeflux_eego-master/eego_online_viewer.py`；除非任务明确涉及 Timeflux，不要误改旧的 `timeflux_eego/nodes/driver.py`。
- 保持数据形状约定：采集/GUI/录制内部均为 `样本 × 通道`；MetaBCI/EEGLAB 算法接口可能要求转置，调用处必须明确。
- 保持单位约定：GUI 和 CSV 使用 `µV`；接近 SDK 边界时确认是否仍为伏。
- 显示滤波和原始数据保存必须分离；不要无提示地把滤波后数据当原始数据导出。
- 通道顺序必须来自实际已选通道，并与 `metadata.json` 一致；不要仅凭固定 64 通道表猜测设备返回顺序。
- 新增事件类型时，同时更新标签编码、录制元数据、EEGLAB 导入说明和相关 UI。
- 涉及线程时，不在 GUI 主线程执行持续采集、重分析或大量文件写入；停止时要释放采集流并等待工作线程退出。
- 修改硬件代码时必须保留模拟模式，使无设备开发和回归测试仍可进行。
- 不提交录制数据、运行缓存、模型检查点或本机 IDE 配置；相关路径已部分写入 `.gitignore`。
- 源码中有一些历史中文乱码/编码显示问题。编辑含中文文件时使用 UTF-8，并避免无关的大面积重新编码。
- 尊重现有用户修改；提交前检查 `git diff`，不要覆盖无关改动。

## 11. 后续任务的推荐阅读顺序

按任务类型读取最小必要上下文：

- eego GUI、采集或导出：先读 `eego_online_viewer.py`，再读 `eego_record.py` 和 `eego/sdk.py`。
- SSVEP 在线识别：读 `ssvep_online_analyzer.py`、集成范式类以及 MetaBCI 的 `cca.py`/`base.py`。
- 注意力指标：读 `attention_estimator.py`，并明确其非临床性质。
- MetaBCI 数据集/离线算法：读相应 `datasets/`、`paradigms/`、`algorithms/` 和最接近的 `demos/` 示例。
- 安装或依赖：以 `pyproject.toml`、CI 工作流和当前解释器实测为准，不只看旧 README 或 `environment.yml`。
- EEGLAB 转换：先核对实际导出目录中的 `metadata.json`、`eeglab_data.csv` 和标签末列，再决定导入参数。
