# -*- coding: utf-8 -*-
"""采样正弦编码 SSVEP 在线闭环范式（陈小刚论文第 4 章复现，工单 ch4-04）。

与旧脚本 ``ssvep_paradigm_online(1).py``（整数频率、墙钟驱动）并行存在，
本脚本是一个全新的范式，不改动旧流程：

1. 8 个刺激目标：频率 8.0~9.4 Hz、0.2 Hz 间隔，相位统一为 0，符号 A~H；
2. 亮度逐帧由 ``metabci.brainstim.sampled_sinusoid`` 生成器给出：
   stim(f, φ, n) = 0.5 * [1 + sin(2πf·n/R + φ)]。
   帧序号 n 从刺激段开始计数（首帧 n=0），每个渲染定时器 tick 加 1。
   刻意不使用 time.perf_counter() 连续时间驱动——墙钟驱动在掉帧时会
   导致相位跳变，而帧序号驱动保证第 n 帧永远显示第 n 个采样点的亮度；
3. 刷新率 R 启动时从 QScreen 实测；读不到或明显异常（<30 或 >240 Hz）
   时明确报错，不静默假设 60 Hz（可用 --refresh-rate 显式覆盖，供无头
   测试或特殊环境使用，覆盖值同样接受范围校验）；
4. trial 时序：提示（cue，黄色边框标记目标，默认 2 s，兼作
   注视转移与眼部缓冲）→ 注视闪烁 2 s（--stimulus-seconds 可切 3 s）
   → 1 s 休息/结果对比。每个 trial 在刺激段结束时输出一个识别结果；
5. 识别使用 OnlineSSVEPAnalyzer 的 SCCA 后端（标准 CCA，基频+二次谐波
   参考信号），识别窗长与刺激时长联动（2 s 刺激用 2 s 窗）。trial 结束
   时取窗尾数据的最后一次判定结果，不做滑动投票；
6. 双数据源：SimulatedSource（按当前 cue 目标合成 9 导信号：基频 +
   二次谐波 + 高斯噪声，无硬件演示）与 EegoSource（沿用 eego_record
   的 EegoDriver，接口保持可接）。
"""
import argparse
import logging
import os
import random
import sys
import time
from pathlib import Path

# eego SDK 必须先于 PyQt5 完成加载：实测先加载 Qt5 DLL 再加载
# eego.glue（C 扩展）会触发 access violation（0x8001010d）直接闪退，
# 顺序反过来则正常。务必保持本 import 在所有 PyQt5 import 之前。
# eego.glue 只在 Windows 实机环境编译存在；其他平台（如 Mac 开发机）
# 没有该扩展，静默跳过——模拟源路径不依赖它。
try:
    import eego_record  # noqa: F401
except Exception:
    eego_record = None

import numpy as np
from PyQt5.QtCore import QSize, Qt, QTimer, pyqtSignal

logger = logging.getLogger(__name__)

from PyQt5.QtGui import QColor, QFont, QGuiApplication, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

# 保证 import 的是本仓库 timeflux_eego-master 下的分析器
MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from ssvep_online_analyzer import OnlineSSVEPAnalyzer  # noqa: E402
from eego_source import EegoSource  # noqa: E402
from metabci.brainstim.sampled_sinusoid import sampled_sinusoid_value  # noqa: E402


SSVEP_CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]

# 8 目标刺激频率：8~15 Hz，1 Hz 间隔，相位统一 0
CH4_FREQUENCIES = np.arange(8.0, 16.0, 1.0, dtype=np.float64)
TARGET_PHASE = 0.0
TARGET_SYMBOLS = list("ABCDEFGH")
PARADIGM_LABEL_NONE = 0
SSVEP_LABEL_BASE = 200

STIMULUS_GRAY_MIN = 30
STIMULUS_GRAY_MAX = 230
IDLE_GRAY = 70

# 刺激区留白：保留适度外圈空白，并加大各刺激窗口之间的间隙。
TARGET_GRID_MARGIN = 30
TARGET_GRID_SPACING = 80
TARGET_FONT_SCALE = 0.28
TARGET_SYMBOL_COLOR = "#f8fafc"
TARGET_SYMBOL_OUTLINE_COLOR = "#111827"
UI_FONT_FAMILY = "Microsoft YaHei"
COMPARISON_HISTORY_COLUMNS = 11
COMPARISON_LABEL_FONT_SIZE = 13
COMPARISON_VALUE_FONT_SIZE = 13

# 刷新率合理范围：超出则视为读取异常，明确报错
REFRESH_RATE_MIN = 30.0
REFRESH_RATE_MAX = 240.0

# 默认识别更新间隔（秒）：刺激段内分析器每 0.1 s 用窗尾数据判定一次，
# trial 结束取最后一次判定（即窗尾判定，非滑动投票）
ANALYZER_UPDATE_SECONDS = 0.1


def measure_refresh_rate(override=None, screen=None):
    """获取显示器实测刷新率 R（Hz）。

    参数
    ----
    override : float 或 None
        显式覆盖值（无头测试 / 特殊环境用）。None 时从 QScreen 实测。
    screen : QScreen 或 None
        指定屏幕，None 时使用主屏幕。

    返回
    ----
    float
        实测刷新率。

    异常
    ----
    RuntimeError
        读不到屏幕 / 刷新率，或数值明显异常（<30 或 >240 Hz）时抛出，
        不静默假设 60 Hz。
    """
    if override is not None:
        rate = float(override)
        source = f"命令行覆盖值 {rate} Hz"
    else:
        if screen is None:
            screen = QGuiApplication.primaryScreen()
        if screen is None:
            raise RuntimeError(
                "无法获取屏幕对象（QGuiApplication.primaryScreen() 返回 None），"
                "无法实测刷新率。请检查显示环境，或用 --refresh-rate 显式指定。"
            )
        rate = float(screen.refreshRate())
        source = f"QScreen 实测值 {rate} Hz"

    if not (REFRESH_RATE_MIN <= rate <= REFRESH_RATE_MAX):
        raise RuntimeError(
            f"刷新率异常：{source}，超出合理范围 "
            f"[{REFRESH_RATE_MIN:.0f}, {REFRESH_RATE_MAX:.0f}] Hz。"
            "采样正弦编码要求按真实刷新率逐帧推进，拒绝静默假设 60 Hz；"
            "请确认显示环境，或用 --refresh-rate 显式指定正确值。"
        )
    return rate


class SimulatedSource:
    """模拟数据源：按当前 cue 目标频率合成 9 导 SSVEP 信号。

    信号 = 基频正弦（18 µV）+ 二次谐波（6 µV）+ 高斯噪声（std 4 µV），
    各导联附加固定相位偏移。非刺激段只输出噪声。
    每次 read() 按距上次调用的墙钟时长补齐采样点，样本序号全局连续，
    保证合成信号相位连续。
    """

    def __init__(self, sampling_rate, target_frequency_getter, seed=2026):
        self.sampling_rate = int(sampling_rate)
        self.target_frequency_getter = target_frequency_getter
        self.n_channels = len(SSVEP_CHANNELS)
        self._sample_index = 0
        self._last_time = None
        self._rng = np.random.default_rng(seed)

    def read(self):
        now = time.perf_counter()
        if self._last_time is None:
            self._last_time = now
            return None
        elapsed = now - self._last_time
        self._last_time = now
        n_samples = int(round(elapsed * self.sampling_rate))
        if n_samples <= 0:
            return None

        t = (np.arange(n_samples) + self._sample_index) / self.sampling_rate
        self._sample_index += n_samples

        data = self._rng.normal(0.0, 4.0, size=(n_samples, self.n_channels))
        frequency = self.target_frequency_getter()
        if frequency is not None:
            for channel in range(self.n_channels):
                phase_offset = channel * 0.25
                data[:, channel] += 18.0 * np.sin(
                    2.0 * np.pi * frequency * t + phase_offset
                )
                data[:, channel] += 6.0 * np.sin(
                    2.0 * np.pi * frequency * 2.0 * t + phase_offset
                )
        return data


class Ch4FlickerTarget(QWidget):
    """单个闪烁目标块：亮度完全由外部按帧序号设置，自身不做任何计时。"""

    def __init__(self, symbol, frequency):
        super().__init__()
        self.symbol = symbol
        self.frequency = float(frequency)
        self.is_cued = False
        self.is_active = False
        # None 表示非刺激段（显示 IDLE_GRAY）；[0,1] 表示采样正弦亮度
        self.brightness = None
        # 字母颜色固定，不随背景亮度改变；深色描边让浅色背景下仍可读。
        self.symbol_color = QColor(TARGET_SYMBOL_COLOR)
        self.symbol_outline_color = QColor(TARGET_SYMBOL_OUTLINE_COLOR)
        self.setMinimumSize(96, 76)

    def set_cued(self, is_cued):
        self.is_cued = is_cued
        self.update()

    def set_active(self, is_active):
        self.is_active = is_active
        if not is_active:
            self.brightness = None
        self.update()

    def set_brightness(self, value):
        """设置当前帧亮度（采样正弦生成器输出，[0,1]）。"""
        self.brightness = float(value)
        self.update()

    def _gray_value(self):
        if self.brightness is None:
            return IDLE_GRAY
        gray_range = STIMULUS_GRAY_MAX - STIMULUS_GRAY_MIN
        return int(STIMULUS_GRAY_MIN + self.brightness * gray_range)

    def paintEvent(self, event):
        value = self._gray_value()

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(value, value, value))

        if self.is_cued:
            border_width = max(4, int(min(self.width(), self.height()) * 0.025))
            inset = max(2, border_width // 2)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#fff36a"), border_width))
            painter.drawRect(self.rect().adjusted(inset, inset, -inset, -inset))

        font_size = max(26, int(min(self.width(), self.height()) * TARGET_FONT_SCALE))
        painter.setFont(QFont(UI_FONT_FAMILY, font_size, QFont.Weight.Bold))
        text_rect = self.rect().adjusted(8, 8, -8, -8)
        # 先画固定深色描边，再画固定浅色字母：仅背景参与闪烁。
        painter.setPen(QPen(self.symbol_outline_color, max(2, font_size // 12)))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self.symbol)
        painter.setPen(self.symbol_color)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self.symbol)


class Ch4ParadigmWindow(QWidget):
    """采样正弦编码 SSVEP 在线闭环主窗口。

    时序状态机完全按帧计数驱动（渲染定时器间隔 = 1000/R ms）：
    cue（cue_frames 帧）→ stimulus（stimulus_frames 帧）→
    feedback（feedback_frames 帧）→ 下一个 cue。

    运行模式（术语见 CONTEXT.md）：
    - 独立模式：自己创建 SimulatedSource / EegoSource（顶栏控件可编辑）。
    - 宿主模式：传入 external_source（viewer 的数据分接），顶栏采集
      参数控件置灰只读；external_simulated=True 时挂"识别率无意义"提示。
    """

    # 范式事件（{"event": 阶段, "target": 1~8, "frequency_hz": float}，
    # 以及 {"event": "trial_result", ...}），供宿主写入 paradigm_label
    event_occurred = pyqtSignal(object)
    window_closed = pyqtSignal()

    def __init__(
        self,
        sampling_rate=1000,
        reference_range=1,
        simulate=True,
        refresh_rate=None,
        stimulus_seconds=2.0,
        # 默认 2 s：cue 段承担「注视转移 + 眼部缓冲」功能（2026-08-04 与
        # 用户确认的实机决策）。论文 cue 本来就是提示期，延长属论文内手段；
        # 输出周期 = cue 2 s + 刺激 2 s + 休息/结果对比 1 s = 5 s
        cue_seconds=2.0,
        feedback_seconds=1.0,
        trial_order="random",
        backend="scca",
        max_trials=None,
        on_trial_result=None,
        external_source=None,
        external_simulated=False,
        offline=False,
        command_consumer=None,
    ):
        super().__init__()
        self.setWindowTitle("SSVEP 第4章 采样正弦编码范式")
        self.resize(1280, 820)

        self.sampling_rate = int(sampling_rate)
        self.reference_range = int(reference_range)
        self.simulate = bool(simulate)
        # 宿主模式：数据源由 viewer 采集流分接而来，本窗口不创建/不关闭
        self.external_source = external_source
        self.external_simulated = bool(external_simulated)
        # 离线采集模式：只跑 cue → 5 s 刺激 → 1 s 休息，关闭在线识别
        self.offline = bool(offline)
        # 指令消费者：每个 trial 识别结果映射为外部指令（如 Tello 无人机），默认空操作
        self.command_consumer = command_consumer
        # 启动即实测刷新率；异常时 measure_refresh_rate 直接抛 RuntimeError
        self.refresh_rate = measure_refresh_rate(override=refresh_rate)
        if self.offline:
            # 离线采集模式：在构造期固定三参数，调用者再传也覆盖——
            # 5 s 闪烁 + 1 s 休息 + 随机 cue + 关分析是当前系统约定；
            # 工单 06 离线分析 pipeline 期望的硬约定。"feedback_seconds"
            # 在离线模式下语义是"休息段"（不播放结果、不响 beep），与在线
            # 模式下的 1 s 结果对比是同名不同物的两个相位，命名沿用原字段以
            # 减少 viewer 侧字段数膨胀，运行时仅用于驱动时序帧数。
            self.stimulus_seconds = 5.0
            self.feedback_seconds = 1.0
            self.trial_order = "random"
            self.analysis_enabled = False
        else:
            self.stimulus_seconds = float(stimulus_seconds)
            self.feedback_seconds = float(feedback_seconds)
            if trial_order not in ("random", "sequential"):
                raise ValueError(f"未知 trial_order: {trial_order!r}")
            self.trial_order = trial_order
            self.analysis_enabled = True
        self.cue_seconds = float(cue_seconds)
        self.backend = backend
        self.max_trials = max_trials
        self.on_trial_result = on_trial_result

        self.frequencies = CH4_FREQUENCIES.astype(np.float64)

        # 各阶段帧数：时长 × 实测刷新率
        self.cue_frames = max(1, int(round(self.cue_seconds * self.refresh_rate)))
        self.stimulus_frames = max(
            1, int(round(self.stimulus_seconds * self.refresh_rate))
        )
        self.feedback_frames = max(
            1, int(round(self.feedback_seconds * self.refresh_rate))
        )

        self.source = None
        self.analyzer = None
        self.started = False
        self.current_target = None  # 1~8
        self.total_trials = 0
        self.correct_trials = 0
        self.phase = "idle"
        self._phase_frame = 0  # 当前阶段已经过的帧数
        self.frame_n = -1  # 刺激段帧序号 n（首帧为 0）
        self._last_result = None  # 刺激段内最近一次有效判定（窗尾判定用）
        self._sequential_next = 0
        self._comparison_history = []
        self._completed_comparison = None
        self._current_display_prediction = None
        self._current_display_state = "result"

        self.targets = []
        self._build_ui()

        # 渲染定时器：间隔按实测刷新率 R 设置
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self._on_frame)
        self._frame_interval_ms = max(1, int(round(1000.0 / self.refresh_rate)))

        # 数据定时器：读数 -> 喂给分析器
        self.data_timer = QTimer(self)
        self.data_timer.timeout.connect(self._poll_data)

    # ---------------- UI ----------------

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 14)
        root.setSpacing(8)
        self.setStyleSheet(
            f"background:#030305; color:#f4f4f5; font-family:{UI_FONT_FAMILY};"
        )

        top = QGridLayout()
        top.setHorizontalSpacing(12)
        top.setVerticalSpacing(3)
        self.comparison_panel = QWidget()
        comparison_layout = QGridLayout(self.comparison_panel)
        comparison_layout.setContentsMargins(0, 0, 0, 0)
        comparison_layout.setHorizontalSpacing(3)
        comparison_layout.setVerticalSpacing(0)
        for row, text in enumerate(("目标：", "识别：")):
            label = QLabel(text)
            label.setFont(
                QFont(UI_FONT_FAMILY, COMPARISON_LABEL_FONT_SIZE, QFont.Weight.Bold)
            )
            label.setStyleSheet("color:#f4f4f5;")
            comparison_layout.addWidget(label, row, 0)

        self.target_history_labels = []
        self.prediction_history_labels = []
        # 前若干列为历史记录，最右列为当前 trial。
        for column in range(COMPARISON_HISTORY_COLUMNS + 1):
            target = QLabel("--")
            prediction = QLabel("--")
            for label in (target, prediction):
                label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                label.setMinimumWidth(20)
                label.setFont(
                    QFont(UI_FONT_FAMILY, COMPARISON_VALUE_FONT_SIZE, QFont.Weight.Bold)
                )
                label.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Preferred)
            comparison_layout.addWidget(target, 0, column + 1)
            comparison_layout.addWidget(prediction, 1, column + 1)
            comparison_layout.setColumnStretch(column + 1, 1)
            self.target_history_labels.append(target)
            self.prediction_history_labels.append(prediction)
        self.comparison_panel.setMinimumWidth(360)
        self.comparison_panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self._refresh_comparison_panel()
        self.phase_label = QLabel("阶段：待机")
        self.phase_label.setFont(QFont(UI_FONT_FAMILY, 15, QFont.Weight.Bold))
        self.result_label = QLabel("结果：--")
        self.result_label.setFont(QFont(UI_FONT_FAMILY, 13))
        self.accuracy_label = QLabel("正确率：--")
        self.accuracy_label.setFont(QFont(UI_FONT_FAMILY, 12))

        self.srate_box = QSpinBox()
        self.srate_box.setRange(128, 5000)
        self.srate_box.setValue(self.sampling_rate)
        self.srate_box.setSingleStep(128)

        self.range_box = QComboBox()
        self.range_box.addItems(["1", "4", "8"])
        self.range_box.setCurrentText(str(self.reference_range))

        self.simulate_box = QCheckBox("模拟源")
        self.simulate_box.setChecked(self.simulate)

        if self.external_source is not None:
            # 宿主模式：采集参数由 viewer 侧决定，置灰只读展示实际值
            self.simulate_box.setChecked(self.external_simulated)
            for widget, name in (
                (self.srate_box, "采样率"),
                (self.range_box, "量程"),
                (self.simulate_box, "模拟源"),
            ):
                widget.setEnabled(False)
                widget.setToolTip(f"{name}由 viewer 采集决定，此处只读")

        self.start_button = QPushButton("开始")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("停止")
        self.stop_button.clicked.connect(self.stop)
        self.fullscreen_button = QPushButton("全屏")
        self.fullscreen_button.setToolTip("切换全屏；全屏状态下按 Esc 或再次点击退出")
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)

        for label in (
            self.phase_label,
            self.result_label,
            self.accuracy_label,
        ):
            label.setWordWrap(True)
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        top.addWidget(self.comparison_panel, 0, 0, 2, 1)
        top.addWidget(self.phase_label, 0, 1)
        top.addWidget(self.result_label, 0, 2)
        top.addWidget(self.accuracy_label, 1, 2)
        top.addWidget(QLabel("采样率"), 0, 3)
        top.addWidget(self.srate_box, 0, 4)
        top.addWidget(QLabel("量程"), 1, 3)
        top.addWidget(self.range_box, 1, 4)
        top.addWidget(self.simulate_box, 0, 5)
        if self.external_source is not None and self.external_simulated:
            sim_hint = QLabel("模拟随机数据，识别率无意义")
            sim_hint.setStyleSheet("color:#e3b341;")
            sim_hint.setToolTip(
                "viewer 的模拟源是随机噪声，不知道 cue 目标，"
                "此路径仅用于验证界面与数据链路"
            )
            top.addWidget(sim_hint, 1, 5)
        top.addWidget(self.start_button, 0, 6)
        top.addWidget(self.stop_button, 0, 7)
        top.addWidget(self.fullscreen_button, 1, 6, 1, 2)
        top.setColumnMinimumWidth(0, 280)
        top.setColumnStretch(0, 3)
        top.setColumnStretch(1, 2)
        top.setColumnStretch(2, 2)
        root.addLayout(top)
        # 保留顶栏引用，便于显式保证普通模式和全屏模式下都始终可见。
        self._top_bar_layout = top
        self._top_bar_widgets = [
            self.comparison_panel,
            self.phase_label,
            self.result_label,
            self.accuracy_label,
            self.srate_box,
            self.range_box,
            self.simulate_box,
            self.start_button,
            self.stop_button,
            self.fullscreen_button,
        ]
        if self.external_source is not None and self.external_simulated:
            self._top_bar_widgets.append(sim_hint)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#74777f; background:#74777f;")
        root.addWidget(line)

        grid = QGridLayout()
        grid.setContentsMargins(
            TARGET_GRID_MARGIN,
            TARGET_GRID_MARGIN,
            TARGET_GRID_MARGIN,
            TARGET_GRID_MARGIN,
        )
        grid.setSpacing(TARGET_GRID_SPACING)
        self.target_grid = grid
        columns = 4
        for index, frequency in enumerate(self.frequencies):
            target = Ch4FlickerTarget(TARGET_SYMBOLS[index], frequency)
            self.targets.append(target)
            grid.addWidget(target, index // columns, index % columns)
            grid.setColumnStretch(index % columns, 1)
            grid.setRowStretch(index // columns, 1)
        root.addLayout(grid, 1)

        self._is_fullscreen = False
        self._top_bar_visible = True
        self._windowed_size = QSize(self.size())

    def _current_paradigm_label(self, phase=None):
        phase = self.phase if phase is None else phase
        if phase == "stimulus" and self.current_target is not None:
            return SSVEP_LABEL_BASE + int(self.current_target)
        return PARADIGM_LABEL_NONE

    def _current_target_symbol(self):
        if self.current_target is None:
            return "--"
        return TARGET_SYMBOLS[self.current_target - 1]

    def _set_comparison(self, predicted_label=None, pending=False, waiting=False):
        """更新最右列的当前 trial，历史列保持最近完成结果。"""
        self._current_display_prediction = predicted_label
        self._current_display_state = "waiting" if waiting else "pending" if pending else "result"
        self._refresh_comparison_panel()

    def _refresh_comparison_panel(self):
        history = self._comparison_history[-COMPARISON_HISTORY_COLUMNS:]
        blank_count = COMPARISON_HISTORY_COLUMNS - len(history)
        for index in range(COMPARISON_HISTORY_COLUMNS):
            target_label = self.target_history_labels[index]
            prediction_label = self.prediction_history_labels[index]
            if index < blank_count:
                target_label.setText("--")
                prediction_label.setText("--")
                target_label.setStyleSheet("color:#667085;")
                prediction_label.setStyleSheet("color:#667085;")
                continue
            target, predicted = history[index - blank_count]
            target_label.setText(TARGET_SYMBOLS[target - 1])
            if predicted is None:
                prediction_label.setText("--")
                prediction_label.setStyleSheet("color:#f97066;")
            else:
                prediction_label.setText(TARGET_SYMBOLS[predicted - 1])
                prediction_label.setStyleSheet(
                    "color:#4ade80;" if predicted == target else "color:#f97066;"
                )
            target_label.setStyleSheet("color:#d0d5dd;")

        target_label = self.target_history_labels[-1]
        prediction_label = self.prediction_history_labels[-1]
        if self.current_target is None:
            target_label.setText("--")
            prediction_label.setText("--")
            target_label.setStyleSheet("color:#f4f4f5;")
            prediction_label.setStyleSheet("color:#f4f4f5;")
            self.comparison_panel.setToolTip("当前写入 paradigm_label：0")
            return

        target_label.setText(TARGET_SYMBOLS[self.current_target - 1])
        target_label.setStyleSheet("color:#e3b341;")
        frequency = self.frequencies[self.current_target - 1]
        self.comparison_panel.setToolTip(
            f"当前写入 paradigm_label：{self._current_paradigm_label()} | "
            f"目标 {target_label.text()} | {frequency:.1f} Hz"
        )
        if self._current_display_state == "waiting":
            prediction_label.setText("--")
            prediction_label.setStyleSheet("color:#e3b341;")
        elif self._current_display_state == "pending":
            prediction_label.setText("…")
            prediction_label.setStyleSheet("color:#e3b341;")
        elif self._current_display_prediction is None:
            prediction_label.setText("--")
            prediction_label.setStyleSheet("color:#f97066;")
        else:
            predicted = self._current_display_prediction
            prediction_label.setText(TARGET_SYMBOLS[predicted - 1])
            prediction_label.setStyleSheet(
                "color:#4ade80;" if predicted == self.current_target else "color:#f97066;"
            )

    def _set_top_bar_visible(self, visible):
        self._top_bar_visible = visible
        for widget in self._top_bar_widgets:
            widget.setVisible(visible)

    def toggle_fullscreen(self):
        if self._is_fullscreen:
            self.exit_fullscreen()
        else:
            self.enter_fullscreen()

    def enter_fullscreen(self):
        if self._is_fullscreen:
            return
        self._windowed_size = self.size()
        self._is_fullscreen = True
        self._set_top_bar_visible(True)
        self.fullscreen_button.setText("退出全屏")
        self.showFullScreen()

    def exit_fullscreen(self):
        if not self._is_fullscreen:
            return
        self._is_fullscreen = False
        self._set_top_bar_visible(True)
        self.fullscreen_button.setText("全屏")
        self.showNormal()
        self.resize(self._windowed_size)

    def keyPressEvent(self, event):
        if self._is_fullscreen and event.key() == Qt.Key.Key_Escape:
            self.exit_fullscreen()
            event.accept()
            return
        super().keyPressEvent(event)

    # ---------------- 启停 ----------------

    def start(self):
        if self.started:
            return

        self.sampling_rate = int(self.srate_box.value())
        self.reference_range = int(self.range_box.currentText())
        self.simulate = self.simulate_box.isChecked()

        try:
            if self.analysis_enabled:
                self.analyzer = OnlineSSVEPAnalyzer(
                    sampling_rate=self.sampling_rate,
                    frequencies=self.frequencies,
                    # 识别窗长与刺激时长联动（2 s 刺激用 2 s 窗）
                    window_seconds=self.stimulus_seconds,
                    update_seconds=ANALYZER_UPDATE_SECONDS,
                    backend=self.backend,
                    allow_fallback=False,
                )
            else:
                self.analyzer = None
            if self.external_source is not None:
                # 宿主模式：吃 viewer 采集流的数据分接，不开自己的数据源
                self.source = self.external_source
            elif self.simulate:
                self.source = SimulatedSource(
                    self.sampling_rate, self._active_cue_frequency
                )
            else:
                self.source = EegoSource(self.sampling_rate, self.reference_range)
        except Exception as exc:
            QMessageBox.critical(self, "启动失败", str(exc))
            self.source = None
            self.analyzer = None
            return

        self.started = True
        self.total_trials = 0
        self.correct_trials = 0
        self._sequential_next = 0
        self._comparison_history.clear()
        self._completed_comparison = None
        self._current_display_prediction = None
        self._current_display_state = "result"
        self.result_label.setText("结果：--")
        self.accuracy_label.setText("正确率：--")
        self._set_comparison()
        self.frame_timer.start(self._frame_interval_ms)
        self.data_timer.start(25)
        self._enter_cue()

    def stop(self):
        self.started = False
        self.frame_timer.stop()
        self.data_timer.stop()
        self.source = None
        self.analyzer = None
        self.current_target = None
        self.phase = "idle"
        self.phase_label.setText("阶段：已停止")
        self.result_label.setText("结果：--")
        self._set_comparison()
        for target in self.targets:
            target.set_cued(False)
            target.set_active(False)

    # ---------------- 时序状态机（按帧计数驱动） ----------------

    def _pick_next_target(self):
        if self.trial_order == "sequential":
            self._sequential_next = self._sequential_next % len(self.frequencies) + 1
            return self._sequential_next
        return random.randint(1, len(self.frequencies))

    def _emit_phase_event(self, phase):
        """向宿主广播范式事件（供 viewer 写 paradigm_label / events.csv）。"""
        if phase in ("cue", "stimulus"):
            self._set_comparison(
                waiting=(phase == "cue"), pending=(phase == "stimulus")
            )
        self.event_occurred.emit(
            {
                "event": phase,
                "target": self.current_target or "",
                "frequency_hz": (
                    float(self.frequencies[self.current_target - 1])
                    if self.current_target is not None
                    else ""
                ),
            }
        )

    def _enter_cue(self):
        if not self.started:
            return
        # 上一轮在结果阶段完成；进入新一轮时才从最右“当前列”移入历史区。
        if self._completed_comparison is not None:
            self._comparison_history.append(self._completed_comparison)
            self._comparison_history = self._comparison_history[-COMPARISON_HISTORY_COLUMNS:]
            self._completed_comparison = None
        self.phase = "cue"
        self._phase_frame = 0
        self.current_target = self._pick_next_target()
        self._last_result = None
        self.result_label.setText("结果：--")
        self._set_comparison(waiting=True)
        symbol = TARGET_SYMBOLS[self.current_target - 1]
        frequency = self.frequencies[self.current_target - 1]
        self.phase_label.setText(
            f"阶段：提示 | 请看 {symbol}（{frequency:.1f} Hz）"
        )
        for index, target in enumerate(self.targets, start=1):
            target.set_cued(index == self.current_target)
            target.set_active(False)
        self._emit_phase_event("cue")

    def _enter_stimulus(self):
        self.phase = "stimulus"
        self._phase_frame = 0
        # 帧序号 n 从刺激段开始计数，首帧为 0
        self.frame_n = -1
        self._last_result = None
        self.result_label.setText("结果：--")
        self._set_comparison(pending=True)
        if self.analyzer is not None:
            # 丢弃刺激前数据，识别窗只装本 trial 的刺激段数据
            self.analyzer.reset()
        symbol = TARGET_SYMBOLS[self.current_target - 1]
        frequency = self.frequencies[self.current_target - 1]
        self.phase_label.setText(
            f"阶段：刺激 | 请看 {symbol}（{frequency:.1f} Hz）"
        )
        for index, target in enumerate(self.targets, start=1):
            # 黄色边框只用于提示阶段；闪烁开始时立即隐藏。
            target.set_cued(False)
            target.set_active(True)
        self._emit_phase_event("stimulus")

    def _enter_feedback(self):
        self._finish_trial()
        self.phase = "feedback"
        self._phase_frame = 0
        for target in self.targets:
            target.set_active(False)
        self._emit_phase_event("feedback")

    def _on_frame(self):
        """渲染定时器 tick：每 tick 对应一帧，相位只由帧序号推进。"""
        if not self.started:
            return
        self._phase_frame += 1

        if self.phase == "cue":
            if self._phase_frame >= self.cue_frames:
                self._enter_stimulus()
        elif self.phase == "stimulus":
            self.frame_n += 1
            # 亮度逐帧由采样正弦生成器给出（工单 01 唯一事实来源）
            for target in self.targets:
                value = sampled_sinusoid_value(
                    target.frequency, TARGET_PHASE, self.frame_n, self.refresh_rate
                )
                target.set_brightness(float(value))
            if self._phase_frame >= self.stimulus_frames:
                self._enter_feedback()
        elif self.phase == "feedback":
            if self._phase_frame >= self.feedback_frames:
                self._enter_cue()

    # ---------------- 数据与识别 ----------------

    def _active_cue_frequency(self):
        """模拟源用：刺激段返回当前 cue 目标频率，其余阶段返回 None。"""
        if self.phase != "stimulus" or self.current_target is None:
            return None
        return float(self.frequencies[self.current_target - 1])

    def _poll_data(self):
        if not self.started or self.source is None or self.analyzer is None:
            return
        data = self.source.read()
        if data is None or data.shape[0] == 0:
            return

        result = self.analyzer.update(data)
        if result is None:
            return
        if not result.valid:
            if self.phase == "stimulus":
                self.result_label.setText("结果：--")
            return
        if self.phase != "stimulus":
            return

        symbol = TARGET_SYMBOLS[result.label - 1]
        result_text = (
            f"结果：{symbol} | {result.frequency:.1f} Hz "
            f"置信度 {result.confidence:.2f}"
        )
        self.result_label.setText(result_text)
        # 刺激段内保留最近一次判定，trial 结束即取窗尾数据判定结果
        self._last_result = result

    def _finish_trial(self):
        if self.current_target is None:
            return
        self.total_trials += 1
        target_label = self.current_target
        target_symbol = TARGET_SYMBOLS[target_label - 1]

        predicted_label = None
        if self._last_result is not None:
            predicted_label = self._last_result.label
            predicted_symbol = TARGET_SYMBOLS[predicted_label - 1]
            correct = predicted_label == target_label
            self._set_comparison(predicted_label)
            if correct:
                self.correct_trials += 1
                QApplication.beep()  # 识别正确发声反馈
            self.phase_label.setText(
                f"阶段：反馈 | 目标 {target_symbol}，识别 {predicted_symbol}"
            )
        elif self.offline:
            correct = False
            self._set_comparison()
            self.phase_label.setText(f"阶段：休息 | 目标 {target_symbol}")
        else:
            correct = False
            self._set_comparison()
            self.phase_label.setText(
                f"阶段：反馈 | 目标 {target_symbol}，无有效识别"
            )

        if not self.offline:
            accuracy = 100.0 * self.correct_trials / max(self.total_trials, 1)
            self.accuracy_label.setText(
                f"正确率：{self.correct_trials}/{self.total_trials}（{accuracy:.1f}%）"
            )

        self._completed_comparison = (target_label, predicted_label)
        self._set_comparison(predicted_label)

        if self.on_trial_result is not None:
            self.on_trial_result(
                {
                    "trial": self.total_trials,
                    "target": target_label,
                    "predicted": predicted_label,
                    "correct": correct,
                }
            )

        if self.command_consumer is not None:
            try:
                self.command_consumer.on_trial_result(
                    {
                        "trial": self.total_trials,
                        "target": target_label,
                        "predicted": predicted_label,
                        "correct": correct,
                    }
                )
            except Exception as exc:
                logger.warning("指令消费者调用失败: %s", exc)

        self.event_occurred.emit(
            {
                "event": "trial_result",
                "target": target_label,
                "frequency_hz": float(self.frequencies[target_label - 1]),
                "prediction": predicted_label or "",
                "correct": int(correct),
            }
        )

        if self.max_trials is not None and self.total_trials >= self.max_trials:
            self.stop()

    def closeEvent(self, event):
        self.stop()
        self.window_closed.emit()
        event.accept()


def main():
    parser = argparse.ArgumentParser(
        description="采样正弦编码 SSVEP 在线闭环范式（陈小刚论文第 4 章）。"
    )
    parser.add_argument("--sampling-rate", type=int, default=1000)
    parser.add_argument("--reference-range", type=int, default=1, choices=[1, 4, 8])
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument(
        "--refresh-rate",
        type=float,
        default=None,
        help="显式指定刷新率（无头/测试用）；缺省从 QScreen 实测，异常时报错",
    )
    parser.add_argument(
        "--stimulus-seconds",
        type=float,
        default=2.0,
        help="注视闪烁时长（论文默认 2 s，可切 3 s）",
    )
    parser.add_argument("--cue-seconds", type=float, default=2.0)
    parser.add_argument("--feedback-seconds", type=float, default=1.0)
    parser.add_argument(
        "--trial-order", choices=["random", "sequential"], default="random"
    )
    parser.add_argument("--backend", choices=["scca", "fbscca"], default="scca")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="离线采集模式：cue 随机 → 5 s 刺激 → 1 s 休息，关闭在线识别",
    )
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setStyleSheet(
        f"QWidget {{ font-family: {UI_FONT_FAMILY}, Arial; font-size: 13px; }}"
        "QPushButton { padding: 6px 12px; }"
        "QSpinBox, QComboBox { padding: 4px; }"
    )
    try:
        window = Ch4ParadigmWindow(
            sampling_rate=args.sampling_rate,
            reference_range=args.reference_range,
            simulate=args.simulate,
            refresh_rate=args.refresh_rate,
            stimulus_seconds=args.stimulus_seconds,
            cue_seconds=args.cue_seconds,
            feedback_seconds=args.feedback_seconds,
            trial_order=args.trial_order,
            backend=args.backend,
            offline=args.offline,
        )
    except RuntimeError as exc:
        # 刷新率实测失败：明确报错退出，不静默假设 60 Hz
        print(f"启动失败：{exc}", file=sys.stderr)
        return 2
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())

