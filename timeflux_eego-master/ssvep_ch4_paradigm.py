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
4. trial 时序对齐论文：提示（cue，黄色三角标记目标，默认 1 s，兼作
   注视转移与眼部缓冲）→ 注视闪烁 2 s（--stimulus-seconds 可切 3 s）
   → 0.3 s 反馈。每个 trial 在刺激段结束时输出一个识别结果；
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
from PyQt5.QtCore import QEvent, QPoint, Qt, QTimer, pyqtSignal

logger = logging.getLogger(__name__)

from PyQt5.QtGui import QColor, QFont, QGuiApplication, QPainter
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

# 论文第 4 章刺激参数：8 目标，8.0~9.4 Hz，0.2 Hz 间隔，相位统一 0
CH4_FREQUENCIES = np.round(np.arange(8.0, 9.4 + 1e-9, 0.2), 1)
TARGET_PHASE = 0.0
TARGET_SYMBOLS = list("ABCDEFGH")

STIMULUS_GRAY_MIN = 30
STIMULUS_GRAY_MAX = 230
IDLE_GRAY = 70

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
        text_value = 255 - value if self.is_active else 210

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(value, value, value))

        if self.is_cued:
            # 黄色倒三角 cue 标记
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#fff36a"))
            cx = self.width() // 2
            arrow_half_width = max(10, int(self.width() * 0.055))
            arrow_top = max(6, int(self.height() * 0.06))
            arrow_height = max(18, int(self.height() * 0.22))
            painter.drawPolygon(
                QPoint(cx - arrow_half_width, arrow_top),
                QPoint(cx + arrow_half_width, arrow_top),
                QPoint(cx, arrow_top + arrow_height),
            )

        painter.setPen(QColor(text_value, text_value, text_value))
        font_size = max(26, int(min(self.width(), self.height()) * 0.36))
        painter.setFont(QFont("Times New Roman", font_size, QFont.Weight.Bold))
        painter.drawText(
            self.rect().adjusted(8, int(self.height() * 0.18), -8, -8),
            Qt.AlignmentFlag.AlignCenter,
            self.symbol,
        )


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
        # 默认 1 s：cue 段承担「注视转移 + 眼部缓冲」功能（2026-08-04 与
        # 用户确认的实机决策）。论文 cue 本来就是提示期，延长属论文内手段；
        # 输出周期 = cue 1 s + 刺激 2 s + 反馈 0.3 s = 3.3 s
        cue_seconds=1.0,
        feedback_seconds=0.3,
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
            # 5 s 闪烁 + 1 s 休息 + 随机 cue + 关分析是 spec.md US13 +
            # 工单 06 离线分析 pipeline 期望的硬约定。"feedback_seconds"
            # 在离线模式下语义是"休息段"（不播放结果、不响 beep），与在线
            # 模式下的 0.3 s 反馈是同名不同物的两个相位，命名沿用原字段以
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
        self.output_symbols = ""
        self.phase = "idle"
        self._phase_frame = 0  # 当前阶段已经过的帧数
        self.frame_n = -1  # 刺激段帧序号 n（首帧为 0）
        self._last_result = None  # 刺激段内最近一次有效判定（窗尾判定用）
        self._sequential_next = 0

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
        self.setStyleSheet("background:#030305; color:#f4f4f5;")

        top = QHBoxLayout()
        self.output_label = QLabel("输出：>")
        self.output_label.setFont(QFont("Consolas", 16, QFont.Weight.Bold))
        self.output_label.setMinimumWidth(180)
        self.phase_label = QLabel("阶段：待机")
        self.phase_label.setFont(QFont("Microsoft YaHei", 15, QFont.Weight.Bold))
        self.result_label = QLabel("结果：--")
        self.result_label.setFont(QFont("Microsoft YaHei", 13))
        self.accuracy_label = QLabel("正确率：--")
        self.accuracy_label.setFont(QFont("Microsoft YaHei", 12))
        self.refresh_label = QLabel(f"R={self.refresh_rate:.1f} Hz")
        self.refresh_label.setFont(QFont("Microsoft YaHei", 12))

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

        top.addWidget(self.output_label, 2)
        top.addWidget(self.phase_label, 2)
        top.addWidget(self.result_label, 2)
        top.addWidget(self.accuracy_label, 1)
        top.addWidget(self.refresh_label, 1)
        top.addStretch(1)
        top.addWidget(QLabel("采样率"))
        top.addWidget(self.srate_box)
        top.addWidget(QLabel("量程"))
        top.addWidget(self.range_box)
        top.addWidget(self.simulate_box)
        if self.external_source is not None and self.external_simulated:
            sim_hint = QLabel("模拟随机数据，识别率无意义")
            sim_hint.setStyleSheet("color:#e3b341;")
            sim_hint.setToolTip(
                "viewer 的模拟源是随机噪声，不知道 cue 目标，"
                "此路径仅用于验证界面与数据链路"
            )
            top.addWidget(sim_hint)
        top.addWidget(self.start_button)
        top.addWidget(self.stop_button)
        top.addWidget(self.fullscreen_button)
        root.addLayout(top)
        # 顶栏引用：全屏模式下整体隐藏，鼠标移到屏幕顶部时再浮出
        self._top_bar_layout = top
        self._top_bar_widgets = [
            self.output_label,
            self.phase_label,
            self.result_label,
            self.accuracy_label,
            self.refresh_label,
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
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        columns = 4
        for index, frequency in enumerate(self.frequencies):
            target = Ch4FlickerTarget(TARGET_SYMBOLS[index], frequency)
            self.targets.append(target)
            grid.addWidget(target, index // columns, index % columns)
            grid.setColumnStretch(index % columns, 1)
            grid.setRowStretch(index // columns, 1)
        root.addLayout(grid, 1)

        # 全屏态下：鼠标进入屏幕顶部边缘时浮出顶栏，离开整个屏幕时隐藏。
        # 在整窗口上挂事件过滤器，避免给每个顶栏 widget 单独装过滤器。
        self.installEventFilter(self)
        self._is_fullscreen = False
        self._top_bar_visible = True
        # 顶栏浮出/隐藏的触发区高度（屏幕顶部 24 px）
        self._top_bar_trigger_height = 24

    def eventFilter(self, watched, event):
        """全屏态下根据鼠标位置自动显隐顶栏。"""
        if not self._is_fullscreen:
            return super().eventFilter(watched, event)
        if event.type() == QEvent.Type.MouseMove:
            # QMouseEvent.pos() 是相对窗口的；用 mapToGlobal + screen geometry
            global_pos = event.globalPosition().toPoint() if hasattr(
                event, "globalPosition"
            ) else event.globalPos()
            screen = self.screen()
            if screen is None:
                return super().eventFilter(watched, event)
            screen_rect = screen.geometry()
            in_screen = screen_rect.contains(global_pos)
            if not in_screen:
                if self._top_bar_visible:
                    self._set_top_bar_visible(False)
                return super().eventFilter(watched, event)
            local_y = global_pos.y() - screen_rect.top()
            should_show = local_y <= self._top_bar_trigger_height
            if should_show != self._top_bar_visible:
                self._set_top_bar_visible(should_show)
        return super().eventFilter(watched, event)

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
        self._is_fullscreen = True
        self._set_top_bar_visible(False)
        self.fullscreen_button.setText("退出全屏")
        self.showFullScreen()

    def exit_fullscreen(self):
        if not self._is_fullscreen:
            return
        self._is_fullscreen = False
        self._set_top_bar_visible(True)
        self.fullscreen_button.setText("全屏")
        self.showNormal()
        # 退出时不保存几何，回到默认 1280x820 居中
        self.resize(1280, 820)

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
        self.output_symbols = ""
        self._sequential_next = 0
        self.result_label.setText("结果：数据积累中")
        self.accuracy_label.setText("正确率：--")
        self.output_label.setText("输出：>")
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
        self.phase = "cue"
        self._phase_frame = 0
        self.current_target = self._pick_next_target()
        self._last_result = None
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
        if self.analyzer is not None:
            # 丢弃刺激前数据，识别窗只装本 trial 的刺激段数据
            self.analyzer.reset()
        symbol = TARGET_SYMBOLS[self.current_target - 1]
        frequency = self.frequencies[self.current_target - 1]
        self.phase_label.setText(
            f"阶段：刺激 | 请看 {symbol}（{frequency:.1f} Hz）"
        )
        for index, target in enumerate(self.targets, start=1):
            target.set_cued(index == self.current_target)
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
            self.result_label.setText("结果：数据积累中")
            return

        symbol = TARGET_SYMBOLS[result.label - 1]
        self.result_label.setText(
            f"结果：{symbol} | {result.frequency:.1f} Hz "
            f"置信度 {result.confidence:.2f}"
        )
        if self.phase == "stimulus":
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
            if correct:
                self.correct_trials += 1
                QApplication.beep()  # 识别正确发声反馈
            self.output_symbols += predicted_symbol
            self.output_label.setText(f"输出：>{self.output_symbols}")
            self.phase_label.setText(
                f"阶段：反馈 | 目标 {target_symbol}，识别 {predicted_symbol}"
            )
        elif self.offline:
            correct = False
            self.phase_label.setText(f"阶段：休息 | 目标 {target_symbol}")
        else:
            correct = False
            self.phase_label.setText(
                f"阶段：反馈 | 目标 {target_symbol}，无有效识别"
            )

        if not self.offline:
            accuracy = 100.0 * self.correct_trials / max(self.total_trials, 1)
            self.accuracy_label.setText(
                f"正确率：{self.correct_trials}/{self.total_trials}（{accuracy:.1f}%）"
            )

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
    parser.add_argument("--cue-seconds", type=float, default=1.0)
    parser.add_argument("--feedback-seconds", type=float, default=0.3)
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
        "QWidget { font-family: Microsoft YaHei, Arial; font-size: 13px; }"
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

