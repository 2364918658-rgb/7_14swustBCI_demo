# -*- coding: utf-8 -*-
"""经典采样正弦编码 SSVEP 在线闭环范式。

与旧脚本 ``ssvep_paradigm_online(1).py``（整数频率、墙钟驱动）并行存在，
本脚本是一个全新的范式，不改动旧流程：

1. 8 个刺激目标：频率 8~15 Hz、1 Hz 间隔，相位统一为 0，符号 A~H；
2. 亮度逐帧由 ``metabci.brainstim.sampled_sinusoid`` 生成器给出：
   stim(f, φ, n) = 0.5 * [1 + sin(2πf·n/R + φ)]。
   帧序号 n 从刺激段开始计数（首帧 n=0），由刺激开始后的真实经过时间
   和刷新率共同计算。渲染定时器抖动或漏 tick 时跳过已经错过的采样点，
   避免把整组刺激频率按定时器的实际慢速率拉低；
3. 刷新率 R 启动时从 QScreen 实测；读不到或明显异常（<30 或 >240 Hz）
   时明确报错，不静默假设 60 Hz（可用 --refresh-rate 显式覆盖，供无头
   测试或特殊环境使用，覆盖值同样接受范围校验）；
4. trial 时序：提示（cue，黄色边框标记目标，默认 2 s，兼作
   注视转移与眼部缓冲）→ 注视闪烁 2 s（--stimulus-seconds 可切 3 s）
   → 1 s 休息/结果对比。每个 trial 在刺激段结束时输出一个识别结果；
5. 识别主结果使用 OnlineSSVEPAnalyzer 的单后端（2026-08-13 决策：
   多算法对比面板已删，因为对比行数变化会让顶部布局瞬间抖动；
   详见 CONTEXT.md 反转「在线多算法识别对比」决策条目）。默认
   backend 是 scca（与仓库历史一致，e2495a1 / c3a5eb3 / e5658bd
   commit 都是 scca）；用户启动后可在 SelectionPage.algorithm_box
   切到 fbscca（对谐波更鲁棒）或 harmonic_power（无 MetaBCI 时的
   回退方案）。默认使用 1.5 s 滑动窗，在 2 s 刺激末段产生多次判定，
   trial 结束时用多数投票输出结果。
6. 双数据源：SimulatedSource（按当前 cue 目标合成 9 导信号：基频 +
   二次谐波 + 高斯噪声，无硬件演示）与 EegoSource（沿用 eego_record
   的 EegoDriver，接口保持可接）。
"""
import argparse
from collections import Counter, deque
from dataclasses import dataclass
import logging
import math
import os
import random
import sys
import threading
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
from PyQt5.QtCore import QObject, QSize, Qt, QTimer, pyqtSignal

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

from ssvep_online_analyzer import (  # noqa: E402
    DEFAULT_BACKEND,
    OnlineSSVEPAnalyzer,
    SUPPORTED_BACKENDS,
)
from eego_source import EegoSource  # noqa: E402
from metabci.brainstim.sampled_sinusoid import sampled_sinusoid_value  # noqa: E402
from paradigm_labels import (  # noqa: E402
    PARADIGM_LABEL_NONE,
    SSVEP_LABEL_BASE,
)
from ssvep_config import CH4_FREQUENCIES, PARADIGM_SYMBOLS  # noqa: E402


SSVEP_CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]

# 8 目标刺激频率：8~15 Hz，1 Hz 间隔，相位统一 0
# CH4_FREQUENCIES / PARADIGM_SYMBOLS 来自 ssvep_config
TARGET_PHASE = 0.0
# PARADIGM_LABEL_NONE / SSVEP_LABEL_BASE 来自 paradigm_labels
TARGET_SYMBOLS = list(PARADIGM_SYMBOLS)

STIMULUS_GRAY_MIN = 30
STIMULUS_GRAY_MAX = 230
IDLE_GRAY = 70

# 刺激块固定为 3.5 cm × 3.5 cm；网格间距是用户确认的可调工程默认值，
# 不是论文最优值。
TARGET_BLOCK_SIZE_CM = 3.5
TARGET_GRID_SPACING_CM = 2.5
TARGET_GRID_COLUMNS = 4
TARGET_SYMBOL_COLOR = "#f8fafc"
UI_FONT_FAMILY = "Microsoft YaHei"
COMPARISON_HISTORY_COLUMNS = 11
COMPARISON_LABEL_FONT_SIZE = 13
COMPARISON_VALUE_FONT_SIZE = 13

# 刷新率合理范围：超出则视为读取异常，明确报错
REFRESH_RATE_MIN = 30.0
REFRESH_RATE_MAX = 240.0

# 默认识别更新间隔（秒）：刺激段内分析器每 0.1 s 用窗尾数据判定一次，
# trial 结束对全部有效判定做多数投票。
ANALYZER_UPDATE_SECONDS = 0.1
# 识别窗必须短于默认 2 s 刺激，给采集/GUI 调度留出余量并产生多次判定。
ANALYSIS_WINDOW_SECONDS = 1.5
# 刺激停止后异步等待工作线程清空当前 trial 队列；不阻塞 GUI。
ANALYSIS_FINALIZE_TIMEOUT_SECONDS = 0.5
SCREEN_METRIC_SIGNALS = (
    "physicalDotsPerInchChanged",
    "physicalSizeChanged",
    "refreshRateChanged",
)


@dataclass(frozen=True)
class TargetLayoutPixels:
    """当前屏幕上的刺激块与间距尺寸（Qt 设备无关像素）。"""

    block_width: int
    block_height: int
    horizontal_spacing: int
    vertical_spacing: int


def physical_length_to_logical_pixels(
    length_cm, native_pixels_per_inch, device_pixel_ratio
):
    """把物理长度换算为 Qt 设备无关像素。

    ``native_pixels_per_inch`` 是显示设备的原生像素密度；Qt 控件几何使用
    设备无关像素，因此还需除以 ``device_pixel_ratio``。调用方从 QScreen
    取值时会先把 Qt 报告的设备无关 physical DPI 还原为原生像素密度，避免
    在高 DPI 屏上重复缩放。
    """
    length_cm = float(length_cm)
    native_pixels_per_inch = float(native_pixels_per_inch)
    device_pixel_ratio = float(device_pixel_ratio)
    values = (length_cm, native_pixels_per_inch, device_pixel_ratio)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("物理长度、屏幕物理 DPI 和设备像素比必须是有限正数")
    logical_pixels = (
        length_cm / 2.54 * native_pixels_per_inch / device_pixel_ratio
    )
    return max(1, int(round(logical_pixels)))


def target_layout_pixels(screen):
    """按 ``screen`` 的物理 DPI 计算刺激块和可调网格间距。"""
    if screen is None:
        raise RuntimeError("无法获取屏幕对象，不能保证刺激块的物理尺寸")

    device_pixel_ratio = float(screen.devicePixelRatio())
    logical_dpi_x = float(screen.physicalDotsPerInchX())
    logical_dpi_y = float(screen.physicalDotsPerInchY())
    values = (device_pixel_ratio, logical_dpi_x, logical_dpi_y)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        screen_name = screen.name() if hasattr(screen, "name") else "未知屏幕"
        raise RuntimeError(
            f"屏幕 {screen_name} 未提供有效物理 DPI，"
            "不能可靠换算刺激块尺寸；请检查显示器 EDID/缩放设置。"
        )

    # Qt 文档规定 QScreen.physicalDotsPerInchX/Y 以设备无关点表示；先乘
    # DPR 得到原生物理像素密度，再交给通用换算函数除回 Qt 几何单位。
    device_dpi_x = logical_dpi_x * device_pixel_ratio
    device_dpi_y = logical_dpi_y * device_pixel_ratio
    return TargetLayoutPixels(
        block_width=physical_length_to_logical_pixels(
            TARGET_BLOCK_SIZE_CM, device_dpi_x, device_pixel_ratio
        ),
        block_height=physical_length_to_logical_pixels(
            TARGET_BLOCK_SIZE_CM, device_dpi_y, device_pixel_ratio
        ),
        horizontal_spacing=physical_length_to_logical_pixels(
            TARGET_GRID_SPACING_CM, device_dpi_x, device_pixel_ratio
        ),
        vertical_spacing=physical_length_to_logical_pixels(
            TARGET_GRID_SPACING_CM, device_dpi_y, device_pixel_ratio
        ),
    )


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


class ParadigmAnalysisSignals(QObject):
    """把工作线程的结果安全送回 Qt 主线程。"""

    result_ready = pyqtSignal(int, object)
    failed = pyqtSignal(int, str)
    drained = pyqtSignal(int)


class ParadigmAnalysisWorker:
    """在后台串行执行 OnlineSSVEPAnalyzer.update。

    analyzer 只在本工作线程中 reset/update，避免跨线程同时访问内部缓冲。
    generation 标识当前 trial；旧 trial 的迟到结果会由界面侧忽略。
    """

    def __init__(self, analyzer):
        self.analyzer = analyzer
        self.signals = ParadigmAnalysisSignals()
        self._condition = threading.Condition()
        self._pending_chunks = deque()
        self._generation = 0
        self._reset_requested = None
        self._finalize_requested = None
        self._stopping = False
        self.thread = threading.Thread(
            target=self._run,
            name="ssvep-paradigm-analysis",
            daemon=True,
        )
        self.thread.start()

    def reset(self):
        """开始新 trial，丢弃尚未分析的旧数据并返回新的代次编号。"""
        with self._condition:
            self._generation += 1
            generation = self._generation
            self._pending_chunks.clear()
            self._reset_requested = generation
            self._finalize_requested = None
            self._condition.notify()
            return generation

    def submit(self, data):
        arr = np.asarray(data, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return
        with self._condition:
            if self._stopping:
                return
            generation = self._generation
            self._pending_chunks.append((generation, arr))
            self._condition.notify()

    def finalize(self, generation):
        """当前代次的已提交数据处理完后发出 drained，不阻塞调用线程。"""
        with self._condition:
            if self._stopping or generation != self._generation:
                return
            self._finalize_requested = generation
            self._condition.notify()

    def stop(self):
        with self._condition:
            self._stopping = True
            self._pending_chunks.clear()
            self._condition.notify()
        self.thread.join(timeout=2.0)

    def _next_action(self):
        with self._condition:
            while (
                not self._stopping
                and self._reset_requested is None
                and not self._pending_chunks
                and self._finalize_requested is None
            ):
                self._condition.wait(timeout=0.2)
            if self._stopping:
                return None
            if self._reset_requested is not None:
                generation = self._reset_requested
                self._reset_requested = None
                return "reset", generation, None

            if self._pending_chunks:
                generation = self._pending_chunks[0][0]
                chunks = []
                while (
                    self._pending_chunks
                    and self._pending_chunks[0][0] == generation
                ):
                    _, chunk = self._pending_chunks.popleft()
                    chunks.append(chunk)
                data = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
                return "update", generation, data

            generation = self._finalize_requested
            self._finalize_requested = None
            return "drained", generation, None

    def _run(self):
        while True:
            action = self._next_action()
            if action is None:
                return
            kind, generation, data = action
            try:
                if kind == "reset":
                    self.analyzer.reset()
                    continue
                if kind == "drained":
                    self.signals.drained.emit(generation)
                    continue
                result = self.analyzer.update(data)
            except Exception as exc:
                self.signals.failed.emit(generation, str(exc))
                continue
            if result is not None:
                self.signals.result_ready.emit(generation, result)


class Ch4FlickerTarget(QWidget):
    """单个刺激块：只绘制逐帧亮度，自身不持有目标符号或计时器。"""

    def __init__(self, frequency):
        super().__init__()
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

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(value, value, value))

        if self.is_cued:
            border_width = max(4, int(min(self.width(), self.height()) * 0.025))
            inset = max(2, border_width // 2)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#fff36a"), border_width))
            painter.drawRect(self.rect().adjusted(inset, inset, -inset, -inset))


class Ch4TargetCell(QWidget):
    """上下分离目标：固定无框符号在上，闪烁刺激块在下。"""

    def __init__(self, symbol, frequency):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.symbol_label = QLabel(str(symbol))
        self.symbol_label.setFrameShape(QFrame.Shape.NoFrame)
        self.symbol_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.symbol_label.setStyleSheet(
            f"border:none; background:transparent; color:{TARGET_SYMBOL_COLOR};"
        )
        self.symbol_label.setFont(
            QFont(UI_FONT_FAMILY, 26, QFont.Weight.Bold)
        )

        self.flicker_target = Ch4FlickerTarget(frequency)
        layout.addWidget(self.symbol_label)
        layout.addWidget(self.flicker_target)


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
        # 默认 2 s：单次 trial 闪烁时长，对齐 IntegratedSSVEPParadigmWindow
        # 的 stimulus_seconds（同样 2 s，见 CONTEXT.md「识别窗口」条目与
        # 2026-08-13 在线/离线 trial 时长统一决策）。
        # cue 段承担「注视转移 + 眼部缓冲」功能（2026-08-04 与用户确认的实机
        # 决策），论文 cue 本来就是提示期，延长属论文内手段；
        # 输出周期 = cue 2 s + 刺激 2 s + 休息/结果对比 1 s = 5 s
        cue_seconds=2.0,
        feedback_seconds=1.0,
        trial_order="random",
        backend=DEFAULT_BACKEND,
        max_trials=None,
        on_trial_result=None,
        external_source=None,
        external_simulated=False,
        offline=False,
        command_consumer=None,
        recording_controller=None,
    ):
        super().__init__()
        self.setWindowTitle("SSVEP 经典范式")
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
        # 录制控制器：宿主模式下由 ViewerPage 提供，共享同一份 EEGRecorder
        self.recording_controller = recording_controller
        # 显式覆盖值只用于无头测试/特殊环境；未覆盖时随窗口所在屏幕更新。
        self._refresh_rate_override = (
            None if refresh_rate is None else float(refresh_rate)
        )
        # 启动即实测刷新率；异常时 measure_refresh_rate 直接抛 RuntimeError
        self.refresh_rate = measure_refresh_rate(override=refresh_rate)
        if self.offline:
            # 离线采集模式：在构造期固定三参数，调用者再传也覆盖——
            # 2 s 闪烁 + 1 s 休息 + 随机 cue + 关分析是当前系统约定
            # （2026-08-13 在线/离线 trial 时长统一决策，闪烁时长对齐
            # IntegratedSSVEPParadigmWindow.stimulus_seconds = 2 s）；工单 06
            # 离线分析 pipeline 期望的硬约定。"feedback_seconds" 在离线模式下
            # 语义是 "休息段"（不播放结果、不响 beep），与在线模式下的 1 s 结果
            # 对比是同名不同物的两个相位，命名沿用原字段以减少 viewer 侧字段数
            # 膨胀，运行时仅用于驱动时序帧数。
            self.stimulus_seconds = 2.0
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
        # 2026-08-13 决策：单一后端，不再做多算法对比。用户可在启动页选择
        # fbscca / scca / harmonic_power；运行时只显示主识别结果（顶部 result_label
        # + accuracy_label），不再渲染算法对比面板。
        from ssvep_online_analyzer import validate_backend
        self.backend = validate_backend(str(backend))

        self.frequencies = CH4_FREQUENCIES.astype(np.float64)

        self._recompute_frame_timing()

        self.source = None
        self.analyzer = None
        self.analysis_worker = None
        self._analysis_generation = 0
        self._analysis_finalize_timed_out = False
        self.started = False
        self.current_target = None  # 1~8
        self.total_trials = 0
        self.correct_trials = 0
        self.phase = "idle"
        self._phase_frame = 0  # 当前阶段已经过的帧数
        self._phase_started_at = 0.0  # 当前阶段开始时的 perf_counter()（秒）
        self.frame_n = -1  # 刺激段帧序号 n（首帧为 0）
        self._last_result = None  # 刺激段内最近一次有效判定（窗尾判定用）
        self._trial_results = []  # 当前刺激段内的全部有效滑窗判定
        self._sequential_next = 0
        self._comparison_history = []
        self._completed_comparison = None
        self._current_display_prediction = None
        self._current_display_state = "result"

        self.targets = []
        self.target_cells = []
        self.physical_layout_valid = False
        self._screen_layout_handle = None
        self._layout_screen = None
        self._metrics_screen = None
        self._build_ui()

        # 渲染定时器：间隔按实测刷新率 R 设置
        self.frame_timer = QTimer(self)
        self.frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.frame_timer.timeout.connect(self._on_frame)

        # 数据定时器只负责读数和投递；识别计算由 ParadigmAnalysisWorker 执行。
        self.data_timer = QTimer(self)
        self.data_timer.timeout.connect(self._poll_data)

    # ---------------- UI ----------------

    def _recompute_frame_timing(self):
        """按当前刷新率重算各阶段帧数和渲染定时器间隔。"""
        self.cue_frames = max(1, int(round(self.cue_seconds * self.refresh_rate)))
        self.stimulus_frames = max(
            1, int(round(self.stimulus_seconds * self.refresh_rate))
        )
        self.feedback_frames = max(
            1, int(round(self.feedback_seconds * self.refresh_rate))
        )
        self._frame_interval_ms = max(
            1, int(round(1000.0 / self.refresh_rate))
        )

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
        self.phase_label.setFont(QFont(UI_FONT_FAMILY, 12, QFont.Weight.Bold))
        # 12 足够显示「阶段：刺激 | 请看 G (14.0 Hz)」不换行；
        # 旧值 15 在某些屏幕宽度下会因中文+空格+数字字符总长超列宽被 QGridLayout 换行。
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
        self.record_button = QPushButton("记录")
        self.record_button.setToolTip("开始/停止 EEG 记录")
        self.record_button.clicked.connect(self._toggle_recording)
        self._update_record_button(False)

        for label in (
            self.phase_label,
            self.result_label,
            self.accuracy_label,
        ):
            label.setWordWrap(True)
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)

        top.addWidget(self.comparison_panel, 0, 0, 3, 1)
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
        top.addWidget(self.record_button, 0, 8, 2, 1)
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
            self.record_button,
        ]
        if self.external_source is not None and self.external_simulated:
            self._top_bar_widgets.append(sim_hint)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#74777f; background:#74777f;")
        root.addWidget(line)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        self.target_grid = grid
        columns = TARGET_GRID_COLUMNS
        rows = int(math.ceil(len(self.frequencies) / columns))
        for column in range(columns):
            grid.setColumnStretch(column, 1)
        for row in range(rows):
            grid.setRowStretch(row, 1)
        for index, frequency in enumerate(self.frequencies):
            cell = Ch4TargetCell(TARGET_SYMBOLS[index], frequency)
            target = cell.flicker_target
            self.target_cells.append(cell)
            self.targets.append(target)
            grid.addWidget(
                cell,
                index // columns,
                index % columns,
                alignment=Qt.AlignmentFlag.AlignCenter,
            )
        root.addLayout(grid, 1)
        self._on_screen_changed(QGuiApplication.primaryScreen())

        self._is_fullscreen = False
        self._top_bar_visible = True
        self._windowed_size = QSize(self.size())

    def apply_physical_target_layout(self, screen):
        """按窗口当前屏幕重算刺激块与物理网格间距。"""
        layout = target_layout_pixels(screen)
        self.target_grid.setHorizontalSpacing(layout.horizontal_spacing)
        self.target_grid.setVerticalSpacing(layout.vertical_spacing)
        for cell in self.target_cells:
            cell.flicker_target.setFixedSize(
                layout.block_width, layout.block_height
            )
            cell.symbol_label.setFixedWidth(layout.block_width)
            cell.setFixedWidth(layout.block_width)
        self._fit_window_to_screen(screen)
        self.physical_layout_valid = True
        self.start_button.setEnabled(True)
        screen_name = screen.name() if hasattr(screen, "name") else "未知屏幕"
        logger.info(
            "SSVEP target layout on %s: block=%dx%d Qt px, spacing=%dx%d Qt px",
            screen_name,
            layout.block_width,
            layout.block_height,
            layout.horizontal_spacing,
            layout.vertical_spacing,
        )
        return layout

    def _fit_window_to_screen(self, screen):
        """让普通窗口适配目标屏；固定物理布局放不下时明确失败。"""
        available_geometry = getattr(screen, "availableGeometry", None)
        if available_geometry is None:
            return
        available = available_geometry()
        if not available.isValid():
            raise RuntimeError("屏幕没有有效的可用显示区域")

        self.layout().activate()
        minimum = self.minimumSizeHint()
        if (
            minimum.width() > available.width()
            or minimum.height() > available.height()
        ):
            raise RuntimeError(
                "屏幕可用区域无法完整容纳刺激块和目标间距"
            )

        desired = self.sizeHint().expandedTo(minimum)
        windowed_size = QSize(
            min(desired.width(), available.width()),
            min(desired.height(), available.height()),
        )
        self._windowed_size = windowed_size
        if getattr(self, "_is_fullscreen", False):
            return

        self.resize(windowed_size)
        x = min(
            max(self.x(), available.left()),
            available.right() - windowed_size.width() + 1,
        )
        y = min(
            max(self.y(), available.top()),
            available.bottom() - windowed_size.height() + 1,
        )
        self.move(x, y)

    def _connect_screen_layout_updates(self):
        handle = self.windowHandle()
        if handle is None:
            return
        if handle is not self._screen_layout_handle:
            handle.screenChanged.connect(self._on_screen_changed)
            self._screen_layout_handle = handle
        screen = handle.screen()
        if screen is not None:
            self._on_screen_changed(screen)

    def _connect_screen_metrics_updates(self, screen):
        if screen is self._metrics_screen:
            return
        if self._metrics_screen is not None:
            for signal_name in SCREEN_METRIC_SIGNALS:
                try:
                    getattr(self._metrics_screen, signal_name).disconnect(
                        self._on_screen_metrics_changed
                    )
                except (AttributeError, TypeError):
                    pass
        self._metrics_screen = screen
        for signal_name in SCREEN_METRIC_SIGNALS:
            signal = getattr(screen, signal_name, None)
            if signal is not None:
                signal.connect(self._on_screen_metrics_changed)

    def _on_screen_metrics_changed(self, *_args):
        screen = self._layout_screen
        if screen is None:
            return
        was_started = self.started
        if was_started:
            self.stop()
        self._on_screen_changed(screen)
        if was_started and self.physical_layout_valid:
            self.phase_label.setText(
                "显示器参数已变化，范式已停止；请重新开始"
            )

    def _on_screen_changed(self, screen):
        screen_changed = (
            self._layout_screen is not None and screen is not self._layout_screen
        )
        restart_required = self.started and screen_changed
        if restart_required:
            self.stop()
        self._layout_screen = screen
        self._connect_screen_metrics_updates(screen)
        try:
            if self._refresh_rate_override is None:
                self.refresh_rate = measure_refresh_rate(screen=screen)
                self._recompute_frame_timing()
            self.apply_physical_target_layout(screen)
        except (RuntimeError, ValueError) as exc:
            if self.started:
                self.stop()
            self.physical_layout_valid = False
            self.start_button.setEnabled(False)
            logger.error("无法按新屏幕重算 SSVEP 物理布局：%s", exc)
            self.phase_label.setText(f"显示器物理尺寸不可用：{exc}")
            return
        if restart_required:
            self.phase_label.setText("显示器已更换，范式已停止；请重新开始")

    def showEvent(self, event):
        super().showEvent(event)
        self._connect_screen_layout_updates()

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

    def _toggle_recording(self):
        if self.recording_controller is None:
            return
        if self.recording_controller.is_recording():
            self.recording_controller.stop_recording()
        else:
            self.recording_controller.start_recording()

    def _update_record_button(self, is_recording):
        if is_recording:
            self.record_button.setText("停止记录")
            self.record_button.setStyleSheet("color:#fca5a5;")
        else:
            self.record_button.setText("记录")
            self.record_button.setStyleSheet("")

    def update_recording_state(self, is_recording):
        self._update_record_button(is_recording)

    def start(self):
        if self.started:
            return
        if not self.physical_layout_valid:
            self.phase_label.setText(
                "显示器物理尺寸不可用，不能保证刺激块尺寸；无法开始"
            )
            return

        self.sampling_rate = int(self.srate_box.value())
        self.reference_range = int(self.range_box.currentText())
        self.simulate = self.simulate_box.isChecked()

        try:
            if self.analysis_enabled:
                from ssvep_online_analyzer import OnlineSSVEPAnalyzer
                self.analyzer = OnlineSSVEPAnalyzer(
                    sampling_rate=self.sampling_rate,
                    frequencies=self.frequencies,
                    window_seconds=min(
                        ANALYSIS_WINDOW_SECONDS, self.stimulus_seconds
                    ),
                    update_seconds=ANALYZER_UPDATE_SECONDS,
                    n_harmonics=5,
                    backend=self.backend,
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

        if self.analyzer is not None:
            self.analysis_worker = ParadigmAnalysisWorker(self.analyzer)
            self.analysis_worker.signals.result_ready.connect(
                self._accept_analysis_result
            )
            self.analysis_worker.signals.failed.connect(self._analysis_failed)
            self.analysis_worker.signals.drained.connect(self._analysis_drained)

        # 宿主模式下：若尚未录制，自动开始共享录制会话
        if self.recording_controller is not None and not self.recording_controller.is_recording():
            self.recording_controller.start_recording()
        else:
            self.update_recording_state(
                self.recording_controller is not None and self.recording_controller.is_recording()
            )

        self.started = True
        self.total_trials = 0
        self.correct_trials = 0
        self._sequential_next = 0
        self._comparison_history.clear()
        self._completed_comparison = None
        self._current_display_prediction = None
        self._current_display_state = "result"
        self._trial_results = []
        self.result_label.setText("结果：--")
        self.accuracy_label.setText("正确率：--")
        self._set_comparison()
        self.frame_timer.start(self._frame_interval_ms)
        self.data_timer.start(25)
        self._enter_cue()

    def stop(self):
        was_started = self.started
        self.started = False
        self.frame_timer.stop()
        self.data_timer.stop()
        worker, self.analysis_worker = self.analysis_worker, None
        if worker is not None:
            try:
                worker.signals.result_ready.disconnect(self._accept_analysis_result)
                worker.signals.failed.disconnect(self._analysis_failed)
                worker.signals.drained.disconnect(self._analysis_drained)
            except (TypeError, RuntimeError):
                pass
            worker.stop()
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
        if was_started:
            self.event_occurred.emit(
                {"event": "none", "target": "", "frequency_hz": ""}
            )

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
        self._phase_started_at = time.perf_counter()
        self.current_target = self._pick_next_target()
        self._last_result = None
        self._trial_results = []
        self._analysis_finalize_timed_out = False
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
        self._phase_started_at = time.perf_counter()
        # 首帧立即使用 n=0；后续 n 按真实经过时间校正。
        self.frame_n = 0
        self._last_result = None
        self._trial_results = []
        self.result_label.setText("结果：--")
        self._set_comparison(pending=True)
        if self.analysis_worker is not None:
            # analyzer 的内部缓冲只由工作线程访问；新代次会丢弃迟到的旧结果。
            self._analysis_generation = self.analysis_worker.reset()
        # 清掉数据源中尚未被轮询取走的 cue 段样本。宿主数据分接提供
        # discard_pending；独立数据源用一次 read() 刷新读取边界。
        discard_pending = getattr(self.source, "discard_pending", None)
        if callable(discard_pending):
            discard_pending()
        elif self.source is not None:
            self.source.read()
        symbol = TARGET_SYMBOLS[self.current_target - 1]
        frequency = self.frequencies[self.current_target - 1]
        self.phase_label.setText(
            f"阶段：刺激 | 请看 {symbol}（{frequency:.1f} Hz）"
        )
        for index, target in enumerate(self.targets, start=1):
            # 黄色边框只用于提示阶段；闪烁开始时立即隐藏。
            target.set_cued(False)
            target.set_active(True)
            target.set_brightness(
                float(
                    sampled_sinusoid_value(
                        target.frequency, TARGET_PHASE, 0, self.refresh_rate
                    )
                )
            )
        self._emit_phase_event("stimulus")

    def _begin_analysis_wait(self):
        """停止刺激并异步等待当前 trial 的识别队列处理完毕。"""
        if self.analysis_worker is None:
            self._enter_feedback()
            return

        # phase 仍为 stimulus 时读取最后一批数据，模拟源才会生成目标频率。
        if self.source is not None:
            data = self.source.read()
            if data is not None and data.shape[0] > 0:
                self.analysis_worker.submit(data)

        self.phase = "analysis_wait"
        self._phase_frame = 0
        self._phase_started_at = time.perf_counter()
        self.phase_label.setText("阶段：等待识别结果…")
        for target in self.targets:
            target.set_active(False)
        # 闪烁已经结束，录制标签立即回到 0，避免把收尾等待误标为刺激。
        self._emit_phase_event("analysis_wait")
        self.analysis_worker.finalize(self._analysis_generation)

    def _enter_feedback(self):
        self._finish_trial()
        if not self.started:
            return
        self.phase = "feedback"
        self._phase_frame = 0
        self._phase_started_at = time.perf_counter()
        for target in self.targets:
            target.set_active(False)
        self._emit_phase_event("feedback")

    def _on_frame(self):
        """渲染定时器 tick：每 tick 画一帧，状态机按真实经过时间推进。

        - frame_n 按真实经过时间和刷新率生成，避免 QTimer 漏 tick 时频率变慢。
        - 状态切换用 time.perf_counter() - _phase_started_at 判定，避免
          Windows QTimer 精度上限（≈15.6 ms）让 cue/stimulus 阶段被
          拉长到 5-10 秒（即便 QScreen 报告 120 / 240 Hz）。
        """
        if not self.started:
            return
        self._phase_frame += 1
        now = time.perf_counter()
        elapsed = now - self._phase_started_at

        if self.phase == "cue":
            if elapsed >= self.cue_seconds:
                self._enter_stimulus()
        elif self.phase == "stimulus":
            self.frame_n = min(
                self.stimulus_frames - 1,
                max(0, int(elapsed * self.refresh_rate)),
            )
            # 亮度逐帧由采样正弦生成器给出（工单 01 唯一事实来源）
            for target in self.targets:
                value = sampled_sinusoid_value(
                    target.frequency, TARGET_PHASE, self.frame_n, self.refresh_rate
                )
                target.set_brightness(float(value))
            if elapsed >= self.stimulus_seconds:
                self._begin_analysis_wait()
        elif self.phase == "analysis_wait":
            if elapsed >= ANALYSIS_FINALIZE_TIMEOUT_SECONDS:
                self._analysis_finalize_timed_out = True
                self._enter_feedback()
        elif self.phase == "feedback":
            if elapsed >= self.feedback_seconds:
                self._enter_cue()

    # ---------------- 数据与识别 ----------------

    def _active_cue_frequency(self):
        """模拟源用：刺激段返回当前 cue 目标频率，其余阶段返回 None。"""
        if self.phase != "stimulus" or self.current_target is None:
            return None
        return float(self.frequencies[self.current_target - 1])

    def _poll_data(self):
        if not self.started or self.source is None or self.analysis_worker is None:
            return
        data = self.source.read()
        if data is None or data.shape[0] == 0:
            return

        if self.phase == "stimulus":
            self.analysis_worker.submit(data)

    def _analysis_failed(self, generation, message):
        if generation != self._analysis_generation or not self.started:
            return
        self.result_label.setText(f"结果：识别异常（{message}）")

    def _analysis_drained(self, generation):
        """工作线程已处理完当前 trial；此时所有结果信号均已先行发出。"""
        if (
            generation != self._analysis_generation
            or not self.started
            or self.phase != "analysis_wait"
        ):
            return
        self._enter_feedback()

    def _accept_analysis_result(self, generation, primary_result):
        """在 Qt 主线程接收后台识别结果并更新 UI/投票。"""
        if (
            generation != self._analysis_generation
            or not self.started
            or self.phase not in ("stimulus", "analysis_wait")
        ):
            return

        if not primary_result.valid:
            self.result_label.setText("结果：--")
            return

        symbol = TARGET_SYMBOLS[primary_result.label - 1]
        result_text = (
            f"结果：{symbol} | {primary_result.frequency:.1f} Hz "
            f"置信度 {primary_result.confidence:.2f}"
        )
        self.result_label.setText(result_text)
        self._last_result = primary_result
        self._trial_results.append(primary_result)

    def _voted_trial_result(self):
        """Return the majority result, using confidence and recency as tie-breakers."""
        if not self._trial_results:
            # 兼容外部集成和旧测试直接注入单个末次结果的用法。
            return self._last_result
        counts = Counter(result.label for result in self._trial_results)
        confidence_sums = {
            label: sum(
                float(result.confidence)
                for result in self._trial_results
                if result.label == label
            )
            for label in counts
        }
        winning_label = max(
            counts,
            key=lambda label: (counts[label], confidence_sums[label]),
        )
        # 返回获胜类别中最新的结果，保留对应频率、特征和置信度。
        return next(
            result
            for result in reversed(self._trial_results)
            if result.label == winning_label
        )

    def _finish_trial(self):
        if self.current_target is None:
            return
        self.total_trials += 1
        target_label = self.current_target
        target_symbol = TARGET_SYMBOLS[target_label - 1]

        primary_predicted = None
        voted_result = self._voted_trial_result()
        if voted_result is not None:
            primary_predicted = voted_result.label
            predicted_symbol = TARGET_SYMBOLS[primary_predicted - 1]
            correct = primary_predicted == target_label
            self._set_comparison(primary_predicted)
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
            reason = "识别超时" if self._analysis_finalize_timed_out else "无有效识别"
            self.phase_label.setText(f"阶段：反馈 | 目标 {target_symbol}，{reason}")

        if not self.offline:
            accuracy = 100.0 * self.correct_trials / max(self.total_trials, 1)
            self.accuracy_label.setText(
                f"正确率：{self.correct_trials}/{self.total_trials}（{accuracy:.1f}%）"
            )

        self._completed_comparison = (target_label, primary_predicted)
        self._set_comparison(primary_predicted)

        if self.on_trial_result is not None:
            self.on_trial_result(
                {
                    "trial": self.total_trials,
                    "target": target_label,
                    "predicted": primary_predicted,
                    "correct": correct,
                }
            )

        if self.command_consumer is not None:
            try:
                self.command_consumer.on_trial_result(
                    {
                        "trial": self.total_trials,
                        "target": target_label,
                        "predicted": primary_predicted,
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
                "prediction": primary_predicted or "",
                "correct": int(correct),
            }
        )

        if self.max_trials is not None and self.total_trials >= self.max_trials:
            self.stop()

    def closeEvent(self, event):
        if self.recording_controller is not None and self.recording_controller.is_recording():
            self.recording_controller.stop_recording()
        self.stop()
        self.window_closed.emit()
        event.accept()


def main():
    parser = argparse.ArgumentParser(
        description="经典采样正弦编码 SSVEP 在线闭环范式。"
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
    parser.add_argument("--backend", choices=list(SUPPORTED_BACKENDS), default=DEFAULT_BACKEND)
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

