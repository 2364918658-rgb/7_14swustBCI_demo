import csv
import json
import math
import queue
import random
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

# eego SDK 必须先于 PyQt5 完成加载：实测先加载 Qt5 DLL 再加载
# eego.glue（C 扩展）会触发 access violation（0x8001010d）直接闪退，
# 顺序反过来则正常。务必保持本 import 在所有 PyQt5 import 之前。
# eego.glue 只在 Windows 实机环境编译存在；其他平台没有该扩展，静默跳过。
try:
    import eego_record  # noqa: F401
except Exception:
    eego_record = None

import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None
try:
    from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos
except ImportError as exc:
    raise ImportError(
        "SciPy 是 eego GUI 和 EEGLAB .set 导出的必需依赖。"
        "请运行: python -m pip install -r requirements-viewer.txt"
    ) from exc

from eeglab_set_exporter import (
    EEGLAB_FDT_FILENAME,
    EEGLAB_SET_FILENAME,
    write_eeglab_samples,
    write_eeglab_set,
)

from PyQt5.QtCore import QObject, QRect, Qt, QThread, QTimer, pyqtSignal, pyqtSlot
from PyQt5.QtGui import QColor, QFont, QFontMetrics, QImage, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QBoxLayout,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollBar,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from attention_estimator import SingleChannelAttentionEstimator
from paradigm_labels import PARADIGM_LABEL_CODES, ssvep_target_label
from ssvep_config import PARADIGM_FREQUENCIES, PARADIGM_SYMBOLS
from eeglab_set_exporter import (
    EEGLAB_FDT_FILENAME,
    EEGLAB_SET_FILENAME,
    write_eeglab_samples,
    write_eeglab_set,
)
from ssvep_online_analyzer import DEFAULT_BACKEND, OnlineSSVEPAnalyzer, SUPPORTED_BACKENDS, validate_backend
from eego_source import (
    CHANNELS_64,
    build_reference_mask_names,
    resolve_channel_indices,
)
from ssvep_ch4_paradigm import Ch4ParadigmWindow
from ssvep_game_paradigms import MazeSSVEPGameWindow


# Normalized positions in a head-shaped map. They are for UI selection only;
# physical channel selection follows the eego SDK reference-channel order.
CHANNEL_POSITIONS = {
    "FP1": (0.42, 0.12), "FPZ": (0.50, 0.08), "FP2": (0.58, 0.12),
    "AF7": (0.24, 0.20), "AF3": (0.34, 0.20), "AF4": (0.66, 0.20), "AF8": (0.76, 0.20),
    "F7": (0.22, 0.30), "F5": (0.30, 0.30), "F3": (0.38, 0.30), "F1": (0.46, 0.30),
    "FZ": (0.50, 0.30), "F2": (0.54, 0.30), "F4": (0.62, 0.30), "F6": (0.70, 0.30), "F8": (0.78, 0.30),
    "FT7": (0.18, 0.40), "FC5": (0.29, 0.40), "FC3": (0.37, 0.40), "FC1": (0.45, 0.40),
    "FCZ": (0.50, 0.40), "FC2": (0.55, 0.40), "FC4": (0.63, 0.40), "FC6": (0.71, 0.40), "FT8": (0.82, 0.40),
    "T7": (0.17, 0.50), "C5": (0.29, 0.50), "C3": (0.37, 0.50), "C1": (0.45, 0.50),
    "CZ": (0.50, 0.50), "C2": (0.55, 0.50), "C4": (0.63, 0.50), "C6": (0.71, 0.50), "T8": (0.83, 0.50),
    "TP7": (0.18, 0.60), "CP5": (0.29, 0.60), "CP3": (0.37, 0.60), "CP1": (0.45, 0.60),
    "CPZ": (0.50, 0.60), "CP2": (0.55, 0.60), "CP4": (0.63, 0.60), "CP6": (0.71, 0.60), "TP8": (0.82, 0.60),
    "P7": (0.22, 0.70), "P5": (0.30, 0.70), "P3": (0.38, 0.70), "P1": (0.46, 0.70),
    "PZ": (0.50, 0.70), "P2": (0.54, 0.70), "P4": (0.62, 0.70), "P6": (0.70, 0.70), "P8": (0.78, 0.70),
    "PO7": (0.30, 0.79), "PO5": (0.36, 0.79), "PO3": (0.43, 0.79), "POZ": (0.50, 0.79),
    "PO4": (0.57, 0.79), "PO6": (0.64, 0.79), "PO8": (0.70, 0.79),
    "O1": (0.43, 0.88), "OZ": (0.50, 0.91), "O2": (0.57, 0.88),
    "CB1": (0.36, 0.91), "CB2": (0.64, 0.91), "M1": (0.08, 0.50), "M2": (0.92, 0.50),
    "EOG": (0.95, 0.20),
}

SSVEP_CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]
MI_CHANNELS = ["C3", "CZ", "C4"]

# 辅助电极：不在 64 导 EEG 数据通道中，但在阻抗检测图中显示。
# CPz 为参考电极，AFz 为地电极（帽上标识常写作 GND）。
AUXILIARY_ELECTRODES = ["CPZ", "AFZ"]

# PARADIGM_FREQUENCIES / PARADIGM_SYMBOLS come from ssvep_config
# (single source of truth — also imported by ssvep_ch4_paradigm).

# Virtual training-label channel. It is written alongside the EEG samples,
# but does not consume a physical eego64 input channel.
PARADIGM_LABEL_CHANNEL = "paradigm_label"
# PARADIGM_LABEL_CODES comes from paradigm_labels.

IMPEDANCE_GOOD_OHM = 10000.0
IMPEDANCE_OPEN_OHM = 1000000.0

DEFAULT_DISPLAY_FILTER_SETTINGS = {
    "enabled": True,
    "highpass_enabled": True,
    "highpass_hz": 1.0,
    "lowpass_enabled": True,
    "lowpass_hz": 45.0,
    "notch_mode": "50",
    "car_enabled": True,
    "order": 4,
}


def paradigm_label_code(event):
    """Convert a paradigm phase into the virtual training-label code."""
    phase = str(event.get("event", ""))
    target = event.get("target", "")
    if phase == "stimulus":
        try:
            target_index = int(target)
        except (TypeError, ValueError):
            target_index = 0
        if 1 <= target_index <= len(PARADIGM_FREQUENCIES):
            return PARADIGM_LABEL_CODES["ssvep_stimulus"] + target_index
    elif phase == "mi_imagery":
        target_text = str(target).lower()
        if target_text == "left":
            return PARADIGM_LABEL_CODES["mi_left_imagery"]
        if target_text == "right":
            return PARADIGM_LABEL_CODES["mi_right_imagery"]
    return PARADIGM_LABEL_CODES["none"]


class ElectrodeButton(QPushButton):
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self._bg = "#ffffff"
        self._fg = "#263238"
        self._border = "#98a2b3"
        self.setCheckable(True)
        self.setFlat(True)
        self.setCursor(Qt.PointingHandCursor)

    def set_colors(self, bg, fg, border):
        self._bg = bg
        self._fg = fg
        self._border = border
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setBrush(QColor(self._bg))
        border = QColor("#1f77b4" if self.underMouse() else self._border)
        pen_width = 2 if self.isChecked() or self.underMouse() else 1
        painter.setPen(QPen(border, pen_width))
        painter.drawEllipse(self.rect().adjusted(1, 1, -2, -2))

        lines = [line for line in self.text().splitlines() if line]
        if not lines:
            return
        font_size = self._fit_font_size(lines)
        font = QFont("Arial", font_size)
        painter.setFont(font)
        painter.setPen(QColor(self._fg))
        metrics = QFontMetrics(font)
        line_height = metrics.height()
        total_height = line_height * len(lines)
        y = max(0, (self.height() - total_height) // 2)
        for line in lines:
            painter.drawText(
                0,
                y,
                self.width(),
                line_height,
                Qt.AlignmentFlag.AlignCenter,
                line,
            )
            y += line_height

    def _fit_font_size(self, lines):
        diameter = max(1, min(self.width(), self.height()))
        size = max(6, round(diameter * (0.36 if len(lines) == 1 else 0.24)))
        max_width = max(1, self.width() - 6)
        max_height = max(1, round(self.height() * 0.78))
        while size > 5:
            metrics = QFontMetrics(QFont("Arial", size))
            text_width = max(metrics.horizontalAdvance(line) for line in lines)
            text_height = metrics.height() * len(lines)
            if text_width <= max_width and text_height <= max_height:
                return size
            size -= 1
        return size


class ElectrodeMap(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(720, 520)
        self.buttons = {}
        self.impedance_values = None
        self.auxiliary_electrodes = set()
        for channel in CHANNELS_64:
            button = ElectrodeButton(channel, self)
            button.setToolTip(channel)
            button.toggled.connect(self.update)
            self.buttons[channel] = button
        for aux in AUXILIARY_ELECTRODES:
            button = ElectrodeButton(aux, self)
            button.setCheckable(False)
            button.setToolTip(f"{aux}（辅助电极，不参与 EEG 采集）")
            button.setEnabled(False)
            self.buttons[aux] = button
            self.auxiliary_electrodes.add(aux)
        self._layout_buttons()
        self._update_button_styles()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_buttons()
        self.update()

    def _layout_buttons(self):
        map_rect = self._map_rect()
        scale = min(map_rect.width() / 1100.0, map_rect.height() / 650.0)
        nearest_spacing = self._nearest_channel_spacing(map_rect)
        diameter = max(30, round(min(48 * scale, nearest_spacing * 0.92)))
        for channel, button in self.buttons.items():
            button.setFixedSize(diameter, diameter)
            position = CHANNEL_POSITIONS.get(channel)
            if position is None:
                continue
            x_norm, y_norm = position
            x = map_rect.left() + x_norm * map_rect.width() - button.width() / 2
            y = map_rect.top() + y_norm * map_rect.height() - button.height() / 2
            button.move(int(x), int(y))

    def _map_rect(self):
        width = max(1, self.width())
        height = max(1, self.height())
        margin = max(14, round(min(width, height) * 0.025))
        available_width = max(1, width - margin * 2)
        available_height = max(1, height - margin * 2)
        aspect_ratio = 1.70
        map_width = min(available_width, int(available_height * aspect_ratio))
        map_height = min(available_height, int(map_width / aspect_ratio))
        left = (width - map_width) // 2
        top = (height - map_height) // 2
        return QRect(left, top, map_width, map_height)

    @staticmethod
    def _nearest_channel_spacing(map_rect):
        points = [
            (
                map_rect.left() + x_norm * map_rect.width(),
                map_rect.top() + y_norm * map_rect.height(),
            )
            for x_norm, y_norm in CHANNEL_POSITIONS.values()
        ]
        nearest = float("inf")
        for index, first in enumerate(points):
            for second in points[index + 1:]:
                distance = math.hypot(first[0] - second[0], first[1] - second[1])
                if distance < nearest:
                    nearest = distance
        return nearest if np.isfinite(nearest) else 40.0

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#f7f8fb"))

        map_rect = self._map_rect()
        head_rect = map_rect.adjusted(
            round(map_rect.width() * 0.02),
            round(map_rect.height() * 0.05),
            -round(map_rect.width() * 0.02),
            -round(map_rect.height() * 0.03),
        )
        pen_width = max(1, round(min(map_rect.width(), map_rect.height()) / 420))
        painter.setPen(QPen(QColor("#1f2933"), pen_width))
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(head_rect)

        nose_x = head_rect.center().x()
        nose_width = max(18, round(head_rect.width() * 0.035))
        nose_base_y = head_rect.top() + 4
        nose_tip_y = max(4, head_rect.top() - max(12, round(head_rect.height() * 0.04)))
        painter.drawLine(nose_x - nose_width, nose_base_y, nose_x, nose_tip_y)
        painter.drawLine(nose_x + nose_width, nose_base_y, nose_x, nose_tip_y)

        ear_y = head_rect.center().y()
        ear_width = max(28, round(head_rect.width() * 0.06))
        ear_height = max(54, round(head_rect.height() * 0.17))
        painter.drawEllipse(
            max(4, head_rect.left() - ear_width // 2),
            ear_y - ear_height // 2,
            ear_width,
            ear_height,
        )
        painter.drawEllipse(
            min(self.width() - ear_width - 4, head_rect.right() - ear_width // 2),
            ear_y - ear_height // 2,
            ear_width,
            ear_height,
        )

        self._update_button_styles()

    def _update_button_styles(self):
        for channel, button in self.buttons.items():
            is_aux = channel in self.auxiliary_electrodes
            if self.impedance_values is not None:
                bg, fg, border = self._impedance_colors(
                    self.impedance_values.get(channel)
                )
                if button.isChecked():
                    border = "#155a8a"
            else:
                if button.isChecked():
                    bg = "#1f77b4"
                    fg = "#ffffff"
                    border = "#155a8a"
                else:
                    bg = "#ffffff"
                    fg = "#263238"
                    border = "#98a2b3"
            if is_aux:
                border = "#7c3aed"
                fg = "#4c1d95"
            button.set_colors(bg, fg, border)

    @staticmethod
    def _format_impedance(value):
        if value is None or not np.isfinite(value) or value >= IMPEDANCE_OPEN_OHM:
            return "∞"
        if value >= 1000.0:
            return f"{value / 1000.0:.0f}kΩ"
        return f"{value:.0f}Ω"

    @staticmethod
    def _impedance_colors(value):
        if value is None or not np.isfinite(value) or value >= IMPEDANCE_OPEN_OHM:
            return "#ffffff", "#263238", "#98a2b3"
        if value <= IMPEDANCE_GOOD_OHM:
            return "#188038", "#ffffff", "#0f5f28"
        return "#fdd663", "#1f2933", "#d99a00"

    def set_impedances(self, impedances):
        self.impedance_values = dict(impedances) if impedances is not None else None
        for channel, button in self.buttons.items():
            if self.impedance_values is None:
                button.setText(channel)
                button.setToolTip(channel)
                continue
            value = self.impedance_values.get(channel)
            formatted = self._format_impedance(value)
            button.setText(f"{channel}\n{formatted}")
            button.setToolTip(f"{channel}: {formatted}")
        self._update_button_styles()
        self.update()

    def selected_channels(self):
        return [
            name
            for name in CHANNELS_64
            if self.buttons[name].isChecked()
        ]

    def selected_mask_names(self):
        return build_reference_mask_names(self.selected_channels())

    def set_selected(self, channels):
        selected = set(channels)
        for name, button in self.buttons.items():
            button.setChecked(name in selected)
        self.update()


class ChannelSelectionDialog(QDialog):
    def __init__(self, selected_channels, parent=None):
        super().__init__(parent)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowFlag(Qt.WindowMinimizeButtonHint, True)
        self._viewer = parent  # 用于自动刷新时协调 ViewerPage 的采集线程
        self._impedance_thread = None
        self._impedance_worker = None
        self._dialog_scale = None
        self._base_dialog_font = QFont(self.font())
        self._base_dialog_font_size = self._base_dialog_font.pointSizeF()
        if self._base_dialog_font_size <= 0:
            self._base_dialog_font_size = 10.0
        self.setWindowTitle("选择 EEG 电极")
        self.setMinimumSize(760, 520)
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1180, 820)
        else:
            available = screen.availableGeometry()
            self.resize(
                min(1500, max(760, int(available.width() * 0.86))),
                min(980, max(520, int(available.height() * 0.86))),
            )

        root = self.root_layout = QVBoxLayout(self)
        self.summary = QLabel()
        root.addWidget(self.summary)

        self.map = ElectrodeMap()
        self.map.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        root.addWidget(self.map, 1)

        shortcuts = self.shortcuts_layout = QHBoxLayout()
        select_visual = QPushButton("选择枕区 SSVEP")
        select_visual.clicked.connect(lambda: self.map.set_selected(SSVEP_CHANNELS))
        select_attention = QPushButton("选择 Fpz 专注度")
        select_attention.clicked.connect(lambda: self.map.set_selected(["FPZ"]))
        select_all = QPushButton("全选")
        select_all.clicked.connect(lambda: self.map.set_selected(CHANNELS_64))
        clear = QPushButton("清空")
        clear.clicked.connect(lambda: self.map.set_selected([]))
        self.impedance_button = QPushButton("检测阻抗")
        self.impedance_button.clicked.connect(self._start_impedance_check)
        self.auto_refresh_checkbox = QCheckBox("每 5 秒自动刷新")
        self.auto_refresh_checkbox.setToolTip(
            "开启后阻抗检测窗口保持打开并每 5 秒自动重测一次；"
            "自动刷新期间 EEG 采集保持暂停"
        )
        self.auto_refresh_checkbox.toggled.connect(self._on_auto_refresh_toggled)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(5000)
        self._refresh_timer.timeout.connect(self._auto_refresh_tick)
        self.fullscreen_button = QPushButton("全屏")
        self.fullscreen_button.clicked.connect(self._toggle_fullscreen)
        shortcuts.addWidget(select_visual)
        shortcuts.addWidget(select_attention)
        shortcuts.addWidget(select_all)
        shortcuts.addWidget(clear)
        shortcuts.addWidget(self.impedance_button)
        shortcuts.addWidget(self.auto_refresh_checkbox)
        shortcuts.addWidget(self.fullscreen_button)
        shortcuts.addStretch(1)
        root.addLayout(shortcuts)

        impedance_row = self.impedance_row = QHBoxLayout()
        self.impedance_status = QLabel("阻抗: 未检测")
        self.impedance_status.setStyleSheet("color:#475467;")
        self.impedance_progress = QProgressBar()
        self.impedance_progress.setRange(0, 100)
        self.impedance_progress.setValue(0)
        self.impedance_progress.setFixedWidth(180)
        self.impedance_progress.setVisible(False)
        impedance_legend = QLabel("白=∞/未接触  黄=偏高  绿=最佳")
        impedance_legend.setStyleSheet("color:#667085;")
        impedance_row.addWidget(self.impedance_status)
        impedance_row.addWidget(self.impedance_progress)
        impedance_row.addStretch(1)
        impedance_row.addWidget(impedance_legend)
        root.addLayout(impedance_row)

        actions = self.actions_layout = QHBoxLayout()
        actions.addStretch(1)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        self.apply_selection = QPushButton("确认选择")
        self.apply_selection.setDefault(True)
        self.apply_selection.clicked.connect(self.accept)
        actions.addWidget(cancel)
        actions.addWidget(self.apply_selection)
        root.addLayout(actions)

        for button in self.map.buttons.values():
            button.toggled.connect(self._update_summary)
        self.map.set_selected(selected_channels)
        self._update_summary()
        self._dialog_buttons = (
            select_visual,
            select_attention,
            select_all,
            clear,
            self.impedance_button,
            self.fullscreen_button,
            cancel,
            self.apply_selection,
        )
        self._dialog_labels = (
            self.summary,
            self.impedance_status,
            impedance_legend,
        )
        self._apply_dialog_scale()
        if screen is not None:
            self.setWindowState(self.windowState() | Qt.WindowMaximized)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_dialog_scale()

    def _toggle_fullscreen(self):
        if self.isFullScreen():
            self.showMaximized()
            self.fullscreen_button.setText("全屏")
        else:
            self.showFullScreen()
            self.fullscreen_button.setText("退出全屏")

    def _apply_dialog_scale(self):
        if not hasattr(self, "_dialog_buttons") or not hasattr(self, "root_layout"):
            return
        scale = max(0.85, min(1.45, self.width() / 1300.0, self.height() / 900.0))
        if self._dialog_scale is not None and abs(scale - self._dialog_scale) < 0.015:
            return
        self._dialog_scale = scale

        font = QFont(self._base_dialog_font)
        font.setPointSizeF(max(9.0, self._base_dialog_font_size * scale))
        self.setFont(font)

        summary_font = QFont(font)
        summary_font.setPointSizeF(max(11.0, 13.0 * scale))
        summary_font.setBold(True)
        self.summary.setFont(summary_font)

        small_font = QFont(font)
        small_font.setPointSizeF(max(9.0, 10.0 * scale))
        for label in self._dialog_labels[1:]:
            label.setFont(small_font)

        margin_x = max(12, round(18 * scale))
        margin_y = max(8, round(14 * scale))
        self.root_layout.setContentsMargins(margin_x, margin_y, margin_x, margin_y)
        self.root_layout.setSpacing(max(6, round(10 * scale)))
        self.shortcuts_layout.setSpacing(max(5, round(8 * scale)))
        self.impedance_row.setSpacing(max(5, round(8 * scale)))
        self.actions_layout.setSpacing(max(5, round(8 * scale)))

        padding_y = max(3, round(5 * scale))
        padding_x = max(6, round(10 * scale))
        for button in self._dialog_buttons:
            button.setStyleSheet(f"padding:{padding_y}px {padding_x}px;")
        self.impedance_progress.setFixedWidth(max(160, round(220 * scale)))

    def selected_channels(self):
        return self.map.selected_channels()

    def accept(self):
        if self._impedance_thread is not None:
            QMessageBox.information(self, "阻抗检测中", "请等待阻抗检测完成。")
            return
        self._refresh_timer.stop()
        self.auto_refresh_checkbox.setChecked(False)
        super().accept()

    def reject(self):
        if self._impedance_thread is not None:
            QMessageBox.information(self, "阻抗检测中", "请等待阻抗检测完成。")
            return
        self._refresh_timer.stop()
        self.auto_refresh_checkbox.setChecked(False)
        super().reject()

    def _start_impedance_check(self):
        if self._impedance_thread is not None:
            return
        self.impedance_button.setEnabled(False)
        self.impedance_progress.setValue(0)
        self.impedance_progress.setVisible(True)
        self.impedance_status.setText("阻抗: 正在检测...")
        self.map.set_impedances({channel: np.nan for channel in CHANNELS_64})

        try:
            from eego_record import EegoImpedanceReader

            self.impedance_status.setText("阻抗: 正在连接 eego...")
            reader = EegoImpedanceReader(reference_channels=None)
        except Exception as exc:
            self._impedance_failed(str(exc))
            self.impedance_button.setEnabled(True)
            self._impedance_worker = None
            self._impedance_thread = None
            return

        self._impedance_thread = QThread(self)
        self._impedance_worker = ImpedanceCheckWorker(reader)
        self._impedance_worker.moveToThread(self._impedance_thread)
        self._impedance_thread.started.connect(self._impedance_worker.run)
        self._impedance_worker.progress_changed.connect(
            self._update_impedance_progress
        )
        self._impedance_worker.finished.connect(self._apply_impedance_result)
        self._impedance_worker.failed.connect(self._impedance_failed)
        self._impedance_worker.finished.connect(self._impedance_thread.quit)
        self._impedance_worker.failed.connect(self._impedance_thread.quit)
        self._impedance_thread.finished.connect(
            self._impedance_worker.deleteLater
        )
        self._impedance_thread.finished.connect(self._impedance_thread.deleteLater)
        self._impedance_thread.finished.connect(self._impedance_finished)
        self._impedance_thread.start()

    def _update_impedance_progress(self, message, progress):
        self.impedance_status.setText(f"阻抗: {message}")
        self.impedance_progress.setValue(int(progress))

    def _apply_impedance_result(self, result):
        try:
            reference_names = list(result.get("reference_channel_names", []))
            values = np.asarray(result.get("values", []), dtype=np.float64)
            indices = resolve_channel_indices(reference_names, CHANNELS_64)
            impedances = {
                channel: values[index]
                for channel, index in zip(CHANNELS_64, indices)
                if index < values.size
            }
            if len(impedances) != len(CHANNELS_64):
                raise RuntimeError("阻抗数据列数不足，无法覆盖 64 个电极。")
            self.map.set_impedances(impedances)
            valid = [
                value
                for value in impedances.values()
                if np.isfinite(value) and value < IMPEDANCE_OPEN_OHM
            ]
            good_count = sum(value <= IMPEDANCE_GOOD_OHM for value in valid)
            self.impedance_status.setText(
                f"阻抗: 已检测 {len(valid)}/64，良好 {good_count}/64"
            )
            self.impedance_progress.setValue(100)
        except Exception as exc:
            self._impedance_failed(str(exc))

    def _impedance_failed(self, message):
        self.impedance_status.setText("阻抗: 检测失败")
        QMessageBox.warning(self, "阻抗检测失败", message)

    def _impedance_finished(self):
        self.impedance_button.setEnabled(True)
        self._impedance_worker = None
        self._impedance_thread = None
        # 自动刷新期间 EEG 采集被暂停；阻抗完成后尝试恢复采集线程。
        if self._viewer is not None:
            self._viewer._resume_acquisition_after_impedance()
        if self.auto_refresh_checkbox.isChecked() and self._refresh_timer is not None:
            self._refresh_timer.start()

    def _on_auto_refresh_toggled(self, checked):
        if checked:
            self._auto_refresh_tick()
        elif self._refresh_timer is not None:
            self._refresh_timer.stop()

    def _auto_refresh_tick(self):
        if not self.auto_refresh_checkbox.isChecked():
            return
        if self._impedance_thread is not None:
            return
        # 自动刷新期间暂停 EEG 采集，避免独占式阻抗流与 EEG 采集互相干扰。
        if self._viewer is not None:
            self._viewer._pause_acquisition_for_impedance()
        self._start_impedance_check()

    def _update_summary(self):
        selected = self.map.selected_channels()
        self.summary.setText(f"已选择 {len(selected)} 个电极")
        self.apply_selection.setEnabled(bool(selected))


class SelectionPage(QWidget):
    def __init__(self, on_start):
        super().__init__()
        self.on_start = on_start
        self.selected_channels = list(SSVEP_CHANNELS)
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(14)

        title = QLabel("实验设置")
        title.setFont(QFont("Microsoft YaHei", 18, QFont.Weight.Bold))
        root.addWidget(title)

        self.readiness = QLabel()
        self.readiness.setFont(QFont("Microsoft YaHei", 10))
        root.addWidget(self.readiness)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        root.addWidget(line)

        channel_title = QLabel("通道与分析")
        channel_title.setFont(QFont("Microsoft YaHei", 11, QFont.Weight.Bold))
        root.addWidget(channel_title)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("常用方案"))
        self.preset_group = QButtonGroup(self)
        self.preset_group.setExclusive(True)
        self.preset_buttons = {}
        presets = [
            ("枕区 SSVEP", SSVEP_CHANNELS),
            ("中央区 MI", MI_CHANNELS),
            ("Fpz 专注度", ["FPZ"]),
            ("全通道", CHANNELS_64),
        ]
        for name, channels in presets:
            button = QPushButton(name)
            button.setCheckable(True)
            button.setMinimumHeight(34)
            button.clicked.connect(
                lambda checked, selected=list(channels): self._apply_preset(selected)
            )
            self.preset_group.addButton(button)
            self.preset_buttons[name] = button
            preset_row.addWidget(button)
        preset_row.addStretch(1)
        root.addLayout(preset_row)

        channel_row = QHBoxLayout()
        self.channel_summary = QLabel()
        self.channel_summary.setMinimumHeight(42)
        self.channel_summary.setMinimumWidth(0)
        self.channel_summary.setWordWrap(True)
        self.channel_summary.setToolTip("")
        choose_channels = QPushButton("选择 EEG 电极")
        choose_channels.setMinimumHeight(36)
        choose_channels.clicked.connect(self._open_channel_selector)
        channel_row.addWidget(self.channel_summary)
        channel_row.addStretch(1)
        channel_row.addWidget(choose_channels)
        root.addLayout(channel_row)

        self.analysis_summary = QLabel()
        self.analysis_summary.setMinimumWidth(0)
        self.analysis_summary.setMinimumHeight(40)
        self.analysis_summary.setWordWrap(True)
        root.addWidget(self.analysis_summary)

        parameter_line = QFrame()
        parameter_line.setFrameShape(QFrame.Shape.HLine)
        root.addWidget(parameter_line)

        parameter_title = QLabel("采集参数")
        parameter_title.setFont(QFont("Microsoft YaHei", 11, QFont.Weight.Bold))
        root.addWidget(parameter_title)

        controls = QBoxLayout(QBoxLayout.TopToBottom)
        self.controls = controls
        self.settings_controls = QBoxLayout(QBoxLayout.LeftToRight)
        self.action_controls = QHBoxLayout()
        self.srate = QSpinBox()
        self.srate.setRange(128, 5000)
        self.srate.setValue(1000)
        self.srate.setSingleStep(128)
        self.srate.setSuffix(" Hz")
        self.srate.setFixedWidth(140)

        self.range_box = QComboBox()
        self.range_box.addItem("±1 V", 1.0)
        self.range_box.addItem("±0.75 V", 0.75)
        self.range_box.addItem("±0.15 V", 0.15)
        self.range_box.setFixedWidth(120)

        source_label = QLabel("数据来源")
        self.source_mode = QComboBox()
        self.source_mode.addItem("连接 eego64", False)
        self.source_mode.addItem("模拟数据", True)
        self.source_mode.setFixedWidth(180)
        self.source_mode.setToolTip(
            "选择连接 eego64 放大器，或使用本地模拟 EEG 数据进行测试"
        )
        self.source_mode.currentIndexChanged.connect(
            lambda _index: self._update_readiness()
        )

        mode_label = QLabel("运行模式")
        self.mode_box = QComboBox()
        self.mode_box.addItem("在线识别", False)
        self.mode_box.addItem("离线采集", True)
        self.mode_box.setFixedWidth(180)
        self.mode_box.setToolTip(
            "在线识别：采集+记录+实时算法反馈；"
            "离线采集：只采集记录与范式标签，不运行算法"
        )
        self.mode_box.currentIndexChanged.connect(
            lambda _index: self._update_readiness()
        )

        # 在线识别算法选择（2026-08-13 决策：用户可自选；默认 scca
        # 保持仓库历史默认值，e2495a1 / c3a5eb3 / e5658bd commit 都是 scca）
        # 离线模式下隐藏——离线不运行算法，选项无意义
        algo_label = QLabel("识别算法")
        self.algorithm_box = QComboBox()
        self.algorithm_box.addItem("SCCA（标准 CCA）", "scca")
        self.algorithm_box.addItem("FBSCCA（滤波器组 CCA）", "fbscca")
        self.algorithm_box.addItem("HARMONIC_POWER（谐波功率）", "harmonic_power")
        self.algorithm_box.setFixedWidth(180)
        self.algorithm_box.setToolTip(
            "在线识别时使用的 SSVEP 识别算法；"
            "默认 SCCA 与仓库历史一致；FBSCCA 对谐波更鲁棒；"
            "HARMONIC_POWER 是无 MetaBCI 时的回退方案"
        )

        self.start_button = QPushButton("开始")
        self.start_button.setMinimumHeight(40)
        self.start_button.clicked.connect(self._start)

        self.settings_controls.addWidget(QLabel("采样率"))
        self.settings_controls.addWidget(self.srate)
        self.settings_controls.addWidget(QLabel("参考量程"))
        self.settings_controls.addWidget(self.range_box)
        self.settings_controls.addStretch(1)
        self.action_controls.addWidget(source_label)
        self.action_controls.addWidget(self.source_mode)
        self.action_controls.addWidget(mode_label)
        self.action_controls.addWidget(self.mode_box)
        self.action_controls.addWidget(algo_label)
        self.action_controls.addWidget(self.algorithm_box)
        self.action_controls.addStretch(1)
        self.action_controls.addWidget(self.start_button)

        # 离线模式下隐藏算法选择（离线不运行算法）
        self.mode_box.currentIndexChanged.connect(self._on_mode_changed)
        self._on_mode_changed(self.mode_box.currentIndex())

        controls.addLayout(self.settings_controls)
        controls.addLayout(self.action_controls)
        root.addLayout(controls)
        root.addStretch(1)

        self._update_channel_summary()
        self._update_readiness()

    def _apply_preset(self, channels):
        self.selected_channels = list(channels)
        self._update_channel_summary()

    def _open_channel_selector(self):
        dialog = ChannelSelectionDialog(self.selected_channels, self)
        if dialog.exec_() == QDialog.Accepted:
            self.selected_channels = dialog.selected_channels()
            self._update_channel_summary()

    def _update_channel_summary(self):
        selected = self.selected_channels
        selected_set = set(selected)
        if selected == SSVEP_CHANNELS:
            preset = "枕区 SSVEP"
        elif selected == MI_CHANNELS:
            preset = "中央区 MI"
        elif selected == ["FPZ"]:
            preset = "Fpz 专注度"
        elif selected_set == set(CHANNELS_64):
            preset = "全通道"
        else:
            preset = "自定义方案"

        self.preset_group.setExclusive(False)
        for name, button in self.preset_buttons.items():
            button.setChecked(name == preset)
        self.preset_group.setExclusive(True)

        preview = "、".join(selected[:7])
        if len(selected) > 7:
            preview += "..."
        self.channel_summary.setText(
            f"通道方案：{preset} · {len(selected)} 个电极\n"
            f"{preview or '尚未选择电极'}"
        )
        self.channel_summary.setToolTip("、".join(selected))

        ssvep_count = len(set(selected).intersection(SSVEP_CHANNELS))
        ssvep_state = (
            f"已启用（{ssvep_count} 个枕区通道）"
            if ssvep_count
            else "未启用"
        )
        attention_state = "已启用" if "FPZ" in selected else "未启用（需要 FPZ）"
        self.analysis_summary.setText(
            f"分析准备　SSVEP：{ssvep_state}　　专注度：{attention_state}"
        )
        self.analysis_summary.setStyleSheet("color:#475467;")

        self.start_button.setEnabled(bool(selected))
        self._update_readiness()

    def _on_mode_changed(self, index):
        # 离线模式（data=True）下隐藏算法选择——离线不运行算法。
        # 注意：这里只隐藏/显示，不重置 currentIndex；用户切回在线模式后，
        # 算法选择应保持切离线前的状态（Spec 6 / S4 2026-08-13 决策）。
        offline = bool(self.mode_box.itemData(index))
        self.algorithm_box.setVisible(not offline)

    def _update_readiness(self):
        if not self.selected_channels:
            self.readiness.setText("尚未就绪 · 请选择 EEG 电极")
            self.readiness.setStyleSheet("color:#b42318;")
            return
        mode = "模拟数据" if self.source_mode.currentData() else "eego64"
        self.readiness.setText(
            f"准备就绪 · {mode} · {len(self.selected_channels)} 通道"
        )
        self.readiness.setStyleSheet("color:#18794e;")

    def _start(self):
        channels = self.selected_channels
        if not channels:
            QMessageBox.warning(self, "请选择电极", "至少选择一个电极后再开始。")
            return
        selected = set(channels)
        self.on_start(
            channels=channels,
            mask_names=build_reference_mask_names(selected),
            sampling_rate=self.srate.value(),
            reference_range=float(self.range_box.currentData()),
            simulate=bool(self.source_mode.currentData()),
            offline=bool(self.mode_box.currentData()),
            start_recording=False,
            algorithm_backend=str(self.algorithm_box.currentData() or DEFAULT_BACKEND),
        )


class EegoSource:
    def __init__(self, channels, mask_names, sampling_rate, reference_range):
        from eego_record import EegoDriver

        self.channels = list(channels)
        self.sampling_rate = sampling_rate
        self.driver = EegoDriver(
            sampling_rate=sampling_rate,
            # Read all physical Ref inputs so placeholder ref_N indices remain
            # available for validated CA-208 positional mapping before slicing.
            reference_channels=None,
            reference_range=reference_range,
            bipolar_channels=[],
            buffer_size=max(sampling_rate * 10, 4096),
        )
        self.channel_indices = self._resolve_channel_indices()

    def _resolve_channel_indices(self):
        # 严格名校验 + ref_N 占位名位置回退，逻辑统一在 eego_source
        return resolve_channel_indices(
            self.driver.reference_channel_names, self.channels
        )

    def read(self):
        eeg_data, _ = self.driver.get_data()
        if eeg_data is None or eeg_data.shape[0] == 0:
            return None
        if eeg_data.shape[1] <= max(self.channel_indices):
            raise RuntimeError("设备数据列数少于已验证的 EEG 通道映射")
        return eeg_data[:, self.channel_indices] * 1e6

    def close(self):
        self.driver.close()


class ImpedanceCheckWorker(QObject):
    progress_changed = pyqtSignal(str, int)
    finished = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, reader, duration_seconds=2.0, poll_interval=0.05):
        super().__init__()
        self.reader = reader
        self.duration_seconds = float(duration_seconds)
        self.poll_interval = float(poll_interval)

    @pyqtSlot()
    def run(self):
        reader = self.reader
        self.reader = None
        try:
            self.progress_changed.emit("正在读取阻抗...", 0)
            reference_names = list(reader.reference_channel_names)
            chunks = []
            started = time.perf_counter()
            while time.perf_counter() - started < self.duration_seconds:
                data = reader.get_data()
                if data is not None and data.size:
                    chunks.append(data)
                elapsed = time.perf_counter() - started
                progress = min(100, int(100 * elapsed / self.duration_seconds))
                self.progress_changed.emit("正在读取阻抗...", progress)
                time.sleep(self.poll_interval)

            if not chunks:
                raise RuntimeError(
                    "未读取到阻抗数据，请确认放大器已连接且没有正在运行 EEG 采集。"
                )

            data = np.vstack(chunks)
            values = self._geometric_mean(data)
            self.finished.emit(
                {
                    "reference_channel_names": reference_names,
                    "values": values,
                }
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            if reader is not None:
                reader.close()

    @staticmethod
    def _geometric_mean(data):
        data = np.asarray(data, dtype=np.float64)
        result = np.full(data.shape[1], np.nan, dtype=np.float64)
        for column in range(data.shape[1]):
            values = data[:, column]
            values = values[np.isfinite(values) & (values >= 0.0)]
            if values.size:
                result[column] = float(
                    np.exp(np.mean(np.log(values + 1e-3))) - 1e-3
                )
        return result


class SimulatedSource:
    def __init__(self, channels, sampling_rate):
        self.channels = list(channels)
        self.sampling_rate = int(sampling_rate)
        self.phase = 0
        self.last_read_time = time.perf_counter()
        self.pending_samples = 0.0
        self.rng = np.random.default_rng()
        channel_count = len(self.channels)

        self.alpha_frequency = self.rng.uniform(8.0, 12.5, channel_count)
        self.theta_frequency = self.rng.uniform(4.0, 7.5, channel_count)
        self.slow_frequency = self.rng.uniform(0.05, 0.35, channel_count)
        self.alpha_amplitude = self.rng.uniform(7.0, 18.0, channel_count)
        self.theta_amplitude = self.rng.uniform(3.0, 10.0, channel_count)
        self.slow_amplitude = self.rng.uniform(30.0, 100.0, channel_count)
        self.alpha_phase = self.rng.uniform(0.0, 2.0 * math.pi, channel_count)
        self.theta_phase = self.rng.uniform(0.0, 2.0 * math.pi, channel_count)
        self.slow_phase = self.rng.uniform(0.0, 2.0 * math.pi, channel_count)
        self.mains_amplitude = self.rng.uniform(1.0, 5.0, channel_count)
        self.mains_phase = self.rng.uniform(0.0, 2.0 * math.pi, channel_count)

        self.common_drift = 0.0
        self.channel_drift = np.zeros(channel_count, dtype=np.float64)
        self.colored_noise = np.zeros(channel_count, dtype=np.float64)
        self.artifact = np.zeros(channel_count, dtype=np.float64)
        self.common_decay = math.exp(-1.0 / (8.0 * self.sampling_rate))
        self.drift_decay = math.exp(-1.0 / (5.0 * self.sampling_rate))
        self.noise_decay = math.exp(-1.0 / (0.025 * self.sampling_rate))
        self.artifact_decay = math.exp(-1.0 / (0.18 * self.sampling_rate))

    def read(self):
        now = time.perf_counter()
        elapsed = max(0.0, now - self.last_read_time)
        self.last_read_time = now
        self.pending_samples += elapsed * self.sampling_rate
        n_samples = int(self.pending_samples)
        if n_samples <= 0:
            return None
        self.pending_samples -= n_samples
        t = (np.arange(n_samples) + self.phase) / self.sampling_rate
        time_column = t[:, np.newaxis]
        signal = (
            self.alpha_amplitude
            * np.sin(
                2.0 * math.pi * time_column * self.alpha_frequency
                + self.alpha_phase
            )
            + self.theta_amplitude
            * np.sin(
                2.0 * math.pi * time_column * self.theta_frequency
                + self.theta_phase
            )
            + self.slow_amplitude
            * np.sin(
                2.0 * math.pi * time_column * self.slow_frequency
                + self.slow_phase
            )
            + self.mains_amplitude
            * np.sin(
                2.0 * math.pi * 50.0 * time_column
                + self.mains_phase
            )
        )

        irregular = np.empty_like(signal)
        channel_count = len(self.channels)
        for sample_index in range(n_samples):
            self.common_drift = (
                self.common_decay * self.common_drift
                + self.rng.normal(0.0, 15.0 * math.sqrt(1.0 - self.common_decay ** 2))
            )
            self.channel_drift = (
                self.drift_decay * self.channel_drift
                + self.rng.normal(
                    0.0,
                    45.0 * math.sqrt(1.0 - self.drift_decay ** 2),
                    channel_count,
                )
            )
            self.colored_noise = (
                self.noise_decay * self.colored_noise
                + self.rng.normal(
                    0.0,
                    5.0 * math.sqrt(1.0 - self.noise_decay ** 2),
                    channel_count,
                )
            )
            self.artifact *= self.artifact_decay
            if channel_count and self.rng.random() < 0.8 / self.sampling_rate:
                artifact_channel = int(self.rng.integers(channel_count))
                self.artifact[artifact_channel] += self.rng.choice((-1.0, 1.0)) * (
                    self.rng.uniform(220.0, 420.0)
                )
            irregular[sample_index] = (
                self.common_drift
                + self.channel_drift
                + self.colored_noise
                + self.artifact
            )

        self.phase += n_samples
        return signal + irregular

    def close(self):
        return None


class AcquisitionWorker(QObject):
    """Read an EEG source outside the Qt UI thread."""

    data_ready = pyqtSignal(object)
    status_changed = pyqtSignal(str)
    started = pyqtSignal()
    failed = pyqtSignal(str)
    stopped = pyqtSignal()

    def __init__(self, source_type, source_args, status_text, poll_interval_ms=15):
        super().__init__()
        self.source_type = source_type
        self.source_args = source_args
        self.status_text = status_text
        self.poll_interval_ms = poll_interval_ms
        self.source = None
        self.poll_timer = None
        self.running = False
        self.waiting_since = None
        self.waiting_reported = False

    @pyqtSlot()
    def start(self):
        try:
            self.source = self.source_type(*self.source_args)
        except Exception as exc:
            self.failed.emit(f"EEG 数据源启动失败: {exc}")
            self.stopped.emit()
            return

        self.running = True
        self.poll_timer = QTimer(self)
        self.poll_timer.timeout.connect(self._read_once)
        self.poll_timer.start(self.poll_interval_ms)
        self.status_changed.emit(self.status_text)
        self.started.emit()

    @pyqtSlot()
    def stop(self):
        self.running = False
        if self.poll_timer is not None:
            self.poll_timer.stop()
            self.poll_timer.deleteLater()
            self.poll_timer = None
        if self.source is not None:
            try:
                self.source.close()
            except Exception:
                pass
            self.source = None
        self.stopped.emit()

    @pyqtSlot()
    def _read_once(self):
        if not self.running or self.source is None:
            return

        try:
            data = self.source.read()
        except Exception as exc:
            self.failed.emit(f"EEG 数据读取失败: {exc}")
            self.stop()
            return

        if data is None:
            if self.waiting_since is None:
                self.waiting_since = time.monotonic()
            elif not self.waiting_reported and time.monotonic() - self.waiting_since >= 1.5:
                self.status_changed.emit("正在等待 EEG 数据...")
                self.waiting_reported = True
            return

        if self.waiting_reported:
            self.status_changed.emit(self.status_text)
        self.waiting_since = None
        self.waiting_reported = False
        self.data_ready.emit(data)


class ParadigmDataTap:
    """宿主模式下给第4章范式窗口供数的数据分接。

    viewer 采集 chunk 经 AcquisitionWorker.data_ready 推入（push），
    范式窗口按自己的节奏 read() 取走；列重排到范式要求的通道顺序。
    分接只复制数据，不影响 viewer 的显示 / 记录 / 分析。
    """

    def __init__(self, source_channels, target_channels, sampling_rate):
        normalized = [str(c).strip().upper() for c in source_channels]
        self.indices = [
            normalized.index(str(c).strip().upper()) for c in target_channels
        ]
        self.pending = deque()
        self.pending_samples = 0
        # 范式窗口未启动或卡顿时丢弃最旧数据，防止内存积压
        self.max_samples = max(int(sampling_rate) * 4, 4096)
        # push 在采集 worker 线程执行（pyqtSignal 对非 QObject 接收者等同
        # DirectConnection），read 由范式窗口定时器在主线程执行，必须加锁
        self._lock = threading.Lock()

    def push(self, data):
        arr = np.asarray(data)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] <= max(self.indices):
            return
        chunk = arr[:, self.indices]
        with self._lock:
            self.pending.append(chunk)
            self.pending_samples += chunk.shape[0]
            while self.pending_samples > self.max_samples and self.pending:
                dropped = self.pending.popleft()
                self.pending_samples -= dropped.shape[0]

    def read(self):
        with self._lock:
            if not self.pending:
                return None
            chunks = list(self.pending)
            self.pending.clear()
            self.pending_samples = 0
        if len(chunks) == 1:
            return chunks[0]
        return np.concatenate(chunks, axis=0)

    def discard_pending(self):
        """丢弃尚未读取的数据，用于在刺激开始时清除 cue 段样本。"""
        with self._lock:
            self.pending.clear()
            self.pending_samples = 0


class SignalQualityMonitor:
    def __init__(self, channels, sampling_rate):
        self.channels = list(channels)
        self.sampling_rate = int(sampling_rate)
        self.window_samples = max(8, self.sampling_rate * 2)
        self.update_samples = max(8, self.sampling_rate)
        self.buffer = np.empty((0, len(channels)), dtype=np.float64)
        self.samples_since_update = 0

    def update(self, data):
        data = np.asarray(data, dtype=np.float64)
        if (
            data.ndim != 2
            or data.shape[0] == 0
            or data.shape[1] < len(self.channels)
        ):
            return None
        data = data[:, :len(self.channels)]
        self.buffer = np.concatenate((self.buffer, data), axis=0)[-self.window_samples:]
        self.samples_since_update += data.shape[0]
        if (
            self.buffer.shape[0] < self.update_samples
            or self.samples_since_update < self.update_samples
        ):
            return None
        self.samples_since_update = 0

        problems = []
        for index, channel in enumerate(self.channels):
            signal = self.buffer[:, index]
            finite = signal[np.isfinite(signal)]
            if finite.size < signal.size * 0.98:
                problems.append((channel, "数据无效"))
                continue
            peak_to_peak = float(np.ptp(finite))
            standard_deviation = float(np.std(finite))
            if standard_deviation < 0.5:
                problems.append((channel, "信号平直"))
            elif peak_to_peak > 300.0:
                problems.append((channel, "振幅过大"))

        bad_count = len(problems)
        total = len(self.channels)
        if bad_count == 0:
            state = "良好"
            color = "#18794e"
        elif bad_count <= max(1, total // 4):
            state = "注意"
            color = "#9a6700"
        else:
            state = "较差"
            color = "#b42318"
        detail = "；".join(f"{name}: {reason}" for name, reason in problems)
        return state, color, total - bad_count, total, detail


class EEGDisplayFilter:
    """Streaming display filter; raw recording data remains unchanged."""

    def __init__(self, sampling_rate, channel_count, settings=None):
        self.sampling_rate = float(sampling_rate)
        self.channel_count = int(channel_count)
        self.settings = dict(DEFAULT_DISPLAY_FILTER_SETTINGS)
        if settings is not None:
            self.settings.update(settings)
        self.car_enabled = bool(self.settings["car_enabled"])
        self.sos = None
        self.zi = None
        if butter is None or self.sampling_rate < 16:
            return

        nyquist = self.sampling_rate / 2.0
        sections = []
        notch_frequencies = {
            "none": (),
            "50": (50.0,),
            "60": (60.0,),
            "50_100": (50.0, 100.0),
            "60_120": (60.0, 120.0),
        }.get(str(self.settings["notch_mode"]), ())
        for frequency in notch_frequencies:
            if frequency < nyquist - 1.0:
                notch_b, notch_a = iirnotch(
                    frequency,
                    30.0,
                    fs=self.sampling_rate,
                )
                sections.append(tf2sos(notch_b, notch_a))

        highpass = (
            float(self.settings["highpass_hz"])
            if self.settings["highpass_enabled"]
            else None
        )
        lowpass = (
            min(float(self.settings["lowpass_hz"]), nyquist - 1.0)
            if self.settings["lowpass_enabled"]
            else None
        )
        order = int(self.settings["order"])
        if highpass is not None and lowpass is not None and highpass < lowpass:
            sections.append(
                butter(
                    order,
                    [highpass, lowpass],
                    btype="bandpass",
                    fs=self.sampling_rate,
                    output="sos",
                )
            )
        elif highpass is not None and highpass < nyquist - 1.0:
            sections.append(
                butter(
                    order,
                    highpass,
                    btype="highpass",
                    fs=self.sampling_rate,
                    output="sos",
                )
            )
        elif lowpass is not None and lowpass > 0:
            sections.append(
                butter(
                    order,
                    lowpass,
                    btype="lowpass",
                    fs=self.sampling_rate,
                    output="sos",
                )
            )
        if sections:
            self.sos = np.vstack(sections)

    def apply(self, data):
        samples = np.asarray(data, dtype=np.float64)
        if samples.ndim != 2 or samples.shape[0] == 0:
            return samples

        display_samples = samples
        if self.car_enabled and self.channel_count > 1:
            display_samples = display_samples - np.mean(
                display_samples, axis=1, keepdims=True
            )
        if self.sos is None:
            return display_samples
        if self.zi is None:
            base_zi = sosfilt_zi(self.sos)
            self.zi = (
                base_zi[:, :, np.newaxis]
                * display_samples[0][np.newaxis, np.newaxis, :]
            )
        filtered, self.zi = sosfilt(
            self.sos,
            display_samples,
            axis=0,
            zi=self.zi,
        )
        return filtered


class DisplayFilterDialog(QDialog):
    def __init__(self, settings, sampling_rate, parent=None):
        super().__init__(parent)
        self.setWindowTitle("波形滤波设置")
        self.setMinimumWidth(430)
        self.sampling_rate = float(sampling_rate)
        current = dict(DEFAULT_DISPLAY_FILTER_SETTINGS)
        current.update(settings)

        root = QVBoxLayout(self)
        description = QLabel(
            "这些设置只影响实时波形显示，eeg.csv 始终保存原始数据。"
        )
        description.setWordWrap(True)
        root.addWidget(description)

        self.enabled_check = QCheckBox("启用显示滤波")
        self.enabled_check.setChecked(bool(current["enabled"]))
        root.addWidget(self.enabled_check)

        grid = QGridLayout()
        self.highpass_check = QCheckBox("高通")
        self.highpass_check.setChecked(bool(current["highpass_enabled"]))
        self.highpass_spin = QDoubleSpinBox()
        self.highpass_spin.setRange(0.1, max(0.2, self.sampling_rate / 2.0 - 1.0))
        self.highpass_spin.setDecimals(1)
        self.highpass_spin.setSingleStep(0.5)
        self.highpass_spin.setSuffix(" Hz")
        self.highpass_spin.setValue(float(current["highpass_hz"]))
        grid.addWidget(self.highpass_check, 0, 0)
        grid.addWidget(self.highpass_spin, 0, 1)

        self.lowpass_check = QCheckBox("低通")
        self.lowpass_check.setChecked(bool(current["lowpass_enabled"]))
        self.lowpass_spin = QDoubleSpinBox()
        self.lowpass_spin.setRange(1.0, max(1.0, self.sampling_rate / 2.0 - 1.0))
        self.lowpass_spin.setDecimals(1)
        self.lowpass_spin.setSingleStep(1.0)
        self.lowpass_spin.setSuffix(" Hz")
        self.lowpass_spin.setValue(float(current["lowpass_hz"]))
        grid.addWidget(self.lowpass_check, 1, 0)
        grid.addWidget(self.lowpass_spin, 1, 1)

        grid.addWidget(QLabel("工频陷波"), 2, 0)
        self.notch_box = QComboBox()
        self.notch_box.addItem("关闭", "none")
        self.notch_box.addItem("50 Hz", "50")
        self.notch_box.addItem("60 Hz", "60")
        self.notch_box.addItem("50 + 100 Hz", "50_100")
        self.notch_box.addItem("60 + 120 Hz", "60_120")
        notch_index = self.notch_box.findData(str(current["notch_mode"]))
        self.notch_box.setCurrentIndex(max(0, notch_index))
        grid.addWidget(self.notch_box, 2, 1)

        grid.addWidget(QLabel("滤波阶数"), 3, 0)
        self.order_box = QComboBox()
        for order in (2, 4, 6):
            self.order_box.addItem(str(order), order)
        order_index = self.order_box.findData(int(current["order"]))
        self.order_box.setCurrentIndex(max(0, order_index))
        grid.addWidget(self.order_box, 3, 1)

        self.car_check = QCheckBox("通道平均重参考（CAR）")
        self.car_check.setChecked(bool(current["car_enabled"]))
        grid.addWidget(self.car_check, 4, 0, 1, 2)
        root.addLayout(grid)

        self.preview_label = QLabel()
        self.preview_label.setStyleSheet("color:#475467;")
        root.addWidget(self.preview_label)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.button(QDialogButtonBox.Ok).setText("应用")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.enabled_check.toggled.connect(self._update_control_states)
        self.highpass_check.toggled.connect(self._update_control_states)
        self.lowpass_check.toggled.connect(self._update_control_states)
        self.highpass_spin.valueChanged.connect(self._update_preview)
        self.lowpass_spin.valueChanged.connect(self._update_preview)
        self.notch_box.currentIndexChanged.connect(self._update_preview)
        self.car_check.toggled.connect(self._update_preview)
        self._update_control_states()

    def _update_control_states(self):
        enabled = self.enabled_check.isChecked()
        for control in (
            self.highpass_check,
            self.lowpass_check,
            self.notch_box,
            self.order_box,
            self.car_check,
        ):
            control.setEnabled(enabled)
        self.highpass_spin.setEnabled(enabled and self.highpass_check.isChecked())
        self.lowpass_spin.setEnabled(enabled and self.lowpass_check.isChecked())
        self._update_preview()

    def _update_preview(self):
        if not self.enabled_check.isChecked():
            self.preview_label.setText("当前选择：原始波形显示")
            return
        parts = []
        if self.highpass_check.isChecked():
            parts.append(f"高通 {self.highpass_spin.value():g} Hz")
        if self.lowpass_check.isChecked():
            parts.append(f"低通 {self.lowpass_spin.value():g} Hz")
        if self.notch_box.currentData() != "none":
            parts.append(f"陷波 {self.notch_box.currentText()}")
        if self.car_check.isChecked():
            parts.append("CAR")
        self.preview_label.setText(
            "当前选择：" + (" · ".join(parts) if parts else "无数字滤波")
        )

    def _validate_and_accept(self):
        if (
            self.enabled_check.isChecked()
            and self.highpass_check.isChecked()
            and self.lowpass_check.isChecked()
            and self.highpass_spin.value() >= self.lowpass_spin.value()
        ):
            QMessageBox.warning(
                self,
                "滤波参数无效",
                "高通截止频率必须低于低通截止频率。",
            )
            return
        self.accept()

    def selected_settings(self):
        return {
            "enabled": self.enabled_check.isChecked(),
            "highpass_enabled": self.highpass_check.isChecked(),
            "highpass_hz": self.highpass_spin.value(),
            "lowpass_enabled": self.lowpass_check.isChecked(),
            "lowpass_hz": self.lowpass_spin.value(),
            "notch_mode": self.notch_box.currentData(),
            "car_enabled": self.car_check.isChecked(),
            "order": int(self.order_box.currentData()),
        }


class AnalysisSignals(QObject):
    results_ready = pyqtSignal(object)


class OnlineAnalysisWorker:
    def __init__(
        self,
        quality_monitor,
        attention_estimator,
        attention_channel_index,
        ssvep_analyzer,
        ssvep_channel_indices,
        ssvep_active_getter=None,
    ):
        self.quality_monitor = quality_monitor
        self.attention_estimator = attention_estimator
        self.attention_channel_index = attention_channel_index
        self.ssvep_analyzer = ssvep_analyzer
        self.ssvep_channel_indices = list(ssvep_channel_indices)
        self.ssvep_active_getter = ssvep_active_getter
        self.attention_chunks = []
        self.attention_samples = 0
        self.attention_update_samples = (
            max(1, int(attention_estimator.sampling_rate * 0.25))
            if attention_estimator is not None
            else 0
        )
        self.signals = AnalysisSignals()
        self.data_queue = queue.Queue(maxsize=3)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(
            target=self._run,
            name="eego-online-analysis",
            daemon=True,
        )
        self.thread.start()

    def submit(self, data):
        if self.stop_event.is_set():
            return
        try:
            self.data_queue.put_nowait(data)
            return
        except queue.Full:
            pass

        try:
            self.data_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.data_queue.put_nowait(data)
        except queue.Full:
            pass

    def stop(self):
        self.stop_event.set()
        try:
            self.data_queue.put_nowait(None)
        except queue.Full:
            try:
                self.data_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.data_queue.put_nowait(None)
            except queue.Full:
                pass
        self.thread.join(timeout=2.0)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                data = self.data_queue.get(timeout=0.2)
            except queue.Empty:
                continue
            if data is None:
                break

            chunks = [data]
            while True:
                try:
                    pending = self.data_queue.get_nowait()
                except queue.Empty:
                    break
                if pending is None:
                    self.stop_event.set()
                    break
                chunks.append(pending)
            if len(chunks) > 1:
                data = np.concatenate(chunks, axis=0)

            results = {}
            try:
                if self.quality_monitor is not None:
                    results["quality"] = self.quality_monitor.update(data)
                if (
                    self.attention_estimator is not None
                    and self.attention_channel_index is not None
                ):
                    samples = data[:, self.attention_channel_index]
                    self.attention_chunks.append(samples)
                    self.attention_samples += samples.size
                    if self.attention_samples >= self.attention_update_samples:
                        attention_data = np.concatenate(self.attention_chunks)
                        self.attention_chunks.clear()
                        self.attention_samples = 0
                        results["attention"] = self.attention_estimator.update(
                            attention_data
                        )
                if (
                    self.ssvep_analyzer is not None
                    and self.ssvep_channel_indices
                    and (
                        self.ssvep_active_getter is None
                        or self.ssvep_active_getter()
                    )
                ):
                    ssvep_data = data[:, self.ssvep_channel_indices]
                    results["ssvep"] = self.ssvep_analyzer.update(ssvep_data)
            except Exception as exc:
                results["error"] = str(exc)

            if not self.stop_event.is_set() and results:
                self.signals.results_ready.emit(results)


class WaveformCanvas(QWidget):
    channel_window_requested = pyqtSignal(int)
    zoom_requested = pyqtSignal(int)
    minimum_zoom = 0.5
    maximum_zoom = 2.0
    channel_colors = (
        "#49D17D",
        "#4CC9F0",
        "#F6C85F",
        "#F28E8E",
        "#A78BFA",
        "#60A5FA",
        "#F59E0B",
        "#2DD4BF",
        "#FB7185",
        "#C084FC",
        "#84CC16",
        "#E879F9",
        "#38BDF8",
        "#F97316",
        "#A3E635",
        "#F472B6",
    )

    def __init__(self):
        super().__init__()
        self.channels = []
        self.buffer = np.empty((0, 0), dtype=np.float64)
        self.setMinimumSize(600, 360)
        self.seconds = 5
        self.amplitude_uv = 100.0
        self.channel_offset = 0
        self.base_page_size = 16
        self.page_size = self.base_page_size
        self.zoom_factor = 1.0
        self.setToolTip(
            "通道较多时，可使用鼠标滚轮切换显示通道；"
            "按住 Ctrl 滚动可调节波形大小；"
            "较大波形允许跨越相邻通道并相互交错"
        )

    def configure(self, channels, sampling_rate):
        self.channels = channels
        self.sampling_rate = sampling_rate
        self.max_samples = int(
            self.seconds * sampling_rate / self.minimum_zoom
        )
        self.buffer = np.empty((0, len(channels)), dtype=np.float64)
        self.channel_offset = 0
        self.update()

    def set_seconds(self, seconds):
        self.seconds = int(seconds)
        if hasattr(self, "sampling_rate"):
            self.max_samples = int(
                self.seconds * self.sampling_rate / self.minimum_zoom
            )
            self.buffer = self.buffer[-self.max_samples:]
        self.update()

    def set_amplitude(self, amplitude_uv):
        self.amplitude_uv = float(amplitude_uv)
        self.update()

    def clear(self):
        self.buffer = np.empty((0, len(self.channels)), dtype=np.float64)
        self.update()

    def set_channel_offset(self, offset):
        max_offset = max(0, len(self.channels) - self.page_size)
        self.channel_offset = max(0, min(int(offset), max_offset))
        self.update()

    def adjust_zoom(self, step):
        multiplier = 1.25 if step < 0 else 0.8
        zoom = max(
            self.minimum_zoom,
            min(self.maximum_zoom, round(self.zoom_factor * multiplier, 3)),
        )
        if zoom == self.zoom_factor:
            return False
        self.zoom_factor = zoom
        self.page_size = max(
            8,
            min(32, round(self.base_page_size / self.zoom_factor)),
        )
        self.set_channel_offset(self.channel_offset)
        return True

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if not delta:
            event.ignore()
            return
        step = -1 if delta > 0 else 1
        if event.modifiers() & Qt.ControlModifier:
            self.zoom_requested.emit(step)
            event.accept()
            return
        if len(self.channels) > self.page_size:
            self.channel_window_requested.emit(step)
            event.accept()
            return
        event.ignore()

    def append(self, data):
        if data is None:
            return
        data = np.asarray(data, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] == 0:
            return
        if data.shape[1] < len(self.channels):
            return
        data = data[:, :len(self.channels)]
        self.buffer = np.concatenate((self.buffer, data), axis=0)[-self.max_samples:]
        self.update()

    def paintEvent(self, event):
        if not self.channels or self.buffer.size == 0:
            painter = QPainter(self)
            painter.fillRect(self.rect(), QColor("#101820"))
            painter.setPen(QColor("#e5e7eb"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "等待 EEG 数据...")
            return

        data = self.buffer
        if data.ndim != 2 or data.shape[0] < 2:
            return

        canvas_width = self.width()
        canvas_height = self.height()
        left = 76
        right = canvas_width - 20
        top = 24
        bottom = canvas_height - 28
        plot_w = max(1, right - left)
        plot_h = max(1, bottom - top)
        display_start = self.channel_offset
        display_end = min(len(self.channels), display_start + self.page_size)
        display_channels = self.channels[display_start:display_end]
        n_channels = len(display_channels)
        row_h = plot_h / n_channels

        visible_samples = max(
            2,
            int(self.seconds * self.sampling_rate / self.zoom_factor),
        )
        visible = data[-visible_samples:, display_start:display_end]
        visible = visible - np.nanmean(visible, axis=0, keepdims=True)
        visible = np.nan_to_num(visible, nan=0.0, posinf=0.0, neginf=0.0)

        if cv2 is not None:
            painter = self._paint_fast_envelope(
                visible,
                left,
                right,
                top,
                bottom,
                row_h,
            )
        else:
            painter = self._paint_qt_envelope(
                visible,
                left,
                right,
                top,
                bottom,
                row_h,
            )

        painter.setPen(QColor("#d6e2f0"))
        for ch_idx, name in enumerate(display_channels):
            center_y = top + row_h * (ch_idx + 0.5)
            painter.setPen(
                QColor(
                    self.channel_colors[
                        (display_start + ch_idx) % len(self.channel_colors)
                    ]
                )
            )
            painter.drawText(10, int(center_y + 4), name)

        painter.setPen(QColor("#9fb3c8"))
        painter.drawText(
            left,
            canvas_height - 8,
            f"{self.seconds / self.zoom_factor:.1f} 秒视图 | {self.zoom_factor:.0%} | "
            f"每通道 ±{self.amplitude_uv:.0f} µV | "
            f"通道 {display_start + 1}-{display_end}/{len(self.channels)}",
        )

    @staticmethod
    def _envelope(visible, max_columns):
        sample_count = visible.shape[0]
        columns = max(2, min(int(max_columns), sample_count))
        if sample_count <= columns:
            return visible, visible
        starts = np.linspace(0, sample_count, columns + 1, dtype=np.intp)[:-1]
        minimums = np.minimum.reduceat(visible, starts, axis=0)
        maximums = np.maximum.reduceat(visible, starts, axis=0)
        return minimums, maximums

    def _paint_fast_envelope(self, visible, left, right, top, bottom, row_h):
        frame = np.empty((self.height(), self.width(), 3), dtype=np.uint8)
        frame[:] = (32, 24, 16)
        n_channels = visible.shape[1]
        for index in range(n_channels + 1):
            y = int(top + index * row_h)
            cv2.line(frame, (left, y), (right, y), (66, 52, 38), 1)

        minimums, maximums = self._envelope(visible, right - left)
        x_values = np.linspace(left, right, minimums.shape[0]).astype(np.int32)
        for channel_index in range(n_channels):
            center_y = top + row_h * (channel_index + 0.5)
            color = QColor(
                self.channel_colors[
                    (self.channel_offset + channel_index)
                    % len(self.channel_colors)
                ]
            )
            upper = np.clip(
                center_y
                - maximums[:, channel_index]
                / self.amplitude_uv
                * 0.48
                * row_h,
                top,
                bottom,
            )
            lower = np.clip(
                center_y
                - minimums[:, channel_index]
                / self.amplitude_uv
                * 0.48
                * row_h,
                top,
                bottom,
            )
            points = np.empty((minimums.shape[0] * 2, 1, 2), dtype=np.int32)
            points[0::2, 0, 0] = x_values
            points[1::2, 0, 0] = x_values
            points[0::2, 0, 1] = upper.astype(np.int32)
            points[1::2, 0, 1] = lower.astype(np.int32)
            cv2.polylines(
                frame,
                [points],
                False,
                (color.blue(), color.green(), color.red()),
                1,
                lineType=cv2.LINE_AA,
            )

        image = QImage(
            frame.data,
            frame.shape[1],
            frame.shape[0],
            frame.strides[0],
            QImage.Format_BGR888,
        )
        painter = QPainter(self)
        painter.drawImage(0, 0, image)
        return painter

    def _paint_qt_envelope(self, visible, left, right, top, bottom, row_h):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101820"))
        painter.setRenderHint(QPainter.Antialiasing, False)
        n_channels = visible.shape[1]
        painter.setPen(QPen(QColor("#263442"), 1))
        for index in range(n_channels + 1):
            y = top + index * row_h
            painter.drawLine(left, int(y), right, int(y))

        point_budget = 1200
        max_columns = max(32, point_budget // max(1, n_channels))
        minimums, maximums = self._envelope(visible, max_columns)
        x_values = np.linspace(left, right, minimums.shape[0])
        for channel_index in range(n_channels):
            center_y = top + row_h * (channel_index + 0.5)
            color = QColor(
                self.channel_colors[
                    (self.channel_offset + channel_index)
                    % len(self.channel_colors)
                ]
            )
            painter.setPen(QPen(color, 1))
            upper = np.clip(
                center_y
                - maximums[:, channel_index]
                / self.amplitude_uv
                * 0.48
                * row_h,
                top,
                bottom,
            )
            lower = np.clip(
                center_y
                - minimums[:, channel_index]
                / self.amplitude_uv
                * 0.48
                * row_h,
                top,
                bottom,
            )
            path = QPainterPath()
            path.moveTo(float(x_values[0]), float(upper[0]))
            for x, y_min, y_max in zip(x_values, upper, lower):
                path.lineTo(float(x), float(y_min))
                path.lineTo(float(x), float(y_max))
            painter.drawPath(path)
        return painter


class EEGRecorder:
    """Writes raw EEG samples on a worker thread so acquisition stays responsive."""

    def __init__(self, base_directory, channels, sampling_rate, metadata):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.output_directory = Path(base_directory) / f"eego_recording_{timestamp}"
        self.output_directory.mkdir(parents=True, exist_ok=False)
        self.csv_path = self.output_directory / "eeg.csv"
        self.eeglab_set_path = self.output_directory / EEGLAB_SET_FILENAME
        self.eeglab_fdt_path = self.output_directory / EEGLAB_FDT_FILENAME
        self.metadata_path = self.output_directory / "metadata.json"
        self.eeglab_set_path = self.output_directory / EEGLAB_SET_FILENAME
        self.eeglab_fdt_path = self.output_directory / EEGLAB_FDT_FILENAME
        self.channels = list(channels)
        self.sampling_rate = int(sampling_rate)
        self.queue = queue.Queue(maxsize=512)
        self.stop_token = object()
        self.samples_written = 0
        self.dropped_chunks = 0
        self.dropped_samples = 0
        self.error = None
        self.eeglab_error = None
        self.eeglab_events = []
        self.metadata_lock = threading.RLock()
        self.label_lock = threading.Lock()
        self.current_label = PARADIGM_LABEL_CODES["none"]
        self.samples_enqueued = 0
        self.started_at = datetime.now().astimezone()
        self.ended_at = None
        self.eeglab_events = []
        self.metadata = dict(metadata)
        self.metadata.update(
            {
                "format": "eego EEG recording with EEGLAB dataset",
                "data_file": self.csv_path.name,
                "eeglab_data_file": self.eeglab_set_path.name,
                "eeglab_set_file": self.eeglab_set_path.name,
                "eeglab_fdt_file": self.eeglab_fdt_path.name,
                "eeglab_storage": "two_files_set_header_and_float32_fdt_data",
                "eeglab_data_layout": "channels_by_samples_when_loaded_in_eeglab",
                "eeglab_data_precision": "float32_little_endian",
                "units": "uV",
                "channels": self.channels + [PARADIGM_LABEL_CHANNEL],
                "physical_channels": self.channels,
                "virtual_channels": [PARADIGM_LABEL_CHANNEL],
                "label_channel": {
                    "name": PARADIGM_LABEL_CHANNEL,
                    "type": "integer_event_label",
                    "codes": {
                        "0": (
                            "rest_or_non_training_or_unlabeled_self_paced_game_phase"
                        ),
                        f"{PARADIGM_LABEL_CODES['ssvep_stimulus'] + 1}-"
                        f"{PARADIGM_LABEL_CODES['ssvep_stimulus'] + len(PARADIGM_FREQUENCIES)}":
                            f"SSVEP stimulus target 1-{len(PARADIGM_FREQUENCIES)}",
                        "401": "motor imagery left hand",
                        "402": "motor imagery right hand",
                    },
                },
                "sampling_rate_hz": self.sampling_rate,
                "eeglab_import": {
                    "data_format": "EEGLAB .set dataset",
                    "open_method": "File > Load existing dataset",
                    "number_of_channels": len(self.channels),
                    "continuous_data": True,
                    "label_storage": "EEG.event (not an EEG channel)",
                },
                "started_at": self.started_at.isoformat(timespec="seconds"),
                "recording_status": "recording",
            }
        )
        self._write_metadata()
        self.thread = threading.Thread(
            target=self._write_loop,
            name="eeg-recorder",
            daemon=True,
        )
        self.thread.start()

    def append(self, data):
        if self.error is not None:
            return False
        try:
            samples = np.asarray(data, dtype=np.float64).copy()
            with self.label_lock:
                label = int(self.current_label)
            self.queue.put_nowait((samples, label))
            self.samples_enqueued += int(samples.shape[0])
            return True
        except queue.Full:
            self.dropped_chunks += 1
            self.dropped_samples += int(data.shape[0])
            return False

    def current_sample_index(self):
        with self.label_lock:
            return int(self.samples_enqueued)

    def current_label_code(self):
        with self.label_lock:
            return int(self.current_label)

    def set_label_code(self, label_code):
        with self.label_lock:
            self.current_label = int(label_code)

    def set_label_for_event(self, event):
        """Set the label for samples acquired after this paradigm event."""
        label = paradigm_label_code(event)
        with self.label_lock:
            self.current_label = label

    def update_metadata(self, values):
        """Merge additional session context and persist ``metadata.json``."""
        with self.metadata_lock:
            self.metadata.update(dict(values))
            self._write_metadata_unlocked()

    def write_json_artifact(self, filename, payload):
        """Write a JSON artifact inside this recording directory."""
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.lower().endswith(".json"):
            raise ValueError(f"无效的录制附件文件名: {filename!r}")
        path = self.output_directory / safe_name
        temporary = path.with_suffix(path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
        temporary.replace(path)
        return path

    def stop(self):
        if self.thread.is_alive():
            self.queue.put(self.stop_token)
            self.thread.join(timeout=10)
        if self.thread.is_alive() and self.error is None:
            self.error = "记录文件未能在 10 秒内完成写入"
        return self.summary()

    def summary(self):
        return {
            "directory": self.output_directory,
            "samples_written": self.samples_written,
            "dropped_chunks": self.dropped_chunks,
            "dropped_samples": self.dropped_samples,
            "error": self.error,
            "eeglab_error": self.eeglab_error,
        }

    @staticmethod
    def _close_event(active_event, end_index):
        """Compute EEGLAB event duration in samples.

        ``active_event["latency"]`` is stored 1-based (per EEGLAB convention);
        ``end_index`` is the 0-based sample index of the next label transition
        (or the total samples written at flush). Duration = end_index -
        (latency - 1) so a same-block event resolves to 0 if it never
        transitioned out before the buffer ended.
        """
        if active_event is None:
            return None
        active_event["duration"] = end_index - (int(active_event["latency"]) - 1)
        return active_event

    def _write_loop(self):
        previous_label = PARADIGM_LABEL_CODES["none"]
        active_event = None
        try:
            with self.csv_path.open("w", newline="", encoding="utf-8") as stream, self.eeglab_fdt_path.open(
                "wb"
            ) as eeglab_stream:
                writer = csv.writer(stream)
                writer.writerow(
                    ["sample_index", "time_s", *self.channels, PARADIGM_LABEL_CHANNEL]
                )
                previous_label = PARADIGM_LABEL_CODES["none"]
                active_event = None
                while True:
                    item = self.queue.get()
                    if item is self.stop_token:
                        break
                    data, label = item
                    label = int(label)
                    start_index = self.samples_written
                    if label != previous_label:
                        if active_event is not None:
                            active_event["duration"] = start_index - (
                                int(active_event["latency"]) - 1
                            )
                            active_event = None
                        if label != PARADIGM_LABEL_CODES["none"]:
                            active_event = {
                                "type": label,
                                "latency": start_index + 1,
                                "duration": 0,
                            }
                            self.eeglab_events.append(active_event)
                        previous_label = label
                    for offset, row in enumerate(data):
                        sample_index = start_index + offset
                        writer.writerow(
                            [
                                sample_index,
                                f"{sample_index / self.sampling_rate:.6f}",
                                *row,
                                label,
                            ]
                        )
                    write_eeglab_samples(eeglab_stream, data, len(self.channels))
                    self.samples_written += data.shape[0]
                    stream.flush()
                    eeglab_stream.flush()
                if active_event is not None:
                    active_event["duration"] = self.samples_written - (
                        int(active_event["latency"]) - 1
                    )
        except Exception as exc:
            self.error = str(exc)
        finally:
            self.ended_at = datetime.now().astimezone()
            if self.error is None:
                try:
                    write_eeglab_set(
                        self.eeglab_set_path,
                        self.eeglab_fdt_path,
                        self.channels,
                        self.sampling_rate,
                        self.samples_written,
                        self.eeglab_events,
                    )
                except Exception as exc:
                    self.eeglab_error = str(exc)
                    self.error = str(exc)
            self.metadata.update(
                {
                    "ended_at": self.ended_at.isoformat(timespec="seconds"),
                    "samples_written": self.samples_written,
                    "duration_seconds": self.samples_written / self.sampling_rate,
                    "dropped_chunks": self.dropped_chunks,
                    "dropped_samples": self.dropped_samples,
                    "eeglab_event_count": len(self.eeglab_events),
                    "recording_status": "failed" if self.error else "completed",
                    "error": self.error,
                }
            )
            try:
                self._write_metadata()
            except Exception as exc:
                if self.error is None:
                    self.error = str(exc)

    def _write_metadata(self):
        with self.metadata_lock:
            self._write_metadata_unlocked()

    def _write_metadata_unlocked(self):
        with self.metadata_path.open("w", encoding="utf-8") as stream:
            json.dump(self.metadata, stream, ensure_ascii=False, indent=2)


class ParadigmTarget(QWidget):
    def __init__(self, symbol, frequency):
        super().__init__()
        self.symbol = symbol
        self.frequency = float(frequency)
        self.cued = False
        self.active = False
        self.setMinimumSize(220, 180)

    def set_state(self, cued, active):
        self.cued = bool(cued)
        self.active = bool(active)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#101820"))
        if self.active:
            luminance = 0.5 + 0.5 * math.sin(
                2 * math.pi * self.frequency * time.perf_counter()
            )
            value = int(110 + luminance * 130)
        else:
            value = 155
        painter.setPen(QPen(QColor("#f7d154") if self.cued else QColor("#334155"), 3))
        painter.drawRect(self.rect().adjusted(2, 2, -3, -3))
        painter.setPen(QColor(value, value, value))
        font_size = max(42, int(min(self.width(), self.height()) * 0.42))
        painter.setFont(QFont("Arial", font_size, QFont.Weight.Bold))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.symbol)


class IntegratedSSVEPParadigmWindow(QWidget):
    phase_changed = pyqtSignal(str, object)
    event_occurred = pyqtSignal(object)
    window_closed = pyqtSignal()

    rest_seconds = 4.0
    cue_seconds = 2.0
    stimulus_seconds = 2.0
    feedback_seconds = 1.0
    interval_seconds = 0.8
    analysis_start_seconds = 2.0

    def __init__(self, frequencies, parent=None):
        super().__init__(parent)
        self.setWindowTitle("SSVEP 在线范式")
        self.resize(1400, 900)
        self.frequencies = np.asarray(frequencies, dtype=np.float64)
        self.targets = []
        self.started = False
        self.phase = "idle"
        self.phase_started_at = time.perf_counter()
        self.current_target = None
        self.trial_predictions = []
        self.total_trials = 0
        self.correct_trials = 0
        self._build_ui()

        self.render_timer = QTimer(self)
        self.render_timer.timeout.connect(self._refresh_targets)
        self.render_timer.start(16)
        self.phase_timer = QTimer(self)
        self.phase_timer.timeout.connect(self._advance_phase)
        self.phase_timer.start(50)

    def _build_ui(self):
        root = QVBoxLayout(self)
        self.setStyleSheet(
            "IntegratedSSVEPParadigmWindow { background: #000000; color: #f4f4f5; }"
            "QLabel { color: #f4f4f5; }"
            "QPushButton { background: #171717; color: #f4f4f5; "
            "border: 1px solid #525252; padding: 7px 14px; }"
            "QPushButton:hover { background: #262626; border-color: #a3a3a3; }"
        )
        top = QHBoxLayout()
        self.phase_label = QLabel("阶段：未开始")
        self.countdown_label = QLabel("倒计时：--")
        self.result_label = QLabel("识别结果：--")
        self.accuracy_label = QLabel("正确率：--")
        self.start_button = QPushButton("开始范式")
        self.stop_button = QPushButton("停止范式")
        self.start_button.clicked.connect(self.start_experiment)
        self.stop_button.clicked.connect(self.stop_experiment)
        top.addWidget(self.phase_label)
        top.addWidget(self.countdown_label)
        top.addWidget(self.result_label)
        top.addWidget(self.accuracy_label)
        top.addStretch(1)
        top.addWidget(self.start_button)
        top.addWidget(self.stop_button)
        root.addLayout(top)

        grid = QGridLayout()
        grid.setSpacing(6)
        for index, frequency in enumerate(self.frequencies):
            target = ParadigmTarget(PARADIGM_SYMBOLS[index], frequency)
            self.targets.append(target)
            grid.addWidget(target, index // 4, index % 4)
        root.addLayout(grid, 1)

    def start_experiment(self):
        if self.started:
            return
        self.started = True
        self.total_trials = 0
        self.correct_trials = 0
        self.result_label.setText("识别结果：等待刺激")
        self.accuracy_label.setText("正确率：--")
        self._begin_rest()

    def stop_experiment(self):
        if not self.started:
            return
        self.started = False
        self.current_target = None
        self.trial_predictions = []
        self._set_phase("idle")
        self.phase_label.setText("阶段：已停止")
        self.countdown_label.setText("倒计时：--")
        self._update_targets()

    def accept_prediction(self, result):
        if not self.started or self.phase != "stimulus" or not result.valid:
            return
        symbol = PARADIGM_SYMBOLS[result.label - 1]
        self.result_label.setText(
            f"识别结果：{symbol} · {result.frequency:.4g} Hz · 置信 {result.confidence:.2f}"
        )
        elapsed = time.perf_counter() - self.phase_started_at
        if elapsed >= self.analysis_start_seconds:
            self.trial_predictions.append(result.label)

    def _begin_rest(self):
        self.current_target = random.randint(1, len(self.frequencies))
        self.trial_predictions = []
        self._set_phase("rest")
        symbol = PARADIGM_SYMBOLS[self.current_target - 1]
        frequency = self.frequencies[self.current_target - 1]
        self.phase_label.setText(
            f"阶段：休息 · 下一个目标 {symbol}（{frequency:.4g} Hz）"
        )
        self._update_rest_countdown()
        self._update_targets()

    def _begin_cue(self):
        if self.current_target is None:
            self.current_target = random.randint(1, len(self.frequencies))
        self.trial_predictions = []
        self._set_phase("cue")
        symbol = PARADIGM_SYMBOLS[self.current_target - 1]
        frequency = self.frequencies[self.current_target - 1]
        self.phase_label.setText(f"阶段：提示，请注视 {symbol}（{frequency:.4g} Hz）")
        self.countdown_label.setText("倒计时：--")
        self._update_targets()

    def _begin_stimulus(self):
        self.trial_predictions = []
        self._set_phase("stimulus")
        self.phase_label.setText("阶段：闪烁刺激")
        self.countdown_label.setText("倒计时：--")
        self._update_targets()

    def _begin_feedback(self):
        self._finish_trial()
        self._set_phase("feedback")
        self._update_targets()

    def _begin_interval(self):
        self.current_target = None
        self.trial_predictions = []
        self._set_phase("interval")
        self.phase_label.setText("阶段：间隔")
        self.countdown_label.setText("倒计时：--")
        self._update_targets()

    def _finish_trial(self):
        if self.current_target is None:
            return
        self.total_trials += 1
        predicted = Counter(self.trial_predictions).most_common(1)[0][0] if self.trial_predictions else None
        correct = predicted == self.current_target
        if correct:
            self.correct_trials += 1
        target_symbol = PARADIGM_SYMBOLS[self.current_target - 1]
        result_symbol = PARADIGM_SYMBOLS[predicted - 1] if predicted else "无"
        self.phase_label.setText(
            f"阶段：反馈 · 目标 {target_symbol} · 结果 {result_symbol}"
        )
        accuracy = 100 * self.correct_trials / self.total_trials
        self.accuracy_label.setText(
            f"正确率：{self.correct_trials}/{self.total_trials}（{accuracy:.1f}%）"
        )
        self.event_occurred.emit(
            {
                "event": "trial_result",
                "target": self.current_target,
                "frequency_hz": float(self.frequencies[self.current_target - 1]),
                "prediction": predicted or "",
                "correct": int(correct),
            }
        )

    def _set_phase(self, phase):
        self.phase = phase
        self.phase_started_at = time.perf_counter()
        payload = {
            "event": phase,
            "target": self.current_target or "",
            "frequency_hz": (
                float(self.frequencies[self.current_target - 1])
                if self.current_target is not None
                else ""
            ),
        }
        self.phase_changed.emit(phase, payload)
        self.event_occurred.emit(payload)

    def _advance_phase(self):
        if not self.started:
            return
        elapsed = time.perf_counter() - self.phase_started_at
        if self.phase == "rest":
            self._update_rest_countdown(elapsed)
        if self.phase == "rest" and elapsed >= self.rest_seconds:
            self._begin_cue()
        elif self.phase == "cue" and elapsed >= self.cue_seconds:
            self._begin_stimulus()
        elif self.phase == "stimulus" and elapsed >= self.stimulus_seconds:
            self._begin_feedback()
        elif self.phase == "feedback" and elapsed >= self.feedback_seconds:
            self._begin_interval()
        elif self.phase == "interval" and elapsed >= self.interval_seconds:
            self._begin_rest()

    def _update_rest_countdown(self, elapsed=0.0):
        remaining = max(0, math.ceil(self.rest_seconds - elapsed))
        self.countdown_label.setText(f"休息倒计时：{remaining} 秒")

    def _update_targets(self):
        for index, target in enumerate(self.targets, start=1):
            target.set_state(index == self.current_target, self.phase == "stimulus")

    def _refresh_targets(self):
        if self.phase == "stimulus":
            for target in self.targets:
                target.update()

    def closeEvent(self, event):
        self.stop_experiment()
        self.window_closed.emit()
        event.accept()


class MotorImageryParadigmWindow(QWidget):
    phase_changed = pyqtSignal(str, object)
    event_occurred = pyqtSignal(object)
    window_closed = pyqtSignal()

    rest_seconds = 4.0
    cue_seconds = 1.0
    imagery_seconds = 4.0
    feedback_seconds = 1.0
    interval_seconds = 0.8

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("运动想象范式")
        self.resize(1100, 760)
        self.started = False
        self.phase = "idle"
        self.phase_started_at = time.perf_counter()
        self.current_target = None
        self.trial_number = 0
        self.trial_order = []
        self._build_ui()

        self.phase_timer = QTimer(self)
        self.phase_timer.timeout.connect(self._advance_phase)
        self.phase_timer.start(50)

    def _build_ui(self):
        root = QVBoxLayout(self)
        self.setStyleSheet(
            "MotorImageryParadigmWindow { background: #000000; color: #f4f4f5; }"
            "QLabel { color: #f4f4f5; }"
            "QPushButton { background: #171717; color: #f4f4f5; "
            "border: 1px solid #525252; padding: 7px 14px; }"
            "QPushButton:hover { background: #262626; border-color: #a3a3a3; }"
        )
        top = QHBoxLayout()
        self.phase_label = QLabel("阶段：未开始")
        self.countdown_label = QLabel("倒计时：--")
        self.trial_label = QLabel("试次：0")
        self.start_button = QPushButton("开始范式")
        self.stop_button = QPushButton("停止范式")
        self.start_button.clicked.connect(self.start_experiment)
        self.stop_button.clicked.connect(self.stop_experiment)
        top.addWidget(self.phase_label)
        top.addWidget(self.countdown_label)
        top.addWidget(self.trial_label)
        top.addStretch(1)
        top.addWidget(self.start_button)
        top.addWidget(self.stop_button)
        root.addLayout(top)

        self.instruction_label = QLabel("+")
        self.instruction_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.instruction_label.setFont(QFont("Microsoft YaHei", 64, QFont.Weight.Bold))
        self.instruction_label.setStyleSheet("border: 2px solid #303030;")
        root.addWidget(self.instruction_label, 1)

    def start_experiment(self):
        if self.started:
            return
        self.started = True
        self.trial_number = 0
        self.trial_order = []
        self._begin_rest()

    def stop_experiment(self):
        if not self.started:
            return
        self.started = False
        self.current_target = None
        self._set_phase("idle")
        self.phase_label.setText("阶段：已停止")
        self.countdown_label.setText("倒计时：--")
        self.instruction_label.setText("+")

    def _next_target(self):
        if not self.trial_order:
            self.trial_order = ["left", "right"]
            random.shuffle(self.trial_order)
        return self.trial_order.pop()

    def _begin_rest(self):
        self.current_target = self._next_target()
        self._set_phase("mi_rest")
        target_text = "左手" if self.current_target == "left" else "右手"
        self.phase_label.setText(f"阶段：休息 · 下一试次 {target_text}运动想象")
        self.instruction_label.setText("+")
        self._update_countdown()

    def _begin_cue(self):
        self._set_phase("mi_cue")
        target_text = "左手" if self.current_target == "left" else "右手"
        self.phase_label.setText(f"阶段：提示 · 请准备想象{target_text}运动")
        self.instruction_label.setText(target_text)
        self._update_countdown()

    def _begin_imagery(self):
        self._set_phase("mi_imagery")
        target_text = "左手" if self.current_target == "left" else "右手"
        self.phase_label.setText(f"阶段：运动想象 · 持续想象{target_text}运动")
        self.instruction_label.setText(f"想象{target_text}运动")
        self._update_countdown()

    def _begin_feedback(self):
        self.trial_number += 1
        self._set_phase("mi_feedback")
        self.phase_label.setText("阶段：反馈 · 本轮数据已记录")
        self.trial_label.setText(f"试次：{self.trial_number}")
        self.instruction_label.setText("完成")

    def _begin_interval(self):
        self._set_phase("mi_interval")
        self.phase_label.setText("阶段：间隔")
        self.instruction_label.setText("+")

    def _set_phase(self, phase):
        self.phase = phase
        self.phase_started_at = time.perf_counter()
        self.phase_changed.emit(phase, {"event": phase, "target": self.current_target or ""})
        self.event_occurred.emit({"event": phase, "target": self.current_target or ""})

    def _advance_phase(self):
        if not self.started:
            return
        elapsed = time.perf_counter() - self.phase_started_at
        self._update_countdown(elapsed)
        if self.phase == "mi_rest" and elapsed >= self.rest_seconds:
            self._begin_cue()
        elif self.phase == "mi_cue" and elapsed >= self.cue_seconds:
            self._begin_imagery()
        elif self.phase == "mi_imagery" and elapsed >= self.imagery_seconds:
            self._begin_feedback()
        elif self.phase == "mi_feedback" and elapsed >= self.feedback_seconds:
            self._begin_interval()
        elif self.phase == "mi_interval" and elapsed >= self.interval_seconds:
            self._begin_rest()

    def _update_countdown(self, elapsed=0.0):
        duration = {
            "mi_rest": self.rest_seconds,
            "mi_cue": self.cue_seconds,
            "mi_imagery": self.imagery_seconds,
            "mi_feedback": self.feedback_seconds,
            "mi_interval": self.interval_seconds,
        }.get(self.phase)
        if duration is None:
            self.countdown_label.setText("倒计时：--")
            return
        remaining = max(0, math.ceil(duration - elapsed))
        self.countdown_label.setText(f"倒计时：{remaining} 秒")

    def closeEvent(self, event):
        self.stop_experiment()
        self.window_closed.emit()
        event.accept()


class ParadigmRecordingController:
    """宿主模式下把范式窗口的记录按钮接到 ViewerPage 的 EEGRecorder。"""

    def __init__(self, viewer_page):
        self._viewer = viewer_page

    def is_recording(self):
        return self._viewer.recorder is not None

    def start_recording(self):
        if not self.is_recording():
            self._viewer._start_recording()
        self._sync_button()

    def configure_paradigm(self, metadata):
        """Attach paradigm context before or during a shared recording."""
        values = dict(metadata)
        if self._viewer.recording_context is not None:
            self._viewer.recording_context.update(values)
        if self._viewer.recorder is not None:
            self._viewer.recorder.update_metadata(values)

    def clear_paradigm(self):
        if self._viewer.recording_context is not None:
            self._viewer.recording_context.pop("paradigm", None)
            self._viewer.recording_context.pop("game_summary", None)

    def write_game_log(self, payload):
        recorder = self._viewer.recorder
        if recorder is None:
            return None
        path = recorder.write_json_artifact("game_log.json", payload)
        recorder.update_metadata(
            {
                "game_log_file": path.name,
                "game_summary": {"rounds": list(payload.get("rounds", []))},
            }
        )
        return path

    def stop_recording(self):
        if self.is_recording():
            self._viewer._stop_recording(notify=True, choose_destination=True)
        self._sync_button()

    def _sync_button(self):
        window = self._viewer.paradigm_window
        if window is not None:
            window.update_recording_state(self.is_recording())


class ViewerPage(QWidget):
    stop_acquisition = pyqtSignal()

    def __init__(self, go_back):
        super().__init__()
        self.go_back = go_back
        self._base_ui_font = QFont(self.font())
        self._base_ui_font_size = max(9.0, self._base_ui_font.pointSizeF())
        self._viewer_scale = None
        self.source = None
        self.attention_estimator = None
        self.attention_channel_index = None
        self.ssvep_analyzer = None
        self.ssvep_channel_indices = []
        self.quality_monitor = None
        self.display_filter = None
        self.analysis_worker = None
        self.is_paused = False
        self.acquisition_thread = None
        self.acquisition_worker = None
        # 自动刷新阻抗期间需要先停后启采集线程；以下字段记录启动参数以便恢复。
        self._acquisition_simulate = False
        self._acquisition_channels = None
        self._acquisition_sampling_rate = 0
        self._acquisition_mask_names = None
        self._acquisition_reference_range = 0.0
        self._acquisition_status_text = ""
        self._acquisition_paused_for_impedance = False
        self.pending_data = deque()
        self.pending_samples = 0
        self.max_pending_samples = 0
        self.dropped_samples = 0
        self.recorder = None
        self.recording_context = None
        self.temporary_recording_root = None
        self.pending_export = None
        self.paradigm_window = None
        self.paradigm_mode = False
        self.paradigm_tap = None
        self.mi_paradigm_window = None
        self.mi_mode = False
        self.ssvep_stimulus_active = True
        self.received_samples = 0
        self.session_started_at = 0.0
        self.current_mask_names = None
        self.current_reference_range = 1
        self.current_simulate = False
        self.offline_mode = False
        # 启动页选择的在线识别算法；fbscca / scca / harmonic_power
        # （2026-08-13 决策：用户可在启动页选；默认 scca 与仓库历史
        # 一致，e2495a1 / c3a5eb3 / e5658bd commit 都是 scca）。
        self.algorithm_backend = DEFAULT_BACKEND
        self.current_label_code = PARADIGM_LABEL_CODES["none"]
        self.current_prediction_text = "--"
        self.display_filter_settings = dict(DEFAULT_DISPLAY_FILTER_SETTINGS)

        root = QVBoxLayout(self)
        self.root_layout = root
        root.setContentsMargins(24, 16, 24, 16)
        root.setSpacing(8)
        status_row = QHBoxLayout()
        self.status_row = status_row
        status_row.setSpacing(12)

        self.record_time_label = QLabel("记录: 未开始")
        self.record_time_label.setMinimumWidth(120)
        self.label_value = QLabel("标签: 0")
        self.label_value.setMinimumWidth(76)
        self.prediction_value = QLabel("预测: --")
        self.prediction_value.setMinimumWidth(180)

        self.status = QLabel("未开始")
        status_font = QFont("Microsoft YaHei")
        status_font.setPointSizeF(10.0)
        status_font.setBold(True)
        self.status.setFont(status_font)

        self.quality_label = QLabel("信号质量: --")
        self.quality_label.setMinimumWidth(120)

        self.attention_label = QLabel("专注度: --")
        self.attention_label.setMinimumWidth(80)

        self.attention_bar = QProgressBar()
        self.attention_bar.setRange(0, 100)
        self.attention_bar.setValue(0)
        self.attention_bar.setFixedWidth(120)
        self.attention_bar.setTextVisible(False)
        self.attention_bar.setToolTip("基于 Fpz 单通道 beta/(theta+alpha) 的实时估计值")

        self.ssvep_label = QLabel("SSVEP: --")
        self.ssvep_label.setMinimumWidth(145)
        self.ssvep_label.setToolTip("基于 MetaBCI FBSCCA 的连续滑窗在线分析")

        status_row.addWidget(self.status)
        status_row.addStretch(1)
        status_row.addWidget(self.quality_label)
        root.addLayout(status_row)

        analysis_row = QHBoxLayout()
        self.analysis_row = analysis_row
        analysis_row.setSpacing(10)
        analysis_row.addWidget(self.label_value)
        analysis_row.addWidget(self.prediction_value)
        analysis_row.addStretch(1)
        analysis_row.addWidget(self.attention_label)
        analysis_row.addWidget(self.attention_bar)
        analysis_row.addWidget(self.ssvep_label)
        root.addLayout(analysis_row)

        display_controls = QHBoxLayout()
        action_controls = QHBoxLayout()
        self.display_controls = display_controls
        self.action_controls = action_controls
        display_controls.setSpacing(8)
        action_controls.setSpacing(8)
        self.channel_window_label = QLabel()
        self.channel_window_label.setVisible(False)

        self.window_box = QComboBox()
        self.window_box.addItem("2 秒", 2)
        self.window_box.addItem("5 秒", 5)
        self.window_box.addItem("10 秒", 10)
        self.window_box.setCurrentIndex(1)
        self.window_box.currentIndexChanged.connect(self._time_window_changed)

        self.sampling_rate_box = QComboBox()
        for rate in (250, 500, 1000, 2000):
            self.sampling_rate_box.addItem(f"{rate} Hz", rate)
        self.sampling_rate_box.setToolTip(
            "修改后会重新初始化采集流；记录或范式运行期间不可切换"
        )
        self.sampling_rate_box.currentIndexChanged.connect(
            self._sampling_rate_changed
        )

        self.amplitude_box = QComboBox()
        for amplitude in (
            5,
            10,
            15,
            25,
            50,
            100,
            200,
            500,
            1000,
            2000,
            5000,
            10000,
            20000,
            50000,
            100000,
            200000,
            500000,
        ):
            self.amplitude_box.addItem(f"±{amplitude} µV", amplitude)
        self.amplitude_box.setMinimumWidth(130)
        self.amplitude_box.setCurrentIndex(2)
        self.amplitude_box.currentIndexChanged.connect(self._amplitude_changed)

        self.amplitude_decrease_button = QPushButton("-")
        self.amplitude_decrease_button.setFixedSize(34, 34)
        self.amplitude_decrease_button.setToolTip("减小显示幅值范围")
        self.amplitude_decrease_button.clicked.connect(
            lambda: self._step_amplitude(-1)
        )

        self.amplitude_increase_button = QPushButton("+")
        self.amplitude_increase_button.setFixedSize(34, 34)
        self.amplitude_increase_button.setToolTip("增大显示幅值范围")
        self.amplitude_increase_button.clicked.connect(
            lambda: self._step_amplitude(1)
        )

        self.filter_display_button = QPushButton("滤波（开）")
        self.filter_display_button.setToolTip(
            "配置实时波形显示的高通、低通、工频陷波和平均重参考"
        )
        self.filter_display_button.clicked.connect(self._open_filter_dialog)

        self.pause_button = QPushButton("暂停")
        self.pause_button.setCheckable(True)
        self.pause_button.setToolTip("仅暂停波形显示，数据采集和算法分析继续运行")
        self.pause_button.toggled.connect(self._pause_toggled)

        self.impedance_button = QPushButton("检测阻抗")
        self.impedance_button.setToolTip(
            "临时停止当前采集，打开 64 通道阻抗检测图，关闭后恢复采集"
        )
        self.impedance_button.clicked.connect(
            self._open_impedance_dialog_from_viewer
        )

        self.recording_label = QLabel("")
        self.recording_label.setStyleSheet("color:#667085;")
        self.record_button = QPushButton("记录")
        self.record_button.setToolTip("立即开始记录；停止后再选择保存位置")
        self.record_button.clicked.connect(self._toggle_recording)

        self.paradigm_button = QPushButton("SSVEP 范式")
        self.paradigm_button.setToolTip(
            "选择经典 SSVEP 范式或迷宫寻路"
        )
        self.paradigm_button.clicked.connect(self._launch_ssvep_paradigm)

        self.mi_paradigm_button = QPushButton("运动想象")
        self.mi_paradigm_button.setToolTip("使用当前采集连接启动左手/右手运动想象范式")
        self.mi_paradigm_button.clicked.connect(self._launch_mi_paradigm)

        back = QPushButton("返回")
        back.clicked.connect(self.stop_and_back)
        self.back_button = back
        self.sampling_rate_label = QLabel("采样率")
        self.window_label = QLabel("时间窗")
        self.amplitude_label = QLabel("显示幅值")

        display_controls.addWidget(self.channel_window_label)
        display_controls.addWidget(self.sampling_rate_label)
        display_controls.addWidget(self.sampling_rate_box)
        display_controls.addWidget(self.window_label)
        display_controls.addWidget(self.window_box)
        display_controls.addWidget(self.amplitude_label)
        display_controls.addWidget(self.amplitude_decrease_button)
        display_controls.addWidget(self.amplitude_box)
        display_controls.addWidget(self.amplitude_increase_button)
        display_controls.addWidget(self.filter_display_button)
        display_controls.addWidget(self.pause_button)
        display_controls.addWidget(self.impedance_button)
        display_controls.addStretch(1)
        root.addLayout(display_controls)

        action_controls.addWidget(self.record_time_label)
        action_controls.addWidget(self.record_button)
        action_controls.addWidget(self.recording_label)
        action_controls.addWidget(self.paradigm_button)
        action_controls.addWidget(self.mi_paradigm_button)
        action_controls.addStretch(1)
        action_controls.addWidget(back)
        root.addLayout(action_controls)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        root.addWidget(line)

        self.canvas = WaveformCanvas()
        self.canvas.channel_window_requested.connect(self._scroll_channel_window)
        self.canvas.zoom_requested.connect(self._adjust_waveform_zoom)
        self.channel_scrollbar = QScrollBar(Qt.Vertical)
        self.channel_scrollbar.setSingleStep(1)
        self.channel_scrollbar.valueChanged.connect(self._channel_offset_changed)
        self.channel_scrollbar.setToolTip("滚动浏览更多 EEG 通道")
        self.channel_scrollbar.setVisible(False)
        waveform_row = QHBoxLayout()
        self.waveform_row = waveform_row
        waveform_row.setContentsMargins(0, 0, 0, 0)
        waveform_row.setSpacing(4)
        waveform_row.addWidget(self.canvas, 1)
        waveform_row.addWidget(self.channel_scrollbar)
        root.addLayout(waveform_row, 1)

        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)
        self._responsive_buttons = (
            self.filter_display_button,
            self.pause_button,
            self.impedance_button,
            self.record_button,
            self.paradigm_button,
            self.mi_paradigm_button,
            self.back_button,
        )
        self._responsive_inputs = (
            self.sampling_rate_box,
            self.window_box,
            self.amplitude_box,
        )
        for button in self._responsive_buttons:
            button.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        for control in self._responsive_inputs:
            control.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.channel_window_label.setSizePolicy(
            QSizePolicy.Fixed,
            QSizePolicy.Fixed,
        )
        self._apply_viewer_scale()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_viewer_scale()

    def _apply_viewer_scale(self):
        scale = max(
            0.72,
            min(1.0, self.width() / 1180.0, self.height() / 760.0),
        )
        if self._viewer_scale is not None and abs(scale - self._viewer_scale) < 0.015:
            return
        self._viewer_scale = scale
        compact = scale < 0.85

        font = QFont(self._base_ui_font)
        font.setPointSizeF(max(8.0, self._base_ui_font_size * scale))
        self.setFont(font)
        status_font = QFont(font)
        status_font.setPointSizeF(max(8.5, 10.0 * scale))
        status_font.setBold(True)
        self.status.setFont(status_font)

        horizontal_margin = max(12, round(24 * scale))
        vertical_margin = max(8, round(16 * scale))
        self.root_layout.setContentsMargins(
            horizontal_margin,
            vertical_margin,
            horizontal_margin,
            vertical_margin,
        )
        self.root_layout.setSpacing(max(5, round(8 * scale)))
        self.status_row.setSpacing(max(7, round(12 * scale)))
        self.analysis_row.setSpacing(max(6, round(10 * scale)))
        self.display_controls.setSpacing(max(5, round(8 * scale)))
        self.action_controls.setSpacing(max(5, round(8 * scale)))
        self.waveform_row.setSpacing(max(3, round(4 * scale)))

        button_vertical_padding = max(3, round(4 * scale))
        button_horizontal_padding = max(5, round(8 * scale))
        for button in self._responsive_buttons:
            button.setStyleSheet(
                f"padding:{button_vertical_padding}px "
                f"{button_horizontal_padding}px;"
            )
        input_padding = max(2, round(3 * scale))
        for control in self._responsive_inputs:
            control.setStyleSheet(f"padding:{input_padding}px;")

        amplitude_button_size = max(26, round(34 * scale))
        self.amplitude_decrease_button.setFixedSize(
            amplitude_button_size,
            amplitude_button_size,
        )
        self.amplitude_decrease_button.setStyleSheet("padding:0;")
        self.amplitude_increase_button.setFixedSize(
            amplitude_button_size,
            amplitude_button_size,
        )
        self.amplitude_increase_button.setStyleSheet("padding:0;")
        self.attention_bar.setFixedWidth(max(86, round(120 * scale)))
        self.channel_window_label.setFixedWidth(max(100, round(145 * scale)))
        self.sampling_rate_box.setFixedWidth(max(78, round(108 * scale)))
        self.window_box.setFixedWidth(max(65, round(90 * scale)))
        self.amplitude_box.setFixedWidth(max(94, round(130 * scale)))
        self.record_time_label.setMinimumWidth(max(86, round(120 * scale)))
        self.label_value.setMinimumWidth(max(55, round(76 * scale)))
        self.prediction_value.setMinimumWidth(max(130, round(180 * scale)))
        self.quality_label.setMinimumWidth(max(86, round(120 * scale)))
        self.attention_label.setMinimumWidth(max(58, round(80 * scale)))
        self.ssvep_label.setMinimumWidth(max(104, round(145 * scale)))
        self.sampling_rate_label.setText("采样" if compact else "采样率")
        self.window_label.setText("时窗" if compact else "时间窗")
        self.amplitude_label.setText("幅值" if compact else "显示幅值")
        for label in (
            self.sampling_rate_label,
            self.window_label,
            self.amplitude_label,
        ):
            label.setFixedWidth(
                label.fontMetrics().horizontalAdvance(label.text()) + 4
            )
        has_channel_overflow = (
            bool(self.canvas.channels)
            and len(self.canvas.channels) > self.canvas.page_size
        )
        self.channel_window_label.setVisible(
            has_channel_overflow and not compact
        )
        self.canvas.setMinimumSize(
            max(432, round(600 * scale)),
            max(260, round(360 * scale)),
        )
        self.root_layout.invalidate()
        self.root_layout.activate()
        self.updateGeometry()

    def start(self, channels, mask_names, sampling_rate, reference_range, simulate, offline=False, start_recording=False, algorithm_backend=DEFAULT_BACKEND):
        self.stop(prompt_for_export=False)
        if self.acquisition_thread is not None:
            return False
        self.canvas.configure(channels, sampling_rate)
        self.current_mask_names = list(mask_names) if mask_names is not None else None
        self.current_reference_range = float(reference_range)
        self.current_simulate = bool(simulate)
        self.offline_mode = bool(offline)
        from ssvep_online_analyzer import validate_backend
        self.algorithm_backend = validate_backend(str(algorithm_backend))
        self.sampling_rate_box.blockSignals(True)
        rate_index = self.sampling_rate_box.findData(int(sampling_rate))
        if rate_index < 0:
            self.sampling_rate_box.addItem(f"{int(sampling_rate)} Hz", int(sampling_rate))
            rate_index = self.sampling_rate_box.findData(int(sampling_rate))
        self.sampling_rate_box.setCurrentIndex(rate_index)
        self.sampling_rate_box.blockSignals(False)
        self._configure_channel_window(channels)
        self.canvas.set_seconds(self.window_box.currentData())
        self.canvas.set_amplitude(self.amplitude_box.currentData())
        self.quality_monitor = SignalQualityMonitor(channels, sampling_rate)
        self.display_filter = (
            EEGDisplayFilter(
                sampling_rate,
                len(channels),
                self.display_filter_settings,
            )
            if self.display_filter_settings["enabled"]
            else None
        )
        self._update_filter_button()
        self.is_paused = False
        self.pause_button.blockSignals(True)
        self.pause_button.setChecked(False)
        self.pause_button.setText("暂停")
        self.pause_button.blockSignals(False)
        self.quality_label.setText("信号质量: 检测中")
        self.quality_label.setStyleSheet("color:#667085;")
        self._configure_attention(channels, sampling_rate)
        if self.offline_mode:
            self.ssvep_analyzer = None
            self.ssvep_channel_indices = []
            self.ssvep_label.setText("SSVEP: 离线")
            self.prediction_value.setVisible(False)
        else:
            self.prediction_value.setVisible(True)
            if not self._configure_ssvep(channels, sampling_rate):
                return False
        self._start_analysis_worker()

        self.pending_data.clear()
        self.pending_samples = 0
        self.dropped_samples = 0
        self.received_samples = 0
        self.current_label_code = PARADIGM_LABEL_CODES["none"]
        self.current_prediction_text = "--"
        self.record_time_label.setText("记录: 未开始")
        self.label_value.setText("标签: 0")
        self.prediction_value.setText("预测: --")
        self.session_started_at = time.perf_counter()
        self.max_pending_samples = max(sampling_rate * 2, 4096)
        self.recording_context = {
            "source": "simulated" if simulate else "eego64",
            "reference_range_v": float(reference_range),
            "selected_channel_count": len(channels),
        }
        # 保存采集启动参数，自动刷新阻抗暂停后用这些字段恢复采集。
        self._acquisition_simulate = bool(simulate)
        self._acquisition_channels = list(channels)
        self._acquisition_sampling_rate = int(sampling_rate)
        self._acquisition_mask_names = (
            list(mask_names) if mask_names is not None else None
        )
        self._acquisition_reference_range = float(reference_range)
        self._acquisition_paused_for_impedance = False
        result = self._build_acquisition_source(
            simulate, channels, sampling_rate, mask_names, reference_range
        )
        if result is None:
            return False
        source_type, source_args, status_text, initial_status = result

        self.status.setText(initial_status)
        self._start_acquisition(source_type, source_args, status_text)
        self.timer.start()
        self._apply_offline_ui()
        if start_recording:
            self._start_recording()
        return True

    def _apply_offline_ui(self):
        offline = getattr(self, "offline_mode", False)
        self.prediction_value.setVisible(not offline)
        self.ssvep_label.setText("SSVEP: 离线" if offline else "SSVEP: --")
        self.paradigm_button.setToolTip(
            "离线采集模式启动范式时不运行识别算法，仅记录标签"
            if offline
            else "使用当前采集连接启动经典 SSVEP 范式（8 目标闭环）"
        )

    def stop(self, prompt_for_export=True):
        self.timer.stop()
        self.source = None
        self._stop_acquisition()
        self._stop_recording(
            notify=prompt_for_export,
            choose_destination=prompt_for_export,
        )
        self._stop_analysis_worker()
        self._close_paradigm_window()
        self._close_mi_paradigm_window()
        self.pending_data.clear()
        self.pending_samples = 0
        self.attention_estimator = None
        self.attention_channel_index = None
        self.ssvep_analyzer = None
        self.ssvep_channel_indices = []
        self.quality_monitor = None
        self.display_filter = None
        self.recording_context = None
        self.ssvep_stimulus_active = True
        self.paradigm_mode = False
        self.mi_mode = False
        self.offline_mode = False
        self.is_paused = False
        self.attention_label.setText("专注度: --")
        self.attention_bar.setValue(0)
        self.ssvep_label.setText("SSVEP: --")
        self.quality_label.setText("信号质量: --")
        self.quality_label.setStyleSheet("")

    def stop_and_back(self):
        self.stop()
        self.go_back()

    def _open_impedance_dialog_from_viewer(self):
        if self.recorder is not None or self.pending_export is not None:
            QMessageBox.warning(
                self,
                "无法检测阻抗",
                "请先停止记录并完成导出，再检测阻抗。",
            )
            return
        if self.paradigm_window is not None or self.mi_paradigm_window is not None:
            QMessageBox.warning(
                self,
                "无法检测阻抗",
                "请先关闭当前范式，再检测阻抗。",
            )
            return
        channels = list(self.canvas.channels)
        if not channels:
            QMessageBox.warning(self, "无法检测阻抗", "当前没有 EEG 通道。")
            return

        mask_names = (
            list(self.current_mask_names)
            if self.current_mask_names is not None
            else build_reference_mask_names(channels)
        )
        sampling_rate = int(self.canvas.sampling_rate)
        reference_range = float(self.current_reference_range)
        simulate = bool(self.current_simulate)
        was_running = self.acquisition_thread is not None

        self.impedance_button.setEnabled(False)
        try:
            if was_running:
                self.status.setText("正在暂停采集以检测阻抗...")
                self.stop(prompt_for_export=False)

            dialog = ChannelSelectionDialog(channels, self)
            QTimer.singleShot(0, dialog._start_impedance_check)
            dialog.exec_()
        finally:
            if was_running:
                self.status.setText("正在恢复 EEG 采集...")
                restarted = self.start(
                    channels=channels,
                    mask_names=mask_names,
                    sampling_rate=sampling_rate,
                    reference_range=reference_range,
                    simulate=simulate,
                )
                if not restarted:
                    QMessageBox.critical(
                        self,
                        "采集恢复失败",
                        "阻抗检测完成后无法恢复原来的 EEG 数据源，请返回后重新开始。",
                    )
            self.impedance_button.setEnabled(True)

    def _tick(self):
        if self.recorder is not None and self.recorder.error:
            self._stop_recording(notify=True)
        self._update_live_recording_info()
        if not self.pending_data:
            return
        chunks = []
        while self.pending_data:
            chunk = self.pending_data.popleft()
            self.pending_samples -= chunk.shape[0]
            chunks.append(chunk)
        data = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
        if not self.is_paused:
            display_data = (
                self.display_filter.apply(data)
                if self.display_filter is not None
                else data
            )
            self.canvas.append(display_data)
        if self.analysis_worker is not None:
            self.analysis_worker.submit(data)

    def _update_live_recording_info(self):
        recorder = self.recorder
        if recorder is None:
            self.record_time_label.setText("记录: 未开始")
            self.label_value.setText(f"标签: {self.current_label_code}")
            return
        sample_index = recorder.current_sample_index()
        elapsed = sample_index / recorder.sampling_rate
        self.current_label_code = recorder.current_label_code()
        self.record_time_label.setText(f"记录: {elapsed:.3f} s")
        self.label_value.setText(f"标签: {self.current_label_code}")

    def _start_analysis_worker(self):
        self.analysis_worker = OnlineAnalysisWorker(
            quality_monitor=self.quality_monitor,
            attention_estimator=self.attention_estimator,
            attention_channel_index=self.attention_channel_index,
            ssvep_analyzer=self.ssvep_analyzer,
            ssvep_channel_indices=self.ssvep_channel_indices,
            ssvep_active_getter=lambda: self.ssvep_stimulus_active,
        )
        self.analysis_worker.signals.results_ready.connect(
            self._apply_analysis_results
        )

    def _stop_analysis_worker(self):
        if self.analysis_worker is None:
            return
        worker, self.analysis_worker = self.analysis_worker, None
        try:
            worker.signals.results_ready.disconnect(self._apply_analysis_results)
        except (TypeError, RuntimeError):
            pass
        worker.stop()

    def _apply_analysis_results(self, results):
        error = results.get("error")
        if error:
            self.status.setText(f"在线分析异常: {error}")
        quality = results.get("quality")
        if quality is not None:
            self._apply_quality(quality)
        attention = results.get("attention")
        if attention is not None:
            self._apply_attention(attention)
        ssvep = results.get("ssvep")
        if ssvep is not None:
            self._apply_ssvep(ssvep)

    def _start_acquisition(self, source_type, source_args, status_text):
        self.acquisition_thread = QThread(self)
        self.acquisition_worker = AcquisitionWorker(source_type, source_args, status_text)
        self.acquisition_worker.moveToThread(self.acquisition_thread)
        self.acquisition_thread.started.connect(self.acquisition_worker.start)
        self.stop_acquisition.connect(self.acquisition_worker.stop)
        self.acquisition_worker.data_ready.connect(self._queue_data)
        self.acquisition_worker.status_changed.connect(self.status.setText)
        self.acquisition_worker.failed.connect(self._acquisition_failed)
        self.acquisition_worker.stopped.connect(
            self.acquisition_thread.quit, Qt.DirectConnection
        )
        self.acquisition_thread.finished.connect(self.acquisition_worker.deleteLater)
        self.acquisition_thread.start()

    def _stop_acquisition(self):
        if self.acquisition_thread is None:
            return

        self.stop_acquisition.emit()
        if not self.acquisition_thread.wait(3000):
            self.status.setText("EEG 采集线程未能及时停止")
            return
        self.acquisition_thread.deleteLater()
        self.acquisition_thread = None
        self.acquisition_worker = None

    def _build_acquisition_source(
        self, simulate, channels, sampling_rate, mask_names, reference_range
    ):
        """构造 (source_type, source_args, status_text, initial_status)；失败返回 None。

        自动刷新阻抗期间采集被暂停，恢复采集时复用同样的 source 构造路径。
        """
        if simulate:
            source_type = SimulatedSource
            source_args = (channels, sampling_rate)
            status_text = f"模拟数据 | {sampling_rate} Hz | {len(channels)} 通道"
            return source_type, source_args, status_text, status_text
        # eego SDK（COM/RPC）必须在主线程完成初始化：在 worker 线程里
        # 首次加载 eego.glue/DLL 会触发 access violation（0x8001010d）
        # 导致进程直接退出。这里在主线程建好数据源，worker 线程只读数据。
        try:
            prebuilt_source = EegoSource(
                channels, mask_names, sampling_rate, reference_range
            )
        except Exception as exc:
            QMessageBox.critical(self, "eego 连接失败", str(exc))
            return None
        source_type = lambda: prebuilt_source  # noqa: E731
        source_args = ()
        status_text = f"eego 在线采集 | {sampling_rate} Hz | {len(channels)} 通道"
        initial_status = f"eego 已连接 | {sampling_rate} Hz | {len(channels)} 通道"
        return source_type, source_args, status_text, initial_status

    def _pause_acquisition_for_impedance(self):
        """自动刷新阻抗前暂停 EEG 采集线程，避免独占式阻抗流与采集互相干扰。

        幂等：已经暂停或无采集线程时直接返回。
        """
        if self._acquisition_paused_for_impedance:
            return
        if self.acquisition_thread is None:
            return
        self._acquisition_paused_for_impedance = True
        self._stop_acquisition()

    def _resume_acquisition_after_impedance(self):
        """阻抗结束后恢复采集线程。

        仅在采集被本方法暂停过时才恢复；用户主动停止的采集不会被重启。
        """
        if not self._acquisition_paused_for_impedance:
            return
        if self.acquisition_thread is not None:
            self._acquisition_paused_for_impedance = False
            return
        if self._acquisition_channels is None:
            self._acquisition_paused_for_impedance = False
            return
        result = self._build_acquisition_source(
            self._acquisition_simulate,
            self._acquisition_channels,
            self._acquisition_sampling_rate,
            self._acquisition_mask_names,
            self._acquisition_reference_range,
        )
        if result is None:
            self._acquisition_paused_for_impedance = False
            self.status.setText("采集恢复失败：无法重建数据源")
            return
        source_type, source_args, status_text, initial_status = result
        self.status.setText(initial_status)
        self._start_acquisition(source_type, source_args, status_text)
        self._acquisition_paused_for_impedance = False

    def _queue_data(self, data):
        data = np.asarray(data, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] == 0:
            return
        self.pending_data.append(data)
        self.received_samples += data.shape[0]
        self.pending_samples += data.shape[0]
        while self.pending_data and self.pending_samples > self.max_pending_samples:
            dropped = self.pending_data.popleft()
            self.pending_samples -= dropped.shape[0]
            self.dropped_samples += dropped.shape[0]
        if self.dropped_samples:
            self.status.setText(f"显示延迟，已跳过 {self.dropped_samples} 个样本")

    def _toggle_recording(self):
        if self.recorder is not None:
            self._stop_recording(notify=True, choose_destination=True)
        elif self.pending_export is not None:
            self._export_pending_recording(notify=True)
        else:
            self._start_recording()

    def _start_recording(self):
        if self.acquisition_worker is None or self.recording_context is None:
            QMessageBox.warning(self, "无法开始记录", "请先开始 EEG 采集。")
            return

        try:
            self.temporary_recording_root = Path(
                tempfile.mkdtemp(prefix="eego_recording_")
            )
            recorder = EEGRecorder(
                self.temporary_recording_root,
                self.canvas.channels,
                self.canvas.sampling_rate,
                self.recording_context,
            )
            recorder.set_label_code(self.current_label_code)
            self.recorder = recorder
            self.acquisition_worker.data_ready.connect(
                self._record_data,
                Qt.DirectConnection,
            )
        except Exception as exc:
            if self.recorder is not None:
                self.recorder.stop()
            self.recorder = None
            self.temporary_recording_root = None
            QMessageBox.critical(self, "无法开始记录", str(exc))
            return

        self.record_button.setText("停止")
        self.recording_label.setText("记录中")
        self.recording_label.setStyleSheet("color:#b42318;")
        self.recording_label.setToolTip("记录将在停止后选择保存位置")
        self._sync_paradigm_record_button()

    def _sync_paradigm_record_button(self):
        if self.paradigm_window is not None:
            self.paradigm_window.update_recording_state(self.recorder is not None)

    def _record_data(self, data):
        recorder = self.recorder
        if recorder is not None:
            recorder.append(data)

    def _stop_recording(self, notify=False, choose_destination=False):
        recorder, self.recorder = self.recorder, None
        if recorder is None:
            return
        if self.acquisition_worker is not None:
            try:
                self.acquisition_worker.data_ready.disconnect(self._record_data)
            except (TypeError, RuntimeError):
                pass

        summary = recorder.stop()
        self.record_button.setText("记录")
        if summary["error"]:
            self.recording_label.setText("记录失败")
            self.recording_label.setStyleSheet("color:#b42318;")
            self.recording_label.setToolTip(summary["error"])
            if notify:
                QMessageBox.critical(self, "记录失败", summary["error"])
            self._sync_paradigm_record_button()
            return

        self.pending_export = summary
        if choose_destination:
            self._export_pending_recording(notify=notify)
            self._sync_paradigm_record_button()
            return

        saved_text = f"记录完成，待导出 {summary['samples_written']} 个样本"
        if summary["dropped_samples"]:
            saved_text += f"，丢弃 {summary['dropped_samples']} 个样本"
        self.recording_label.setText(saved_text)
        self.recording_label.setStyleSheet("color:#b54708;")
        self.recording_label.setToolTip(str(summary["directory"]))
        self.record_button.setText("导出")
        self._sync_paradigm_record_button()

    def _export_pending_recording(self, notify=False):
        if self.pending_export is None:
            return
        default_directory = Path.home() / "Documents"
        if not default_directory.exists():
            default_directory = Path.home()
        directory = QFileDialog.getExistingDirectory(
            self,
            "选择 EEG 记录保存位置",
            str(default_directory),
        )
        if not directory:
            self.recording_label.setText("记录完成，等待导出")
            self.recording_label.setStyleSheet("color:#b54708;")
            self.record_button.setText("导出")
            return

        summary = self.pending_export
        source_directory = Path(summary["directory"])
        target_directory = Path(directory) / source_directory.name
        try:
            if target_directory.exists():
                raise FileExistsError(f"目标文件夹已存在: {target_directory}")
            shutil.move(str(source_directory), str(target_directory))
            if self.temporary_recording_root is not None:
                self.temporary_recording_root.rmdir()
        except Exception as exc:
            self.recording_label.setText("导出失败，可重试")
            self.recording_label.setStyleSheet("color:#b42318;")
            self.recording_label.setToolTip(str(exc))
            self.record_button.setText("导出")
            if notify:
                QMessageBox.critical(self, "导出失败", str(exc))
            return

        self.pending_export = None
        self.temporary_recording_root = None
        saved_text = f"已保存 {summary['samples_written']} 个样本"
        if summary["dropped_samples"]:
            saved_text += f"，丢弃 {summary['dropped_samples']} 个样本"
        self.recording_label.setText(saved_text)
        self.recording_label.setStyleSheet("color:#18794e;")
        self.recording_label.setToolTip(str(target_directory))
        self.record_button.setText("记录")
        if notify:
            QMessageBox.information(
                self,
                "记录已保存",
                f"原始 EEG 数据已导出到：\n{target_directory}",
            )

    def _acquisition_failed(self, message):
        QMessageBox.critical(self, "EEG 采集失败", message)
        self.stop()
        self.go_back()

    def _launch_ssvep_paradigm(self):
        if self.acquisition_worker is None:
            QMessageBox.warning(self, "无法启动范式", "请先开始 EEG 采集。")
            return
        if self.mi_paradigm_window is not None:
            QMessageBox.warning(self, "无法启动范式", "请先关闭运动想象范式。")
            return
        missing = [name for name in SSVEP_CHANNELS if name not in self.canvas.channels]
        if missing:
            QMessageBox.warning(
                self,
                "无法启动范式",
                "SSVEP 范式需要枕区通道：" + "、".join(missing),
            )
            return
        if self.paradigm_window is not None:
            self.paradigm_window.activateWindow()
            self.paradigm_window.raise_()
            return

        chooser = QMessageBox(self)
        chooser.setWindowTitle("选择 SSVEP 范式")
        chooser.setText("请选择要启动的 SSVEP 范式")
        ch4_button = chooser.addButton(
            "经典范式", QMessageBox.ButtonRole.ActionRole
        )
        maze_button = chooser.addButton(
            "迷宫寻路", QMessageBox.ButtonRole.ActionRole
        )
        chooser.addButton(QMessageBox.StandardButton.Cancel)
        chooser.exec()
        selected = chooser.clickedButton()
        if selected is ch4_button:
            self._launch_ssvep_variant("ch4")
        elif selected is maze_button:
            self._launch_ssvep_variant("maze")

    def _launch_ssvep_variant(self, variant):
        """Launch one SSVEP window while sharing the viewer acquisition."""
        if variant not in {"ch4", "maze"}:
            raise ValueError(f"未知 SSVEP 范式: {variant!r}")

        # 宿主模式（ADR: docs/adr/0001）：范式吃 viewer 采集流的数据分接，
        # 不自己开设备；范式窗口自带分析器，viewer 实时分析暂停，
        # 范式窗口关闭后自动恢复
        self._stop_analysis_worker()
        self.paradigm_mode = True
        self.ssvep_stimulus_active = False
        self.ssvep_label.setText("SSVEP: 范式运行中")

        tap = ParadigmDataTap(
            self.canvas.channels, SSVEP_CHANNELS, self.canvas.sampling_rate
        )
        self.acquisition_worker.data_ready.connect(tap.push)

        recording_controller = ParadigmRecordingController(self)

        try:
            common = {
                "sampling_rate": int(self.canvas.sampling_rate),
                "external_source": tap,
                "external_simulated": bool(self.current_simulate),
                "recording_controller": recording_controller,
                "backend": self.algorithm_backend,
            }
            if variant == "ch4":
                window = Ch4ParadigmWindow(
                    reference_range=int(self.current_reference_range),
                    offline=self.offline_mode,
                    **common,
                )
            elif variant == "maze":
                window = MazeSSVEPGameWindow(**common)
        except Exception as exc:
            # 构造失败（如刷新率实测异常）：恢复 viewer 分析，不留半开状态
            self.acquisition_worker.data_ready.disconnect(tap.push)
            self.paradigm_mode = False
            self.ssvep_stimulus_active = True
            self.ssvep_label.setText("SSVEP: --")
            if self._configure_ssvep(self.canvas.channels, self.canvas.sampling_rate):
                self._start_analysis_worker()
            QMessageBox.critical(self, "无法启动范式", str(exc))
            return

        recording_controller._sync_button()

        self.paradigm_tap = tap
        window.event_occurred.connect(self._record_paradigm_event)
        window.window_closed.connect(self._paradigm_closed)
        self.paradigm_window = window
        window.show()

    def _paradigm_phase_changed(self, phase, event):
        self.ssvep_stimulus_active = phase == "stimulus"
        if self.ssvep_stimulus_active and self.ssvep_analyzer is not None:
            self.ssvep_analyzer.reset()

    def _record_paradigm_event(self, event):
        payload = dict(event)
        self.current_label_code = paradigm_label_code(payload)
        if self.recorder is None:
            return
        self.recorder.set_label_for_event(payload)

    def _close_paradigm_window(self):
        window, self.paradigm_window = self.paradigm_window, None
        tap, self.paradigm_tap = self.paradigm_tap, None
        if tap is not None and self.acquisition_worker is not None:
            try:
                self.acquisition_worker.data_ready.disconnect(tap.push)
            except TypeError:
                pass
        if window is not None:
            window.blockSignals(True)
            window.close()

    def _paradigm_closed(self):
        self.paradigm_window = None
        self.paradigm_mode = False
        self.ssvep_stimulus_active = True
        if self.paradigm_tap is not None and self.acquisition_worker is not None:
            try:
                self.acquisition_worker.data_ready.disconnect(self.paradigm_tap.push)
            except TypeError:
                pass
        self.paradigm_tap = None
        ParadigmRecordingController(self).clear_paradigm()
        self.ssvep_label.setText("SSVEP: --")
        if self.acquisition_worker is None:
            return
        self._stop_analysis_worker()
        if self._configure_ssvep(self.canvas.channels, self.canvas.sampling_rate):
            self._start_analysis_worker()

    def _launch_mi_paradigm(self):
        if self.acquisition_worker is None:
            QMessageBox.warning(self, "无法启动范式", "请先开始 EEG 采集。")
            return
        if self.paradigm_window is not None:
            QMessageBox.warning(self, "无法启动范式", "请先关闭 SSVEP 范式。")
            return
        required_channels = ["C3", "CZ", "C4"]
        missing = [name for name in required_channels if name not in self.canvas.channels]
        if missing:
            QMessageBox.warning(
                self,
                "无法启动范式",
                "运动想象范式需要中央区通道：" + "、".join(missing),
            )
            return
        if self.mi_paradigm_window is not None:
            self.mi_paradigm_window.activateWindow()
            self.mi_paradigm_window.raise_()
            return

        self.mi_mode = True
        self.ssvep_stimulus_active = False
        self.mi_paradigm_window = MotorImageryParadigmWindow()
        self.mi_paradigm_window.phase_changed.connect(self._mi_phase_changed)
        self.mi_paradigm_window.event_occurred.connect(self._record_paradigm_event)
        self.mi_paradigm_window.window_closed.connect(self._mi_paradigm_closed)
        self.mi_paradigm_window.show()

    def _mi_phase_changed(self, phase, event):
        self.ssvep_stimulus_active = False

    def _close_mi_paradigm_window(self):
        window, self.mi_paradigm_window = self.mi_paradigm_window, None
        if window is not None:
            window.blockSignals(True)
            window.close()

    def _mi_paradigm_closed(self):
        self.mi_paradigm_window = None
        self.mi_mode = False
        self.ssvep_stimulus_active = True

    def _time_window_changed(self):
        self.canvas.set_seconds(self.window_box.currentData())

    def _sampling_rate_changed(self):
        if self.acquisition_thread is None:
            return
        new_rate = int(self.sampling_rate_box.currentData())
        if new_rate == int(self.canvas.sampling_rate):
            return
        if self.recorder is not None or self.paradigm_window is not None or self.mi_paradigm_window is not None:
            self.sampling_rate_box.blockSignals(True)
            current_index = self.sampling_rate_box.findData(int(self.canvas.sampling_rate))
            self.sampling_rate_box.setCurrentIndex(current_index)
            self.sampling_rate_box.blockSignals(False)
            QMessageBox.warning(
                self,
                "无法切换采样率",
                "请先停止记录并关闭当前范式后再修改采样率。",
            )
            return

        channels = list(self.canvas.channels)
        mask_names = list(self.current_mask_names) if self.current_mask_names is not None else None
        reference_range = self.current_reference_range
        simulate = self.current_simulate
        self.status.setText(f"正在切换到 {new_rate} Hz...")
        self.stop(prompt_for_export=False)
        if not self.start(
            channels=channels,
            mask_names=mask_names,
            sampling_rate=new_rate,
            reference_range=reference_range,
            simulate=simulate,
        ):
            QMessageBox.critical(self, "采样率切换失败", "无法重新启动当前 EEG 数据源。")

    def _configure_channel_window(self, channels, offset=0):
        maximum = max(0, len(channels) - self.canvas.page_size)
        offset = max(0, min(offset, maximum))
        self.channel_scrollbar.blockSignals(True)
        self.channel_scrollbar.setRange(0, maximum)
        self.channel_scrollbar.setPageStep(self.canvas.page_size)
        self.channel_scrollbar.setValue(offset)
        self.channel_scrollbar.blockSignals(False)
        has_overflow = maximum > 0
        self.channel_scrollbar.setVisible(has_overflow)
        self.channel_window_label.setVisible(
            has_overflow
            and (self._viewer_scale is None or self._viewer_scale >= 0.85)
        )
        self._channel_offset_changed(0)

    def _scroll_channel_window(self, step):
        self.channel_scrollbar.setValue(self.channel_scrollbar.value() + step)

    def _channel_offset_changed(self, offset):
        self.canvas.set_channel_offset(offset)
        if not self.canvas.channels:
            return
        start = self.canvas.channel_offset + 1
        end = min(len(self.canvas.channels), start + self.canvas.page_size - 1)
        self.channel_window_label.setText(
            f"通道 {start}-{end}/{len(self.canvas.channels)}"
        )

    def _amplitude_changed(self):
        self.canvas.set_amplitude(self.amplitude_box.currentData())
        index = self.amplitude_box.currentIndex()
        self.amplitude_decrease_button.setEnabled(index > 0)
        self.amplitude_increase_button.setEnabled(
            index < self.amplitude_box.count() - 1
        )

    def _step_amplitude(self, step):
        index = self.amplitude_box.currentIndex()
        new_index = max(
            0,
            min(self.amplitude_box.count() - 1, index + int(step)),
        )
        self.amplitude_box.setCurrentIndex(new_index)

    def _open_filter_dialog(self):
        sampling_rate = (
            self.canvas.sampling_rate
            if hasattr(self.canvas, "sampling_rate")
            else int(self.sampling_rate_box.currentData())
        )
        dialog = DisplayFilterDialog(
            self.display_filter_settings,
            sampling_rate,
            self,
        )
        if dialog.exec_() != QDialog.Accepted:
            return

        self.display_filter_settings = dialog.selected_settings()
        if (
            self.display_filter_settings["enabled"]
            and hasattr(self.canvas, "sampling_rate")
        ):
            self.display_filter = EEGDisplayFilter(
                self.canvas.sampling_rate,
                len(self.canvas.channels),
                self.display_filter_settings,
            )
        else:
            self.display_filter = None
        self.canvas.clear()
        self._update_filter_button()

    def _update_filter_button(self):
        settings = self.display_filter_settings
        if not settings["enabled"]:
            self.filter_display_button.setText("滤波（关）")
            self.filter_display_button.setToolTip(
                "当前显示原始波形；点击配置显示滤波"
            )
            return

        parts = []
        highpass_enabled = settings["highpass_enabled"]
        lowpass_enabled = settings["lowpass_enabled"]
        highpass_hz = settings["highpass_hz"]
        lowpass_hz = settings["lowpass_hz"]
        if highpass_enabled and lowpass_enabled:
            parts.append(f"{highpass_hz:g}-{lowpass_hz:g} Hz")
        elif highpass_enabled:
            parts.append(f"高通 {highpass_hz:g} Hz")
        elif lowpass_enabled:
            parts.append(f"低通 {lowpass_hz:g} Hz")

        notch_labels = {
            "none": "无陷波",
            "50": "50 Hz 陷波",
            "60": "60 Hz 陷波",
            "50_100": "50/100 Hz 陷波",
            "60_120": "60/120 Hz 陷波",
        }
        parts.append(notch_labels.get(settings["notch_mode"], "无陷波"))
        if settings["car_enabled"]:
            parts.append("平均重参考")
        if not parts:
            parts.append("无处理")

        self.filter_display_button.setText("滤波（开）")
        self.filter_display_button.setToolTip(
            "当前显示处理：" + "，".join(parts)
            + "；仅影响屏幕显示，不改变原始记录和信号质量检测"
        )

    def _adjust_waveform_zoom(self, step):
        offset = self.canvas.channel_offset
        if self.canvas.adjust_zoom(step):
            self._configure_channel_window(self.canvas.channels, offset)

    def _pause_toggled(self, paused):
        self.is_paused = bool(paused)
        self.pause_button.setText("继续" if paused else "暂停")

    def _apply_quality(self, result):
        state, color, good_count, total, detail = result
        self.quality_label.setText(
            f"信号质量: {state} · {good_count}/{total}"
        )
        self.quality_label.setStyleSheet(f"color:{color};")
        self.quality_label.setToolTip(detail or "所有已选通道均通过基础质量检查")

    def _configure_attention(self, channels, sampling_rate):
        if "FPZ" not in channels:
            self.attention_estimator = None
            self.attention_channel_index = None
            self.attention_label.setText("专注度: 需选择 FPZ")
            self.attention_bar.setValue(0)
            return

        self.attention_channel_index = channels.index("FPZ")
        self.attention_estimator = SingleChannelAttentionEstimator(sampling_rate)
        self.attention_label.setText("专注度: 采集中")
        self.attention_bar.setValue(0)

    def _apply_attention(self, result):
        self.attention_bar.setValue(int(round(result.score)))
        if result.confidence <= 0:
            self.attention_label.setText("专注度: 校准中")
        elif result.valid:
            self.attention_label.setText(f"专注度: {result.score:0.0f}")
        else:
            self.attention_label.setText(f"专注度: {result.score:0.0f} 低置信")

    def _configure_ssvep(
        self,
        channels,
        sampling_rate,
        frequencies=None,
        update_seconds=1.0,
    ):
        self.ssvep_channel_indices = [
            channels.index(name) for name in SSVEP_CHANNELS if name in channels
        ]
        if not self.ssvep_channel_indices:
            self.ssvep_analyzer = None
            self.ssvep_label.setText("SSVEP: 需选择枕区")
            return True

        try:
            self.ssvep_analyzer = OnlineSSVEPAnalyzer(
                sampling_rate=sampling_rate,
                frequencies=frequencies,
                window_seconds=2.0,
                update_seconds=update_seconds,
                allow_fallback=True,
            )
        except Exception as exc:
            QMessageBox.critical(self, "SSVEP 初始化失败", str(exc))
            self.ssvep_analyzer = None
            return False

        freqs = self.ssvep_analyzer.frequencies
        backend = "FBSCCA" if self.ssvep_analyzer.backend == "metabci_fbscca" else "频谱"
        self.ssvep_label.setText(f"SSVEP: {len(freqs)}目标 {backend}准备中")
        return True

    def _apply_ssvep(self, result):
        if not result.valid:
            self.current_prediction_text = "采集中"
            self.prediction_value.setText("预测: 采集中")
            self.ssvep_label.setText("SSVEP: 收集窗口")
            return

        prediction_text = (
            f"目标{result.label} / {result.frequency:.1f} Hz / "
            f"置信度 {result.confidence:.2f}"
        )
        self.current_prediction_text = prediction_text
        self.prediction_value.setText(f"预测: {prediction_text}")
        self.ssvep_label.setText("SSVEP: 实时分析中")
        if self.paradigm_window is not None:
            self.paradigm_window.accept_prediction(result)


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("eego EEG 在线显示")
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1180, 760)
        else:
            available = screen.availableGeometry()
            self.resize(
                min(1600, max(640, int(available.width() * 0.78))),
                min(1000, max(480, int(available.height() * 0.78))),
            )
        self.setMinimumSize(640, 480)

        layout = QVBoxLayout(self)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack)

        self.selection = SelectionPage(self.start_viewer)
        self.viewer = ViewerPage(self.show_selection)
        self.stack.addWidget(self.selection)
        self.stack.addWidget(self.viewer)

    def start_viewer(self, **kwargs):
        if self.viewer.start(**kwargs):
            self.stack.setCurrentWidget(self.viewer)

    def show_selection(self):
        self.stack.setCurrentWidget(self.selection)

    def closeEvent(self, event):
        self.viewer.stop(prompt_for_export=False)
        event.accept()


def configure_application_style(app):
    screen = app.primaryScreen()
    font_size = 10.0
    button_padding = "6px 10px"
    input_padding = "4px"
    if screen is not None:
        logical_dpi = screen.logicalDotsPerInch()
        available = screen.availableGeometry()
        is_compact = available.width() <= 1600 or available.height() <= 900
        is_high_resolution = available.width() >= 2560
        if is_compact:
            font_size = 9.5
            button_padding = "4px 8px"
            input_padding = "3px"
        elif logical_dpi >= 120 or is_high_resolution:
            font_size = 11.0

    application_font = QFont("Microsoft YaHei")
    application_font.setPointSizeF(font_size)
    app.setFont(application_font)
    app.setStyleSheet(
        "QWidget { font-family: Microsoft YaHei, Arial; }"
        f"QPushButton {{ padding: {button_padding}; }}"
        f"QSpinBox, QDoubleSpinBox, QComboBox {{ padding: {input_padding}; }}"
    )


def main():
    app = QApplication(sys.argv)
    configure_application_style(app)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
