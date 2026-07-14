import math
import sys
import time
from collections import deque

import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from attention_estimator import SingleChannelAttentionEstimator
from ssvep_online_analyzer import OnlineSSVEPAnalyzer

CHANNELS_64 = [
    "FP1", "FPZ", "FP2",
    "AF3", "AF4",
    "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8",
    "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8",
    "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8",
    "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8",
    "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8",
    "PO7", "PO5", "PO3", "POZ", "PO4", "PO6", "PO8",
    "O1", "OZ", "O2",
    "CB1", "CB2", "M1", "M2",
]


# Normalized positions in a head-shaped map. They are for UI selection only;
# physical channel selection still follows CHANNELS_64 order.
CHANNEL_POSITIONS = {
    "FP1": (0.42, 0.12), "FPZ": (0.50, 0.08), "FP2": (0.58, 0.12),
    "AF3": (0.34, 0.20), "AF4": (0.66, 0.20),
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
}

SSVEP_CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]


class ElectrodeMap(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(780, 620)
        self.buttons = {}
        for channel in CHANNELS_64:
            button = QPushButton(channel, self)
            button.setCheckable(True)
            button.setFixedSize(44, 32)
            button.setFont(QFont("Arial", 8))
            button.setToolTip(channel)
            self.buttons[channel] = button
        self._update_button_styles()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        margin = 44
        width = self.width() - margin * 2
        height = self.height() - margin * 2
        for channel, button in self.buttons.items():
            x_norm, y_norm = CHANNEL_POSITIONS[channel]
            x = margin + x_norm * width - button.width() / 2
            y = margin + y_norm * height - button.height() / 2
            button.move(int(x), int(y))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#f7f8fb"))

        margin = 72
        head_rect = self.rect().adjusted(margin, 28, -margin, -36)
        painter.setPen(QPen(QColor("#1f2933"), 2))
        painter.setBrush(QColor("#ffffff"))
        painter.drawEllipse(head_rect)

        nose_x = self.width() // 2
        painter.drawLine(nose_x - 32, 31, nose_x, 6)
        painter.drawLine(nose_x + 32, 31, nose_x, 6)

        ear_y = self.height() // 2
        painter.drawEllipse(31, ear_y - 48, 58, 96)
        painter.drawEllipse(self.width() - 89, ear_y - 48, 58, 96)

        self._update_button_styles()

    def _update_button_styles(self):
        for channel, button in self.buttons.items():
            if button.isChecked():
                bg = "#1f77b4"
                fg = "#ffffff"
                border = "#155a8a"
            else:
                bg = "#ffffff"
                fg = "#263238"
                border = "#98a2b3"
            button.setStyleSheet(
                "QPushButton {"
                f"background:{bg}; color:{fg}; border:1px solid {border};"
                "border-radius:16px; padding:0;"
                "}"
                "QPushButton:hover { border:2px solid #1f77b4; }"
            )

    def selected_channels(self):
        return [name for name in CHANNELS_64 if self.buttons[name].isChecked()]

    def selected_mask_names(self):
        selected = set(self.selected_channels())
        return [name if name in selected else None for name in CHANNELS_64]

    def set_selected(self, channels):
        selected = set(channels)
        for name, button in self.buttons.items():
            button.setChecked(name in selected)
        self.update()


class SelectionPage(QWidget):
    def __init__(self, on_start):
        super().__init__()
        self.on_start = on_start
        root = QVBoxLayout(self)

        title = QLabel("选择 EEG 电极")
        title.setFont(QFont("Microsoft YaHei", 18, QFont.Weight.Bold))
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(title)

        self.map = ElectrodeMap()
        root.addWidget(self.map, 1)

        controls = QHBoxLayout()
        self.srate = QSpinBox()
        self.srate.setRange(128, 5000)
        self.srate.setValue(1000)
        self.srate.setSingleStep(128)

        self.range_box = QComboBox()
        self.range_box.addItems(["1", "4", "8"])

        self.simulate = QCheckBox("没有设备时使用模拟数据")
        self.simulate.setChecked(False)

        select_visual = QPushButton("选择枕区 SSVEP")
        select_visual.clicked.connect(lambda: self.map.set_selected(SSVEP_CHANNELS))

        select_attention = QPushButton("选择 Fpz 专注度")
        select_attention.clicked.connect(lambda: self.map.set_selected(["FPZ"]))

        select_all = QPushButton("全选")
        select_all.clicked.connect(lambda: self.map.set_selected(CHANNELS_64))
        clear = QPushButton("清空")
        clear.clicked.connect(lambda: self.map.set_selected([]))

        start = QPushButton("开始实时显示")
        start.setMinimumHeight(38)
        start.clicked.connect(self._start)

        controls.addWidget(QLabel("采样率"))
        controls.addWidget(self.srate)
        controls.addWidget(QLabel("参考量程"))
        controls.addWidget(self.range_box)
        controls.addWidget(self.simulate)
        controls.addStretch(1)
        controls.addWidget(select_visual)
        controls.addWidget(select_attention)
        controls.addWidget(select_all)
        controls.addWidget(clear)
        controls.addWidget(start)
        root.addLayout(controls)

        self.map.set_selected(SSVEP_CHANNELS)

    def _start(self):
        channels = self.map.selected_channels()
        if not channels:
            QMessageBox.warning(self, "请选择电极", "至少选择一个电极后再开始。")
            return
        self.on_start(
            channels=channels,
            mask_names=self.map.selected_mask_names(),
            sampling_rate=self.srate.value(),
            reference_range=int(self.range_box.currentText()),
            simulate=self.simulate.isChecked(),
        )


class EegoSource:
    def __init__(self, channels, mask_names, sampling_rate, reference_range):
        from eego_record import EegoDriver

        self.channels = channels
        self.sampling_rate = sampling_rate
        self.driver = EegoDriver(
            sampling_rate=sampling_rate,
            reference_channels=mask_names,
            reference_range=reference_range,
            bipolar_channels=[],
            buffer_size=max(sampling_rate * 10, 4096),
        )

    def read(self):
        eeg_data, _ = self.driver.get_data()
        if eeg_data is None or eeg_data.shape[0] == 0:
            return None
        return eeg_data[:, :len(self.channels)] * 1e6


class SimulatedSource:
    def __init__(self, channels, sampling_rate):
        self.channels = channels
        self.sampling_rate = sampling_rate
        self.phase = 0

    def read(self):
        n_samples = max(1, int(self.sampling_rate * 0.03))
        t = (np.arange(n_samples) + self.phase) / self.sampling_rate
        rows = []
        for index, _ in enumerate(self.channels):
            freq = 8 + (index % 8) * 1.5
            signal = 25 * np.sin(2 * math.pi * freq * t)
            signal += 8 * np.sin(2 * math.pi * 50 * t)
            signal += np.random.normal(0, 4, size=n_samples)
            rows.append(signal)
        self.phase += n_samples
        return np.vstack(rows).T


class WaveformCanvas(QWidget):
    def __init__(self):
        super().__init__()
        self.channels = []
        self.buffer = None
        self.setMinimumSize(960, 560)
        self.seconds = 5
        self.gain = 1.0

    def configure(self, channels, sampling_rate):
        self.channels = channels
        self.sampling_rate = sampling_rate
        self.max_samples = int(self.seconds * sampling_rate)
        self.buffer = deque(maxlen=self.max_samples)
        self.update()

    def append(self, data):
        if self.buffer is None or data is None:
            return
        for row in data:
            self.buffer.append(row)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#101820"))

        if not self.channels or not self.buffer:
            painter.setPen(QColor("#e5e7eb"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "等待 EEG 数据...")
            return

        data = np.asarray(self.buffer, dtype=np.float64)
        if data.ndim != 2 or data.shape[0] < 2:
            return

        left = 76
        right = self.width() - 20
        top = 24
        bottom = self.height() - 28
        plot_w = max(1, right - left)
        plot_h = max(1, bottom - top)
        n_channels = len(self.channels)
        row_h = plot_h / n_channels

        painter.setPen(QPen(QColor("#263442"), 1))
        for i in range(n_channels + 1):
            y = top + i * row_h
            painter.drawLine(left, int(y), right, int(y))

        visible = data[-self.max_samples:, :n_channels]
        visible = visible - np.nanmean(visible, axis=0, keepdims=True)
        scale_uv = max(20.0, 80.0 / self.gain)

        for ch_idx, name in enumerate(self.channels):
            center_y = top + row_h * (ch_idx + 0.5)
            painter.setPen(QColor("#d6e2f0"))
            painter.drawText(10, int(center_y + 4), name)

            values = np.clip(visible[:, ch_idx] / scale_uv, -0.48, 0.48)
            x_values = np.linspace(left, right, len(values))
            y_values = center_y - values * row_h

            pen = QPen(QColor("#49d17d"), 1.4)
            painter.setPen(pen)
            last_x = int(x_values[0])
            last_y = int(y_values[0])
            for x, y in zip(x_values[1:], y_values[1:]):
                painter.drawLine(last_x, last_y, int(x), int(y))
                last_x, last_y = int(x), int(y)

        painter.setPen(QColor("#9fb3c8"))
        painter.drawText(left, self.height() - 8, f"{self.seconds}s window | scale ~ {scale_uv:.0f} uV/row")


class ViewerPage(QWidget):
    def __init__(self, go_back):
        super().__init__()
        self.go_back = go_back
        self.source = None
        self.attention_estimator = None
        self.attention_channel_index = None
        self.ssvep_analyzer = None
        self.ssvep_channel_indices = []

        root = QVBoxLayout(self)
        header = QHBoxLayout()

        self.status = QLabel("未开始")
        self.status.setFont(QFont("Microsoft YaHei", 11))

        self.attention_label = QLabel("专注度: --")
        self.attention_label.setMinimumWidth(96)

        self.attention_bar = QProgressBar()
        self.attention_bar.setRange(0, 100)
        self.attention_bar.setValue(0)
        self.attention_bar.setFixedWidth(180)
        self.attention_bar.setTextVisible(False)
        self.attention_bar.setToolTip("基于 Fpz 单通道 beta/(theta+alpha) 的实时估计值")

        self.ssvep_label = QLabel("SSVEP: --")
        self.ssvep_label.setMinimumWidth(180)
        self.ssvep_label.setToolTip("基于 MetaBCI FBSCCA 的连续滑窗在线分析")

        back = QPushButton("返回选择")
        back.clicked.connect(self.stop_and_back)

        self.gain = QSpinBox()
        self.gain.setRange(1, 10)
        self.gain.setValue(1)
        self.gain.valueChanged.connect(self._gain_changed)

        header.addWidget(self.status)
        header.addStretch(1)
        header.addWidget(self.attention_label)
        header.addWidget(self.attention_bar)
        header.addWidget(self.ssvep_label)
        header.addWidget(QLabel("增益"))
        header.addWidget(self.gain)
        header.addWidget(back)
        root.addLayout(header)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        root.addWidget(line)

        self.canvas = WaveformCanvas()
        root.addWidget(self.canvas, 1)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)

    def start(self, channels, mask_names, sampling_rate, reference_range, simulate):
        self.stop()
        self.canvas.configure(channels, sampling_rate)
        self._configure_attention(channels, sampling_rate)
        if not self._configure_ssvep(channels, sampling_rate):
            return False
        if simulate:
            self.source = SimulatedSource(channels, sampling_rate)
            self.status.setText(f"模拟数据 | {sampling_rate} Hz | {len(channels)} 通道")
        else:
            try:
                self.source = EegoSource(channels, mask_names, sampling_rate, reference_range)
                self.status.setText(f"eego 在线采集 | {sampling_rate} Hz | {len(channels)} 通道")
            except Exception as exc:
                QMessageBox.critical(self, "eego 连接失败", str(exc))
                self.source = None
                return False
        self.timer.start(30)
        return True

    def stop(self):
        self.timer.stop()
        self.source = None
        self.attention_estimator = None
        self.attention_channel_index = None
        self.ssvep_analyzer = None
        self.ssvep_channel_indices = []
        self.attention_label.setText("专注度: --")
        self.attention_bar.setValue(0)
        self.ssvep_label.setText("SSVEP: --")

    def stop_and_back(self):
        self.stop()
        self.go_back()

    def _tick(self):
        if self.source is None:
            return
        data = self.source.read()
        self.canvas.append(data)
        self._update_attention(data)
        self._update_ssvep(data)

    def _gain_changed(self, value):
        self.canvas.gain = float(value)
        self.canvas.update()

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

    def _update_attention(self, data):
        if (
            self.attention_estimator is None
            or self.attention_channel_index is None
            or data is None
            or data.shape[0] == 0
        ):
            return

        samples = data[:, self.attention_channel_index]
        result = self.attention_estimator.update(samples)
        self.attention_bar.setValue(int(round(result.score)))
        if result.confidence <= 0:
            self.attention_label.setText("专注度: 校准中")
        elif result.valid:
            self.attention_label.setText(f"专注度: {result.score:0.0f}")
        else:
            self.attention_label.setText(f"专注度: {result.score:0.0f} 低置信")

    def _configure_ssvep(self, channels, sampling_rate):
        self.ssvep_channel_indices = [
            channels.index(name) for name in SSVEP_CHANNELS if name in channels
        ]
        if not self.ssvep_channel_indices:
            self.ssvep_analyzer = None
            self.ssvep_label.setText("SSVEP: 需选择枕区")
            return True

        try:
            self.ssvep_analyzer = OnlineSSVEPAnalyzer(sampling_rate=sampling_rate)
        except Exception as exc:
            QMessageBox.critical(self, "SSVEP 初始化失败", str(exc))
            self.ssvep_analyzer = None
            return False

        freqs = self.ssvep_analyzer.frequencies
        backend = "FBSCCA" if self.ssvep_analyzer.backend == "metabci_fbscca" else "频谱"
        self.ssvep_label.setText(f"SSVEP: {len(freqs)}目标 {backend}准备中")
        return True

    def _update_ssvep(self, data):
        if (
            self.ssvep_analyzer is None
            or not self.ssvep_channel_indices
            or data is None
            or data.shape[0] == 0
        ):
            return

        result = self.ssvep_analyzer.update(data[:, self.ssvep_channel_indices])
        if result is None:
            return
        if not result.valid:
            self.ssvep_label.setText("SSVEP: 收集窗口")
            return

        self.ssvep_label.setText(
            f"SSVEP: 目标{result.label} {result.frequency:.1f}Hz 置信{result.confidence:.2f}"
        )


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("eego EEG 在线显示")
        self.resize(1180, 760)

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
        self.viewer.stop()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(
        "QWidget { font-family: Microsoft YaHei, Arial; font-size: 13px; }"
        "QPushButton { padding: 6px 12px; }"
        "QSpinBox, QComboBox { padding: 4px; }"
    )
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
