import argparse
import math
import random
import sys
import time
from collections import Counter

import numpy as np
from PyQt5.QtCore import QPoint, Qt, QTimer
from PyQt5.QtGui import QColor, QFont, QPainter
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

from ssvep_online_analyzer import OnlineSSVEPAnalyzer


SSVEP_CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]

# Eight-target setup with integer SSVEP coding frequencies: 8, 9, ..., 15 Hz.
DEFAULT_FREQUENCIES = np.arange(8, 16, dtype=np.float64)
TARGET_SYMBOLS = list("ABCDEFGH")
STIMULUS_GRAY_MIN = 30
STIMULUS_GRAY_MAX = 230
IDLE_GRAY = 70

# Trial timeline.
REST_SECONDS = 1.5
CUE_SECONDS = 1.0
STIMULUS_SECONDS = 4.0
FEEDBACK_SECONDS = 1.0
INTERVAL_SECONDS = 0.8

# Online recognition settings.
SSVEP_WINDOW_SECONDS = 1.5
SSVEP_UPDATE_SECONDS = 0.2
ANALYSIS_START_SECONDS = SSVEP_WINDOW_SECONDS


class EegoSource:
    def __init__(self, sampling_rate, reference_range):
        from eego_record import EegoDriver

        self.channels = SSVEP_CHANNELS
        self.driver = EegoDriver(
            sampling_rate=sampling_rate,
            reference_channels=SSVEP_CHANNELS,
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
    def __init__(self, sampling_rate, target_frequency_getter):
        self.sampling_rate = sampling_rate
        self.target_frequency_getter = target_frequency_getter
        self.phase = 0

    def read(self):
        n_samples = max(1, int(self.sampling_rate * 0.03))
        t = (np.arange(n_samples) + self.phase) / self.sampling_rate
        target_frequency = self.target_frequency_getter()
        rows = []
        for channel_index in range(len(SSVEP_CHANNELS)):
            noise = np.random.normal(0, 4.0, size=n_samples)
            if target_frequency is None:
                rows.append(noise)
                continue
            phase_offset = channel_index * 0.25
            signal = 18.0 * np.sin(2 * math.pi * target_frequency * t + phase_offset)
            signal += 6.0 * np.sin(2 * math.pi * target_frequency * 2 * t + phase_offset)
            rows.append(signal + noise)
        self.phase += n_samples
        return np.vstack(rows).T


class FlickerTarget(QWidget):
    def __init__(self, symbol, label, frequency):
        super().__init__()
        self.symbol = symbol
        self.label = label
        self.frequency = float(frequency)
        self.is_cued = False
        self.is_active = False
        self.setMinimumSize(96, 76)

    def set_cued(self, is_cued):
        self.is_cued = is_cued
        self.update()

    def set_active(self, is_active):
        self.is_active = is_active
        self.update()

    def _sine_gray_value(self):
        elapsed = time.perf_counter()
        luminance = 0.5 + 0.5 * math.sin(2 * math.pi * self.frequency * elapsed)
        gray_range = STIMULUS_GRAY_MAX - STIMULUS_GRAY_MIN
        return int(STIMULUS_GRAY_MIN + luminance * gray_range)

    def paintEvent(self, event):
        value = self._sine_gray_value() if self.is_active else IDLE_GRAY
        text_value = 255 - value if self.is_active else 210

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(value, value, value))

        if self.is_cued:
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


class SSVEPParadigmWindow(QWidget):
    def __init__(self, sampling_rate, reference_range, simulate):
        super().__init__()
        self.setWindowTitle("SSVEP Online Paradigm")
        self.resize(1280, 820)

        self.sampling_rate = int(sampling_rate)
        self.reference_range = int(reference_range)
        self.simulate = bool(simulate)
        self.frequencies = DEFAULT_FREQUENCIES.astype(np.float64)

        self.source = None
        self.analyzer = None
        self.started = False
        self.current_target = None
        self.trial_predictions = []
        self.total_trials = 0
        self.correct_trials = 0
        self.output_symbols = ""
        self.phase = "idle"
        self.phase_started_at = time.perf_counter()

        self.targets = []
        self._build_ui()

        self.render_timer = QTimer(self)
        self.render_timer.timeout.connect(self._refresh_targets)
        self.render_timer.start(16)

        self.data_timer = QTimer(self)
        self.data_timer.timeout.connect(self._tick)

        self.trial_timer = QTimer(self)
        self.trial_timer.timeout.connect(self._advance_trial_state)
        self.trial_timer.start(50)

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 10, 14, 14)
        root.setSpacing(8)
        self.setStyleSheet("background:#030305; color:#f4f4f5;")

        top = QHBoxLayout()
        self.output_label = QLabel("Output: >")
        self.output_label.setFont(QFont("Consolas", 16, QFont.Weight.Bold))
        self.output_label.setMinimumWidth(180)
        self.phase_label = QLabel("Phase: idle")
        self.phase_label.setFont(QFont("Microsoft YaHei", 15, QFont.Weight.Bold))
        self.result_label = QLabel("Result: --")
        self.result_label.setFont(QFont("Microsoft YaHei", 13))
        self.accuracy_label = QLabel("Accuracy: --")
        self.accuracy_label.setFont(QFont("Microsoft YaHei", 12))

        self.srate_box = QSpinBox()
        self.srate_box.setRange(128, 5000)
        self.srate_box.setValue(self.sampling_rate)
        self.srate_box.setSingleStep(128)

        self.range_box = QComboBox()
        self.range_box.addItems(["1", "4", "8"])
        self.range_box.setCurrentText(str(self.reference_range))

        self.simulate_box = QCheckBox("Sim")
        self.simulate_box.setChecked(self.simulate)

        self.start_button = QPushButton("Start")
        self.start_button.clicked.connect(self.start)
        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop)
        self.next_button = QPushButton("Next")
        self.next_button.clicked.connect(self._begin_rest)

        top.addWidget(self.output_label, 2)
        top.addWidget(self.phase_label, 2)
        top.addWidget(self.result_label, 2)
        top.addWidget(self.accuracy_label, 1)
        top.addStretch(1)
        top.addWidget(QLabel("Srate"))
        top.addWidget(self.srate_box)
        top.addWidget(QLabel("Range"))
        top.addWidget(self.range_box)
        top.addWidget(self.simulate_box)
        top.addWidget(self.start_button)
        top.addWidget(self.stop_button)
        top.addWidget(self.next_button)
        root.addLayout(top)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color:#74777f; background:#74777f;")
        root.addWidget(line)

        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        columns = 4
        for index, frequency in enumerate(self.frequencies):
            symbol = TARGET_SYMBOLS[index]
            target = FlickerTarget(symbol, index + 1, frequency)
            self.targets.append(target)
            row = index // columns
            column = index % columns
            grid.addWidget(target, row, column)
            grid.setColumnStretch(column, 1)
            grid.setRowStretch(row, 1)
        root.addLayout(grid, 1)

    def start(self):
        if self.started:
            return

        self.sampling_rate = int(self.srate_box.value())
        self.reference_range = int(self.range_box.currentText())
        self.simulate = self.simulate_box.isChecked()

        try:
            self.analyzer = OnlineSSVEPAnalyzer(
                sampling_rate=self.sampling_rate,
                frequencies=self.frequencies,
                window_seconds=SSVEP_WINDOW_SECONDS,
                update_seconds=SSVEP_UPDATE_SECONDS,
                allow_fallback=True,
                # 本流程是既有整数频率范式，固定使用 FBSCCA，
                # 不受分析器默认后端切换（SCCA）影响
                backend="fbscca",
            )
            if self.simulate:
                self.source = SimulatedSource(self.sampling_rate, self._active_frequency)
            else:
                self.source = EegoSource(self.sampling_rate, self.reference_range)
        except Exception as exc:
            QMessageBox.critical(self, "Start failed", str(exc))
            self.source = None
            self.analyzer = None
            return

        self.started = True
        self.total_trials = 0
        self.correct_trials = 0
        self.output_symbols = ""
        self.result_label.setText("Result: collecting")
        self.accuracy_label.setText("Accuracy: --")
        self.output_label.setText("Output: >")
        self.data_timer.start(30)
        self._begin_rest()

    def stop(self):
        self.started = False
        self.data_timer.stop()
        self.source = None
        self.analyzer = None
        self.current_target = None
        self.trial_predictions = []
        self.phase = "idle"
        self.phase_label.setText("Phase: stopped")
        self.result_label.setText("Result: --")
        for target in self.targets:
            target.set_cued(False)
            target.set_active(False)

    def _refresh_targets(self):
        for target in self.targets:
            target.update()

    def _active_frequency(self):
        if self.phase != "stimulus" or self.current_target is None:
            return None
        return float(self.frequencies[self.current_target - 1])

    def _begin_rest(self):
        if not self.started:
            return
        self.phase = "rest"
        self.phase_started_at = time.perf_counter()
        self.current_target = None
        self.trial_predictions = []
        self.phase_label.setText("Phase: rest")
        for target in self.targets:
            target.set_cued(False)
            target.set_active(False)

    def _begin_cue(self):
        self.phase = "cue"
        self.phase_started_at = time.perf_counter()
        self.current_target = random.randint(1, len(self.frequencies))
        self.trial_predictions = []
        symbol = TARGET_SYMBOLS[self.current_target - 1]
        frequency = self.frequencies[self.current_target - 1]
        self.phase_label.setText(f"Phase: cue | look at {symbol} ({frequency:.1f} Hz)")
        for index, target in enumerate(self.targets, start=1):
            target.set_cued(index == self.current_target)
            target.set_active(False)

    def _begin_stimulus(self):
        self.phase = "stimulus"
        self.phase_started_at = time.perf_counter()
        self.trial_predictions = []
        symbol = TARGET_SYMBOLS[self.current_target - 1]
        frequency = self.frequencies[self.current_target - 1]
        self.phase_label.setText(f"Phase: stimulus | look at {symbol} ({frequency:.1f} Hz)")
        for index, target in enumerate(self.targets, start=1):
            target.set_cued(index == self.current_target)
            target.set_active(True)

    def _begin_feedback(self):
        self._finish_trial()
        self.phase = "feedback"
        self.phase_started_at = time.perf_counter()
        for target in self.targets:
            target.set_active(False)

    def _begin_interval(self):
        self.phase = "interval"
        self.phase_started_at = time.perf_counter()
        self.current_target = None
        self.trial_predictions = []
        self.phase_label.setText("Phase: interval")
        for target in self.targets:
            target.set_cued(False)
            target.set_active(False)

    def _advance_trial_state(self):
        if not self.started:
            return
        elapsed = time.perf_counter() - self.phase_started_at
        if self.phase == "rest" and elapsed >= REST_SECONDS:
            self._begin_cue()
        elif self.phase == "cue" and elapsed >= CUE_SECONDS:
            self._begin_stimulus()
        elif self.phase == "stimulus" and elapsed >= STIMULUS_SECONDS:
            self._begin_feedback()
        elif self.phase == "feedback" and elapsed >= FEEDBACK_SECONDS:
            self._begin_interval()
        elif self.phase == "interval" and elapsed >= INTERVAL_SECONDS:
            self._begin_rest()

    def _finish_trial(self):
        if self.current_target is None:
            return
        self.total_trials += 1

        target_symbol = TARGET_SYMBOLS[self.current_target - 1]
        if self.trial_predictions:
            predicted = Counter(self.trial_predictions).most_common(1)[0][0]
            predicted_symbol = TARGET_SYMBOLS[predicted - 1]
            if predicted == self.current_target:
                self.correct_trials += 1
            self.output_symbols += predicted_symbol
            self.output_label.setText(f"Output: >{self.output_symbols}")
            self.phase_label.setText(f"Phase: feedback | target {target_symbol}, result {predicted_symbol}")
        else:
            self.phase_label.setText(f"Phase: feedback | target {target_symbol}, no valid result")

        accuracy = 100.0 * self.correct_trials / max(self.total_trials, 1)
        self.accuracy_label.setText(
            f"Accuracy: {self.correct_trials}/{self.total_trials} ({accuracy:.1f}%)"
        )

    def _tick(self):
        if not self.started or self.source is None or self.analyzer is None:
            return
        data = self.source.read()
        if data is None or data.shape[0] == 0:
            return

        result = self.analyzer.update(data)
        if result is None:
            return
        if not result.valid:
            self.result_label.setText("Result: collecting")
            return

        symbol = TARGET_SYMBOLS[result.label - 1]
        self.result_label.setText(
            f"Result: {symbol} | target {result.label} {result.frequency:.1f} Hz conf {result.confidence:.2f}"
        )

        phase_elapsed = time.perf_counter() - self.phase_started_at
        if self.phase == "stimulus" and phase_elapsed >= ANALYSIS_START_SECONDS:
            self.trial_predictions.append(result.label)


def main():
    parser = argparse.ArgumentParser(description="SSVEP online paradigm with MetaBCI FBSCCA recognition.")
    parser.add_argument("--sampling-rate", type=int, default=1000)
    parser.add_argument("--reference-range", type=int, default=1, choices=[1, 4, 8])
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()

    app = QApplication(sys.argv)
    app.setStyleSheet(
        "QWidget { font-family: Microsoft YaHei, Arial; font-size: 13px; }"
        "QPushButton { padding: 6px 12px; }"
        "QSpinBox, QComboBox { padding: 4px; }"
    )
    window = SSVEPParadigmWindow(
        sampling_rate=args.sampling_rate,
        reference_range=args.reference_range,
        simulate=args.simulate,
    )
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
