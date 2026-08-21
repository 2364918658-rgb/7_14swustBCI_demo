# -*- coding: utf-8 -*-
"""Four-command SSVEP games hosted by :mod:`eego_online_viewer`.

The games intentionally keep their self-paced EEG windows unlabeled.  All four
targets flicker at once, so the attended target is not known until the online
classifier returns a prediction.  Predictions and game state are written to a
separate ``game_log.json`` artifact instead of being presented as ground truth
in ``paradigm_label``.
"""

from collections import Counter
import math
import time

import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen
from PyQt5.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from metabci.brainstim.sampled_sinusoid import sampled_sinusoid_value
from ssvep_ch4_paradigm import (
    ANALYSIS_FINALIZE_TIMEOUT_SECONDS,
    ANALYSIS_WINDOW_SECONDS,
    ANALYZER_UPDATE_SECONDS,
    ParadigmAnalysisWorker,
    SSVEP_CHANNELS,
    measure_refresh_rate,
)
from ssvep_online_analyzer import OnlineSSVEPAnalyzer, validate_backend


# 游戏频率独立于经典 8 目标范式；后者仍保持 8--15 Hz 的原始配置。
GAME_FREQUENCIES = np.asarray((8.0, 11.0, 14.0, 17.0), dtype=np.float64)
TARGET_PHASE = 0.0
DECISION_SECONDS = 2.0
# 每次识别后的反馈/间隔，给用户转移视线和观察游戏状态的时间。
FEEDBACK_SECONDS = 2.0

# Target index order follows the existing SSVEP label convention.
DIRECTION_BY_TARGET = {1: "up", 2: "right", 3: "down", 4: "left"}
DIRECTION_TEXT = {"up": "上", "right": "右", "down": "下", "left": "左"}
DIRECTION_ARROW = {"up": "↑", "right": "→", "down": "↓", "left": "←"}


class SimulatedGameEEGSource:
    """Generate deterministic, classifier-ready synthetic multi-channel SSVEP data."""

    def __init__(self, sampling_rate, n_channels=len(SSVEP_CHANNELS), seed=2026):
        self.sampling_rate = int(sampling_rate)
        self.n_channels = int(n_channels)
        self.sample_index = 0
        self.rng = np.random.default_rng(seed)

    def generate(self, frequency, duration_seconds=ANALYSIS_WINDOW_SECONDS):
        n_samples = max(8, int(round(float(duration_seconds) * self.sampling_rate)))
        time_points = (np.arange(n_samples) + self.sample_index) / self.sampling_rate
        self.sample_index += n_samples
        data = self.rng.normal(0.0, 4.0, size=(n_samples, self.n_channels))
        for channel in range(self.n_channels):
            phase_offset = channel * 0.25
            data[:, channel] += 18.0 * np.sin(
                2.0 * np.pi * float(frequency) * time_points + phase_offset
            )
            data[:, channel] += 6.0 * np.sin(
                4.0 * np.pi * float(frequency) * time_points + phase_offset
            )
        return data


class GameFlickerTarget(QWidget):
    """One sampled-sinusoid target used by both game windows."""

    def __init__(self, target_index, direction, frequency):
        super().__init__()
        self.target_index = int(target_index)
        self.direction = str(direction)
        self.frequency = float(frequency)
        self.active = False
        self.brightness = 0.5
        # 保持四个刺激块同样的正方形视觉角尺寸。
        self.setFixedSize(300, 300)

    def set_active(self, active):
        self.active = bool(active)
        self.update()

    def set_brightness(self, brightness):
        self.brightness = float(brightness)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        if self.active:
            gray = int(30 + max(0.0, min(1.0, self.brightness)) * 200)
        else:
            gray = 70
        painter.fillRect(self.rect(), QColor(gray, gray, gray))
        painter.setPen(QPen(QColor("#94a3b8"), 2))
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))
        text_color = QColor("#111827") if gray >= 135 else QColor("#f8fafc")
        painter.setPen(text_color)
        painter.setFont(QFont("Microsoft YaHei", 72, QFont.Weight.Bold))
        painter.drawText(
            self.rect(),
            Qt.AlignmentFlag.AlignCenter,
            DIRECTION_ARROW[self.direction],
        )


class GridBoard(QWidget):
    """Shared board renderer for a small integer grid."""

    rows = 10
    columns = 10

    def __init__(self):
        super().__init__()
        self.setMinimumSize(520, 420)

    def _cell_geometry(self):
        cell = max(1.0, min(self.width() / self.columns, self.height() / self.rows))
        left = (self.width() - cell * self.columns) / 2.0
        top = (self.height() - cell * self.rows) / 2.0
        return left, top, cell


class MazeBoard(GridBoard):
    rows = 10
    columns = 10

    def __init__(self, game):
        super().__init__()
        self.game = game
        # 10×10 格、每格 40 px；不能随窗口尺寸改变。
        self.setFixedSize(400, 400)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#000000"))
        left, top, cell = self._cell_geometry()
        for row, line in enumerate(self.game.MAZE):
            for column, value in enumerate(line):
                x = int(left + column * cell)
                y = int(top + row * cell)
                size = int(math.ceil(cell))
                if value == "#":
                    color = QColor("#334155")
                else:
                    color = QColor("#e2e8f0")
                painter.fillRect(x, y, size, size, color)
                painter.setPen(QPen(QColor("#64748b"), 1))
                painter.drawRect(x, y, size, size)

        goal_row, goal_column = self.game.GOAL
        painter.fillRect(
            int(left + goal_column * cell + 3),
            int(top + goal_row * cell + 3),
            max(1, int(cell - 6)),
            max(1, int(cell - 6)),
            QColor("#22c55e"),
        )
        row, column = self.game.position
        painter.setBrush(QColor("#2563eb"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(
            int(left + column * cell + cell * 0.18),
            int(top + row * cell + cell * 0.18),
            max(2, int(cell * 0.64)),
            max(2, int(cell * 0.64)),
        )


class BaseSSVEPGameWindow(QWidget):
    """Shared self-paced four-target SSVEP decision loop."""

    event_occurred = pyqtSignal(object)
    window_closed = pyqtSignal()

    game_type = "base"
    game_title = "SSVEP 游戏"

    def __init__(
        self,
        sampling_rate,
        external_source,
        external_simulated=False,
        backend="scca",
        recording_controller=None,
        refresh_rate=None,
        parent=None,
    ):
        super().__init__(parent)
        self.setWindowTitle(self.game_title)
        self.resize(1280, 1130)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.sampling_rate = int(sampling_rate)
        self.source = external_source
        self.external_simulated = bool(external_simulated)
        self.backend = validate_backend(str(backend))
        self.recording_controller = recording_controller
        self.refresh_rate = measure_refresh_rate(override=refresh_rate)
        self.frame_interval_ms = max(1, int(round(1000.0 / self.refresh_rate)))
        self.frequencies = GAME_FREQUENCIES.copy()

        self.started = False
        self.finished = False
        self.phase = "idle"
        self.phase_started_at = 0.0
        self.frame_n = 0
        self.analyzer = None
        self.analysis_worker = None
        self.analysis_generation = 0
        self.simulated_eeg_source = None
        self.simulated_target_index = None
        self.trial_results = []
        self.decision_index = 0
        self.round_index = 0
        self.round_started_at = None
        self.game_events = []
        self.round_summaries = []

        self._build_ui()
        self.frame_timer = QTimer(self)
        self.frame_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.frame_timer.timeout.connect(self._on_frame)
        self.data_timer = QTimer(self)
        self.data_timer.timeout.connect(self._poll_data)

    def _build_ui(self):
        self.setStyleSheet(
            "BaseSSVEPGameWindow { background:#000000; color:#f8fafc; }"
            "QLabel { color:#f8fafc; }"
            "QPushButton { padding:7px 14px; background:#1e293b; color:#f8fafc; "
            "border:1px solid #64748b; }"
        )
        root = QVBoxLayout(self)
        top = QHBoxLayout()
        self.phase_label = QLabel("阶段：未开始")
        self.result_label = QLabel("识别：--")
        self.stats_label = QLabel("")
        self.start_button = QPushButton("开始游戏")
        self.start_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.start_button.clicked.connect(self.start_game)
        self.stop_button = QPushButton("停止")
        self.stop_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.stop_button.clicked.connect(self.stop)
        top.addWidget(self.phase_label)
        top.addWidget(self.result_label)
        top.addWidget(self.stats_label)
        top.addStretch(1)
        self.hint_label = QLabel(
            "模拟 EEG：按方向键或 W/A/S/D 注入对应频率的合成 SSVEP 数据"
            if self.external_simulated
            else "真实 EEG：注视对应方向的闪烁目标"
        )
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top.addWidget(self.hint_label)
        top.addStretch(1)
        top.addWidget(self.start_button)
        top.addWidget(self.stop_button)
        root.addLayout(top)

        game_grid = QGridLayout()
        self.game_grid = game_grid
        game_grid.setContentsMargins(0, 0, 0, 0)
        # 四个刺激块与地图边界之间保持 150 px 的固定间隔。
        game_grid.setHorizontalSpacing(150)
        game_grid.setVerticalSpacing(150)
        game_grid.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.board = self.create_board()
        game_grid.addWidget(self.board, 1, 1)

        self.targets = []
        # 四个方向刺激围绕中央地图，而不是排在地图下方。
        positions = {1: (0, 1), 2: (1, 2), 3: (2, 1), 4: (1, 0)}
        for target_index, frequency in enumerate(self.frequencies, start=1):
            direction = DIRECTION_BY_TARGET[target_index]
            target = GameFlickerTarget(target_index, direction, frequency)
            self.targets.append(target)
            row, column = positions[target_index]
            game_grid.addWidget(
                target,
                row,
                column,
                Qt.AlignmentFlag.AlignCenter,
            )
        # 400 px 地图、300 px 刺激块与 150 px 间隔需要较大画布。
        # 用可滚动视图保留固定像素尺寸，窗口较小时不会裁掉下方目标。
        game_container = QWidget()
        game_container.setLayout(game_grid)
        game_container.setMinimumSize(1300, 1300)
        game_container.setStyleSheet("background:#000000;")
        self.game_scroll = QScrollArea()
        self.game_scroll.setWidgetResizable(True)
        self.game_scroll.setStyleSheet(
            "QScrollArea { border: 0; background:#000000; }"
            "QScrollArea QWidget { background:#000000; }"
        )
        self.game_scroll.setWidget(game_container)
        root.addWidget(self.game_scroll, 1)

    def create_board(self):
        raise NotImplementedError

    def reset_game_state(self):
        raise NotImplementedError

    def apply_direction(self, direction):
        raise NotImplementedError

    def game_stats_text(self):
        return f"决策：{self.decision_index}"

    def recording_metadata(self):
        return {
            "paradigm": {
                "type": self.game_type,
                "name": self.game_title,
                "frequencies_hz": self.frequencies.tolist(),
                "target_direction_mapping": {
                    str(index): DIRECTION_BY_TARGET[index] for index in range(1, 5)
                },
                "decision_seconds": DECISION_SECONDS,
                "feedback_seconds": FEEDBACK_SECONDS,
                "label_policy": (
                    "Self-paced game windows remain paradigm_label=0 because the "
                    "attended target is unknown until after classification."
                ),
                "game_log_file": "game_log.json",
            }
        }

    def start_game(self):
        if self.started:
            return
        if self.source is None:
            self.phase_label.setText("阶段：缺少 EEG 数据源")
            return
        self.stop_runtime()
        self.reset_game_state()
        self.round_index += 1
        self.decision_index = 0
        self.round_started_at = time.perf_counter()
        self.started = True
        self.finished = False
        self.start_button.setText("重新开始")

        try:
            self.analyzer = OnlineSSVEPAnalyzer(
                sampling_rate=self.sampling_rate,
                frequencies=self.frequencies,
                window_seconds=min(ANALYSIS_WINDOW_SECONDS, DECISION_SECONDS),
                update_seconds=ANALYZER_UPDATE_SECONDS,
                n_harmonics=5,
                backend=self.backend,
            )
            self.analysis_worker = ParadigmAnalysisWorker(self.analyzer)
            self.analysis_worker.signals.result_ready.connect(self._accept_analysis_result)
            self.analysis_worker.signals.failed.connect(self._analysis_failed)
            self.analysis_worker.signals.drained.connect(self._analysis_drained)
            if self.external_simulated:
                self.simulated_eeg_source = SimulatedGameEEGSource(self.sampling_rate)
        except Exception as exc:
            self.started = False
            self.phase_label.setText(f"阶段：识别初始化失败（{exc}）")
            return

        if self.recording_controller is not None:
            self.recording_controller.configure_paradigm(self.recording_metadata())
            if not self.recording_controller.is_recording():
                self.recording_controller.start_recording()

        self.frame_timer.start(self.frame_interval_ms)
        self.data_timer.start(25)
        self._enter_decision()
        self.board.update()
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _enter_decision(self):
        if not self.started or self.finished:
            return
        self.phase = "decision"
        self.phase_started_at = time.perf_counter()
        self.frame_n = 0
        self.trial_results = []
        self.simulated_target_index = None
        self.result_label.setText("识别：等待选择")
        self.phase_label.setText("阶段：注视方向目标")
        for target in self.targets:
            target.set_active(True)
            target.set_brightness(
                sampled_sinusoid_value(target.frequency, TARGET_PHASE, 0, self.refresh_rate)
            )
        discard_pending = getattr(self.source, "discard_pending", None)
        if callable(discard_pending):
            discard_pending()
        if self.analysis_worker is not None:
            self.analysis_generation = self.analysis_worker.reset()
        self.event_occurred.emit({"event": "game_stimulus", "target": ""})

    def _begin_analysis_wait(self):
        if not self.started or self.phase != "decision":
            return
        for target in self.targets:
            target.set_active(False)
        if self.analysis_worker is None:
            self._complete_decision(None, 0.0)
            return
        if not self.external_simulated:
            data = self.source.read()
            if data is not None and np.asarray(data).shape[0] > 0:
                self.analysis_worker.submit(data)
        self.phase = "analysis_wait"
        self.phase_started_at = time.perf_counter()
        self.phase_label.setText("阶段：等待识别结果")
        self.event_occurred.emit({"event": "game_analysis_wait", "target": ""})
        self.analysis_worker.finalize(self.analysis_generation)

    def _voted_result(self):
        if not self.trial_results:
            return None
        counts = Counter(result.label for result in self.trial_results)
        confidence = {
            label: sum(float(item.confidence) for item in self.trial_results if item.label == label)
            for label in counts
        }
        winning = max(counts, key=lambda label: (counts[label], confidence[label]))
        return next(item for item in reversed(self.trial_results) if item.label == winning)

    def _complete_decision(self, target_index, confidence):
        if not self.started or self.phase not in ("decision", "analysis_wait"):
            return
        for target in self.targets:
            target.set_active(False)
        before = self.current_state_snapshot()
        direction = DIRECTION_BY_TARGET.get(target_index)
        action = self.apply_direction(direction) if direction else {
            "valid": False,
            "outcome": "no_prediction",
        }
        after = self.current_state_snapshot()
        self.decision_index += 1
        elapsed = 0.0 if self.round_started_at is None else time.perf_counter() - self.round_started_at
        event = {
            "round": self.round_index,
            "decision": self.decision_index,
            "time_s": round(elapsed, 6),
            "predicted_target": target_index,
            "direction": direction,
            "confidence": round(float(confidence), 6),
            "valid": bool(action.get("valid", False)),
            "outcome": str(action.get("outcome", "")),
            "before": before,
            "after": after,
        }
        for key, value in action.items():
            if key not in event:
                event[key] = value
        self.game_events.append(event)
        self._persist_game_log()

        if direction:
            self.result_label.setText(
                f"识别：{DIRECTION_TEXT[direction]} · 置信度 {float(confidence):.2f}"
            )
        else:
            self.result_label.setText("识别：无有效结果")
        self.stats_label.setText(self.game_stats_text())
        self.board.update()

        if action.get("finished"):
            self._finish_round(str(action.get("outcome", "finished")))
            return
        self.phase = "feedback"
        self.phase_started_at = time.perf_counter()
        self.phase_label.setText(self.feedback_text(action))
        self.event_occurred.emit({"event": "game_feedback", "target": ""})

    def feedback_text(self, action):
        outcome = str(action.get("outcome", ""))
        if outcome == "moved" and "steps" in action:
            return f"阶段：移动 {int(action['steps'])} 格"
        messages = {
            "turned": "阶段：转向完成",
            "blocked": "阶段：无法移动",
            "checkpoint": "阶段：已通过检查点",
            "no_prediction": "阶段：未识别，位置不变",
        }
        return messages.get(outcome, f"阶段：{outcome or '反馈'}")

    def _finish_round(self, outcome):
        self.finished = True
        self.started = False
        self.phase = "finished"
        self.frame_timer.stop()
        self.data_timer.stop()
        self._stop_analysis_worker()
        for target in self.targets:
            target.set_active(False)
        duration = 0.0 if self.round_started_at is None else time.perf_counter() - self.round_started_at
        summary = self.round_summary(outcome, duration)
        self.round_summaries.append(summary)
        self.phase_label.setText(self.finished_text(outcome, duration))
        self.start_button.setText("再来一局")
        self.event_occurred.emit({"event": "none", "target": ""})
        self._persist_game_log()

    def round_summary(self, outcome, duration):
        return {
            "round": self.round_index,
            "outcome": outcome,
            "duration_s": round(float(duration), 6),
            "decisions": self.decision_index,
        }

    def finished_text(self, outcome, duration):
        return f"游戏结束：{outcome} · {duration:.1f} 秒"

    def current_state_snapshot(self):
        raise NotImplementedError

    def _persist_game_log(self):
        if self.recording_controller is None:
            return
        self.recording_controller.write_game_log(
            {
                "schema_version": 1,
                "game_type": self.game_type,
                "frequencies_hz": self.frequencies.tolist(),
                "target_direction_mapping": {
                    str(index): DIRECTION_BY_TARGET[index] for index in range(1, 5)
                },
                "rounds": list(self.round_summaries),
                "decisions": list(self.game_events),
            }
        )

    def _on_frame(self):
        if not self.started:
            return
        elapsed = time.perf_counter() - self.phase_started_at
        if self.phase == "decision":
            self.frame_n = max(0, int(elapsed * self.refresh_rate))
            for target in self.targets:
                target.set_brightness(
                    sampled_sinusoid_value(
                        target.frequency, TARGET_PHASE, self.frame_n, self.refresh_rate
                    )
                )
            if elapsed >= DECISION_SECONDS:
                self._begin_analysis_wait()
        elif self.phase == "analysis_wait":
            if elapsed >= ANALYSIS_FINALIZE_TIMEOUT_SECONDS:
                voted = self._voted_result()
                self._complete_decision(
                    None if voted is None else int(voted.label),
                    0.0 if voted is None else float(voted.confidence),
                )
        elif self.phase == "feedback" and elapsed >= FEEDBACK_SECONDS:
            self._enter_decision()

    def _poll_data(self):
        if (
            not self.started
            or self.phase != "decision"
            or self.analysis_worker is None
            or self.source is None
        ):
            return
        if self.external_simulated:
            return
        data = self.source.read()
        if data is not None and np.asarray(data).shape[0] > 0:
            self.analysis_worker.submit(data)

    def _accept_analysis_result(self, generation, result):
        if (
            generation != self.analysis_generation
            or not self.started
            or self.phase not in ("decision", "analysis_wait")
        ):
            return
        if result.valid and 1 <= int(result.label) <= 4:
            self.trial_results.append(result)
            direction = DIRECTION_BY_TARGET[int(result.label)]
            self.result_label.setText(
                f"识别：{DIRECTION_TEXT[direction]} · 置信度 {float(result.confidence):.2f}"
            )

    def _analysis_drained(self, generation):
        if generation != self.analysis_generation or not self.started or self.phase != "analysis_wait":
            return
        voted = self._voted_result()
        self._complete_decision(
            None if voted is None else int(voted.label),
            0.0 if voted is None else float(voted.confidence),
        )

    def _analysis_failed(self, generation, message):
        if generation == self.analysis_generation and self.started:
            self.result_label.setText(f"识别异常：{message}")

    def _stop_analysis_worker(self):
        worker, self.analysis_worker = self.analysis_worker, None
        if worker is not None:
            try:
                worker.signals.result_ready.disconnect(self._accept_analysis_result)
                worker.signals.failed.disconnect(self._analysis_failed)
                worker.signals.drained.disconnect(self._analysis_drained)
            except (TypeError, RuntimeError):
                pass
            worker.stop()
        self.analyzer = None

    def stop_runtime(self):
        self.frame_timer.stop()
        self.data_timer.stop()
        self._stop_analysis_worker()

    def stop(self):
        was_active = self.started or self.phase not in ("idle", "finished")
        self.started = False
        self.stop_runtime()
        for target in self.targets:
            target.set_active(False)
        self.phase = "idle"
        self.phase_label.setText("阶段：已停止")
        if was_active:
            self.event_occurred.emit({"event": "none", "target": ""})
        self._persist_game_log()

    def keyPressEvent(self, event):
        if self.external_simulated and self.started and self.phase == "decision":
            key_map = {
                Qt.Key.Key_Up: 1,
                Qt.Key.Key_W: 1,
                Qt.Key.Key_Right: 2,
                Qt.Key.Key_D: 2,
                Qt.Key.Key_Down: 3,
                Qt.Key.Key_S: 3,
                Qt.Key.Key_Left: 4,
                Qt.Key.Key_A: 4,
            }
            target_index = key_map.get(event.key())
            if target_index is not None and self.simulated_target_index is None:
                self.simulated_target_index = target_index
                frequency = self.frequencies[target_index - 1]
                data = self.simulated_eeg_source.generate(frequency)
                self.analysis_worker.submit(data)
                self.result_label.setText(
                    f"模拟 EEG：已注入 {DIRECTION_TEXT[DIRECTION_BY_TARGET[target_index]]} "
                    f"({frequency:g} Hz)，等待算法识别"
                )
                event.accept()
                return
        super().keyPressEvent(event)

    def update_recording_state(self, is_recording):
        # Kept for compatibility with ParadigmRecordingController.
        return None

    def closeEvent(self, event):
        self._persist_game_log()
        if self.recording_controller is not None and self.recording_controller.is_recording():
            self.recording_controller.stop_recording()
        self.stop()
        self.window_closed.emit()
        event.accept()


class MazeSSVEPGameWindow(BaseSSVEPGameWindow):
    game_type = "ssvep_maze"
    game_title = "SSVEP 迷宫寻路"
    MAZE = (
        "#########G",
        "#.....#...",
        "###.#.#.##",
        "#...#.#.##",
        "#.###.#.##",
        "#.#.#...##",
        "#.#.###.##",
        "#.#.....##",
        "..########",
        "S#########",
    )
    START = (9, 0)
    GOAL = (0, 9)
    DELTA = {"up": (-1, 0), "right": (0, 1), "down": (1, 0), "left": (0, -1)}

    def __init__(self, *args, **kwargs):
        self.position = self.START
        self.valid_moves = 0
        self.invalid_moves = 0
        super().__init__(*args, **kwargs)

    def create_board(self):
        return MazeBoard(self)

    def reset_game_state(self):
        self.position = self.START
        self.valid_moves = 0
        self.invalid_moves = 0
        if hasattr(self, "board"):
            self.board.update()

    def current_state_snapshot(self):
        return {"position": list(self.position)}

    def apply_direction(self, direction):
        if direction is None:
            self.invalid_moves += 1
            return {"valid": False, "outcome": "no_prediction"}
        delta = self.DELTA[direction]
        candidate = (self.position[0] + delta[0], self.position[1] + delta[1])
        row, column = candidate
        if not (
            0 <= row < len(self.MAZE)
            and 0 <= column < len(self.MAZE[0])
        ) or self.MAZE[row][column] == "#":
            self.invalid_moves += 1
            return {"valid": False, "outcome": "blocked"}

        # 一条方向指令沿直线滑行，停在墙体或地图边界之前的最后一格；
        # 不会在路口自动拐弯，转弯仍须由下一条 SSVEP 指令决定。
        steps = 0
        while (
            0 <= candidate[0] < len(self.MAZE)
            and 0 <= candidate[1] < len(self.MAZE[0])
            and self.MAZE[candidate[0]][candidate[1]] != "#"
        ):
            self.position = candidate
            steps += 1
            if self.position == self.GOAL:
                self.valid_moves += 1
                return {
                    "valid": True,
                    "outcome": "success",
                    "finished": True,
                    "steps": steps,
                }
            candidate = (self.position[0] + delta[0], self.position[1] + delta[1])

        self.valid_moves += 1
        return {"valid": True, "outcome": "moved", "steps": steps}

    def game_stats_text(self):
        return f"有效指令：{self.valid_moves} · 无效：{self.invalid_moves}"

    def round_summary(self, outcome, duration):
        summary = super().round_summary(outcome, duration)
        summary.update({"valid_moves": self.valid_moves, "invalid_moves": self.invalid_moves})
        return summary

    def finished_text(self, outcome, duration):
        return (
            f"通关成功 · 用时 {duration:.1f} 秒 · "
            f"有效指令 {self.valid_moves} · 无效指令 {self.invalid_moves}"
        )


__all__ = [
    "DECISION_SECONDS",
    "DIRECTION_BY_TARGET",
    "FEEDBACK_SECONDS",
    "GAME_FREQUENCIES",
    "MazeSSVEPGameWindow",
]
