# -*- coding: utf-8 -*-
import json
import os
import sys
import tempfile
from collections import deque
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PyQt5.QtCore import QEvent, Qt  # noqa: E402
from PyQt5.QtGui import QKeyEvent  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from eego_online_viewer import (  # noqa: E402
    EEGRecorder,
    ParadigmRecordingController,
    paradigm_label_code,
)
from ssvep_game_paradigms import (  # noqa: E402
    DIRECTION_BY_TARGET,
    GAME_FREQUENCIES,
    MazeSSVEPGameWindow,
)
from ssvep_online_analyzer import OnlineSSVEPAnalyzer  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class EmptySource:
    def read(self):
        return None

    def discard_pending(self):
        return None


class FakeRecordingController:
    def __init__(self):
        self.recording = False
        self.metadata = None
        self.logs = []

    def configure_paradigm(self, metadata):
        self.metadata = metadata

    def is_recording(self):
        return self.recording

    def start_recording(self):
        self.recording = True

    def stop_recording(self):
        self.recording = False

    def write_game_log(self, payload):
        self.logs.append(payload)


def _make_game(qapp, game_class, controller=None):
    return game_class(
        sampling_rate=1000,
        external_source=EmptySource(),
        external_simulated=True,
        recording_controller=controller,
        refresh_rate=60.0,
        backend="harmonic_power",
    )


def test_four_target_mapping_is_stable():
    assert GAME_FREQUENCIES.tolist() == [8.0, 11.0, 14.0, 17.0]
    assert DIRECTION_BY_TARGET == {1: "up", 2: "right", 3: "down", 4: "left"}


def test_targets_surround_the_central_game_board(qapp):
    window = _make_game(qapp, MazeSSVEPGameWindow)
    grid = window.game_grid

    assert window.board.size().width() == 400
    assert window.board.size().height() == 400
    assert window.board.rows == window.board.columns == 10
    assert window.board._cell_geometry()[2] == 40.0
    assert all(target.size().width() == 300 for target in window.targets)
    assert all(target.size().height() == 300 for target in window.targets)
    assert grid.horizontalSpacing() == grid.verticalSpacing() == 150
    assert grid.getItemPosition(grid.indexOf(window.board))[:2] == (1, 1)
    expected_positions = {1: (0, 1), 2: (1, 2), 3: (2, 1), 4: (1, 0)}
    assert {
        target_id: grid.getItemPosition(grid.indexOf(target))[:2]
        for target_id, target in enumerate(window.targets, start=1)
    } == expected_positions
    for target_id, position in expected_positions.items():
        item = grid.itemAtPosition(*position)
        assert item.widget() is window.targets[target_id - 1]
        assert item.alignment() == Qt.AlignmentFlag.AlignCenter
    window.close()


def test_game_events_do_not_create_training_labels():
    assert paradigm_label_code({"event": "game_stimulus", "target": ""}) == 0
    assert paradigm_label_code({"event": "game_feedback", "target": 1}) == 0


def test_simulated_keyboard_injects_data_for_the_normal_decision_path(qapp):
    controller = FakeRecordingController()
    window = _make_game(qapp, MazeSSVEPGameWindow, controller)
    emitted = []
    window.event_occurred.connect(lambda event: emitted.append(dict(event)))
    window.start_game()

    assert window.phase == "decision"
    assert controller.recording is True
    key = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Up, Qt.KeyboardModifier.NoModifier)
    window.keyPressEvent(key)

    assert window.phase == "decision"
    assert window.position == window.START
    assert window.simulated_target_index == 1
    assert "已注入 上 (8 Hz)" in window.result_label.text()
    assert all(paradigm_label_code(event) == 0 for event in emitted)
    window.stop()


def test_simulated_data_is_recognized_at_the_injected_frequency(qapp):
    window = _make_game(qapp, MazeSSVEPGameWindow)
    window.start_game()
    data = window.simulated_eeg_source.generate(GAME_FREQUENCIES[2])
    analyzer = OnlineSSVEPAnalyzer(
        sampling_rate=1000,
        frequencies=GAME_FREQUENCIES,
        backend="harmonic_power",
    )
    result = analyzer.update(data)

    assert result.valid is True
    assert result.label == 3
    window.stop()


def test_maze_wall_and_goal_rules(qapp):
    window = _make_game(qapp, MazeSSVEPGameWindow)
    window.reset_game_state()

    assert len(window.MAZE) == 10
    assert all(len(row) == 10 for row in window.MAZE)
    visited = {window.START}
    pending = deque([window.START])
    while pending:
        row, column = pending.popleft()
        for row_delta, column_delta in window.DELTA.values():
            candidate = (row + row_delta, column + column_delta)
            if (
                0 <= candidate[0] < 10
                and 0 <= candidate[1] < 10
                and candidate not in visited
                and window.MAZE[candidate[0]][candidate[1]] != "#"
            ):
                visited.add(candidate)
                pending.append(candidate)
    assert window.GOAL in visited
    assert len(visited) > 30
    blocked = window.apply_direction("left")
    assert blocked == {"valid": False, "outcome": "blocked"}
    assert window.position == window.START

    window.position = (1, 1)
    glide = window.apply_direction("right")
    assert glide == {"valid": True, "outcome": "moved", "steps": 4}
    assert window.position == (1, 5)

    window.position = (1, 9)
    success = window.apply_direction("up")
    assert success["finished"] is True
    assert success["outcome"] == "success"
    assert success["steps"] == 1
    assert window.position == window.GOAL
    window.close()


def test_recorder_exports_game_log_and_metadata(qapp):
    with tempfile.TemporaryDirectory() as temporary:
        recorder = EEGRecorder(
            temporary,
            channels=["OZ"],
            sampling_rate=100,
            metadata={"source": "simulated"},
        )
        viewer = SimpleNamespace(
            recorder=recorder,
            recording_context={"source": "simulated"},
            paradigm_window=None,
        )
        controller = ParadigmRecordingController(viewer)
        controller.configure_paradigm(
            {
                "paradigm": {
                    "type": "ssvep_maze",
                    "label_policy": "self-paced windows remain label 0",
                }
            }
        )
        payload = {
            "schema_version": 1,
            "game_type": "ssvep_maze",
            "rounds": [{"round": 1, "outcome": "success"}],
            "decisions": [{"decision": 1, "direction": "up"}],
        }
        controller.write_game_log(payload)
        assert recorder.append(np.ones((10, 1), dtype=np.float64))
        summary = recorder.stop()
        assert summary["error"] is None

        metadata = json.loads(recorder.metadata_path.read_text(encoding="utf-8"))
        game_log = json.loads(
            (recorder.output_directory / "game_log.json").read_text(encoding="utf-8")
        )
        rows = recorder.csv_path.read_text(encoding="utf-8").strip().splitlines()
        assert metadata["paradigm"]["type"] == "ssvep_maze"
        assert metadata["game_log_file"] == "game_log.json"
        assert metadata["game_summary"]["rounds"] == payload["rounds"]
        assert game_log == payload
        assert len(rows) == 11
        assert all(row.endswith(",0") for row in rows[1:])
