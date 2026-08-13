# -*- coding: utf-8 -*-
"""Tests for impedance display auxiliary electrodes and auto-refresh."""
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from eego_online_viewer import AUXILIARY_ELECTRODES, ChannelSelectionDialog, ElectrodeMap
from PyQt5.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_electrode_map_shows_auxiliary_electrodes(app):
    electrode_map = ElectrodeMap()
    for aux in AUXILIARY_ELECTRODES:
        assert aux in electrode_map.buttons
        assert not electrode_map.buttons[aux].isCheckable()
    selected = electrode_map.selected_channels()
    for aux in AUXILIARY_ELECTRODES:
        assert aux not in selected


def test_channel_selection_dialog_has_auto_refresh_checkbox(app):
    dialog = ChannelSelectionDialog(["PZ"], parent=None)
    assert dialog.auto_refresh_checkbox is not None
    assert dialog.auto_refresh_checkbox.text() != ""
    dialog.reject()


class _FakeViewer:
    """记录 _pause / _resume 调用的最小替身。"""

    def __init__(self):
        self.pause_calls = 0
        self.resume_calls = 0
        self.impedance_thread = None

    def _pause_acquisition_for_impedance(self):
        self.pause_calls += 1

    def _resume_acquisition_after_impedance(self):
        self.resume_calls += 1


def test_auto_refresh_tick_pauses_eeg_acquisition(app):
    """自动刷新 tick 必须暂停 EEG 采集，而不是单纯重新启动阻抗流。"""
    dialog = ChannelSelectionDialog(["PZ"], parent=None)
    fake_viewer = _FakeViewer()
    dialog._viewer = fake_viewer
    # setChecked(True) 会通过 toggled 信号自动触发一次 tick；这里把它清掉
    # 以单独验证手动调用 _auto_refresh_tick 的行为。
    dialog.auto_refresh_checkbox.setChecked(True)
    fake_viewer.pause_calls = 0
    fake_viewer.resume_calls = 0
    dialog._impedance_thread = None
    dialog._auto_refresh_tick()
    assert fake_viewer.pause_calls == 1
    dialog.reject()


def test_impedance_finished_resumes_eeg_acquisition(app):
    """阻抗结束回调必须恢复 EEG 采集。"""
    dialog = ChannelSelectionDialog(["PZ"], parent=None)
    fake_viewer = _FakeViewer()
    dialog._viewer = fake_viewer
    dialog._impedance_finished()
    assert fake_viewer.resume_calls == 1
    dialog.reject()


def test_auto_refresh_tick_skipped_when_impedance_running(app):
    """阻抗线程已在跑时，自动刷新 tick 必须跳过，不重复暂停采集。"""
    dialog = ChannelSelectionDialog(["PZ"], parent=None)
    fake_viewer = _FakeViewer()
    dialog._viewer = fake_viewer
    dialog.auto_refresh_checkbox.setChecked(True)
    fake_viewer.pause_calls = 0
    fake_viewer.resume_calls = 0
    dialog._impedance_thread = object()  # 非 None 即视为正在运行
    dialog._auto_refresh_tick()
    assert fake_viewer.pause_calls == 0
    dialog.reject()
