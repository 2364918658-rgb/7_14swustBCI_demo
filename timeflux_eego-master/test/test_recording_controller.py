# -*- coding: utf-8 -*-
"""Tests for shared recording session between ViewerPage and Ch4ParadigmWindow."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from eego_online_viewer import ParadigmRecordingController
from PyQt5.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


class FakeViewer:
    def __init__(self):
        self.recorder = None
        self.paradigm_window = None
        self._started = False
        self._stopped = False

    def _start_recording(self):
        self.recorder = object()
        self._started = True

    def _stop_recording(self, notify=False, choose_destination=False):
        self.recorder = None
        self._stopped = True


class FakeWindow:
    def __init__(self):
        self.state = False

    def update_recording_state(self, is_recording):
        self.state = is_recording


def test_controller_starts_and_stops_recording(app):
    viewer = FakeViewer()
    controller = ParadigmRecordingController(viewer)
    window = FakeWindow()
    viewer.paradigm_window = window

    assert not controller.is_recording()
    controller.start_recording()
    assert controller.is_recording()
    assert viewer._started
    assert window.state is True

    controller.stop_recording()
    assert not controller.is_recording()
    assert viewer._stopped
    assert window.state is False
