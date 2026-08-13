# -*- coding: utf-8 -*-
"""Tests for paradigm label reset on stop/close."""
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from ssvep_ch4_paradigm import Ch4ParadigmWindow
from PyQt5.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


def test_stop_emits_label_zero_event(app):
    events = []

    def collect(event):
        events.append(dict(event))

    window = Ch4ParadigmWindow(refresh_rate=120)
    window.event_occurred.connect(collect)
    window.started = True
    window.stop()

    none_events = [e for e in events if e.get("event") == "none"]
    assert len(none_events) == 1
    assert none_events[0].get("target") == ""
