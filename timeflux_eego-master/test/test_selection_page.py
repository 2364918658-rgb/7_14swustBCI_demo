# -*- coding: utf-8 -*-
"""Tests for the viewer launch page (SelectionPage) online/offline mode selector."""
import sys
from pathlib import Path

import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from eego_online_viewer import SelectionPage
from PyQt5.QtWidgets import QApplication


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    return app


class StartSpy:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)


def test_selection_page_has_mode_selector(app):
    spy = StartSpy()
    page = SelectionPage(spy)

    assert page.mode_box is not None
    assert page.mode_box.count() == 2
    assert page.start_button is not None


def test_online_mode_starts_without_recording(app):
    spy = StartSpy()
    page = SelectionPage(spy)
    page.selected_channels = ["PZ", "POZ", "O1"]

    page.mode_box.setCurrentIndex(0)
    page._start()

    assert len(spy.calls) == 1
    call = spy.calls[0]
    assert call["offline"] is False
    assert call["start_recording"] is False


def test_offline_mode_starts_without_recording(app):
    spy = StartSpy()
    page = SelectionPage(spy)
    page.selected_channels = ["PZ", "POZ", "O1"]

    page.mode_box.setCurrentIndex(1)
    page._start()

    assert len(spy.calls) == 1
    call = spy.calls[0]
    assert call["offline"] is True
    assert call["start_recording"] is False
