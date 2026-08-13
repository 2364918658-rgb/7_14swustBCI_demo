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


def test_selection_page_has_algorithm_box_with_three_options(app):
    """Algorithm selector: scca (default) / fbscca / harmonic_power.
    2026-08-13 决策：用户可在启动页选主算法；默认 scca 与仓库历史一致
    （e2495a1 / c3a5eb3 / e5658bd commit 都是 scca）。"""
    spy = StartSpy()
    page = SelectionPage(spy)

    assert page.algorithm_box is not None
    assert page.algorithm_box.count() == 3
    assert page.algorithm_box.itemData(0) == "scca"
    assert page.algorithm_box.itemData(1) == "fbscca"
    assert page.algorithm_box.itemData(2) == "harmonic_power"


def test_selection_page_algorithm_box_hidden_in_offline_mode(app):
    """Algorithm selection is online-only. In offline acquisition mode
    the box should be hidden because the offline pipeline does not run
    any recognition backend."""
    spy = StartSpy()
    page = SelectionPage(spy)
    page.show()  # 让 widget 进入「可见」状态，isVisible() 才能正确反映 setVisible() 调用
    app.processEvents()
    # Default: 在线识别 -> algorithm_box visible
    assert page.algorithm_box.isVisible()
    # Switch to 离线采集 (data=True) -> box should hide
    page.mode_box.setCurrentIndex(1)
    app.processEvents()
    assert not page.algorithm_box.isVisible()
    # Switch back to 在线识别 -> visible again
    page.mode_box.setCurrentIndex(0)
    app.processEvents()
    assert page.algorithm_box.isVisible()
    page.close()


def test_algorithm_box_selection_persists_across_mode_switch(app):
    """Switching to offline and back must not reset the user's algorithm choice.

    Regression guard for Spec 6 / S4: _on_mode_changed only toggles visibility,
    it must not touch currentIndex."""
    spy = StartSpy()
    page = SelectionPage(spy)
    page.show()
    app.processEvents()

    # Start with a non-default selection so we can detect a reset.
    page.algorithm_box.setCurrentIndex(2)  # harmonic_power
    app.processEvents()
    original_index = page.algorithm_box.currentIndex()

    # Switch to offline -> box hides, selection stays.
    page.mode_box.setCurrentIndex(1)
    app.processEvents()
    assert not page.algorithm_box.isVisible()
    assert page.algorithm_box.currentIndex() == original_index

    # Switch back to online -> box shows, selection still the same.
    page.mode_box.setCurrentIndex(0)
    app.processEvents()
    assert page.algorithm_box.isVisible()
    assert page.algorithm_box.currentIndex() == original_index

    page.close()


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


def test_algorithm_choice_is_forwarded_to_on_start(app):
    """User-selected backend must be passed to on_start so ViewerPage
    can pass it through to Ch4ParadigmWindow."""
    spy = StartSpy()
    page = SelectionPage(spy)
    page.selected_channels = ["PZ", "POZ", "O1"]

    # Default: scca（index 0 现在是 SCCA，2026-08-13 决策改回）
    page.mode_box.setCurrentIndex(0)
    page.algorithm_box.setCurrentIndex(0)
    page._start()
    assert spy.calls[0]["algorithm_backend"] == "scca"

    # Switch to fbscca
    page.algorithm_box.setCurrentIndex(1)
    page._start()
    assert spy.calls[1]["algorithm_backend"] == "fbscca"

    # Switch to harmonic_power
    page.algorithm_box.setCurrentIndex(2)
    page._start()
    assert spy.calls[2]["algorithm_backend"] == "harmonic_power"
