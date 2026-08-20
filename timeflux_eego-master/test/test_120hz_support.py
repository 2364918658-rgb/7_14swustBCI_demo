# -*- coding: utf-8 -*-
"""Tests for 120 Hz refresh rate support with integer frequencies."""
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


def test_120hz_refresh_rate_accepted(app):
    window = Ch4ParadigmWindow(refresh_rate=120)
    assert window.refresh_rate == 120.0
    # 刷新率合法范围包含 120 Hz；整数频率表可在 120 Hz 下运行
    # （采样正弦编码允许非整数帧/周期，因此不要求每个频率都整除刷新率）
    assert len(window.frequencies) == 6
    assert window.frequencies[0] == 8.0
    assert window.frequencies[-1] == 18.0


def test_integer_frequencies_match_8_to_18_at_2_hz_intervals(app):
    window = Ch4ParadigmWindow(refresh_rate=120)
    np.testing.assert_array_equal(window.frequencies, np.arange(8.0, 20.0, 2.0))
