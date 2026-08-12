# -*- coding: utf-8 -*-
"""采样正弦范式（工单 ch4-04）单元测试。

覆盖内容：
1. 刷新率实测/校验逻辑：异常值明确报错，不静默假设 60 Hz；
2. 帧序号推进：刺激段首帧 n=0，逐帧 +1，亮度与工单 01 生成器完全一致；
3. 时序状态机：cue → stimulus → feedback → cue 按帧计数切换，
   各阶段帧数 = 时长 × 实测刷新率。

运行方式（仓库根目录）：
    QT_QPA_PLATFORM=offscreen PYTHONPATH=<worktree> \\
        .venv/bin/python -m pytest timeflux_eego-master/test/test_ssvep_ch4_paradigm.py
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from pathlib import Path

import numpy as np
import pytest

# 保证 import 的是本仓库 timeflux_eego-master 下的范式脚本
MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from PyQt5.QtWidgets import QApplication  # noqa: E402

from PyQt5.QtCore import Qt as QtCore  # noqa: E402

from ssvep_ch4_paradigm import (  # noqa: E402
    CH4_FREQUENCIES,
    Ch4FlickerTarget,
    Ch4ParadigmWindow,
    COMPARISON_HISTORY_COLUMNS,
    SimulatedSource,
    TARGET_GRID_MARGIN,
    TARGET_GRID_SPACING,
    TARGET_SYMBOLS,
    measure_refresh_rate,
)
from metabci.brainstim.sampled_sinusoid import sampled_sinusoid_value  # noqa: E402

REFRESH_RATE = 60.0


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    yield app


def _make_window(qapp, **kwargs):
    """构造测试窗口：显式覆盖刷新率，避免依赖具体屏幕环境。"""
    kwargs.setdefault("refresh_rate", REFRESH_RATE)
    kwargs.setdefault("simulate", True)
    return Ch4ParadigmWindow(**kwargs)


def _start_paused(window):
    """启动后立即停掉定时器，改为手动逐帧驱动（测试可控、瞬时完成）。"""
    window.start()
    assert window.started, "窗口未能启动（分析器或数据源创建失败）"
    window.frame_timer.stop()
    window.data_timer.stop()


# ---------------- 1. 刷新率校验 ----------------


def test_refresh_rate_override_valid():
    assert measure_refresh_rate(override=60.0) == 60.0
    assert measure_refresh_rate(override=144.0) == 144.0


@pytest.mark.parametrize("bad_rate", [0.0, -1.0, 29.9, 240.1, 1000.0])
def test_refresh_rate_invalid_raises(bad_rate):
    with pytest.raises(RuntimeError, match="刷新率异常"):
        measure_refresh_rate(override=bad_rate)


def test_refresh_rate_screen_missing_raises():
    # screen 显式给 None 且拿不到主屏时应明确报错；
    # offscreen 平台下主屏存在，这里直接传一个 refreshRate 返回 0 的假屏幕
    class FakeScreen:
        def refreshRate(self):
            return 0.0

    with pytest.raises(RuntimeError, match="刷新率异常"):
        measure_refresh_rate(screen=FakeScreen())


def test_window_uses_measured_refresh_rate(qapp):
    window = _make_window(qapp, refresh_rate=120.0)
    assert window.refresh_rate == 120.0
    # 2 s 刺激 @120 Hz -> 240 帧；1 s 休息/结果对比 -> 120 帧
    assert window.stimulus_frames == 240
    assert window.feedback_frames == 120


def test_comparison_panel_keeps_configured_history_count(qapp):
    window = _make_window(qapp)
    assert len(window.target_history_labels) == COMPARISON_HISTORY_COLUMNS + 1
    assert len(window.prediction_history_labels) == COMPARISON_HISTORY_COLUMNS + 1

    window._comparison_history = [
        (index % len(TARGET_SYMBOLS) + 1, None)
        for index in range(COMPARISON_HISTORY_COLUMNS + 3)
    ]
    window.current_target = 1
    window._set_comparison(waiting=True)

    assert window.target_history_labels[0].text() == "D"
    assert window.target_history_labels[-2].text() == "F"


def test_target_symbol_colours_stay_fixed_when_background_flickers(qapp):
    target = Ch4FlickerTarget("A", 8.0)
    expected = (target.symbol_color.name(), target.symbol_outline_color.name())

    target.set_active(True)
    target.set_brightness(0.0)
    assert (target.symbol_color.name(), target.symbol_outline_color.name()) == expected
    target.set_brightness(1.0)
    assert (target.symbol_color.name(), target.symbol_outline_color.name()) == expected


# ---------------- 2. 帧序号推进与亮度来源 ----------------


def test_frame_index_and_brightness_follow_generator(qapp):
    window = _make_window(qapp, stimulus_seconds=2.0, cue_seconds=0.5)
    _start_paused(window)

    assert window.phase == "cue"
    # 走完 cue 段（0.5 s * 60 Hz = 30 帧）进入刺激段
    for _ in range(window.cue_frames):
        window._on_frame()
    assert window.phase == "stimulus"

    # 逐帧检查：帧序号 n 与每个目标亮度必须和生成器输出完全一致
    for expected_n in range(5):
        window._on_frame()
        assert window.frame_n == expected_n
        for target in window.targets:
            expected = float(
                sampled_sinusoid_value(
                    target.frequency, 0.0, expected_n, REFRESH_RATE
                )
            )
            assert target.brightness == pytest.approx(expected, abs=1e-12)
    window.stop()


def test_frame_index_resets_each_trial(qapp):
    window = _make_window(qapp, stimulus_seconds=2.0)
    _start_paused(window)
    # cue -> stimulus
    for _ in range(window.cue_frames):
        window._on_frame()
    for _ in range(10):
        window._on_frame()
    assert window.frame_n == 9
    # 走完刺激段 -> feedback -> 下一 trial cue -> stimulus，n 重新从 0 开始
    for _ in range(window.stimulus_frames - 10):
        window._on_frame()
    assert window.phase == "feedback"
    for _ in range(window.feedback_frames):
        window._on_frame()
    assert window.phase == "cue"
    for _ in range(window.cue_frames):
        window._on_frame()
    assert window.phase == "stimulus"
    window._on_frame()
    assert window.frame_n == 0
    window.stop()


# ---------------- 3. 时序状态机 ----------------


def test_state_machine_durations_and_trial_count(qapp):
    window = _make_window(
        qapp,
        stimulus_seconds=2.0,
        cue_seconds=0.5,
        feedback_seconds=2.0,
        trial_order="sequential",
    )
    _start_paused(window)

    # 完整走完两个 trial，核对阶段切换帧数与 trial 计数
    for trial in range(1, 3):
        assert window.phase == "cue"
        # 顺序模式下目标依次为 1, 2, ...
        assert window.current_target == trial
        for _ in range(window.cue_frames):
            window._on_frame()
        assert window.phase == "stimulus"
        for _ in range(window.stimulus_frames):
            window._on_frame()
        assert window.phase == "feedback"
        assert window.total_trials == trial
        for _ in range(window.feedback_frames):
            window._on_frame()
    assert window.phase == "cue"
    assert window.current_target == 3  # 顺序推进到下一个目标
    window.stop()


def test_stimulus_seconds_switchable_to_3s(qapp):
    window = _make_window(qapp, stimulus_seconds=3.0)
    _start_paused(window)
    # 3 s @60 Hz -> 180 帧；识别窗长与刺激时长联动
    assert window.stimulus_frames == 180
    assert window.analyzer.window_seconds == pytest.approx(3.0)
    window.stop()


# ---------------- 4. 模拟源基本性质 ----------------


def test_simulated_source_shapes_and_continuity():
    source = SimulatedSource(sampling_rate=1000, target_frequency_getter=lambda: 8.0)
    import time

    assert source.read() is None  # 首次调用只建立时间基准
    time.sleep(0.05)
    data = source.read()
    assert data is not None
    assert data.ndim == 2
    assert data.shape[1] == 9  # 9 导
    # 采样点数与墙钟时长 x 采样率一致（定时器粒度有限，允许 ±20% 误差）
    assert abs(data.shape[0] - 50) <= 10
    # 无目标频率时只输出噪声
    quiet = SimulatedSource(1000, lambda: None)
    quiet.read()
    time.sleep(0.02)
    noise = quiet.read()
    assert noise is not None and noise.shape[1] == 9


def test_target_config_uses_integer_frequencies():
    # 8 目标：8~15 Hz、1 Hz 间隔，符号 A~H
    assert len(CH4_FREQUENCIES) == 8
    assert CH4_FREQUENCIES[0] == pytest.approx(8.0)
    assert CH4_FREQUENCIES[-1] == pytest.approx(15.0)
    assert np.allclose(np.diff(CH4_FREQUENCIES), 1.0)
    assert TARGET_SYMBOLS == list("ABCDEFGH")


# ---------------- 5. 离线采集模式 ----------------


def test_offline_mode_forces_5s_stimulus_and_1s_rest(qapp):
    window = _make_window(qapp, offline=True)
    assert window.offline is True
    assert window.analysis_enabled is False
    assert window.stimulus_seconds == 5.0
    assert window.feedback_seconds == 1.0
    assert window.trial_order == "random"
    assert window.stimulus_frames == int(round(5.0 * REFRESH_RATE))
    assert window.feedback_frames == int(round(1.0 * REFRESH_RATE))


def test_offline_mode_does_not_create_analyzer(qapp):
    window = _make_window(qapp, offline=True)
    _start_paused(window)
    assert window.analyzer is None
    # 数据轮询应因 analyzer 为 None 直接返回，不抛异常
    window._poll_data()
    window.stop()


def test_offline_state_machine_emits_phase_events(qapp):
    events = []
    window = _make_window(qapp, offline=True, max_trials=1)
    window.event_occurred.connect(events.append)
    _start_paused(window)

    # 完整走一个 trial
    for _ in range(window.cue_frames):
        window._on_frame()
    assert window.phase == "stimulus"
    for _ in range(window.stimulus_frames):
        window._on_frame()
    assert window.phase == "feedback"
    for _ in range(window.feedback_frames):
        window._on_frame()
    # max_trials=1 时 _finish_trial 已调 stop()，started 为 False
    assert window.total_trials == 1
    assert window.started is False

    phase_events = [e for e in events if e.get("event") in ("cue", "stimulus", "feedback")]
    assert len(phase_events) >= 3
    assert phase_events[0]["event"] == "cue"
    assert "stimulus" in {e["event"] for e in phase_events}
    assert "feedback" in {e["event"] for e in phase_events}

    # trial_result 事件存在，但离线模式下 prediction 为空
    results = [e for e in events if e.get("event") == "trial_result"]
    assert len(results) == 1
    assert results[0]["prediction"] == ""
    window.stop()


def test_command_consumer_receives_trial_result(qapp):
    """范式在 _finish_trial 调用 command_consumer.on_trial_result。"""

    class FakeConsumer:
        def __init__(self):
            self.calls = []

        def on_trial_result(self, result):
            self.calls.append(result)

    consumer = FakeConsumer()
    window = _make_window(
        qapp,
        stimulus_seconds=2.0,
        cue_seconds=0.5,
        feedback_seconds=0.3,
        trial_order="sequential",
        command_consumer=consumer,
    )
    _start_paused(window)

    # 走一个完整 trial
    for _ in range(window.cue_frames):
        window._on_frame()
    for _ in range(window.stimulus_frames):
        window._on_frame()
    # _finish_trial 在 stimulus 结束、进入 feedback 时触发
    assert window.phase == "feedback"
    assert len(consumer.calls) == 1
    assert consumer.calls[0]["target"] == 1
    window.stop()


# ---------------- 6. 全屏按钮 ----------------


def test_fullscreen_button_toggles_and_keeps_top_bar_visible(qapp):
    """点击按钮进入全屏时顶栏保持可见，按钮文字切到「退出全屏」。"""
    window = _make_window(qapp)
    assert window._is_fullscreen is False
    assert window.fullscreen_button.text() == "全屏"

    window.toggle_fullscreen()
    # offscreen 平台下 showFullScreen 不真正切窗口状态，但我们直接断言内部标志
    assert window._is_fullscreen is True
    assert window.fullscreen_button.text() == "退出全屏"
    for widget in window._top_bar_widgets:
        assert widget.isVisible()

    window.toggle_fullscreen()
    assert window._is_fullscreen is False
    assert window.fullscreen_button.text() == "全屏"
    for widget in window._top_bar_widgets:
        assert widget.isVisible()


def test_target_grid_has_breathing_room(qapp):
    """刺激目标之间及网格四周保留间距，避免全屏时无缝铺满。"""
    window = _make_window(qapp)

    margins = window.target_grid.contentsMargins()
    assert window.target_grid.spacing() == TARGET_GRID_SPACING
    assert margins.left() == TARGET_GRID_MARGIN
    assert margins.top() == TARGET_GRID_MARGIN
    assert margins.right() == TARGET_GRID_MARGIN
    assert margins.bottom() > 0


def test_fullscreen_esc_key_exits(qapp):
    """Esc 键触发 exit_fullscreen。"""
    from PyQt5.QtCore import QEvent
    from PyQt5.QtGui import QKeyEvent

    window = _make_window(qapp)
    window.enter_fullscreen()
    assert window._is_fullscreen is True

    esc = QKeyEvent(QEvent.Type.KeyPress, QtCore.Key.Key_Escape, QtCore.NoModifier)
    window.keyPressEvent(esc)

    assert window._is_fullscreen is False
    assert window.fullscreen_button.text() == "全屏"
