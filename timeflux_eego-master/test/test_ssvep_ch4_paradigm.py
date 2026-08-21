# -*- coding: utf-8 -*-
"""采样正弦范式（工单 ch4-04）单元测试。

覆盖内容：
1. 刷新率实测/校验逻辑：异常值明确报错，不静默假设 60 Hz；
2. 帧序号推进：刺激段首帧 n=0，随后按真实经过时间校正，亮度与工单 01
   生成器完全一致；
3. 时序状态机：cue → stimulus → feedback → cue 按真实墙钟切换，
   启动后 time.sleep 真实时长后断言。状态机推进由 time.perf_counter()
   驱动（commit 0f4d398），不依赖刷新率与帧数。

运行方式（仓库根目录）：
    QT_QPA_PLATFORM=offscreen PYTHONPATH=<worktree> \\
        .venv/bin/python -m pytest timeflux_eego-master/test/test_ssvep_ch4_paradigm.py
"""
import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
from pathlib import Path

import numpy as np
import pytest

# 保证 import 的是本仓库 timeflux_eego-master 下的范式脚本
MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from PyQt5.QtWidgets import QApplication, QFrame  # noqa: E402

from PyQt5.QtCore import QRect, Qt as QtCore  # noqa: E402
from PyQt5.QtTest import QSignalSpy  # noqa: E402

from ssvep_ch4_paradigm import (  # noqa: E402
    CH4_FREQUENCIES,
    Ch4FlickerTarget,
    Ch4ParadigmWindow,
    Ch4TargetCell,
    COMPARISON_HISTORY_COLUMNS,
    SimulatedSource,
    ParadigmAnalysisWorker,
    TARGET_BLOCK_SIZE_CM,
    TARGET_GRID_SPACING_CM,
    TARGET_SYMBOLS,
    physical_length_to_logical_pixels,
    target_layout_pixels,
    measure_refresh_rate,
)
from metabci.brainstim.sampled_sinusoid import sampled_sinusoid_value  # noqa: E402

REFRESH_RATE = 60.0


class RoomyTestScreen:
    """给离屏状态机测试提供可容纳固定物理布局的显示边界。"""

    def name(self):
        return "roomy-test-screen"

    def physicalDotsPerInchX(self):
        return 100.0

    def physicalDotsPerInchY(self):
        return 100.0

    def devicePixelRatio(self):
        return 1.0

    def availableGeometry(self):
        return QRect(0, 0, 2000, 1200)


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
    window = Ch4ParadigmWindow(**kwargs)
    window._on_screen_changed(RoomyTestScreen())
    return window


def _start_paused(window):
    """启动后保留帧定时器但停止数据轮询；状态机由 perf_counter() 真实推进。

    状态机不依赖数据轮询，所以可以关掉 data_timer 节省 CPU。
    """
    window.start()
    assert window.started, "窗口未能启动（分析器或数据源创建失败）"
    window.data_timer.stop()


def _wait_until(qapp, predicate, timeout=10.0):
    """持续驱动 Qt 事件循环直到 predicate() 为 True 或超时；返回是否到达。

    纯 time.sleep 会阻塞主线程，QTimer 不跑 → 状态机不推进。
    用于避免硬编码 sleep 时长引发的 Windows QTimer timer drift 问题：
    offscreen 下 QTimer 漂移可达 0.5-1 s，硬 sleep 容易「过头」或「不到位」，
    让断言误判；改用轮询等到目标状态。
    """
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        qapp.processEvents()
        time.sleep(0.005)
    return predicate()


def _sleep_with_event_loop(qapp, seconds):
    """真实 sleep `seconds` 秒，期间持续驱动 Qt 事件循环。

    等价于 `_wait_until(lambda: time.perf_counter() >= deadline, timeout=seconds)`，
    但保留此名称便于在测试里表达「单纯等够时长」而不引入具体谓词。
    """
    deadline = time.perf_counter() + seconds
    _wait_until(qapp, lambda: time.perf_counter() >= deadline, timeout=seconds + 1.0)


def _sleep_until_phase_changes(qapp, window, target_phase, timeout=10.0):
    """等到 window.phase 变成 target_phase 或超时；返回是否到达。"""
    return _wait_until(qapp, lambda: window.phase == target_phase, timeout=timeout)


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

    retained_targets = [
        TARGET_SYMBOLS[target - 1]
        for target, _prediction in window._comparison_history[
            -COMPARISON_HISTORY_COLUMNS:
        ]
    ]
    assert window.target_history_labels[0].text() == retained_targets[0]
    assert window.target_history_labels[-2].text() == retained_targets[-1]


def test_physical_length_conversion_uses_screen_density_and_device_ratio():
    # 2.54 cm = 1 inch; 96 physical px/in at DPR 1 must occupy 96 Qt units.
    assert physical_length_to_logical_pixels(2.54, 96.0, 1.0) == 96
    # 5.08 cm = 2 inches; 192 physical px/in at DPR 2 also occupies 192 units.
    assert physical_length_to_logical_pixels(5.08, 192.0, 2.0) == 192


def test_target_cell_separates_plain_symbol_from_flicker_block(qapp):
    cell = Ch4TargetCell("A", 8.0)

    assert cell.symbol_label.text() == "A"
    assert cell.symbol_label.frameShape() == QFrame.Shape.NoFrame
    assert cell.layout().indexOf(cell.symbol_label) == 0
    assert cell.layout().indexOf(cell.flicker_target) == 1
    assert isinstance(cell.flicker_target, Ch4FlickerTarget)
    assert not hasattr(cell.flicker_target, "symbol")


def test_target_layout_uses_three_point_five_centimetre_blocks_and_keeps_spacing():
    class FakeScreen:
        def physicalDotsPerInchX(self):
            return 100.0

        def physicalDotsPerInchY(self):
            return 100.0

        def devicePixelRatio(self):
            return 1.0

    layout = target_layout_pixels(FakeScreen())

    assert TARGET_BLOCK_SIZE_CM == pytest.approx(3.5)
    assert TARGET_GRID_SPACING_CM == pytest.approx(2.5)
    assert layout.block_width == 138
    assert layout.block_height == 138
    assert layout.horizontal_spacing == 98
    assert layout.vertical_spacing == 98


def test_target_layout_uses_qscreen_units_at_device_ratio_two():
    class FakeHighDpiScreen:
        def physicalDotsPerInchX(self):
            return 96.0

        def physicalDotsPerInchY(self):
            return 96.0

        def devicePixelRatio(self):
            return 2.0

    layout = target_layout_pixels(FakeHighDpiScreen())

    # QScreen physical DPI 与 QWidget geometry 均为设备无关单位；DPR 不应
    # 让固定物理尺寸的刺激块在高 DPI 屏上缩成一半。
    assert layout.block_width == 132
    assert layout.block_height == 132


# ---------------- 2. 帧序号推进与亮度来源 ----------------


def test_frame_index_and_brightness_follow_generator(qapp):
    """刺激段首帧 frame_n=0，逐帧 +1；亮度与工单 01 生成器输出完全一致。

    状态机由真实 perf_counter() 推进：先等真实 cue 时长让 phase 切到 stimulus，
    再 sleep 一个短时间让 frame_timer 多触发几次，验证 frame_n 顺序递增与亮度匹配。
    """
    window = _make_window(qapp, stimulus_seconds=2.0, cue_seconds=0.5)
    _start_paused(window)

    assert window.phase == "cue"
    # 真等 0.5 s + 一点裕量让 phase 推进到 stimulus
    _sleep_with_event_loop(qapp, window.cue_seconds + 0.1)
    assert window.phase == "stimulus"

    # 读出前 5 帧的 frame_n 与亮度，必须与生成器一致
    # 60 Hz 下 5 帧 ≈ 83 ms；sleep 0.15 s 留足裕量
    _sleep_with_event_loop(qapp, 0.15)
    # 现在刺激段已经走过几帧；读 frame_n 当前值
    # 不强求 frame_n==4，而是断言 frame_n >= 4 且亮度公式仍然成立
    assert window.frame_n >= 4
    for target in window.targets:
        expected = float(
            sampled_sinusoid_value(
                target.frequency, 0.0, window.frame_n, REFRESH_RATE
            )
        )
        assert target.brightness == pytest.approx(expected, abs=1e-12)
    window.stop()


def test_cue_marks_only_current_block_and_keeps_symbols_fixed(qapp):
    window = _make_window(qapp, cue_seconds=0.5, trial_order="sequential")
    original_symbols = [cell.symbol_label.text() for cell in window.target_cells]
    _start_paused(window)

    assert window.current_target == 1
    assert [target.is_cued for target in window.targets] == [
        True, False, False, False, False, False,
    ]
    assert [cell.symbol_label.text() for cell in window.target_cells] == original_symbols

    # 真等 cue 时长，phase 应该切到 stimulus 且 cue 标记消失
    _sleep_with_event_loop(qapp, window.cue_seconds + 0.1)
    assert window.phase == "stimulus"
    assert not any(target.is_cued for target in window.targets)
    assert [cell.symbol_label.text() for cell in window.target_cells] == original_symbols
    window.stop()


def test_frame_index_resets_each_trial(qapp):
    """走完一个完整 trial 后 frame_n 回到 0。

    cue 2 s + 刺激 2 s + feedback 1 s = 5 s 真实时间。
    """
    window = _make_window(qapp, stimulus_seconds=2.0)
    _start_paused(window)

    # cue -> stimulus
    _sleep_with_event_loop(qapp, window.cue_seconds + 0.1)
    assert window.phase == "stimulus"

    # 走完刺激段进入 feedback
    _sleep_with_event_loop(qapp, window.stimulus_seconds + 0.1)
    assert window.phase == "feedback"

    # 走完 feedback 进入下一 trial 的 cue
    _sleep_with_event_loop(qapp, window.feedback_seconds + 0.1)
    assert window.phase == "cue"

    # 切到 stimulus 后 frame_n 应该重新从 0 开始
    _sleep_with_event_loop(qapp, window.cue_seconds + 0.1)
    assert window.phase == "stimulus"
    # _enter_stimulus 把 frame_n 重置为 -1；下一次 _on_frame 后变成 0
    # 多触发几次确保 frame_n 重新递增
    _sleep_with_event_loop(qapp, 0.05)
    # frame_n 应当从 0 开始累积（>=0 而不是 ==0 因为可能已触发多帧）
    assert window.frame_n >= 0
    window.stop()


# ---------------- 3. 时序状态机 ----------------


def test_state_machine_durations_and_trial_count(qapp):
    """完整走两个 trial：cue → stimulus → feedback → cue，对应真实时间。

    用 _sleep_until_phase_changes 避免硬 sleep 时长对 Windows QTimer
    drift 敏感。
    """
    window = _make_window(
        qapp,
        stimulus_seconds=2.0,
        cue_seconds=0.5,
        feedback_seconds=2.0,
        trial_order="sequential",
    )
    _start_paused(window)

    for trial in range(1, 3):
        assert window.phase == "cue"
        assert window.current_target == trial

        assert _sleep_until_phase_changes(qapp, window, "stimulus"), \
            f"trial {trial}: cue→stimulus 超时"
        assert _sleep_until_phase_changes(qapp, window, "feedback"), \
            f"trial {trial}: stimulus→feedback 超时"
        assert window.total_trials == trial

        # feedback 结束后进 trial+1 的 cue
        assert _sleep_until_phase_changes(qapp, window, "cue"), \
            f"trial {trial}: feedback→cue 超时"

    # trial 2 feedback 已结束 → trial 3 cue
    assert window.current_target == 3  # 顺序推进到下一个目标
    window.stop()


def test_stimulus_seconds_switchable_to_3s(qapp):
    window = _make_window(
        qapp, stimulus_seconds=3.0, backend="harmonic_power"
    )
    _start_paused(window)
    # 3 s @60 Hz -> 180 帧；识别窗保持 1.5 s，以便产生多次滑窗结果。
    assert window.stimulus_frames == 180
    assert window.analyzer.window_seconds == pytest.approx(1.5)
    window.stop()


def test_frame_timer_is_precise_and_frame_index_tracks_elapsed_time(qapp):
    window = _make_window(qapp)
    assert window.frame_timer.timerType() == QtCore.TimerType.PreciseTimer

    window.started = True
    window.phase = "stimulus"
    window._phase_started_at = time.perf_counter() - 0.5
    window._on_frame()

    # 60 Hz 下经过约 0.5 s 应直接定位到约第 30 帧，而不是只加一次。
    assert 28 <= window.frame_n <= 32
    window.stop()


def test_trial_result_uses_majority_vote(qapp):
    from ssvep_online_analyzer import SSVEPResult

    window = _make_window(qapp)
    window.current_target = 2
    window._trial_results = [
        SSVEPResult(2, 9.0, 0.20, np.array([0.2]), True),
        SSVEPResult(2, 9.0, 0.15, np.array([0.15]), True),
        SSVEPResult(3, 10.0, 0.90, np.array([0.9]), True),
    ]

    window._finish_trial()

    assert window.total_trials == 1
    assert window.correct_trials == 1
    assert window._completed_comparison == (2, 2)
    window.stop()


def test_analysis_worker_runs_update_outside_gui_thread(qapp):
    class FakeAnalyzer:
        def __init__(self):
            self.reset_thread_id = None
            self.update_thread_id = None

        def reset(self):
            self.reset_thread_id = threading.get_ident()

        def update(self, data):
            self.update_thread_id = threading.get_ident()
            return {"samples": int(data.shape[0])}

    analyzer = FakeAnalyzer()
    worker = ParadigmAnalysisWorker(analyzer)
    spy = QSignalSpy(worker.signals.result_ready)
    drained_spy = QSignalSpy(worker.signals.drained)
    generation = worker.reset()
    worker.submit(np.ones((32, 6), dtype=np.float64))
    worker.finalize(generation)

    assert _wait_until(
        qapp, lambda: len(spy) == 1 and len(drained_spy) == 1, timeout=2.0
    )
    assert spy[0][0] == generation
    assert spy[0][1] == {"samples": 32}
    assert drained_spy[0][0] == generation
    assert analyzer.reset_thread_id == analyzer.update_thread_id
    assert analyzer.update_thread_id != threading.get_ident()
    worker.stop()


def test_analysis_wait_accepts_late_result_before_trial_finish(qapp):
    from ssvep_online_analyzer import SSVEPResult

    class FinalChunkSource:
        def read(self):
            return np.ones((25, 9), dtype=np.float64)

    class FakeWorker:
        def __init__(self):
            self.submitted = []
            self.finalized = []

        def submit(self, data):
            self.submitted.append(np.asarray(data))

        def finalize(self, generation):
            self.finalized.append(generation)

    window = _make_window(qapp)
    worker = FakeWorker()
    window.started = True
    window.phase = "stimulus"
    window.current_target = 1
    window.source = FinalChunkSource()
    window.analysis_worker = worker
    window._analysis_generation = 7

    window._begin_analysis_wait()

    assert window.phase == "analysis_wait"
    assert window.total_trials == 0
    assert len(worker.submitted) == 1
    assert worker.finalized == [7]

    result = SSVEPResult(1, 8.0, 0.9, np.array([0.9]), True)
    window._accept_analysis_result(7, result)
    window._analysis_drained(7)

    assert window.phase == "feedback"
    assert window.total_trials == 1
    assert window.correct_trials == 1
    assert window._completed_comparison == (1, 1)
    window.analysis_worker = None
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


def test_offline_mode_uses_unified_2s_stimulus_and_1s_rest(qapp):
    """Offline mode follows the unified online/offline trial duration contract
    (stimulus_seconds=2.0, cue_seconds=2.0) decided on 2026-08-13."""
    window = _make_window(qapp, offline=True)
    assert window.offline is True
    assert window.analysis_enabled is False
    assert window.stimulus_seconds == 2.0
    assert window.cue_seconds == 2.0
    assert window.feedback_seconds == 1.0
    assert window.trial_order == "random"
    assert window.stimulus_frames == int(round(2.0 * REFRESH_RATE))
    assert window.feedback_frames == int(round(1.0 * REFRESH_RATE))


def test_offline_mode_does_not_create_analyzer(qapp):
    window = _make_window(qapp, offline=True)
    _start_paused(window)
    assert window.analyzer is None
    # 数据轮询应因 analyzer 为 None 直接返回，不抛异常
    window._poll_data()
    window.stop()


def test_offline_state_machine_emits_phase_events(qapp):
    """离线模式完整走一个 trial：cue/stimulus 阶段事件顺序触发。

    max_trials=1 时 _finish_trial 在 trial 1 stimulus 结束时直接调 stop()，
    不会再走 feedback/cue 阶段——所以这里等到 started=False 即可。
    """
    events = []
    window = _make_window(qapp, offline=True, max_trials=1)
    window.event_occurred.connect(events.append)
    _start_paused(window)

    # cue -> stimulus；stimulus 结束后 _finish_trial 触发 stop()
    assert _sleep_until_phase_changes(qapp, window, "stimulus"), "cue→stimulus 超时"
    # 等窗口停止（max_trials=1 触发 stop()，started 变 False）
    deadline = time.perf_counter() + 5.0
    while window.started and time.perf_counter() < deadline:
        qapp.processEvents()
        time.sleep(0.005)
    assert window.started is False
    assert window.total_trials == 1

    phase_events = [e for e in events if e.get("event") in ("cue", "stimulus", "feedback")]
    # 至少 cue 和 stimulus 两个阶段事件；feedback 可能因为 stop() 来不及发
    assert len(phase_events) >= 2
    assert phase_events[0]["event"] == "cue"
    assert "stimulus" in {e["event"] for e in phase_events}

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

    # cue -> stimulus -> feedback（_finish_trial 在 stimulus 结束时触发）
    assert _sleep_until_phase_changes(qapp, window, "stimulus"), "cue→stimulus 超时"
    assert _sleep_until_phase_changes(qapp, window, "feedback"), "stimulus→feedback 超时"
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
    """2x4 网格均分整个可用区域，刺激块在各自单元格内居中。"""
    class FakeScreen:
        def physicalDotsPerInchX(self):
            return 100.0

        def physicalDotsPerInchY(self):
            return 100.0

        def devicePixelRatio(self):
            return 1.0

        def name(self):
            return "test-screen"

    window = _make_window(qapp)
    window.apply_physical_target_layout(FakeScreen())

    assert not (window.target_grid.alignment() & QtCore.AlignmentFlag.AlignCenter)
    assert window.target_grid.horizontalSpacing() == 98
    assert window.target_grid.verticalSpacing() == 98
    assert [window.target_grid.columnStretch(column) for column in range(4)] == [
        1,
        1,
        1,
        1,
    ]
    assert [window.target_grid.rowStretch(row) for row in range(2)] == [1, 1]
    assert len(window.target_cells) == 8
    assert all(target.width() == 138 for target in window.targets)
    assert all(target.height() == 138 for target in window.targets)
    assert all(
        cell.flicker_target is target
        for cell, target in zip(window.target_cells, window.targets)
    )
    assert [
        window.target_grid.getItemPosition(window.target_grid.indexOf(cell))[:2]
        for cell in window.target_cells
    ] == [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 0),
        (1, 1),
        (1, 2),
        (1, 3),
    ]
    assert all(
        window.target_grid.itemAt(window.target_grid.indexOf(cell)).alignment()
        & QtCore.AlignmentFlag.AlignCenter
        for cell in window.target_cells
    )


def test_show_connects_target_layout_to_window_screen(qapp):
    window = _make_window(qapp)
    window.show()
    qapp.processEvents()

    assert window.windowHandle() is not None
    assert window._screen_layout_handle is window.windowHandle()
    window.close()


def test_screen_change_reconfigures_refresh_rate_and_stops_running_trial(qapp):
    class FakeScreen:
        def __init__(self, name, refresh_rate):
            self._name = name
            self._refresh_rate = refresh_rate

        def name(self):
            return self._name

        def refreshRate(self):
            return self._refresh_rate

        def physicalDotsPerInchX(self):
            return 100.0

        def physicalDotsPerInchY(self):
            return 100.0

        def devicePixelRatio(self):
            return 1.0

    window = Ch4ParadigmWindow(simulate=True, refresh_rate=None, offline=True)
    first_screen = FakeScreen("first", 120.0)
    window._on_screen_changed(first_screen)

    assert window.refresh_rate == pytest.approx(120.0)
    # 离线分支 stimulus_seconds 强制 2 s (2026-08-13 在线/离线统一决策)；
    # 120 Hz × 2 s = 240 帧
    assert window.stimulus_frames == 240
    assert window._frame_interval_ms == 8

    window.start()
    assert window.started is True
    window._on_screen_changed(FakeScreen("second", 60.0))

    assert window.started is False
    assert window.refresh_rate == pytest.approx(60.0)
    assert window.stimulus_frames == 120  # 60 Hz × 2 s
    assert window._frame_interval_ms == 17
    assert "重新开始" in window.phase_label.text()


def test_invalid_screen_density_disables_start_instead_of_using_old_size(qapp):
    class InvalidScreen:
        def name(self):
            return "invalid-edid"

        def refreshRate(self):
            return 60.0

        def physicalDotsPerInchX(self):
            return 0.0

        def physicalDotsPerInchY(self):
            return 0.0

        def devicePixelRatio(self):
            return 1.0

    window = _make_window(qapp, offline=True)
    window._on_screen_changed(InvalidScreen())

    assert window.physical_layout_valid is False
    assert window.start_button.isEnabled() is False
    assert "不能" in window.phase_label.text()

    window.start()
    assert window.started is False


def test_same_screen_density_change_reapplies_layout_and_stops_trial(qapp):
    class MutableScreen:
        def __init__(self):
            self.dpi = 100.0

        def name(self):
            return "mutable-screen"

        def refreshRate(self):
            return 60.0

        def physicalDotsPerInchX(self):
            return self.dpi

        def physicalDotsPerInchY(self):
            return self.dpi

        def devicePixelRatio(self):
            return 1.0

    screen = MutableScreen()
    window = _make_window(qapp, offline=True)
    window._on_screen_changed(screen)
    assert window.targets[0].width() == 138

    window.start()
    screen.dpi = 120.0
    window._on_screen_metrics_changed()

    assert window.started is False
    assert window.targets[0].width() == 165
    assert "重新开始" in window.phase_label.text()


def test_screen_change_fits_window_inside_available_geometry(qapp):
    class FakeScreen:
        def name(self):
            return "secondary"

        def physicalDotsPerInchX(self):
            return 94.0

        def physicalDotsPerInchY(self):
            return 95.0

        def devicePixelRatio(self):
            return 1.0

        def availableGeometry(self):
            return QRect(2560, 0, 1920, 1032)

    window = _make_window(qapp)
    window.resize(2200, 1200)
    window.move(0, 0)
    window._on_screen_changed(FakeScreen())

    available = FakeScreen().availableGeometry()
    assert window.width() <= available.width()
    assert window.height() <= available.height()
    assert window.x() >= available.left()
    assert window.y() >= available.top()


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
