# -*- coding: utf-8 -*-
"""Measure Qt frame timing with synchronous versus worker-thread CCA analysis.

This is a performance benchmark, not a pass/fail unit test.  It uses the real
OnlineSSVEPAnalyzer with the same sampling/window/update settings as the SSVEP
paradigm and feeds identical deterministic 9-channel data to both modes. Both
SCCA and FBSCCA can be selected from the command line.
"""
import argparse
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from PyQt5.QtCore import Qt, QTimer  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402

from ssvep_ch4_paradigm import ParadigmAnalysisWorker  # noqa: E402
from ssvep_config import CH4_FREQUENCIES  # noqa: E402
from ssvep_online_analyzer import OnlineSSVEPAnalyzer  # noqa: E402


class TimedAnalyzer:
    def __init__(self, backend):
        self.inner = OnlineSSVEPAnalyzer(
            sampling_rate=1000,
            frequencies=CH4_FREQUENCIES,
            window_seconds=1.5,
            update_seconds=0.2,
            backend=backend,
        )
        self.update_ms = []

    def reset(self):
        self.inner.reset()

    def update(self, data):
        started = time.perf_counter()
        result = self.inner.update(data)
        self.update_ms.append((time.perf_counter() - started) * 1000.0)
        return result


def percentile(values, fraction):
    ordered = sorted(values)
    position = min(len(ordered) - 1, int(round((len(ordered) - 1) * fraction)))
    return ordered[position]


def make_chunk(start_sample, rng, n_samples=20):
    t = (np.arange(n_samples) + start_sample) / 1000.0
    columns = []
    for channel in range(9):
        phase = channel * 0.25
        columns.append(
            18.0 * np.sin(2.0 * np.pi * 12.0 * t + phase)
            + 6.0 * np.sin(2.0 * np.pi * 24.0 * t + phase)
        )
    signal = np.column_stack(columns)
    return signal + rng.normal(0.0, 4.0, size=signal.shape)


def run_case(app, mode, refresh_rate, duration_seconds, backend):
    analyzer = TimedAnalyzer(backend)
    worker = None
    if mode == "worker":
        worker = ParadigmAnalysisWorker(analyzer)
        worker.reset()
    else:
        analyzer.reset()

    frame_times = []
    sample_index = 0
    rng = np.random.default_rng(20260820)
    finished = False
    frame_timer = QTimer()
    frame_timer.setTimerType(Qt.PreciseTimer)
    frame_timer.setInterval(max(1, round(1000.0 / refresh_rate)))
    data_timer = QTimer()
    data_timer.setTimerType(Qt.PreciseTimer)
    data_timer.setInterval(20)
    stop_timer = QTimer()
    stop_timer.setSingleShot(True)

    def frame_tick():
        frame_times.append(time.perf_counter())

    def data_tick():
        nonlocal sample_index
        chunk = make_chunk(sample_index, rng)
        sample_index += len(chunk)
        if worker is None:
            analyzer.update(chunk)
        else:
            worker.submit(chunk)

    def finish():
        nonlocal finished
        frame_timer.stop()
        data_timer.stop()
        finished = True

    frame_timer.timeout.connect(frame_tick)
    data_timer.timeout.connect(data_tick)
    stop_timer.timeout.connect(finish)
    frame_timer.start()
    data_timer.start()
    stop_timer.start(round(duration_seconds * 1000.0))
    while not finished:
        app.processEvents()
        time.sleep(0.0005)
    if worker is not None:
        worker.stop()

    intervals_ms = [
        (right - left) * 1000.0
        for left, right in zip(frame_times, frame_times[1:])
    ]
    budget_ms = 1000.0 / refresh_rate
    late = [value for value in intervals_ms if value > budget_ms * 1.5]
    estimated_dropped = sum(
        max(0, round(value / budget_ms) - 1) for value in intervals_ms
    )
    costly_updates = [value for value in analyzer.update_ms if value >= 1.0]
    return {
        "mode": mode,
        "backend": backend,
        "refresh_hz": refresh_rate,
        "frames": len(frame_times),
        "mean_interval_ms": statistics.fmean(intervals_ms),
        "p95_interval_ms": percentile(intervals_ms, 0.95),
        "p99_interval_ms": percentile(intervals_ms, 0.99),
        "max_interval_ms": max(intervals_ms),
        "late_intervals": len(late),
        "estimated_dropped_frames": estimated_dropped,
        "analysis_updates": len(costly_updates),
        "analysis_mean_ms": statistics.fmean(costly_updates) if costly_updates else 0.0,
        "analysis_max_ms": max(costly_updates, default=0.0),
    }


def main():
    def report_exception(exc_type, exc_value, exc_traceback):
        traceback.print_exception(exc_type, exc_value, exc_traceback)

    sys.excepthook = report_exception
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--backend", choices=("scca", "fbscca"), default="scca")
    args = parser.parse_args()
    app = QApplication.instance() or QApplication([])
    results = []
    for refresh_rate in (60.0, 120.0):
        for repeat in range(args.repeats):
            modes = ("sync", "worker") if repeat % 2 == 0 else ("worker", "sync")
            for mode in modes:
                result = run_case(
                    app, mode, refresh_rate, args.duration, args.backend
                )
                result["repeat"] = repeat + 1
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
    print("RESULTS_JSON=" + json.dumps(results, ensure_ascii=False))


if __name__ == "__main__":
    main()
