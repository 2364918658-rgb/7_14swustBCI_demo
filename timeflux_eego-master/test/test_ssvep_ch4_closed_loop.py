# -*- coding: utf-8 -*-
"""采样正弦范式闭环验收测试（工单 ch4-04 关键验收项）。

用 SimulatedSource 无头（QT_QPA_PLATFORM=offscreen）跑完整在线闭环：
8 个目标各做一次 trial（顺序模式），刺激界面亮度由采样正弦生成器逐帧
驱动，SCCA 分析器在 trial 结束用窗尾数据判定，统计识别正确率。

验收标准：8 目标闭环识别正确率 > 95%。

运行方式（仓库根目录）：
    QT_QPA_PLATFORM=offscreen PYTHONPATH=<worktree> \\
        .venv/bin/python -m pytest timeflux_eego-master/test/test_ssvep_ch4_closed_loop.py -s

预计耗时约 25 s（8 trial x (0.5 cue + 2.0 刺激 + 0.3 反馈) 秒，实时运行）。
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
import time
from pathlib import Path

import pytest

# 保证 import 的是本仓库 timeflux_eego-master 下的范式脚本
MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from PyQt5.QtWidgets import QApplication  # noqa: E402

from ssvep_ch4_paradigm import Ch4ParadigmWindow  # noqa: E402

N_TARGETS = 8
# 8 trial x 2.8 s + 启动开销，留出充足余量
DEADLINE_SECONDS = 120.0


class HeadlessPhysicalScreen:
    """闭环离屏测试使用的确定性物理 DPI；不代表真实显示器。"""

    def physicalDotsPerInchX(self):
        return 100.0

    def physicalDotsPerInchY(self):
        return 100.0

    def devicePixelRatio(self):
        return 1.0

    def name(self):
        return "headless-test-screen"


def test_closed_loop_simulated_source_accuracy():
    app = QApplication.instance() or QApplication([])

    trial_records = []
    window = Ch4ParadigmWindow(
        sampling_rate=1000,
        simulate=True,
        refresh_rate=60.0,  # 无头环境显式指定刷新率（同样经过范围校验）
        stimulus_seconds=2.0,
        cue_seconds=0.5,
        feedback_seconds=0.3,
        trial_order="sequential",  # 每个目标恰好轮到一次
        backend="scca",
        max_trials=N_TARGETS,
        on_trial_result=trial_records.append,
    )
    window.show()
    app.processEvents()
    window.apply_physical_target_layout(HeadlessPhysicalScreen())
    window.start()
    assert window.started, "闭环启动失败（分析器或数据源创建失败）"

    deadline = time.time() + DEADLINE_SECONDS
    while window.started and time.time() < deadline:
        app.processEvents()
        time.sleep(0.005)

    window.close()

    # 必须跑满 8 个 trial（每个目标一次）
    assert len(trial_records) == N_TARGETS, (
        f"超时或中断：只完成 {len(trial_records)}/{N_TARGETS} 个 trial"
    )
    assert {r["target"] for r in trial_records} == set(range(1, N_TARGETS + 1))
    # 每个 trial 都必须给出有效判定（窗尾判定，不允许 no valid result）
    assert all(r["predicted"] is not None for r in trial_records)

    correct = sum(1 for r in trial_records if r["correct"])
    accuracy = correct / len(trial_records)
    for r in trial_records:
        print(
            f"trial {r['trial']}: target={r['target']} "
            f"predicted={r['predicted']} correct={r['correct']}"
        )
    print(f"闭环识别正确率: {correct}/{len(trial_records)} = {accuracy:.1%}")

    assert accuracy > 0.95, f"闭环正确率 {accuracy:.1%} 未达验收标准 (>95%)"
