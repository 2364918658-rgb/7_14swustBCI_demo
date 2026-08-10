# -*- coding: utf-8 -*-
"""工单 ch4-02 冒烟测试：Wang2016 离线 SCCA/FBSCCA 评估函数。

用小规模合成数据（少量试次、单窗长）验证 demos/wang2016_scca_fbscca_offline.py
的评估函数能跑出 0~1 之间的正确率；不测试性能数值本身，不依赖已下载的数据集。
"""

import importlib.util
import os

import numpy as np

#  demos/ 不是包，按路径直接加载被测模块
_DEMO_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "demos",
    "wang2016_scca_fbscca_offline.py",
)
_spec = importlib.util.spec_from_file_location("wang2016_offline_demo", _DEMO_PATH)
demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(demo)


def _make_synthetic_ssvep(n_trials=20, n_channels=9, duration=1.0, srate=250,
                          seed=42):
    """构造合成 SSVEP 数据：真实频率的正弦叠加在噪声上。"""
    rng = np.random.default_rng(seed)
    # 取 Wang2016 频率表中的一小段作为类别
    freqs = [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    n_samples = int(srate * duration)
    t = np.arange(n_samples) / srate
    y = rng.integers(0, len(freqs), size=n_trials)
    X = rng.standard_normal((n_trials, n_channels, n_samples))
    for i in range(n_trials):
        # 各导联叠加同一频率、相位略有差异的正弦信号
        signal = np.sin(2 * np.pi * freqs[y[i]] * t)
        X[i] += 2.0 * signal[None, :]
    return X, y, freqs


def test_evaluate_single_window_returns_valid_accuracy():
    """SCCA 与 FBSCCA 在单窗长下的正确率必须落在 [0, 1]。"""
    X, y, freqs = _make_synthetic_ssvep()
    srate, duration = 250, 1.0
    models = demo.build_models(srate=srate)
    Yf = demo.generate_cca_references(
        freqs, srate, duration, phases=None, n_harmonics=demo.N_HARMONICS
    )
    accs = demo.evaluate_single_window(X, y, Yf, models)

    assert set(accs.keys()) == {"SCCA", "FBSCCA"}
    for name, acc in accs.items():
        assert 0.0 <= acc <= 1.0, "{} 正确率越界: {}".format(name, acc)


def test_evaluate_durations_returns_per_window_results():
    """evaluate_durations 应为每个窗长各返回一个 [0, 1] 内的正确率。"""
    X, y, freqs = _make_synthetic_ssvep(duration=2.0)
    durations = [1.0, 2.0]
    results = demo.evaluate_durations(X, y, freqs, durations, srate=250)

    assert set(results.keys()) == {"SCCA", "FBSCCA"}
    for name, accs in results.items():
        assert len(accs) == len(durations)
        for acc in accs:
            assert 0.0 <= acc <= 1.0, "{} 正确率越界: {}".format(name, acc)
