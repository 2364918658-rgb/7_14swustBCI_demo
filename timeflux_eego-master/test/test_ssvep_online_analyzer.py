# -*- coding: utf-8 -*-
"""OnlineSSVEPAnalyzer 在线分析器测试（工单 ch4-03）。

覆盖内容：
1. 标准 CCA（SCCA）识别路径：合成数据（基频+二次谐波+噪声）输出正确频率；
2. 0.2 Hz 间隔相邻频率（8.0 vs 8.2 Hz）在 2 s 窗下可被 SCCA 区分；
3. FBSCCA 路径行为不变；
4. numpy 谐波功率 fallback 行为不变。
"""
import sys
from pathlib import Path

import numpy as np
import pytest

# 保证 import 的是本仓库 timeflux_eego-master 下的分析器
MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from ssvep_online_analyzer import OnlineSSVEPAnalyzer  # noqa: E402


def synth_ssvep(freq, srate=250, seconds=2.0, n_channels=9, noise_std=0.3, seed=42):
    """合成 9 导 SSVEP 数据：基频+二次谐波（导联加权）+ 高斯噪声。

    返回 shape=(n_samples, n_channels)，与分析器 update() 的输入约定一致。
    """
    rng = np.random.default_rng(seed)
    n = int(srate * seconds)
    t = np.arange(n) / srate
    data = np.zeros((n, n_channels))
    for harmonic, amp in ((1, 1.0), (2, 0.6)):
        phase = rng.uniform(0.0, 2.0 * np.pi)
        gains = rng.uniform(0.6, 1.0, n_channels)
        data += amp * gains * np.sin(2 * np.pi * harmonic * freq * t + phase)[:, None]
    data += noise_std * rng.standard_normal((n, n_channels))
    return data


def run_analyzer(analyzer, data, chunk=50):
    """按块喂数据，返回最后一个有效识别结果。"""
    result = None
    for start in range(0, data.shape[0], chunk):
        out = analyzer.update(data[start:start + chunk])
        if out is not None and out.valid:
            result = out
    return result


def make_analyzer(freqs, backend, window_seconds=2.0, **kwargs):
    return OnlineSSVEPAnalyzer(
        sampling_rate=250,
        frequencies=freqs,
        window_seconds=window_seconds,
        target_srate=250,
        backend=backend,
        **kwargs,
    )


class TestSCCAPath:
    """标准 CCA（SCCA）路径：论文 4.3 节识别算法。"""

    def test_default_backend_is_scca(self):
        """默认构造参数应走标准 CCA 路径。"""
        analyzer = OnlineSSVEPAnalyzer(sampling_rate=250, target_srate=250)
        assert analyzer.backend == "metabci_scca"

    @pytest.mark.parametrize("freq", [8.0, 10.0, 12.4, 15.6])
    def test_scca_recognizes_known_frequency(self, freq):
        """默认频率网格（8.0~15.6 Hz，0.4 Hz 间隔）下输出正确频率。"""
        analyzer = make_analyzer(None, backend="scca")
        result = run_analyzer(analyzer, synth_ssvep(freq))
        assert result is not None
        assert result.frequency == pytest.approx(freq)

    def test_scca_reference_has_two_harmonics(self):
        """SCCA 路径参考信号含基频+二次谐波正余弦（每个频率 4 行）。"""
        analyzer = make_analyzer(None, backend="scca")
        n_freqs = len(analyzer.frequencies)
        assert analyzer.estimator.Yf_.shape == (n_freqs, 4, analyzer.target_samples)

    @pytest.mark.parametrize("freq", [8.0, 8.2])
    def test_scca_distinguishes_adjacent_0p2hz(self, freq):
        """0.2 Hz 间隔相邻频率在 2 s 窗、合理 SNR 下可被 SCCA 区分。"""
        freqs = np.round(np.arange(8.0, 9.0, 0.2), 1)
        analyzer = make_analyzer(freqs, backend="scca", window_seconds=2.0)
        result = run_analyzer(analyzer, synth_ssvep(freq, seconds=2.0))
        assert result is not None
        assert result.frequency == pytest.approx(freq)


class TestFBSCCAPath:
    """FBSCCA 路径：既有能力保持不变。"""

    def test_fbscca_backend_selected(self):
        analyzer = make_analyzer(None, backend="fbscca")
        assert analyzer.backend == "metabci_fbscca"

    @pytest.mark.parametrize("freq", [8.0, 10.0, 12.4])
    def test_fbscca_recognizes_known_frequency(self, freq):
        analyzer = make_analyzer(None, backend="fbscca")
        result = run_analyzer(analyzer, synth_ssvep(freq))
        assert result is not None
        assert result.frequency == pytest.approx(freq)

    def test_invalid_backend_rejected(self):
        with pytest.raises(ValueError):
            make_analyzer(None, backend="trca")


class TestNumpyFallback:
    """metabci 不可用时的 numpy 谐波功率 fallback 行为不变。"""

    @pytest.mark.parametrize("backend", ["scca", "fbscca"])
    def test_fallback_still_recognizes_frequency(self, monkeypatch, backend):
        # 人为屏蔽 metabci 的 cca 模块，触发 fallback
        monkeypatch.setitem(
            sys.modules, "metabci.brainda.algorithms.decomposition.cca", None
        )
        analyzer = make_analyzer(None, backend=backend, allow_fallback=True)
        assert analyzer.backend == "numpy_harmonic_power"
        result = run_analyzer(analyzer, synth_ssvep(10.0))
        assert result is not None
        assert result.frequency == pytest.approx(10.0)
