# -*- coding: utf-8 -*-
"""采样正弦亮度序列生成器测试（陈小刚论文第 4 章，采样正弦编码）。

编码公式：stim(f, φ, n) = 0.5 * [1 + sin(2πf·n/R + φ)]
其中 f 为目标频率（Hz），φ 为初始相位（rad），n 为帧序号，R 为显示器刷新率（Hz）。

测试不依赖任何 UI / 屏幕，仅验证纯数值逻辑。
"""
import numpy as np
import pytest

from metabci.brainstim.sampled_sinusoid import (
    sampled_sinusoid_value,
    sampled_sinusoid_sequence,
)

# 陈小刚论文第 4 章所用刺激参数：8 个频率，0.2 Hz 间隔，刷新率 60 Hz
REFRESH_RATE = 60.0
TARGET_FREQS = np.round(np.arange(8.0, 9.4 + 1e-9, 0.2), 1)  # 8.0, 8.2, ..., 9.4
FFT_TOLERANCE_HZ = 0.05  # FFT 峰值频率容差


def _fft_peak_freq(values, refresh_rate):
    """计算序列 FFT 幅度谱峰值对应的频率（Hz），含抛物线插值提高分辨率。"""
    n = len(values)
    # 去直流分量，避免 0 Hz 处的大幅值干扰
    signal = np.asarray(values, dtype=float) - np.mean(values)
    spectrum = np.abs(np.fft.rfft(signal))
    freqs = np.fft.rfftfreq(n, d=1.0 / refresh_rate)
    peak = int(np.argmax(spectrum))
    # 抛物线插值，获得亚 bin 精度的峰值位置
    if 0 < peak < len(spectrum) - 1:
        y0, y1, y2 = spectrum[peak - 1], spectrum[peak], spectrum[peak + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            offset = 0.5 * (y0 - y2) / denom
        else:
            offset = 0.0
    else:
        offset = 0.0
    bin_width = refresh_rate / n
    return freqs[peak] + offset * bin_width


class TestFftPeak:
    """8 个 0.2 Hz 间隔频率的 FFT 峰值精度测试。"""

    @pytest.mark.parametrize("freq", TARGET_FREQS)
    def test_fft_peak_at_target_frequency(self, freq):
        # 生成 200 秒（12000 帧）序列，FFT bin 宽度 0.005 Hz，远小于容差
        n_frames = int(REFRESH_RATE * 200)
        seq = sampled_sinusoid_sequence(freq, 0.0, REFRESH_RATE, n_frames)
        peak_freq = _fft_peak_freq(seq, REFRESH_RATE)
        assert abs(peak_freq - freq) < FFT_TOLERANCE_HZ, (
            f"目标频率 {freq} Hz，FFT 峰值 {peak_freq:.4f} Hz，"
            f"超出容差 ±{FFT_TOLERANCE_HZ} Hz"
        )


class TestPhaseEffect:
    """相位 φ 生效测试：不同相位的序列差异符合解析公式。"""

    def test_phase_shifts_sequence(self):
        n = np.arange(600)
        phi1, phi2 = 0.0, np.pi / 3
        seq1 = sampled_sinusoid_value(8.0, phi1, n, REFRESH_RATE)
        seq2 = sampled_sinusoid_value(8.0, phi2, n, REFRESH_RATE)
        # 两序列不应相同
        assert not np.allclose(seq1, seq2)
        # 差异必须严格等于公式给出的相位差
        expected_diff = 0.5 * (
            np.sin(2 * np.pi * 8.0 * n / REFRESH_RATE + phi2)
            - np.sin(2 * np.pi * 8.0 * n / REFRESH_RATE + phi1)
        )
        np.testing.assert_allclose(seq2 - seq1, expected_diff, atol=1e-12)

    def test_phase_2pi_periodic(self):
        # φ 与 φ + 2π 应产生相同序列
        n = np.arange(600)
        seq1 = sampled_sinusoid_value(9.4, 0.7, n, REFRESH_RATE)
        seq2 = sampled_sinusoid_value(9.4, 0.7 + 2 * np.pi, n, REFRESH_RATE)
        np.testing.assert_allclose(seq1, seq2, atol=1e-12)

    def test_pi_phase_inversion(self):
        # φ 增加 π 相当于亮度取反：stim(φ+π) = 1 - stim(φ)
        n = np.arange(600)
        seq1 = sampled_sinusoid_value(8.6, 0.0, n, REFRESH_RATE)
        seq2 = sampled_sinusoid_value(8.6, np.pi, n, REFRESH_RATE)
        np.testing.assert_allclose(seq1 + seq2, 1.0, atol=1e-12)


class TestValueRange:
    """输出值域 [0, 1] 测试，含极端参数。"""

    @pytest.mark.parametrize("freq", [0.1, 8.0, 9.4, 29.9, 30.0])
    @pytest.mark.parametrize("phi", [0.0, np.pi / 2, -np.pi, 100.0])
    def test_output_within_unit_interval(self, freq, phi):
        seq = sampled_sinusoid_sequence(freq, phi, REFRESH_RATE, 10000)
        assert seq.min() >= 0.0
        assert seq.max() <= 1.0

    def test_extreme_frame_index(self):
        # 极大帧序号下仍应落在 [0, 1]
        n = np.array([0, 1, 10**6, 10**9])
        values = sampled_sinusoid_value(8.0, 0.3, n, REFRESH_RATE)
        assert np.all(values >= 0.0)
        assert np.all(values <= 1.0)

    def test_near_nyquist_frequency(self):
        # 接近刷新率一半（奈奎斯特频率）的频率仍应有效
        seq = sampled_sinusoid_sequence(29.99, 0.0, REFRESH_RATE, 6000)
        assert seq.min() >= 0.0
        assert seq.max() <= 1.0
        # 且确实在振荡，而不是常数
        assert seq.max() - seq.min() > 0.5


class TestAnalyticFormula:
    """与解析公式逐点一致性测试。"""

    @pytest.mark.parametrize("freq", TARGET_FREQS)
    @pytest.mark.parametrize("phi", [0.0, 0.5, np.pi])
    def test_pointwise_matches_formula(self, freq, phi):
        n = np.arange(2000)
        values = sampled_sinusoid_value(freq, phi, n, REFRESH_RATE)
        expected = 0.5 * (1.0 + np.sin(2 * np.pi * freq * n / REFRESH_RATE + phi))
        np.testing.assert_allclose(values, expected, atol=1e-12)

    def test_scalar_frame_index(self):
        # 单个帧序号（标量）也应可用
        value = sampled_sinusoid_value(8.0, 0.0, 0, REFRESH_RATE)
        assert np.isclose(value, 0.5)  # sin(0) = 0 -> 0.5

    def test_sequence_matches_value_function(self):
        # 序列接口与逐点接口结果一致
        n_frames = 500
        seq = sampled_sinusoid_sequence(8.2, 0.7, REFRESH_RATE, n_frames)
        pointwise = sampled_sinusoid_value(
            8.2, 0.7, np.arange(n_frames), REFRESH_RATE
        )
        assert len(seq) == n_frames
        np.testing.assert_allclose(seq, pointwise, atol=1e-15)
