# -*- coding: utf-8 -*-
"""采样正弦亮度序列生成器（sampled sinusoidal stimulation）。

复现陈小刚论文第 4 章「基于采样正弦编码的 SSVEP-BCI」中的刺激编码方式。

采样正弦编码公式：

    stim(f, φ, n) = 0.5 * [1 + sin(2πf·n/R + φ)]

其中：
    f —— 目标闪烁频率（Hz）
    φ —— 初始相位（rad）
    n —— 帧序号（从 0 开始）
    R —— 显示器刷新率（Hz）

与传统的「分频」方法（只能产生 R/N 的频率）不同，采样正弦编码按帧
逐点采样连续正弦波，可在 LCD 上实现刷新率一半（奈奎斯特频率）以下
的任意频率，从而支持 0.2 Hz 级别的精细频率间隔。

本模块为纯数值实现，不依赖 PyQt / 屏幕 / 任何 UI 组件。
"""
import numpy as np

__all__ = ["sampled_sinusoid_value", "sampled_sinusoid_sequence"]


def sampled_sinusoid_value(freq, phase, n, refresh_rate):
    """计算指定帧序号的采样正弦亮度值。

    参数
    ----
    freq : float
        目标闪烁频率（Hz），应小于 refresh_rate / 2（奈奎斯特频率）。
    phase : float
        初始相位 φ（rad）。
    n : int 或 array_like
        帧序号，支持标量或数组（向量化计算）。
    refresh_rate : float
        显示器刷新率 R（Hz）。

    返回
    ----
    float 或 numpy.ndarray
        亮度值，范围 [0, 1]，形状与 n 一致。
    """
    n = np.asarray(n, dtype=np.float64)
    return 0.5 * (1.0 + np.sin(2.0 * np.pi * freq * n / refresh_rate + phase))


def sampled_sinusoid_sequence(freq, phase, refresh_rate, n_frames):
    """生成一段连续的采样正弦亮度序列。

    参数
    ----
    freq : float
        目标闪烁频率（Hz）。
    phase : float
        初始相位 φ（rad）。
    refresh_rate : float
        显示器刷新率 R（Hz）。
    n_frames : int
        序列帧数。

    返回
    ----
    numpy.ndarray, shape (n_frames,)
        亮度序列，帧序号 n = 0, 1, ..., n_frames-1，值域 [0, 1]。
    """
    n = np.arange(int(n_frames), dtype=np.float64)
    return sampled_sinusoid_value(freq, phase, n, refresh_rate)
