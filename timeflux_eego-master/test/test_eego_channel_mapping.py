# -*- coding: utf-8 -*-
"""EegoSource 通道映射单元测试。

真机上 eego.glue 只暴露 ref_0..ref_N 占位通道名（真实电极名没有通过
pybind 层传出），EegoSource 必须按 CHANNELS_64 物理顺序做位置回退；
若设备返回真实名字则仍走严格名校验。

运行方式（仓库根目录）：
    QT_QPA_PLATFORM=offscreen PYTHONPATH=<worktree> \
        .venv/bin/python -m pytest timeflux_eego-master/test/test_eego_channel_mapping.py
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import sys
import types
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from eego_online_viewer import (  # noqa: E402
    CHANNELS_64,
    EegoSource,
    ImpedanceCheckWorker,
)
from eego_source import build_reference_mask_names  # noqa: E402

SSVEP_CHANNELS = ["PZ", "PO5", "PO3", "POZ", "PO4", "PO6", "O1", "OZ", "O2"]
CA208_SSVEP_REF_INDICES = [25, 53, 54, 28, 55, 56, 29, 63, 30]


class FakeDriver:
    """模拟 eego_record.EegoDriver，只提供通道名表。"""

    def __init__(self, names, **kwargs):
        self.reference_channel_names = names

    def close(self):
        pass


def install_fake_driver(monkeypatch, driver):
    module = types.ModuleType("eego_record")
    module.EegoDriver = driver
    monkeypatch.setitem(sys.modules, "eego_record", module)


def make_source(monkeypatch, names, channels=SSVEP_CHANNELS):
    install_fake_driver(monkeypatch, lambda **kwargs: FakeDriver(names, **kwargs))
    return EegoSource(
        channels=channels,
        mask_names=None,
        sampling_rate=1000,
        reference_range=1,
    )


def test_placeholder_names_fall_back_to_positional_layout(monkeypatch):
    names = [f"ref_{i}" for i in range(64)]
    source = make_source(monkeypatch, names)
    assert source.channel_indices == [
        CHANNELS_64.index(name) for name in SSVEP_CHANNELS
    ]


def test_ca208_ssvep_channels_use_official_ref_slots():
    assert [CHANNELS_64.index(name) for name in SSVEP_CHANNELS] == CA208_SSVEP_REF_INDICES


def test_ca208_mask_names_follow_physical_ref_order():
    selected = {"PZ", "OZ"}
    mask_names = build_reference_mask_names(selected)
    assert len(mask_names) == 64
    assert mask_names[25] == "PZ"
    assert mask_names[63] == "OZ"
    assert sum(name is not None for name in mask_names) == 2


def test_impedance_geometric_mean_ignores_invalid_values():
    data = np.array(
        [
            [1000.0, np.nan, -1.0],
            [4000.0, 9000.0, -2.0],
        ]
    )
    result = ImpedanceCheckWorker._geometric_mean(data)
    assert result[0] == pytest.approx(2000.0, rel=1e-6)
    assert result[1] == pytest.approx(9000.0, rel=1e-6)
    assert np.isnan(result[2])


def test_real_names_use_strict_name_mapping(monkeypatch):
    # 打乱顺序的真实名字：必须按名字而不是位置解析
    names = list(reversed(CHANNELS_64[:64]))
    source = make_source(monkeypatch, names)
    assert source.channel_indices == [
        names.index(name) for name in SSVEP_CHANNELS
    ]


def test_real_names_missing_channel_raises(monkeypatch):
    names = list(CHANNELS_64[:64])
    names[names.index("PZ")] = "XX1"  # 制造一个缺失
    with pytest.raises(ValueError, match="无法验证 EEG 通道映射"):
        make_source(monkeypatch, names)


def test_placeholder_channel_outside_layout_raises(monkeypatch):
    names = [f"ref_{i}" for i in range(64)]
    with pytest.raises(ValueError, match="布局中不存在通道"):
        make_source(monkeypatch, names, channels=["FP3"])


def test_placeholder_overlong_layout_raises(monkeypatch):
    names = [f"ref_{i}" for i in range(len(CHANNELS_64) + 1)]
    with pytest.raises(ValueError, match="超过内置 eego64"):
        make_source(monkeypatch, names)


def test_paradigm_eego_source_slices_positionally(monkeypatch):
    """范式共用的 eego_source.EegoSource 必须按位置切出枕区 9 导。"""
    import numpy as np

    import eego_source

    names = [f"ref_{i}" for i in range(64)]
    expected_indices = [CHANNELS_64.index(n) for n in SSVEP_CHANNELS]

    class FakeStreamDriver:
        def __init__(self, **kwargs):
            # 名字过滤在占位名设备上不可靠，实现必须请求全掩码
            assert kwargs["reference_channels"] is None
            self.reference_channel_names = names

        def get_data(self):
            # 每列填入其列号（单位 V），验证切片列是否正确
            data = np.tile(np.arange(64, dtype=np.float64), (5, 1))
            return data, None

        def close(self):
            pass

    install_fake_driver(monkeypatch, FakeStreamDriver)
    source = eego_source.EegoSource(sampling_rate=1000, reference_range=1)
    assert source.channel_indices == expected_indices

    data = source.read()
    assert data.shape == (5, 9)
    np.testing.assert_array_equal(
        data[0], np.array(expected_indices, dtype=float) * 1e6
    )

