# -*- coding: utf-8 -*-
"""EEGLAB .set/.fdt 导出测试（队友 8_3 仓库移植 + EEGRecorder 集成）。

移植来源：队友仓库 8_3 的 tests/test_eeglab_set_exporter.py（内容级移植，
两仓 git 历史无共同祖先，不做 git merge，见 docs/adr/0002）。适配点：
本仓测试目录在 timeflux_eego-master/test/，conftest.py 已处理 sys.path，
不再需要队友测试里的路径拼接。

覆盖三条接缝：
1. 导出模块纯函数：fdt 字节序/布局、set 头结构、事件一基 latency；
2. scipy 缺失降级：savemat 为 None 时 write_eeglab_set 报清晰错误；
3. EEGRecorder 集成：录制产出的 .set/.fdt 可被 scipy.io.loadmat 读回，
   事件由 paradigm_label 迁移推导（覆盖 201~208 刺激段起止），且
   events.csv 机制完整保留（队友基底比本仓老，其 diff 看似删除
   events.csv，实为基底尚无该机制，移植必须叠加而非替换）。

运行方式（仓库根目录）：
    QT_QPA_PLATFORM=offscreen PYTHONPATH=<worktree> \
        .venv/bin/python -m pytest timeflux_eego-master/test/test_eeglab_set_exporter.py
"""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from eeglab_set_exporter import write_eeglab_samples, write_eeglab_set  # noqa: E402


# ---------------------------------------------------------------------------
# 1. 导出模块纯函数接缝（队友测试，适配 import 后原样保留）
# ---------------------------------------------------------------------------


def test_eeglab_two_file_export_preserves_data_channels_and_events(tmp_path):
    from scipy.io import loadmat

    data = np.array(
        [
            [1.25, -2.5],
            [3.5, 4.75],
            [5.0, 6.0],
            [7.0, 8.0],
        ],
        dtype=np.float64,
    )
    set_path = tmp_path / "eeglab_data.set"
    fdt_path = tmp_path / "eeglab_data.fdt"
    with fdt_path.open("wb") as stream:
        write_eeglab_samples(stream, data[:2], 2)
        write_eeglab_samples(stream, data[2:], 2)

    write_eeglab_set(
        set_path,
        fdt_path,
        ["C3", "CZ"],
        100,
        len(data),
        [{"type": 201, "latency": 2, "duration": 2}],
    )

    saved = loadmat(set_path, squeeze_me=True, struct_as_record=False)["EEG"]
    assert saved.filename == "eeglab_data.set"
    assert saved.data == "eeglab_data.fdt"
    assert saved.nbchan == 2
    assert saved.pnts == 4
    assert saved.srate == 100
    assert [location.labels for location in np.atleast_1d(saved.chanlocs)] == [
        "C3",
        "CZ",
    ]
    assert saved.event.type == "201"
    assert saved.event.latency == 2
    assert saved.event.duration == 2

    raw = np.fromfile(fdt_path, dtype="<f4")
    restored = raw.reshape((len(data), 2), order="C").T
    np.testing.assert_array_equal(restored, data.astype(np.float32).T)


def test_write_eeglab_samples_rejects_wrong_channel_count(tmp_path):
    data = np.zeros((3, 2), dtype=np.float64)
    with (tmp_path / "x.fdt").open("wb") as stream:
        with pytest.raises(ValueError, match="samples x channels"):
            write_eeglab_samples(stream, data, 3)


# ---------------------------------------------------------------------------
# 2. scipy 缺失降级接缝：导出报清晰错误，不炸模块 import
# ---------------------------------------------------------------------------


def test_write_eeglab_set_requires_scipy(tmp_path, monkeypatch):
    import eeglab_set_exporter

    monkeypatch.setattr(eeglab_set_exporter, "savemat", None)
    fdt_path = tmp_path / "eeglab_data.fdt"
    with fdt_path.open("wb") as stream:
        write_eeglab_samples(stream, np.zeros((4, 2), dtype=np.float64), 2)
    with pytest.raises(RuntimeError, match="SciPy"):
        write_eeglab_set(
            tmp_path / "eeglab_data.set",
            fdt_path,
            ["C3", "CZ"],
            100,
            4,
            [],
        )


# ---------------------------------------------------------------------------
# 3. EEGRecorder 集成接缝：录制产出 EEGLAB 数据集 + events.csv 保留
# ---------------------------------------------------------------------------


def _stop_and_load(recorder):
    summary = recorder.stop()
    assert summary["error"] is None
    return summary


def test_recorder_writes_eeglab_dataset_with_label_events(tmp_path):
    from scipy.io import loadmat

    from eego_online_viewer import EEGRecorder, PARADIGM_LABEL_CODES

    recorder = EEGRecorder(
        tmp_path, ["C3", "CZ"], 100, {"operator": "test"}
    )
    none = PARADIGM_LABEL_CODES["none"]
    stimulus = PARADIGM_LABEL_CODES["ssvep_stimulus"] + 1  # 201

    # label 在 append 时随块绑定：0 块 → 201 块 → 0 块，
    # 推导出的 EEGLAB 事件应为 type=201、latency=lenA+1（一基）、duration=lenB
    recorder.append(np.ones((4, 2)))
    recorder.set_label_code(stimulus)
    recorder.record_boundary_event("recording_start")
    recorder.append(np.ones((3, 2)) * 2.0)
    recorder.set_label_code(none)
    recorder.append(np.ones((5, 2)) * 3.0)
    summary = _stop_and_load(recorder)

    assert summary["samples_written"] == 12
    directory = Path(summary["directory"])

    # fdt：12 样本 x 2 通道 float32 小端
    fdt_raw = np.fromfile(directory / "eeglab_data.fdt", dtype="<f4")
    assert fdt_raw.size == 12 * 2

    # set 头：事件由 label 迁移推导
    saved = loadmat(
        directory / "eeglab_data.set", squeeze_me=True, struct_as_record=False
    )["EEG"]
    assert saved.pnts == 12
    assert saved.nbchan == 2
    assert saved.srate == 100
    event = saved.event
    assert str(event.type) == "201"
    assert float(event.latency) == 5.0  # 第 5 个样本（一基）= 第 2 块首样本
    assert float(event.duration) == 3.0

    # events.csv 机制保留：boundary 事件仍在
    events_csv = (directory / "events.csv").read_text(encoding="utf-8")
    assert "recording_start" in events_csv

    # metadata：eeglab 字段与 event_file 字段并存
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["event_file"] == "events.csv"
    assert metadata["eeglab_set_file"] == "eeglab_data.set"
    assert metadata["eeglab_fdt_file"] == "eeglab_data.fdt"
    assert metadata["eeglab_event_count"] == 1
    assert metadata["eeglab_error"] is None
    assert metadata["recording_status"] == "completed"


def test_recorder_eeglab_export_failure_does_not_fail_recording(
    tmp_path, monkeypatch
):
    """scipy 缺失时导出报错清晰，但采集本体（CSV/events/fdt）不受影响。"""
    import eeglab_set_exporter
    from eego_online_viewer import EEGRecorder

    monkeypatch.setattr(eeglab_set_exporter, "savemat", None)
    recorder = EEGRecorder(tmp_path, ["C3", "CZ"], 100, {})
    recorder.append(np.ones((4, 2)))
    summary = _stop_and_load(recorder)

    directory = Path(summary["directory"])
    assert (directory / "eeg.csv").exists()
    assert (directory / "events.csv").exists()
    assert (directory / "eeglab_data.fdt").exists()
    assert not (directory / "eeglab_data.set").exists()

    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["recording_status"] == "completed"
    assert metadata["error"] is None
    assert "SciPy" in metadata["eeglab_error"]
