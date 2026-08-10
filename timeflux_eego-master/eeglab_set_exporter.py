# -*- coding: utf-8 -*-
"""Write EEGLAB-compatible ``.set``/``.fdt`` recording files.

内容级移植来源：队友仓库 8_3 的 eeglab_set_exporter.py（两仓 git 历史无共同祖先，
不做 git merge，见 docs/adr/0002）。移植差异：本模块保留 scipy 作为可选依赖，
import 失败时不直接抛错，而是把 savemat 置为 None；write_eeglab_set 在运行期检测
并抛出含 "SciPy" 的 RuntimeError，确保 EEGRecorder 的 CSV/events/fdt 采集本体
不受影响。

EEGLAB stores continuous data as channels x samples in memory.  In its
two-file format, the ``.set`` MATLAB file contains the EEG structure and the
``.fdt`` companion contains little-endian float32 samples.  Writing a C-order
``samples x channels`` NumPy array produces the same byte order as MATLAB's
``fwrite`` on an EEGLAB ``channels x samples`` matrix.
"""

from pathlib import Path

import numpy as np

try:
    from scipy.io import savemat
except ImportError:
    savemat = None


EEGLAB_SET_FILENAME = "eeglab_data.set"
EEGLAB_FDT_FILENAME = "eeglab_data.fdt"


def write_eeglab_samples(stream, data, channel_count):
    """Append one samples x channels block to an EEGLAB ``.fdt`` stream."""
    samples = np.asarray(data)
    if samples.ndim != 2 or samples.shape[1] != int(channel_count):
        raise ValueError(
            "EEGLAB data must have shape samples x channels; "
            f"received {samples.shape}, expected {channel_count} channels"
        )
    samples = np.ascontiguousarray(samples, dtype="<f4")
    stream.write(samples.tobytes(order="C"))


def _empty_matrix():
    return np.empty((0, 0), dtype=np.float64)


def _channel_locations(channels):
    channel_locations = np.empty((1, len(channels)), dtype=[("labels", "O")])
    for index, channel in enumerate(channels):
        channel_locations["labels"][0, index] = str(channel)
    return channel_locations


def _event_structures(events):
    fields = [("type", "O"), ("latency", "O"), ("duration", "O"), ("urevent", "O")]
    event_array = np.empty((1, len(events)), dtype=fields)
    urevent_array = np.empty((1, len(events)), dtype=fields[:-1])
    for index, event in enumerate(events):
        event_type = str(int(event["type"]))
        latency = float(event["latency"])
        duration = float(event.get("duration", 0))
        event_array["type"][0, index] = event_type
        event_array["latency"][0, index] = latency
        event_array["duration"][0, index] = duration
        event_array["urevent"][0, index] = float(index + 1)
        urevent_array["type"][0, index] = event_type
        urevent_array["latency"][0, index] = latency
        urevent_array["duration"][0, index] = duration
    return event_array, urevent_array


def write_eeglab_set(
    set_path,
    fdt_path,
    channels,
    sampling_rate,
    sample_count,
    events,
):
    """Write an EEGLAB EEG structure that references an existing ``.fdt``.

    Event latencies use EEGLAB's one-based sample indexing.  ``events`` must
    contain dictionaries with ``type`` and ``latency`` and may contain a
    duration measured in samples.
    """
    if savemat is None:
        raise RuntimeError(
            "EEGLAB .set export requires SciPy (scipy.io.savemat). "
            "Install SciPy to enable this feature."
        )

    set_path = Path(set_path)
    fdt_path = Path(fdt_path)
    channels = [str(channel) for channel in channels]
    sample_count = int(sample_count)
    sampling_rate = float(sampling_rate)

    if not channels:
        raise ValueError("Cannot create an EEGLAB dataset without EEG channels")
    if sample_count <= 0:
        raise ValueError("Cannot create an EEGLAB dataset without EEG samples")
    if sampling_rate <= 0:
        raise ValueError("EEGLAB sampling rate must be positive")
    expected_bytes = sample_count * len(channels) * np.dtype("<f4").itemsize
    actual_bytes = fdt_path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"EEGLAB .fdt size mismatch: expected {expected_bytes} bytes, "
            f"found {actual_bytes}"
        )

    event_array, urevent_array = _event_structures(events)
    empty = _empty_matrix()
    eeg = {
        "setname": set_path.parent.name,
        "filename": set_path.name,
        "filepath": str(set_path.parent),
        "subject": "",
        "group": "",
        "condition": "",
        "session": empty,
        "comments": "Recorded by MetaBCI eego online viewer; EEG values are in uV.",
        "nbchan": float(len(channels)),
        "trials": 1.0,
        "pnts": float(sample_count),
        "srate": sampling_rate,
        "xmin": 0.0,
        "xmax": float(sample_count - 1) / sampling_rate,
        "times": empty,
        "data": fdt_path.name,
        "icaact": empty,
        "icawinv": empty,
        "icasphere": empty,
        "icaweights": empty,
        "icachansind": empty,
        "chanlocs": _channel_locations(channels),
        "urchanlocs": empty,
        "chaninfo": {},
        "ref": "unknown",
        "event": event_array,
        "urevent": urevent_array,
        "eventdescription": np.array(
            [["Event code", "One-based sample latency", "Duration in samples", "Original event index"]],
            dtype=object,
        ),
        "epoch": empty,
        "epochdescription": np.empty((1, 0), dtype=object),
        "reject": {},
        "stats": {},
        "specdata": empty,
        "specicaact": empty,
        "splinefile": "",
        "icasplinefile": "",
        "dipfit": empty,
        "history": "",
        "saved": "yes",
        "etc": {"dataunit": "uV"},
        "datfile": fdt_path.name,
        "run": empty,
    }
    savemat(
        str(set_path),
        {"EEG": eeg},
        appendmat=False,
        do_compression=False,
        long_field_names=True,
        oned_as="row",
    )
