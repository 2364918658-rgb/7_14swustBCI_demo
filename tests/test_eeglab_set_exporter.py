import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat


EEGO_ROOT = Path(__file__).resolve().parents[1] / "timeflux_eego-master"
sys.path.insert(0, str(EEGO_ROOT))

from eeglab_set_exporter import write_eeglab_samples, write_eeglab_set  # noqa: E402


def test_eeglab_two_file_export_preserves_data_channels_and_events(tmp_path):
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
