# -*- coding: utf-8 -*-
"""SSVEP stimulation frequency configuration — single source of truth.

Both ``eego_online_viewer.py`` (selection UI / label / recording) and
``ssvep_ch4_paradigm.py`` (Chapter-4 paradigm state machine) used to
duplicate this frequency table inline. Keep them in sync by importing
``PARADIGM_FREQUENCIES`` from here.

Current protocol: six targets from 8 to 18 Hz at 2 Hz intervals. This wider
spacing reduces adjacent-frequency confusion while retaining the same target
block size in the paradigm UI.
"""

import numpy as np

PARADIGM_FREQUENCIES = np.array(
    [8.0, 10.0, 12.0, 14.0, 16.0, 18.0],
    dtype=np.float64,
)

# Backwards-compatible alias for the Chapter-4 paradigm.
CH4_FREQUENCIES = PARADIGM_FREQUENCIES

PARADIGM_SYMBOLS = list("ABCDEF")
