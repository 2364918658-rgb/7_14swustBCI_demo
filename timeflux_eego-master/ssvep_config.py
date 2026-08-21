
# -*- coding: utf-8 -*-
"""SSVEP stimulation frequency configuration — single source of truth.

Both ``eego_online_viewer.py`` (selection UI / label / recording) and
``ssvep_ch4_paradigm.py`` (Chapter-4 paradigm state machine) used to
duplicate this frequency table inline. Keep them in sync by importing
``PARADIGM_FREQUENCIES`` from here.

Current protocol: eight targets from 8 to 15 Hz at 1 Hz intervals.
"""

import numpy as np

PARADIGM_FREQUENCIES = np.array(
    [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0],
    dtype=np.float64,
)

# Backwards-compatible alias for the Chapter-4 paradigm.
CH4_FREQUENCIES = PARADIGM_FREQUENCIES

PARADIGM_SYMBOLS = list("ABCDEFGH")
