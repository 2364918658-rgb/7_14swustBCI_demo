# -*- coding: utf-8 -*-
"""Single source of truth for the virtual ``paradigm_label`` channel encoding.

The same encoding is consumed by ``eego_online_viewer.py`` (recording,
display) and ``ssvep_ch4_paradigm.py`` (paradigm state machine). Keep the
two consumers in sync by importing from this module — do not redefine the
constants inline in either place.

Reference: AGENTS.md §5 (录制与导出格式 — 标签编码) and CONTEXT.md
(paradigm_label 术语).
"""
from ssvep_config import PARADIGM_FREQUENCIES

# Rest / non-stimulation phase.
PARADIGM_LABEL_NONE = 0

# SSVEP stimulus targets are encoded as SSVEP_LABEL_BASE + target_index,
# where target_index covers the configured SSVEP targets.
SSVEP_LABEL_BASE = 200

# Left / right motor imagery labels.
PARADIGM_LABEL_MI_LEFT = 401
PARADIGM_LABEL_MI_RIGHT = 402

PARADIGM_LABEL_CODES = {
    "none": PARADIGM_LABEL_NONE,
    "ssvep_stimulus": SSVEP_LABEL_BASE,
    "mi_left_imagery": PARADIGM_LABEL_MI_LEFT,
    "mi_right_imagery": PARADIGM_LABEL_MI_RIGHT,
}


def ssvep_target_label(target_index):
    """Encode a configured SSVEP target index as its paradigm_label value."""
    if 1 <= int(target_index) <= len(PARADIGM_FREQUENCIES):
        return SSVEP_LABEL_BASE + int(target_index)
    return PARADIGM_LABEL_NONE
