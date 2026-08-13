# -*- coding: utf-8 -*-
"""Tests for multi-algorithm SSVEP analyzer."""
import sys
from pathlib import Path

import numpy as np
import pytest

MODULE_DIR = Path(__file__).resolve().parent.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from ssvep_online_analyzer import MultiAlgorithmSSVEPAnalyzer


def test_multi_algorithm_runs_supported_backends():
    analyzer = MultiAlgorithmSSVEPAnalyzer(
        sampling_rate=1000,
        frequencies=np.arange(8.0, 16.0, 1.0),
        window_seconds=0.5,
        update_seconds=0.1,
        backends=["scca", "fbscca", "harmonic_power"],
    )
    assert set(analyzer.backends) == {"scca", "fbscca", "harmonic_power"}
    assert set(analyzer.analyzers.keys()) == {"scca", "fbscca", "harmonic_power"}

    rng = np.random.default_rng(0)
    for _ in range(10):
        data = rng.normal(0, 1, (100, 9))
        results = analyzer.update(data)
        # First windows are still collecting
        if results:
            assert set(results.keys()).issubset(analyzer.backends)
