"""Drift/bias detection: quiet on the clean history, fires on real shifts, needs enough samples."""
import copy

import numpy as np

from nvda import drift


def test_quiet_on_clean_history(valid_bars):
    alarms = [drift.data_drift(valid_bars[:n])["detected"] for n in range(400, len(valid_bars) + 1, 10)]
    assert np.mean(alarms) < 0.05


def test_detects_volume_shift(valid_bars):
    shifted = copy.deepcopy(valid_bars)
    for b in shifted[-20:]:
        b["volume"] *= 3
    r = drift.data_drift(shifted)
    assert r["detected"] and r["volume_log_median_shift"] > r["threshold"]["volume_log_median_shift_above"]


def test_detects_volatility_shift(valid_bars):
    shifted = copy.deepcopy(valid_bars)
    for i in range(len(shifted) - 20, len(shifted)):
        r = np.log(valid_bars[i]["close"] / valid_bars[i - 1]["close"]) * 4
        shifted[i]["close"] = shifted[i - 1]["close"] * np.exp(r)
    assert drift.data_drift(shifted)["return_ks_pvalue"] < 0.01


def test_needs_enough_bars(valid_bars):
    r = drift.data_drift(valid_bars[:50])
    assert not r["detected"] and r["reason"] == "insufficient_bars"


def test_performance_bias_needs_matured_window_then_compares_to_baseline():
    assert drift.performance_bias([(0.9, 0.0, 0.5)] * 5)["reason"] == "insufficient_matured"
    assert drift.performance_bias([(0.9, 0.0, 0.5)] * 20)["detected"]
    assert not drift.performance_bias([(0.55, 1.0, 0.5)] * 20)["detected"]
