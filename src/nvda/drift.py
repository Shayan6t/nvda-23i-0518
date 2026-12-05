"""Data drift (KS on returns, median-volume ratio) and performance bias (rolling Brier vs baseline).

Computed on validated bars only: malformed rows are data-quality failures, never drift evidence.
Thresholds were calibrated on the clean 2013-2018 history (see DECISIONS.md).
"""
import numpy as np
from scipy.stats import ks_2samp

from . import config


def data_drift(bars):
    """Recent DRIFT_WINDOW bars vs the DRIFT_REFERENCE bars before them."""
    w, ref_n = config.DRIFT_WINDOW, config.DRIFT_REFERENCE
    if len(bars) < w + 61:  # need >= 60 reference returns
        return {"detected": False, "reason": "insufficient_bars", "bars": len(bars), "required": w + 61}
    ret = np.diff(np.log([b["close"] for b in bars]))
    lv = np.log1p(np.array([b["volume"] for b in bars], float))
    ks_p = float(ks_2samp(ret[:-w][-ref_n:], ret[-w:]).pvalue)
    vol_shift = float(abs(np.median(lv[-w:]) - np.median(lv[:-w][-ref_n:])))
    return {"detected": bool(ks_p < config.DRIFT_KS_PVALUE or vol_shift > config.DRIFT_VOLUME_LOG_RATIO),
            "statistic": ks_p, "return_ks_pvalue": ks_p, "volume_log_median_shift": vol_shift,
            "threshold": {"return_ks_pvalue_below": config.DRIFT_KS_PVALUE,
                          "volume_log_median_shift_above": config.DRIFT_VOLUME_LOG_RATIO},
            "window": w, "reference_window": int(min(ref_n, len(ret) - w)), "last_date": bars[-1]["date"]}


def performance_bias(matured):
    """matured: [(probability_up, outcome, baseline_probability)] in event order."""
    recent = matured[-config.PERF_WINDOW:]
    if len(recent) < config.PERF_WINDOW:
        return {"detected": False, "reason": "insufficient_matured", "matured": len(matured), "required": config.PERF_WINDOW}
    p, y, b = (np.array(x, float) for x in zip(*recent))
    model_brier, base_brier = float(np.mean((p - y) ** 2)), float(np.mean((b - y) ** 2))
    return {"detected": model_brier > base_brier + config.PERF_BRIER_MARGIN, "model_brier": model_brier,
            "baseline_brier": base_brier, "margin": config.PERF_BRIER_MARGIN, "window": config.PERF_WINDOW}
