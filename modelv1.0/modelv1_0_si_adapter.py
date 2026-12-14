"""Section 5 Standalone Post-Diagnostic Adapter: Flat-Quote-Gated L1 Shrinkage.

[Isolation Guarantee]
  Completely decoupled from `modelv1_0_core.py` and `modelv1_0_forecast.py`.
  Used ONLY as a post-processing proof-of-concept extension in Section 5.4 after
  diagnosing the high published-quote stickiness boundary (78.72% flat pairs) on SI.
"""
from __future__ import annotations

import numpy as np

from modelv1_0_features import SHORT_STEPS


def apply_sticky_quote_adapter(
    pre_log: np.ndarray,
    actual_log: np.ndarray,
    origins: np.ndarray,
    steps: np.ndarray = SHORT_STEPS,
    *,
    max_window: int = 80,
    min_matured: int = 10,
) -> np.ndarray:
    """Causal flat-quote-gated L1 shrinkage on bounded short-horizon log returns.

    [Causal Guard] Uses strictly matured observations satisfying `origins + h <= origins[i]`.
    """
    adjusted = pre_log.copy()
    for j, h in enumerate(steps):
        h_int = int(h)
        for i in range(len(origins)):
            matured_idx = np.flatnonzero(
                (origins + h_int <= origins[i]) & np.isfinite(actual_log[:, j])
            )[-max_window:]
            if len(matured_idx) < min_matured:
                continue
            y = actual_log[matured_idx, j]
            p_flat = float(np.mean(np.abs(y) <= 1e-8))
            gamma = min(1.0, 2.0 * p_flat)
            if gamma <= 1e-12:
                continue
            half_life = 12.0 + 12.0 * (1.0 - p_flat)
            x = pre_log[matured_idx, j]
            weights = np.exp2(-np.arange(len(matured_idx) - 1, -1, -1) / half_life) * np.abs(x)
            total_w = float(weights.sum())
            if total_w <= 0.0:
                continue
            ratios = np.divide(y, x, where=x != 0, out=np.zeros_like(x))
            order = np.argsort(ratios)
            med_idx = int(np.searchsorted(weights[order].cumsum(), total_w / 2.0))
            med_idx = min(med_idx, len(order) - 1)
            a_hat = float(np.clip(ratios[order[med_idx]], 0.0, 1.0))
            alpha = (1.0 - gamma) * 1.0 + gamma * a_hat
            adjusted[i, j] = alpha * pre_log[i, j]
    return adjusted


def wrap_unadapted_output(out_unadapted: dict) -> dict:
    """Apply Section 5 post-diagnostic adapter to an unmodified core output dictionary."""
    lvl = out_unadapted["lvl"]
    actual_short_log = np.log(out_unadapted["actual"] / lvl)
    cap = out_unadapted["short_cap"]
    adj_log = apply_sticky_quote_adapter(
        out_unadapted["short_pre_log"],
        actual_short_log,
        out_unadapted["origins"],
        SHORT_STEPS,
    )
    out_ad = dict(out_unadapted)
    out_ad["short"] = lvl * np.exp(cap * np.tanh(adj_log / cap))
    return out_ad
