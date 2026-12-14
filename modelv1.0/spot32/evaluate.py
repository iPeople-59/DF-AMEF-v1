"""Evaluation suite for Spot 2.4: MAE non-inferiority (DM-HLN / Wilcoxon / Block Bootstrap),
Big-Move MAE, Brier / Log-Loss / PR-AUC, and Event-Deduplicated Episode Recall & Lead-Time.
"""

import numpy as np
import pandas as pd
from scipy.stats import t as student_t, wilcoxon
from sklearn.metrics import average_precision_score, log_loss

from . import data


def diebold_mariano_hln(loss_a: np.ndarray, loss_b: np.ndarray, lag: int) -> tuple[float, float]:
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5 or np.ptp(d) <= 1e-15:
        return np.nan, np.nan
    d_bar = float(np.mean(d))
    dc = d - d_bar
    g0 = float(np.dot(dc, dc) / n)
    max_l = max(0, min(int(lag), n - 2))
    var_hat = g0
    for ell in range(1, max_l + 1):
        var_hat += 2.0 * (1.0 - ell / (max_l + 1.0)) * float(np.dot(dc[ell:], dc[:-ell]) / n)
    if var_hat <= 1e-18:
        var_hat = max(g0, 1e-18)
    dm_raw = d_bar / np.sqrt(var_hat / n)
    h = max_l + 1
    hln = np.sqrt(max((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n, 1e-12))
    stat = float(dm_raw * hln)
    return stat, float(2.0 * student_t.sf(abs(stat), df=n - 1))


def block_bootstrap_ci(diff: np.ndarray, block: int = 20, draws: int = 2000, seed: int = 42) -> tuple[float, float]:
    d = np.asarray(diff, dtype=float)
    n = len(d)
    if n < block:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    offsets = rng.integers(0, n - block + 1, size=(draws, (n + block - 1) // block))
    idx = (offsets[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    means = d[idx].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def wilcoxon_p(loss_a: np.ndarray, loss_b: np.ndarray) -> float:
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 5 or np.allclose(d, 0.0):
        return np.nan
    try:
        return float(wilcoxon(d, alternative="two-sided").pvalue)
    except ValueError:
        return np.nan


def durbin_watson(residuals: np.ndarray) -> float:
    e = np.asarray(residuals, dtype=float)
    e = e[np.isfinite(e)]
    denom = float(np.dot(e, e))
    if len(e) < 3 or denom <= 1e-18:
        return np.nan
    diff = np.diff(e)
    return float(np.dot(diff, diff) / denom)


def deduplicate_episodes(is_big: np.ndarray, sgn: np.ndarray, min_gap: int = 5) -> list[tuple[int, int, int]]:
    """Group consecutive big-move origins of the same direction separated by < min_gap quiet days into distinct episodes.
    Returns list of (start_idx, end_idx, direction_sign).
    """
    episodes = []
    n = len(is_big)
    i = 0
    while i < n:
        if not is_big[i]:
            i += 1
            continue
        d_sign = int(sgn[i])
        start = i
        last = i
        j = i + 1
        while j < n:
            if is_big[j] and int(sgn[j]) == d_sign and (j - last) <= min_gap:
                last = j
                j += 1
            elif (j - last) > min_gap:
                break
            else:
                j += 1
        episodes.append((start, last, d_sign))
        i = last + 1
    return episodes


def evaluate_point_and_alerts(y_true_price: np.ndarray, y_pred_price: np.ndarray, origin_price: np.ndarray,
                              threshold: float, *, alert_signal: np.ndarray | None = None,
                              alert_dir: np.ndarray | None = None) -> dict:
    """Evaluate single-horizon point accuracy, big-move MAE, window recall/precision, and deduplicated episode metrics."""
    abs_err = np.abs(y_pred_price - y_true_price)
    act_rel = (y_true_price - origin_price) / origin_price
    pred_rel = (y_pred_price - origin_price) / origin_price

    is_big = np.abs(act_rel) >= threshold
    act_sgn = np.sign(act_rel)

    if alert_signal is None:
        fired = np.abs(pred_rel) >= threshold
        pred_sgn = np.sign(pred_rel)
    else:
        fired = np.asarray(alert_signal, dtype=bool)
        pred_sgn = np.sign(alert_dir) if alert_dir is not None else np.sign(pred_rel)

    tp = int(np.sum(is_big & fired & (act_sgn == pred_sgn)))
    n_big = int(np.sum(is_big))
    n_fired = int(np.sum(fired))
    fp = n_fired - tp
    n_quiet = int(np.sum(~is_big))

    # Event-deduplicated episode recall & lead time
    episodes = deduplicate_episodes(is_big, act_sgn, min_gap=5)
    ep_caught = 0
    lead_days = []
    for st, en, d_sgn in episodes:
        # Look for an alert firing anywhere in [max(0, st - 3), en] matching episode direction
        win_start = max(0, st - 3)
        hits = [k for k in range(win_start, en + 1) if fired[k] and int(pred_sgn[k]) == d_sgn]
        if hits:
            ep_caught += 1
            # Lead time relative to episode peak day (day of max |act_rel| inside episode)
            peak_k = st + int(np.argmax(np.abs(act_rel[st:en + 1])))
            lead_days.append(max(0, peak_k - hits[0]))

    quiet_months = max(n_quiet / 21.0, 1e-6)
    return {
        "n_origins": len(y_true_price),
        "mae": float(abs_err.mean()),
        "big_move_mae": float(abs_err[is_big].mean()) if n_big > 0 else np.nan,
        "max_err": float(abs_err.max()),
        "n_big_windows": n_big,
        "tp_windows": tp,
        "fired_windows": n_fired,
        "window_recall_pct": 100.0 * tp / max(n_big, 1),
        "window_precision_pct": 100.0 * tp / max(n_fired, 1) if n_fired > 0 else np.nan,
        "n_episodes": len(episodes),
        "episodes_caught": ep_caught,
        "episode_recall_pct": 100.0 * ep_caught / max(len(episodes), 1),
        "avg_lead_days_to_peak": float(np.mean(lead_days)) if lead_days else np.nan,
        "false_alarms_per_quiet_month": float(fp / quiet_months),
    }


def evaluate_three_class_probs(act_rel: np.ndarray, probs_3cls: np.ndarray, threshold: float) -> dict:
    """Multi-class Brier Score, Log-Loss, and Big-Move (Up+Down vs Quiet) PR-AUC."""
    y_cls = np.where(act_rel >= threshold, 2, np.where(act_rel <= -threshold, 0, 1))
    y_oh = np.eye(3, dtype=float)[y_cls]
    p = np.clip(probs_3cls, 1e-6, 1.0 - 1e-6)
    p = p / p.sum(axis=1, keepdims=True)
    brier = float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))
    ll = float(log_loss(y_cls, p, labels=[0, 1, 2]))
    y_big = (y_cls != 1).astype(int)
    p_big = 1.0 - p[:, 1]
    pr_auc = float(average_precision_score(y_big, p_big)) if y_big.sum() > 0 else np.nan
    return {"brier_score": brier, "log_loss": ll, "big_move_pr_auc": pr_auc}
