"""Pure mathematical and statistical utilities for DF-AMEF modelv1.0 (Lithium Carbonate Core).

Provides causal rolling median, Bates-Granger combination, 5%/10% six-band binning,
largest-remainder rounding, Holm multiple-testing adjustment, and proper scoring rules.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ALPHAS_GRID = np.logspace(-1, 3, 25)


def vmd_decompose(
    signal: np.ndarray,
    K: int = 4,
    alpha: float = 2000.0,
    tau: float = 0.0,
    tol: float = 1e-6,
    max_iter: int = 200,
) -> np.ndarray:
    """Canonical Dragomiretskiy & Zosso (2014) Variational Mode Decomposition (pure NumPy)."""
    f = np.asarray(signal, dtype=float)
    T_orig = len(f)
    half = T_orig // 2
    right_len = half + (T_orig % 2)
    f_mir = np.concatenate([f[half - 1::-1], f, f[-1:-(right_len + 1):-1]])
    T = len(f_mir)
    freqs = np.arange(T, dtype=float) / T - 0.5
    f_hat = np.fft.fftshift(np.fft.fft(f_mir))
    f_hat_plus = f_hat.copy()
    f_hat_plus[:T // 2] = 0.0

    u_hat = np.zeros((K, T), dtype=np.complex128)
    omega = np.linspace(0.0, 0.5, K, endpoint=False)
    lam_hat = np.zeros(T, dtype=np.complex128)

    for _ in range(max_iter):
        u_hat_prev = u_hat.copy()
        sum_u = np.sum(u_hat, axis=0)
        for k in range(K):
            sum_other = sum_u - u_hat[k]
            denom = 1.0 + 2.0 * alpha * (freqs - omega[k]) ** 2
            u_hat[k] = (f_hat_plus - sum_other - lam_hat / 2.0) / denom
            sum_u = sum_other + u_hat[k]
            pwr = np.abs(u_hat[k, T // 2:]) ** 2
            pwr_sum = np.sum(pwr)
            if pwr_sum > 1e-12:
                omega[k] = np.sum(freqs[T // 2:] * pwr) / pwr_sum
        lam_hat += tau * (np.sum(u_hat, axis=0) - f_hat_plus)
        if np.sum(np.abs(u_hat - u_hat_prev) ** 2) / (T + 1e-12) < tol:
            break

    u_time = np.zeros((K, T_orig), dtype=float)
    for k in range(K):
        spec = np.zeros(T, dtype=np.complex128)
        spec[T // 2:] = u_hat[k, T // 2:]
        spec[1:T // 2] = np.conj(u_hat[k, T - 1:T // 2:-1])
        spec[0] = np.conj(u_hat[k, -1])
        u_full = np.real(np.fft.ifft(np.fft.ifftshift(spec)))
        u_time[k] = u_full[half:half + T_orig]
    return u_time


def rolling_causal_median(mat: np.ndarray, window: int = 60) -> np.ndarray:
    """Strictly causal trailing median (no bfill -> bit-for-bit invariant to future truncation)."""
    return pd.DataFrame(mat).rolling(window, min_periods=1).median().fillna(0.0).to_numpy(dtype=float)


def causal_bates_granger_combine(
    experts_log: np.ndarray,
    actual_log_ret: np.ndarray,
    origins: np.ndarray,
    horizon_steps: np.ndarray,
    *,
    window: int = 60,
    power: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal Bates-Granger Inverse-MSE combination across M experts.
    Uses ONLY matured origins satisfying (origins[s] + h <= origins[i]).
    """
    n_o, M, n_h = experts_log.shape
    comb = np.zeros((n_o, n_h), dtype=float)
    w_hist = np.full((n_o, M, n_h), 1.0 / M, dtype=float)

    for i in range(n_o):
        orig = origins[i]
        for j, h in enumerate(horizon_steps):
            mat = np.where((origins + int(h) <= orig) & np.isfinite(actual_log_ret[:, j]))[0]
            if len(mat) < 15:
                w = np.full(M, 1.0 / M)
            else:
                mat_w = mat[-window:]
                errs = experts_log[mat_w, :, j] - actual_log_ret[mat_w, None, j]
                mse = np.mean(errs ** 2, axis=0) + 1e-10
                inv = mse ** (-power / 2.0)
                w = inv / np.sum(inv)
            w_hist[i, :, j] = w
            comb[i, j] = float(np.dot(w, experts_log[i, :, j]))
    return comb, w_hist


def mag_bin(abs_rel: np.ndarray, cuts: tuple[float, float] = (0.05, 0.10)) -> np.ndarray:
    """Map absolute relative returns to 3 magnitude bins: 0=[<=5%], 1=(5%,10%], 2=(>10%]."""
    return np.searchsorted(cuts, np.round(abs_rel, 12), side="left")


def largest_remainder_round_100(vals: list[float] | np.ndarray) -> list[int]:
    """Round non-negative percentages so displayed integers sum strictly to 100."""
    arr = np.asarray(vals, dtype=float)
    arr = arr / max(arr.sum(), 1e-12) * 100.0
    floored = np.floor(arr).astype(int)
    rem = 100 - int(floored.sum())
    order = np.argsort(-(arr - floored))
    for k in range(rem):
        floored[order[k]] += 1
    return [int(x) for x in floored]


def bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    arr = np.array([1.0 if (p is None or not np.isfinite(p)) else float(p) for p in pvals])
    order = np.argsort(arr)
    q = np.ones(m, dtype=float)
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, arr[idx] * m / (rank + 1.0))
        running_min = min(running_min, val)
        q[idx] = running_min
    return [float(x) for x in q]


def holm_adjust(pvals: list[float]) -> list[float | None]:
    m = len(pvals)
    order = np.argsort([1.0 if (p is None or not np.isfinite(p)) else p for p in pvals])
    adj = np.ones(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx]
        val = min(1.0, (m - rank) * p) if (p is not None and np.isfinite(p)) else np.nan
        if np.isfinite(val):
            running_max = max(running_max, val)
            adj[idx] = running_max
        else:
            adj[idx] = np.nan
    return [float(x) if np.isfinite(x) else None for x in adj]


def joint6_rps_matrix(actual_rel: np.ndarray, probs_6bin: np.ndarray) -> np.ndarray:
    """Per-(origin, horizon) ordered 6-bin Ranked Probability Score on matured non-flat pairs (NaN otherwise)."""
    n_o, n_h = actual_rel.shape
    out = np.full((n_o, n_h), np.nan)
    ok = np.isfinite(actual_rel) & (actual_rel != 0.0) & np.all(np.isfinite(probs_6bin), axis=-1)
    if not ok.any():
        return out
    mb = mag_bin(np.abs(actual_rel))
    true_k = np.where(actual_rel > 0.0, 3 + mb, 2 - mb)
    for i in range(n_o):
        for j in range(n_h):
            if not ok[i, j]:
                continue
            p = np.clip(probs_6bin[i, j], 1e-5, 1.0)
            p /= p.sum()
            k = int(true_k[i, j])
            cdf_p = np.cumsum(p)[:5]
            cdf_y = (np.arange(5) >= k).astype(float)
            out[i, j] = float(np.mean((cdf_p - cdf_y) ** 2))
    return out


def dir_brier_matrix(p_up: np.ndarray, actual_rel: np.ndarray) -> np.ndarray:
    ok = np.isfinite(actual_rel) & (actual_rel != 0.0) & np.isfinite(p_up)
    out = np.full(actual_rel.shape, np.nan)
    out[ok] = (np.clip(p_up[ok], 1e-4, 1.0 - 1e-4) - (actual_rel[ok] > 0.0).astype(float)) ** 2
    return out


def dir_miss_matrix(dir_is_up: np.ndarray, actual_rel: np.ndarray) -> np.ndarray:
    """Strict 2D directional miss matrix (0 or 100) masking BOTH unmatured NaNs and flat days as NaN."""
    valid = np.isfinite(actual_rel) & (actual_rel != 0.0)
    return np.where(valid, (dir_is_up != (actual_rel > 0.0)).astype(float) * 100.0, np.nan)
