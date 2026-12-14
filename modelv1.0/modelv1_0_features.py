"""DF-AMEF modelv1.0 — Strictly Causal Feature & Signal Pipeline (Battery-Grade Lithium Carbonate).

[Audit Scope]
  - Pure battery-grade lithium carbonate (LC) causal feature builder aligned to the 17:00 CST daily cutoff.
  - Zero cross-commodity imports, zero look-ahead operations, and zero full-sample statistics.
  - Every volatility, percentile, rolling z-score, and out-of-sample slow trend uses information <= t ONLY.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV

from spot32 import data, engine, features

# ---------------------------------------------------------------------------
# Horizon & Six-Band Return Partition Constants (Paper Sections 3.1 & 3.4)
# ---------------------------------------------------------------------------
SHORT_STEPS = np.array([1, 2, 3])   # Track 1: T+1..T+3 point-price horizons
SHORT_IDX = np.array([0, 1, 2])
LATE_STEPS = np.arange(4, 11)       # Track 2: T+4..T+10 six-band probability horizons
LATE_IDX = np.arange(3, 10)
TRACK2_MAG_CUTS = (0.05, 0.10)      # Return thresholds: ±5%, ±10%
TRACK2_PRICE_MULTIPLIERS = np.array([
    1.0 - TRACK2_MAG_CUTS[1],
    1.0 - TRACK2_MAG_CUTS[0],
    1.0,
    1.0 + TRACK2_MAG_CUTS[0],
    1.0 + TRACK2_MAG_CUTS[1],
])
TRACK2_LOG_CUTS = np.log(TRACK2_PRICE_MULTIPLIERS)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically clipped logistic map for smooth shock-regime probability routing."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def causal_ewma_vol(log_p: np.ndarray, halflife: float = 8.0, prior: float = 0.012) -> np.ndarray:
    """Strictly causal EWMA daily log-return volatility (recursion uses returns <= t only)."""
    r = np.r_[0.0, np.diff(log_p)]
    alpha = 1.0 - np.exp(-np.log(2.0) / float(halflife))
    var = np.empty(len(r), dtype=float)
    var[0] = prior ** 2
    for i in range(1, len(r)):
        var[i] = (1.0 - alpha) * var[i - 1] + alpha * (r[i] ** 2)
    return np.clip(np.sqrt(var), 0.002, None)


def causal_ewma_abs_vol(log_p: np.ndarray, halflife: float = 4.0, prior: float = 0.012) -> np.ndarray:
    """Strictly causal EWMA mean-absolute-deviation volatility (Gaussian-consistent sqrt(pi/2) scale)."""
    r = np.abs(np.r_[0.0, np.diff(log_p)])
    alpha = 1.0 - np.exp(-np.log(2.0) / float(halflife))
    mad = np.empty(len(r), dtype=float)
    mad[0] = prior / np.sqrt(np.pi / 2.0)
    for i in range(1, len(r)):
        mad[i] = (1.0 - alpha) * mad[i - 1] + alpha * r[i]
    return np.clip(mad * np.sqrt(np.pi / 2.0), 0.002, None)


def causal_ewma_mae_combine(
    experts_log: np.ndarray,
    actual_log_ret: np.ndarray,
    origins: np.ndarray,
    horizon_steps: np.ndarray,
    *,
    halflife: float = 12.0,
    max_window: int = 50,
    power: float = 4.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Causal EWMA inverse-MAE expert combination (Paper Section 3.3 & 3.4).

    [Causal Guard]
      At origin `orig` and horizon `h`, ONLY strictly matured forecasts satisfying
      `origins + h <= orig` (target realized on or before origin day t) enter the
      weight update. Unrealized in-flight forecasts are completely masked.
    """
    n_o, M, n_h = experts_log.shape
    comb = np.zeros((n_o, n_h), dtype=float)
    w_hist = np.full((n_o, M, n_h), 1.0 / M, dtype=float)
    decay = np.exp(-np.log(2.0) / float(halflife))
    for i in range(n_o):
        orig = origins[i]
        for j, h in enumerate(horizon_steps):
            mat = np.where((origins + int(h) <= orig) & np.isfinite(actual_log_ret[:, j]))[0]
            if len(mat) < 10:
                w = np.full(M, 1.0 / M)
            else:
                mat_w = mat[-max_window:]
                ages = (len(mat_w) - 1) - np.arange(len(mat_w), dtype=float)
                ew = decay ** ages
                ew /= ew.sum()
                errs = np.abs(experts_log[mat_w, :, j] - actual_log_ret[mat_w, None, j])
                loss = np.sum(ew[:, None] * errs, axis=0) + 1e-6
                inv = loss ** (-power)
                w = inv / np.sum(inv)
            w_hist[i, :, j] = w
            comb[i, j] = float(np.dot(w, experts_log[i, :, j]))
    return comb, w_hist


def build_compact_stage1_features(
    s1_df: pd.DataFrame,
    s2_df: pd.DataFrame,
    basis_exact: np.ndarray,
    gfex_df: pd.DataFrame,
    price: np.ndarray,
    fut_close: np.ndarray,
) -> np.ndarray:
    """Compact 12-dim low-collinearity Stage-1 predictor subset (used in Table 4 compact ablation)."""
    ls = np.log(np.clip(price, 1e-6, None))
    lf = np.log(np.clip(fut_close, 1e-6, None))
    d_spot_1d = np.r_[0.0, np.diff(ls)]
    d_fut_1d = np.r_[0.0, np.diff(lf)]
    cols = [d_spot_1d, d_fut_1d]
    for df, clist in [
        (s1_df, ["s_mtm_cycle", "s_ret_5d", "s_streak3"]),
        (s2_df, ["fut_settle_gap", "fut_minus_spot_5d", "fut_vol_z20", "fut_oi_chg5"]),
    ]:
        for c in clist:
            if c in df.columns:
                cols.append(df[c].to_numpy(float))
    for c in ["wbill_z20", "term_spread_dom_vs_far_chg5d", "top20_net_ratio_chg_5d"]:
        if c in gfex_df.columns:
            cols.append(gfex_df[c].astype(float).fillna(0.0).to_numpy(float))
    cols.append(basis_exact[:, 0])
    cols.append(basis_exact[:, 6] - basis_exact[:, 0])
    return np.nan_to_num(np.column_stack(cols))


def compute_causal_slow_trend_oof(price: np.ndarray, dates: pd.DatetimeIndex, refit_step: int = 20) -> np.ndarray:
    """Strictly causal 3-dim slow-trend out-of-sample Ridge forecast (Paper Section 3.2).

    [Causal Guard]
      At each 20-origin refit block `b_s`, fits jointly over horizons 1..10 using ONLY
      fully matured origins `tr = [0, b_s + 1 - H)` (i.e., `s + 10 <= b_s`).
    """
    s = pd.Series(price, index=dates).astype(float)
    ls = np.log(s.clip(lower=1e-6))
    arr_ls = ls.to_numpy(float)
    ema5 = features.causal_ema(arr_ls, 5.0)
    ema60 = features.causal_ema(arr_ls, 60.0)
    X_slow3 = np.nan_to_num(np.column_stack([
        ema5 - ema60,
        ls.diff(5).fillna(0.0).to_numpy(float),
        ls.diff(20).fillna(0.0).to_numpy(float),
    ]))
    n = len(price)
    H = data.HORIZON
    oof = np.zeros((n, H), dtype=float)
    alphas = np.logspace(0.0, 3.5, 18)
    for b_s in range(60, n, refit_step):
        b_e = min(b_s + refit_step, n)
        tr = np.arange(0, max(0, b_s + 1 - H))
        if len(tr) < 40:
            continue
        sc = features.RobustScaling.fit(X_slow3[tr])
        Xt = sc.transform(X_slow3[tr])
        Xb = sc.transform(X_slow3[b_s:b_e])
        Y_tr = arr_ls[tr[:, None] + data.STEPS] - arr_ls[tr, None]
        oof[b_s:b_e] = RidgeCV(alphas=alphas).fit(Xt, Y_tr).predict(Xb)
    return oof


def compute_shock_and_curve_signals(
    dates: pd.DatetimeIndex,
    price: np.ndarray,
    fut_close: np.ndarray,
    fut_vol: np.ndarray,
    wbill_z20: np.ndarray,
    top20_net_chg5: np.ndarray,
) -> dict[str, np.ndarray]:
    """Strictly causal (<= t) horizon-specific curve & cross-market shock router signals (Section 3.4)."""
    s = pd.Series(price, index=dates).astype(float).clip(lower=1e-6)
    ls = np.log(s)
    f = pd.Series(fut_close, index=dates).astype(float).clip(lower=1e-6)
    lf = np.log(f)
    vol = pd.Series(fut_vol, index=dates).astype(float).clip(lower=1.0)
    wbz = pd.Series(wbill_z20, index=dates).astype(float).fillna(0.0)
    t20c = pd.Series(top20_net_chg5, index=dates).astype(float).fillna(0.0)

    d_s1 = ls.diff(1).fillna(0.0)
    d_f1 = lf.diff(1).fillna(0.0)
    f_ret3 = lf.diff(3).fillna(0.0)
    f_ret5 = lf.diff(5).fillna(0.0)
    s_ret3 = ls.diff(3).fillna(0.0)
    s_ret5 = ls.diff(5).fillna(0.0)

    vol_fast_f3 = d_f1.ewm(halflife=3.0, min_periods=3).std().fillna(0.015).clip(lower=0.002)
    vol_slow_f20 = d_f1.ewm(halflife=20.0, min_periods=5).std().fillna(0.015).clip(lower=0.002)
    vol_fast_s3 = d_s1.ewm(halflife=3.0, min_periods=3).std().fillna(0.010).clip(lower=0.002)

    log_vol = np.log(vol)
    vol_z20 = ((log_vol - log_vol.rolling(20, min_periods=5).mean()) /
               log_vol.rolling(20, min_periods=5).std().clip(lower=0.05)).fillna(0.0).clip(-4.0, 4.0)
    f_z3 = (f_ret3 / (vol_slow_f20 * np.sqrt(3.0))).clip(-5.0, 5.0)
    signed_shock = f_z3 * (1.0 + 0.5 * np.maximum(vol_z20, 0.0))

    return {
        "signed_shock": np.nan_to_num(signed_shock.to_numpy(float)),
        "wbill_z20": np.nan_to_num(wbz.to_numpy(float)),
        "top20_net_chg5_L7": np.nan_to_num(t20c.shift(7).fillna(0.0).to_numpy(float)),
        "f_ret3": np.nan_to_num(f_ret3.to_numpy(float)),
        "f_ret5": np.nan_to_num(f_ret5.to_numpy(float)),
        "s_ret3": np.nan_to_num(s_ret3.to_numpy(float)),
        "s_ret5": np.nan_to_num(s_ret5.to_numpy(float)),
        "f_z3": np.nan_to_num(f_z3.to_numpy(float)),
        "vol_z20": np.nan_to_num(vol_z20.to_numpy(float)),
        "vol_fast_f3": np.nan_to_num(vol_fast_f3.to_numpy(float)),
        "vol_slow_f20": np.nan_to_num(vol_slow_f20.to_numpy(float)),
        "vol_fast_s3": np.nan_to_num(vol_fast_s3.to_numpy(float)),
    }


def compute_asymmetric_pullback_features(
    price: np.ndarray,
    fut_px: np.ndarray,
    vol20_s: np.ndarray,
    g_rank: np.ndarray,
) -> dict[str, np.ndarray]:
    """Strictly causal (<= t) asymmetric pullback features (Supplement Eqs. S1–S4)."""
    s = pd.Series(price)
    ls = np.log(s.clip(lower=1e-6))
    lf = np.log(pd.Series(fut_px).clip(lower=1e-6))

    r5 = ls.diff(5).fillna(0.0).to_numpy(float)
    r5_z = np.clip(r5 / (vol20_s * np.sqrt(5.0) + 1e-4), -5.0, 5.0)
    ema10 = features.causal_ema(ls.to_numpy(float), 10.0)
    ema40 = features.causal_ema(ls.to_numpy(float), 40.0)
    trend = ema10 - ema40

    hi10 = s.rolling(10, min_periods=3).max().to_numpy(float)
    lo10 = s.rolling(10, min_periods=3).min().to_numpy(float)
    pos10 = (price - lo10) / (hi10 - lo10 + 1e-6)
    f_div3 = (lf.diff(3) - ls.diff(3)).fillna(0.0).to_numpy(float)

    overbought_el = np.maximum(r5_z - 1.0, 0.0) ** 1.3
    hv_overbought = g_rank * overbought_el
    peak_stall = np.maximum(pos10 - 0.80, 0.0) * np.minimum(f_div3, 0.0) * 10.0
    bull_dip = (trend > 0.015).astype(float) * np.maximum(-r5_z - 1.0, 0.0)

    return {
        "r5_z": r5_z,
        "trend": trend,
        "pos10": pos10,
        "hv_overbought": np.nan_to_num(hv_overbought),
        "peak_stall": np.nan_to_num(peak_stall),
        "bull_dip": np.nan_to_num(bull_dip),
    }


def prepare_lc_inputs(ds: data.SpotSeriesDataset) -> dict:
    """Build strictly causal input dictionary for battery-grade lithium carbonate (Lonzhong / Wind).

    [Temporal Alignment — 17:00 CST Cutoff]
      - 12:00 CST: Battery-grade & industrial-grade spot quotes (forward-carried if missing).
      - 15:00 CST: GFEX lithium carbonate futures curve & maturity-matched contracts F_{t,h}.
      - 16:30 CST: Exchange warehouse receipts, top-20 member net positions, and CFETS USD/CNY.
      - 17:00 CST: Feature vector frozen; zero access to any observation after day t.
    """
    idx = ds.dates
    price = ds.price
    log_p = np.log(price)
    n_total = len(price)

    s1_df, s2_df = features.build_rich_short_features(ds.spot, ds.futures, ds.gfex, ds.industrial, lag_futures=0)
    ch = features.build_three_channel_features(ds.spot, ds.futures, lag_futures=0)
    sig_ewma = ch["meta"]["sigma_ewma"].to_numpy(float)
    oof_slow = engine.compute_stage1_rolling_oof(ds, ch["slow"].to_numpy(float), use_logret=True, refit_step=data.REFIT_STEP)

    s_ser = pd.Series(log_p, index=idx)
    f_ser = pd.Series(np.log(ds.futures["target"].astype(float).clip(lower=1e-6)), index=idx)
    vol20_s = s_ser.diff(1).fillna(0.0).rolling(20, min_periods=5).std().fillna(0.01).clip(lower=0.002).to_numpy(float)
    vol20_f = f_ser.diff(1).fillna(0.0).rolling(20, min_periods=5).std().fillna(0.015).clip(lower=0.002).to_numpy(float)
    vol_mix = 0.5 * vol20_s + 0.5 * vol20_f

    vol_fast_s = causal_ewma_vol(log_p, halflife=8.0, prior=0.012)
    f_arr = f_ser.to_numpy(float)
    vol_fast_f = np.full(n_total, 0.015, dtype=float)
    vf = np.isfinite(f_arr)
    if vf.any():
        st_f = int(np.flatnonzero(vf)[0])
        vol_fast_f[st_f:] = causal_ewma_vol(pd.Series(f_arr[st_f:]).ffill().to_numpy(float), halflife=8.0, prior=0.015)

    vol_mad4_s = causal_ewma_abs_vol(log_p, halflife=4.0, prior=0.012)
    net5_s = s_ser.diff(5).abs().fillna(0.0).to_numpy(float) / np.sqrt(5.0)
    net5_ewma = pd.Series(net5_s).ewm(halflife=5.0, min_periods=1).mean().to_numpy(float) * np.sqrt(np.pi / 2.0)
    vol_eff_daily = np.clip(0.55 * vol_mad4_s + 0.45 * net5_ewma, 0.002, None)

    # Expanding volatility percentile rank g_t in (0, 1] using only history <= i
    g_rank = np.array([
        float(np.mean(vol_mix[(ds.listing_idx if i >= ds.listing_idx + 20 else 0):i + 1] <= vol_mix[i]))
        for i in range(n_total)
    ])
    basis_exact = np.log(np.clip(ds.matched_fut, 1e-6, None) / price[:, None])

    g_df = ds.gfex.reindex(idx)
    fx_ret10 = np.log(ds.fx.astype(float).clip(lower=1e-6)).diff(10).fillna(0.0).to_numpy(float)
    X_struct = np.column_stack([
        g_df["wbill_z20"].astype(float).fillna(0.0).to_numpy(float),
        g_df["term_spread_dom_vs_far_chg5d"].astype(float).fillna(0.0).to_numpy(float),
        fx_ret10,
        g_df["top20_net_ratio_chg_5d"].astype(float).fillna(0.0).to_numpy(float),
    ])
    X_full_t1 = np.column_stack([s1_df.to_numpy(float), s2_df.to_numpy(float), X_struct, basis_exact[:, [0, 2, 4, 9]]])

    ry = g_df["annualized_roll_yield"].astype(float).fillna(0.0)
    ry_z60 = ((ry - ry.rolling(60, min_periods=10).mean().fillna(0.0)) /
              ry.rolling(60, min_periods=10).std().fillna(0.1).clip(lower=0.05)).clip(-4.0, 4.0)
    tnf = g_df["term_spread_near_vs_far"].astype(float).fillna(0.0)
    tnf_z60 = ((tnf - tnf.rolling(60, min_periods=10).mean().fillna(0.0)) /
               tnf.rolling(60, min_periods=10).std().fillna(0.01).clip(lower=0.005)).clip(-4.0, 4.0)
    X_ts = np.nan_to_num(np.column_stack([ry.to_numpy(float), ry_z60.to_numpy(float), tnf.to_numpy(float), tnf_z60.to_numpy(float)]))

    fut_target = ds.futures["target"].to_numpy(float)
    pb = compute_asymmetric_pullback_features(price, fut_target, vol20_s, g_rank)
    X_t1_compact = build_compact_stage1_features(s1_df, s2_df, basis_exact, g_df, price, fut_target)
    oof_slow3 = compute_causal_slow_trend_oof(price, idx, refit_step=data.REFIT_STEP)
    shock_signals = compute_shock_and_curve_signals(
        idx, price, fut_target,
        ds.futures["all_contract_volume"].to_numpy(float),
        g_df["wbill_z20"].to_numpy(float),
        g_df["top20_net_ratio_chg_5d"].to_numpy(float),
    )

    return {
        "dates": idx,
        "price": price,
        "log_p": log_p,
        "fut_target": fut_target,
        "X_full_t1": X_full_t1,
        "X_t1_compact": X_t1_compact,
        "basis_exact": basis_exact,
        "oof_slow": oof_slow,
        "oof_slow3": oof_slow3,
        "X_struct": X_struct,
        "sig_ewma": sig_ewma,
        "vol20_s": vol20_s,
        "vol_fast_s": vol_fast_s,
        "vol_fast_f": vol_fast_f,
        "vol_eff_daily": vol_eff_daily,
        "g_rank": g_rank,
        "s_ret_3d": s_ser.diff(3).fillna(0.0).to_numpy(float),
        "f_ret_5d": f_ser.diff(5).fillna(0.0).to_numpy(float),
        "X_term_struct": X_ts,
        "shock_signals": shock_signals,
        "pb": pb,
    }
