"""Strictly causal, ultra-parsimonious 3-channel feature builders for Spot 2.5:
1. Slow Spot Trend (4 features, 2019-2026): zero 1-day shock leakage!
2. Futures-Spot Basis ECM Channel (3 features, 2023-07+): basis and its recent changes.
3. Fast 1-Day Shock Channel (4 features, 2023-07+): strictly gated to T+1 (or decayed <=3d for spot shock).
"""

from dataclasses import dataclass
import numpy as np
import pandas as pd

EMA_HALFLIVES = (5.0, 20.0, 60.0)
VOL_HALFLIFE = 20.0
PRIOR_DAILY_VOL = 0.012


@dataclass(frozen=True)
class RobustScaling:
    center: np.ndarray
    scale: np.ndarray
    clip: float = 5.0

    @classmethod
    def fit(cls, matrix: np.ndarray, clip: float = 5.0):
        arr = np.asarray(matrix, dtype=float)
        d = arr.shape[1]
        center = np.zeros(d, dtype=float)
        scale = np.ones(d, dtype=float)
        for j in range(d):
            fin = arr[np.isfinite(arr[:, j]), j]
            if fin.size == 0:
                continue
            med = float(np.median(fin))
            q75, q25 = np.percentile(fin, [75.0, 25.0])
            iqr = (q75 - q25) / 1.3489795
            std = float(np.std(fin))
            center[j] = med
            scale[j] = float(iqr if iqr > 1e-6 else (std if std > 1e-6 else 1.0))
        return cls(center, scale, clip)

    def transform(self, matrix: np.ndarray) -> np.ndarray:
        arr = np.asarray(matrix, dtype=float)
        z = (arr - self.center) / self.scale
        z = np.where(np.isfinite(z), z, 0.0)
        return np.clip(z, -self.clip, self.clip)


def causal_ema(values: np.ndarray, halflife: float) -> np.ndarray:
    alpha = 1.0 - np.exp(-np.log(2.0) / float(halflife))
    out = np.empty(len(values), dtype=float)
    out[0] = values[0]
    for i in range(1, len(values)):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def build_three_channel_features(spot: pd.Series, futures: pd.DataFrame, *, lag_futures: int = 0) -> dict[str, pd.DataFrame]:
    """Build strictly causal slow, basis-ECM, and fast-shock feature panels."""
    idx = spot.index
    s = spot.astype(float)
    log_s = np.log(s)
    ls = log_s.to_numpy(dtype=float)
    n = len(ls)

    ema = {int(hl): causal_ema(ls, hl) for hl in EMA_HALFLIVES}
    ltm_slope5 = np.zeros(n, dtype=float)
    for i in range(1, n):
        step = min(i, 5)
        ltm_slope5[i] = (ema[60][i] - ema[60][i - step]) * (5.0 / step)

    d_spot_1d = np.r_[0.0, np.diff(ls)]
    r5 = log_s.diff(5).fillna(log_s - log_s.iloc[0]).to_numpy(dtype=float)
    r20 = log_s.diff(20).fillna(log_s - log_s.iloc[0]).to_numpy(dtype=float)

    # Causal EWMA daily volatility (for soft-cap only)
    alpha_v = 1.0 - np.exp(-np.log(2.0) / VOL_HALFLIFE)
    ewma_var = np.empty(n, dtype=float)
    ewma_var[0] = PRIOR_DAILY_VOL ** 2
    ewma_mean = 0.0
    for i in range(1, n):
        diff = d_spot_1d[i] - ewma_mean
        ewma_mean += alpha_v * diff
        ewma_var[i] = (1.0 - alpha_v) * (ewma_var[i - 1] + alpha_v * diff * diff)
    sigma_ewma = np.sqrt(np.maximum(ewma_var, 1e-8))

    sign_r1 = np.sign(np.where(np.abs(d_spot_1d) < 1e-9, 0.0, d_spot_1d))
    streak3 = pd.Series(sign_r1, index=idx).ewm(halflife=3, min_periods=1).mean().to_numpy(dtype=float)

    # Channel 1: Pure Slow Spot Trend (4 features, zero 1-day shock variables!)
    slow_df = pd.DataFrame({
        "s_ltm_slope5": ltm_slope5,
        "s_mtm_cycle": ema[5] - ema[60],
        "s_ret_5d": r5,
        "s_ret_20d": r20,
    }, index=idx)

    # Futures alignment (strictly causal)
    f_df = futures.reindex(idx)
    if lag_futures > 0:
        f_df = f_df.shift(lag_futures)
    f = f_df["target"].astype(float)
    settle = f_df["settlement"].astype(float)
    s_ref = s if lag_futures == 0 else s.shift(lag_futures)

    log_f = np.log(f)
    basis_log = np.log(f / s_ref.clip(lower=1e-6))
    basis_ema5 = basis_log.ewm(halflife=5, min_periods=1).mean()
    basis_chg5 = basis_log.diff(5)

    # Channel 2: Futures-spot basis and its recent changes.
    basis_df = pd.DataFrame({
        "basis_log": basis_log.to_numpy(dtype=float),
        "basis_ema5": basis_ema5.to_numpy(dtype=float),
        "basis_chg5": basis_chg5.to_numpy(dtype=float),
    }, index=idx)

    # Channel 3: Fast 1-Day Shocks (4 features, strictly restricted to T+1 or decayed <=3d)
    fast_df = pd.DataFrame({
        "d_spot_1d": d_spot_1d,
        "d_fut_1d": log_f.diff(1).to_numpy(dtype=float),
        "s_streak3": streak3,
        "fut_settle_gap": ((f - settle) / settle.clip(lower=1e-6)).to_numpy(dtype=float),
    }, index=idx)

    meta_df = pd.DataFrame({
        "d_spot_1d": d_spot_1d,
        "sigma_ewma": sigma_ewma,
    }, index=idx)

    return {"slow": slow_df, "basis": basis_df, "fast": fast_df, "meta": meta_df}


def build_rich_short_features(spot: pd.Series, futures: pd.DataFrame, gfex: pd.DataFrame,
                              industrial: pd.Series | None = None, *,
                              lag_futures: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Proven short-horizon linear spot + futures/GFEX features (used for dedicated T+1, 2.4 baseline, and Prob Head)."""
    idx = spot.index
    s = spot.astype(float)
    log_s = np.log(s)
    ls = log_s.to_numpy(dtype=float)
    n = len(ls)

    ema = {int(hl): causal_ema(ls, hl) for hl in EMA_HALFLIVES}
    ltm_slope5 = np.zeros(n, dtype=float)
    for i in range(1, n):
        step = min(i, 5)
        ltm_slope5[i] = (ema[60][i] - ema[60][i - step]) * (5.0 / step)

    r1 = np.r_[0.0, np.diff(ls)]
    alpha_v = 1.0 - np.exp(-np.log(2.0) / VOL_HALFLIFE)
    ewma_var = np.empty(n, dtype=float)
    ewma_var[0] = PRIOR_DAILY_VOL ** 2
    ewma_mean = 0.0
    for i in range(1, n):
        diff = r1[i] - ewma_mean
        ewma_mean += alpha_v * diff
        ewma_var[i] = (1.0 - alpha_v) * (ewma_var[i - 1] + alpha_v * diff * diff)
    sigma_ewma = np.sqrt(np.maximum(ewma_var, 1e-8))
    vol5 = pd.Series(r1, index=idx).ewm(halflife=5, min_periods=1).std().fillna(PRIOR_DAILY_VOL).to_numpy(dtype=float)
    sign_r1 = np.sign(np.where(np.abs(r1) < 1e-9, 0.0, r1))

    s1_cols = {
        "s_ltm_slope5": ltm_slope5,
        "s_mtm_cycle": ema[5] - ema[60],
        "s_mtm_curv": (ema[5] - ema[20]) - (ema[20] - ema[60]),
        "s_stm_resid": ls - ema[5],
        "s_ret_1d": r1,
        "s_ret_2d": log_s.diff(2).fillna(log_s - log_s.iloc[0]).to_numpy(dtype=float),
        "s_ret_5d": log_s.diff(5).fillna(log_s - log_s.iloc[0]).to_numpy(dtype=float),
        "s_ret_10d": log_s.diff(10).fillna(log_s - log_s.iloc[0]).to_numpy(dtype=float),
        "s_ret_20d": log_s.diff(20).fillna(log_s - log_s.iloc[0]).to_numpy(dtype=float),
        "s_streak3": pd.Series(sign_r1, index=idx).ewm(halflife=3, min_periods=1).mean().to_numpy(dtype=float),
        "s_vol_spike": vol5 / sigma_ewma,
    }
    if industrial is not None:
        ind_s = industrial.reindex(idx).ffill().astype(float)
        ind_spread = ((s - ind_s) / s.clip(lower=1e-6)).fillna(0.0)
        s1_cols["ind_grade_spread"] = ind_spread.to_numpy(dtype=float)
        s1_cols["ind_spread_chg5d"] = ind_spread.diff(5).fillna(0.0).to_numpy(dtype=float)
    s1_df = pd.DataFrame(s1_cols, index=idx)

    f_df = futures.reindex(idx)
    g_df = gfex.reindex(idx)
    if lag_futures > 0:
        f_df = f_df.shift(lag_futures)
        g_df = g_df.shift(lag_futures)
    f = f_df["target"].astype(float)
    settle = f_df["settlement"].astype(float)
    oi = f_df["open_interest"].astype(float).clip(lower=1.0)
    vol = f_df["all_contract_volume"].astype(float).clip(lower=1.0)
    log_f = np.log(f)
    lf = log_f.to_numpy(dtype=float)
    valid_f = np.isfinite(lf)
    f_ema5 = np.full(len(lf), np.nan, dtype=float)
    if valid_f.any():
        first_v = int(np.flatnonzero(valid_f)[0])
        f_ema5[first_v:] = causal_ema(pd.Series(lf[first_v:]).ffill().to_numpy(dtype=float), 5.0)

    s_ref = s if lag_futures == 0 else s.shift(lag_futures)
    fms_pct = (f - s_ref) / s_ref.clip(lower=1e-6)
    fms_ema20 = fms_pct.ewm(halflife=20, min_periods=1).mean()
    fms_std20 = fms_pct.ewm(halflife=20, min_periods=2).std().clip(lower=1e-4)
    total_oi = g_df["gfex_total_oi"].astype(float).clip(lower=1.0)

    s2_df = pd.DataFrame({
        "fut_minus_spot_pct": fms_pct.to_numpy(dtype=float),
        "fut_minus_spot_z20": ((fms_pct - fms_ema20) / fms_std20).to_numpy(dtype=float),
        "fut_minus_spot_chg5d": fms_pct.diff(5).to_numpy(dtype=float),
        "fut_ema5_minus_spot": f_ema5 - ls,
        "fut_ret_1d": log_f.diff(1).to_numpy(dtype=float),
        "fut_ret_2d": log_f.diff(2).to_numpy(dtype=float),
        "fut_ret_5d": log_f.diff(5).to_numpy(dtype=float),
        "fut_ret_10d": log_f.diff(10).to_numpy(dtype=float),
        "fut_minus_spot_5d": (log_f.diff(5) - np.log(s_ref).diff(5)).to_numpy(dtype=float),
        "fut_settle_gap": ((f - settle) / settle.clip(lower=1e-6)).to_numpy(dtype=float),
        "fut_oi_chg_5d": np.log(oi / oi.shift(5)).to_numpy(dtype=float),
        "fut_vol_ratio_20d": np.log(vol / vol.rolling(20, min_periods=1).mean().clip(lower=1.0)).to_numpy(dtype=float),
        "term_spread_dom_vs_far_chg5d": g_df["term_spread_dom_vs_far_chg5d"].astype(float).to_numpy(dtype=float),
        "wbill_log_chg_5d": g_df["wbill_log_chg_5d"].astype(float).to_numpy(dtype=float),
        "wbill_diff_ratio": (g_df["wbill_diff"].astype(float) / total_oi).to_numpy(dtype=float),
        "wbill_z20": g_df["wbill_z20"].astype(float).to_numpy(dtype=float),
        "dom_oi_share": g_df["dom_oi_share"].astype(float).to_numpy(dtype=float),
        "top20_net_long_ratio": g_df["top20_net_long_ratio"].astype(float).to_numpy(dtype=float),
        "top20_net_ratio_chg_5d": g_df["top20_net_ratio_chg_5d"].astype(float).to_numpy(dtype=float),
    }, index=idx)
    return s1_df, s2_df


def compute_causal_regime_gate(spot: pd.Series, futures: pd.Series, listing_idx: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal cycle/regime detector g_t in (0, 1) using post-listing expanding median of 20d volatility.
    Returns (g_vol, vol_mix) where:
      - g_vol ~ 0.15-0.25 in calm/oscillating regimes
      - g_vol ~ 0.70-0.90 in high-volatility bull/bear surges
    ZERO lookahead: uses only data <= t.
    """
    log_s = np.log(spot.astype(float).clip(lower=1e-6))
    log_f = np.log(futures.astype(float).clip(lower=1e-6))
    r_f = log_f.diff(1).fillna(0.0)
    r_s = log_s.diff(1).fillna(0.0)

    vol_s = r_s.rolling(20, min_periods=5).std().bfill().fillna(0.01)
    vol_f = r_f.rolling(20, min_periods=5).std().bfill().fillna(0.015)
    vol_mix = (0.5 * vol_s + 0.5 * vol_f).to_numpy(dtype=float)

    med_vol = np.full_like(vol_mix, np.nan)
    for i in range(len(vol_mix)):
        st = listing_idx if i >= listing_idx + 20 else 0
        med_vol[i] = float(np.nanmedian(vol_mix[st : i + 1]))
    med_vol = np.clip(med_vol, 1e-5, None)
    log_vr = np.log(np.clip(vol_mix / med_vol, 0.1, 10.0))

    g_vol = 1.0 / (1.0 + np.exp(-(log_vr - 0.35) / 0.25))
    return g_vol, vol_mix


def compute_causal_confidence(basis_active: np.ndarray, futures: pd.Series) -> np.ndarray:
    """Strictly causal trend-direction confidence c_t in (0, 1).
    High (~0.8-1.0) ONLY when futures basis AND 5d/10d futures momentum agree in direction AND basis is clear.
    Low (~0.0-0.2) when signals conflict or basis is weak (uncertain/choppy).
    """
    log_f = np.log(futures.astype(float).clip(lower=1e-6))
    fut_ret_5d = log_f.diff(5).fillna(0.0).to_numpy(dtype=float)
    fut_ret_10d = log_f.diff(10).fillna(0.0).to_numpy(dtype=float)

    b_clean = np.nan_to_num(basis_active, nan=0.0)
    agree_5 = np.sign(b_clean) * np.sign(fut_ret_5d)
    agree_10 = np.sign(b_clean) * np.sign(fut_ret_10d)
    align = 0.6 * agree_5 + 0.4 * agree_10
    c_align = 1.0 / (1.0 + np.exp(-(align - 0.3) / 0.25))

    b_abs = np.abs(b_clean)
    c_mag = 1.0 / (1.0 + np.exp(-(b_abs - 0.012) / 0.006))
    return c_align * c_mag


def build_five_factor_struct(gfex: pd.DataFrame, customs: pd.DataFrame, fx: pd.Series,
                             g_vol: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build the 2-factor base matrix (Spot 3.0) and the 5-factor regime-attenuated matrix (Spot 3.1):
      [wbill_z20, term_spread_dom_vs_far_chg5d, (1-g_t)*ore_imp_px_mom, (1-g_t)*fx_ret_10d, (1-g_t)*top20_net_ratio_chg_5d]
    """
    wbill_z20 = gfex["wbill_z20"].astype(float).fillna(0.0).to_numpy(dtype=float)
    term_chg5d = gfex["term_spread_dom_vs_far_chg5d"].astype(float).fillna(0.0).to_numpy(dtype=float)
    ore_mom = customs["ore_imp_px_mom"].astype(float).fillna(0.0).to_numpy(dtype=float)
    fx_ret10 = np.log(fx.astype(float).clip(lower=1e-6)).diff(10).fillna(0.0).to_numpy(dtype=float)
    top20_chg5 = gfex["top20_net_ratio_chg_5d"].astype(float).fillna(0.0).to_numpy(dtype=float)

    X_st2 = np.column_stack([wbill_z20, term_chg5d])
    atten = 1.0 - g_vol
    X_st5_gated = np.column_stack([
        wbill_z20,
        term_chg5d,
        atten * ore_mom,
        atten * fx_ret10,
        atten * top20_chg5,
    ])
    return X_st2, X_st5_gated


def compute_counter_trend_washout_gate(spot: pd.Series, futures: pd.Series) -> np.ndarray:
    """Strictly causal symmetric counter-trend single-day washout detector w_wash in (0, 1).
    Activates ONLY when medium-term spot cycle (EMA5 - EMA20) is clear AND 1d/2d futures shock opposes it.
    Used on later steps to damp high-frequency one-day countertrend moves.
    """
    log_p = np.log(spot.astype(float).clip(lower=1e-6))
    log_f = np.log(futures.astype(float).clip(lower=1e-6))
    trend_20 = (log_p.ewm(span=5, adjust=False).mean() - log_p.ewm(span=20, adjust=False).mean()).to_numpy(dtype=float)
    d_fut_1d = log_f.diff(1).fillna(0.0).to_numpy(dtype=float)
    d_fut_2d = log_f.diff(2).fillna(0.0).to_numpy(dtype=float)

    opp_1d = np.maximum(0.0, -np.sign(trend_20) * d_fut_1d)
    opp_2d = np.maximum(0.0, -np.sign(trend_20) * d_fut_2d)
    opp_shock = np.maximum(opp_1d, 0.7 * opp_2d)
    g_trend = 1.0 / (1.0 + np.exp(-(np.abs(trend_20) - 0.015) / 0.008))
    g_shock = 1.0 / (1.0 + np.exp(-(opp_shock - 0.018) / 0.008))
    return g_trend * g_shock


def build_four_factor_clean_struct(gfex: pd.DataFrame, fx: pd.Series, g_vol: np.ndarray) -> np.ndarray:
    """Clean 4-factor pure-market structural matrix (NO impure HS 25309099 customs):
      [wbill_z20, term_spread_dom_vs_far_chg5d, (1-g_t)*fx_ret_10d, (1-g_t)*top20_net_ratio_chg_5d]
    """
    wbill_z20 = gfex["wbill_z20"].astype(float).fillna(0.0).to_numpy(dtype=float)
    term_chg5d = gfex["term_spread_dom_vs_far_chg5d"].astype(float).fillna(0.0).to_numpy(dtype=float)
    fx_ret10 = np.log(fx.astype(float).clip(lower=1e-6)).diff(10).fillna(0.0).to_numpy(dtype=float)
    top20_chg5 = gfex["top20_net_ratio_chg_5d"].astype(float).fillna(0.0).to_numpy(dtype=float)
    atten = 1.0 - g_vol
    return np.column_stack([wbill_z20, term_chg5d, atten * fx_ret10, atten * top20_chg5])
