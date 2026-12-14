"""Section 5 Isolated Generalization Validation Loader: GFEX Industrial Silicon (SI 441#).

[Isolation Guarantee]
  This module is NEVER imported by the core battery-grade lithium carbonate model
  (`modelv1_0_core.py`, `modelv1_0_forecast.py`, `modelv1_0_features.py`).
  It aligns GFEX industrial silicon data into the identical causal input schema and
  passes it directly into `predict_from_inputs(...)` without any market-specific retuning.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from modelv1_0_features import (
    build_compact_stage1_features,
    causal_ewma_abs_vol,
    causal_ewma_vol,
    compute_asymmetric_pullback_features,
    compute_causal_slow_trend_oof,
    compute_shock_and_curve_signals,
)
from modelv1_0_forecast import predict_from_inputs
from spot32 import data, features, models

ROOT = Path(__file__).resolve().parents[1]


def load_si_validation_inputs(si_dir: Path | None = None) -> dict:
    """Build strictly causal input dictionary for GFEX Industrial Silicon (SI 441#)."""
    si_dir = si_dir or (ROOT / "数据_工业硅SI/工业硅_SI_数据包")

    df = pd.read_csv(si_dir / "工业硅_建模总表_日度.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    ref = pd.read_csv(si_dir / "exchange_sources/gfex_si_contract_reference.csv", parse_dates=["last_trade_date"])
    all_c = pd.read_csv(si_dir / "exchange_sources/gfex_si_all_contracts_daily.csv", parse_dates=["date"])
    all_c["contract"] = all_c["contract"].str.upper()
    all_c["quote"] = all_c["close"].where(np.isfinite(all_c["close"]) & (all_c["close"] > 0), all_c["settlement"])
    all_c["vol"] = pd.to_numeric(all_c["volume"], errors="coerce").fillna(0.0)

    ltd_map = {str(r.contract).upper(): pd.Timestamp(r.last_trade_date) for r in ref.itertuples()}
    by_date = {}
    for dt, g in all_c.groupby("date"):
        val = g[(g["quote"] > 0) & (g["vol"] > 0) & (g["contract"].isin(ltd_map))]
        if len(val):
            rows = sorted([(ltd_map[r.contract], r.contract, float(r.quote)) for r in val.itertuples()], key=lambda x: x[0])
            by_date[pd.Timestamp(dt)] = rows

    dates = pd.DatetimeIndex(df["date"])
    n = len(dates)
    H = data.HORIZON
    fut_same = np.full((n, H), np.nan)
    near_far_spread = np.full(n, 0.0)
    roll_yield_ann = np.full(n, 0.0)

    for t in range(n):
        d_t = dates[t]
        av_t = by_date.get(d_t, [])
        if len(av_t) >= 2:
            near_ltd, _, near_q = av_t[0]
            far_ltd, _, far_q = av_t[-1]
            dt_yr = max((far_ltd - near_ltd).days / 365.25, 0.08)
            near_far_spread[t] = np.log(near_q / far_q)
            roll_yield_ann[t] = np.log(near_q / far_q) / dt_yr
        for j in range(H):
            if t + j + 1 >= n:
                continue
            target_d = dates[t + j + 1]
            q_t = np.nan
            for ltd, cname, q in av_t:
                if ltd >= target_d:
                    q_t = q
                    break
            fut_same[t, j] = q_t / 1e4

    spot_s = pd.Series(df["spot_yuan"].to_numpy(float) / 1e4, index=dates)
    ind_s = pd.Series(df["grade_feature_yuan_asof"].to_numpy(float) / 1e4, index=dates)
    fut_df = pd.DataFrame({
        "target": df["dom_quote_yuan"].to_numpy(float) / 1e4,
        "settlement": df["dom_settlement_yuan"].to_numpy(float) / 1e4,
        "open_interest": df["dom_oi"].to_numpy(float),
        "all_contract_volume": df["gfex_total_volume"].to_numpy(float),
    }, index=dates)
    gfex_df = pd.DataFrame({
        "gfex_total_oi": df["gfex_total_oi"].to_numpy(float),
        "term_spread_dom_vs_far_chg5d": df["term_spread_dom_vs_far_chg5d"].to_numpy(float),
        "wbill_log_chg_5d": df["wbill_log_chg_5d"].to_numpy(float),
        "wbill_diff": df["wbill_diff"].to_numpy(float),
        "wbill_z20": df["wbill_z20"].to_numpy(float),
        "dom_oi_share": df["dom_oi_share"].to_numpy(float),
        "top20_net_long_ratio": df["top20_net_long_ratio"].to_numpy(float),
        "top20_net_ratio_chg_5d": df["top20_net_ratio_chg_5d"].to_numpy(float),
    }, index=dates)
    fx_s = pd.Series(df["usdcny_cfets"].to_numpy(float), index=dates)

    price = spot_s.to_numpy(float)
    log_p = np.log(price)
    s1_df, s2_df = features.build_rich_short_features(spot_s, fut_df, gfex_df, ind_s, lag_futures=0)
    ch = features.build_three_channel_features(spot_s, fut_df, lag_futures=0)
    sig_ewma = ch["meta"]["sigma_ewma"].to_numpy(float)

    X_slow = ch["slow"].to_numpy(float)
    oof_slow = np.full((n, H), 0.0)
    for b_s in range(60, n, data.REFIT_STEP):
        b_e = min(b_s + data.REFIT_STEP, n)
        tr = np.arange(0, max(0, b_s + 1 - H))
        if len(tr) >= 40:
            Y_tr = log_p[tr[:, None] + data.STEPS] - log_p[tr, None]
            oof_slow[b_s:b_e] = models.fit_stage1_slow_linear(X_slow[tr], Y_tr).predict(X_slow[b_s:b_e])

    s_ser = pd.Series(log_p, index=dates)
    f_ser = pd.Series(np.log(fut_df["target"].clip(lower=1e-6)), index=dates)
    vol20_s = s_ser.diff(1).fillna(0.0).rolling(20, min_periods=5).std().fillna(0.01).clip(lower=0.002).to_numpy(float)
    vol20_f = f_ser.diff(1).fillna(0.0).rolling(20, min_periods=5).std().fillna(0.015).clip(lower=0.002).to_numpy(float)
    vol_mix = 0.5 * vol20_s + 0.5 * vol20_f
    g_rank = np.array([float(np.mean(vol_mix[:i + 1] <= vol_mix[i])) for i in range(n)])

    vol_fast_s = causal_ewma_vol(log_p, halflife=8.0, prior=0.012)
    vol_fast_f = causal_ewma_vol(f_ser.ffill().to_numpy(float), halflife=8.0, prior=0.015)

    vol_mad4_s = causal_ewma_abs_vol(log_p, halflife=4.0, prior=0.012)
    net5_s = s_ser.diff(5).abs().fillna(0.0).to_numpy(float) / np.sqrt(5.0)
    net5_ewma = pd.Series(net5_s).ewm(halflife=5.0, min_periods=1).mean().to_numpy(float) * np.sqrt(np.pi / 2.0)
    vol_eff_daily = np.clip(0.55 * vol_mad4_s + 0.45 * net5_ewma, 0.002, None)

    act_f = fut_df["target"].to_numpy(float)[:, None]
    fut_matched = np.where(np.isfinite(fut_same) & (fut_same > 0), fut_same, act_f)
    basis_exact = np.log(np.clip(fut_matched, 1e-6, None) / price[:, None])

    fx_ret10 = np.log(fx_s.clip(lower=1e-6)).diff(10).fillna(0.0).to_numpy(float)
    X_struct = np.column_stack([
        gfex_df["wbill_z20"].fillna(0.0).to_numpy(float),
        gfex_df["term_spread_dom_vs_far_chg5d"].fillna(0.0).to_numpy(float),
        fx_ret10,
        gfex_df["top20_net_ratio_chg_5d"].fillna(0.0).to_numpy(float),
    ])
    X_full_t1 = np.column_stack([s1_df.to_numpy(float), s2_df.to_numpy(float), X_struct, basis_exact[:, [0, 2, 4, 9]]])

    ry = pd.Series(roll_yield_ann, index=dates)
    ry_z60 = ((ry - ry.rolling(60, min_periods=10).mean().fillna(0.0)) /
              ry.rolling(60, min_periods=10).std().fillna(0.1).clip(lower=0.05)).clip(-4.0, 4.0)
    tnf = pd.Series(near_far_spread, index=dates)
    tnf_z60 = ((tnf - tnf.rolling(60, min_periods=10).mean().fillna(0.0)) /
               tnf.rolling(60, min_periods=10).std().fillna(0.01).clip(lower=0.005)).clip(-4.0, 4.0)
    X_ts = np.nan_to_num(np.column_stack([ry.to_numpy(float), ry_z60.to_numpy(float), tnf.to_numpy(float), tnf_z60.to_numpy(float)]))

    fut_target = fut_df["target"].to_numpy(float)
    pb = compute_asymmetric_pullback_features(price, fut_target, vol20_s, g_rank)
    X_t1_compact = build_compact_stage1_features(s1_df, s2_df, basis_exact, gfex_df, price, fut_target)
    oof_slow3 = compute_causal_slow_trend_oof(price, dates, refit_step=data.REFIT_STEP)
    shock_signals = compute_shock_and_curve_signals(
        dates, price, fut_target,
        fut_df["all_contract_volume"].to_numpy(float),
        gfex_df["wbill_z20"].to_numpy(float),
        gfex_df["top20_net_ratio_chg_5d"].to_numpy(float),
    )

    return {
        "dates": dates,
        "price": price,
        "log_p": log_p,
        "fut_target": fut_target,
        "fut_matched": fut_matched,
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


def predict_si_unadapted() -> dict:
    """Direct zero-retuning generalization validation of unmodified DF-AMEF modelv1.0 on SI."""
    inp = load_si_validation_inputs()
    return predict_from_inputs(inp, start_idx=5, start_date=pd.Timestamp("2024-01-02"))
