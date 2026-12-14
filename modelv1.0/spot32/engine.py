"""Unified Prediction Engine for Spot 3.2:
Shared by BOTH historical backtest (pipeline.py) AND prospective daily archive (archive.py).
Guarantees bit-for-bit identical Stage-1 rolling OOS predictions, Stage-2 20-day refit schedules,
label maturity filtering, capping, and aligned post-cap rolling-OOS [P10, P90] intervals.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import numpy as np
import pandas as pd

from . import data, features, models


CORE_MODELS = (
    "Raw_Matched_Futures_Hybrid",   # Primary baseline: T+1_3.2 + raw exact matched futures (NO tanh cap)
    "Hybrid_Simple",                # Capped futures baseline: T+1_3.2 + tanh-capped futures
    "FixedWeight_3.2",              # Static outer weight w_bar (pre-selected on DEV_STRICT)
    "SingleGate_3.2",               # Parsimonious candidate: volatility gate g_t
    "SingleGate_Plus_ConfOnly",     # Component ablation: g_t + confidence gate c_t (washout OFF)
    "SingleGate_Plus_WashoutOnly",  # Component ablation: g_t + washout filter (c_t OFF)
    "DualGate_3.2_Ext",             # Full dual-gate extension: g_t + c_t + washout filter
)


def code_fingerprint() -> str:
    pkg_dir = Path(__file__).resolve().parent
    h = sha256()
    for name in ("data.py", "features.py", "models.py", "engine.py"):
        h.update((pkg_dir / name).read_bytes())
    return h.hexdigest()[:16]


def compute_stage1_rolling_oof(
    ds: data.SpotSeriesDataset,
    X_s1: np.ndarray,
    *,
    use_logret: bool,
    refit_step: int = data.REFIT_STEP,
) -> np.ndarray:
    """Strictly causal rolling OOS predictions for Stage-1 from listing_idx through the very last date (len(price))."""
    price = ds.price
    log_p = np.log(price)
    n_total = len(price)
    oof = np.full((n_total, data.HORIZON), np.nan, dtype=float)
    eval_start = ds.listing_idx

    for b_start in range(eval_start, n_total, refit_step):
        b_end = min(b_start + refit_step, n_total)
        fit_stop = b_start + 1  # only matured labels with origin + H < fit_stop
        tr = ds.complete_origins(0, fit_stop)
        if len(tr) < 40:
            oof[b_start:b_end] = 0.0
            continue
        if use_logret:
            Y_tr = log_p[tr[:, None] + data.STEPS] - log_p[tr, None]
            fit = models.fit_stage1_slow_linear(X_s1[tr], Y_tr)
        else:
            Y_tr = ds.relative(tr)
            fit = models.fit_convex_linear_24(X_s1[tr], Y_tr, lam_ridge=2.5, lam_smooth=1.5, lam_drift=4.0, horizon_power=0.5)
        oof[b_start:b_end] = fit.predict(X_s1[b_start:b_end])
    return oof


@dataclass
class UnifiedForecastOutput:
    origins: np.ndarray                      # (n_orig,) date indices
    refit_origin_idx: np.ndarray             # (n_orig,) exact Stage-2 refit origin index per origin
    pred_price: dict[str, np.ndarray]        # model -> (n_orig, H) final published point forecasts
    pred_log_pub: dict[str, np.ndarray]      # model -> (n_orig, H) log(pred_price / spot_t0)
    oos_p10: dict[str, np.ndarray]           # model -> (n_orig, H) aligned post-cap OOS P10 price
    oos_p90: dict[str, np.ndarray]           # model -> (n_orig, H) aligned post-cap OOS P90 price
    g_vol: np.ndarray                        # (n_orig,)
    c_conf: np.ndarray                       # (n_orig,)
    w_wash: np.ndarray                       # (n_orig,)
    vol_mix: np.ndarray                      # (n_orig,)
    fixed_weight_dev: float                  # pre-selected static outer weight on DEV_STRICT
    t1_no_chase_price: np.ndarray            # (n_orig,) T+1 ablation with lam_chase=0.0
    oof_slow_log: np.ndarray                 # full-length Stage-1 slow OOF (reused by pipeline benchmarks)
    oof_rich_rel: np.ndarray                 # full-length Stage-1 rich OOF


def _fit_block_core(
    ds: data.SpotSeriesDataset,
    fit_stop: int,
    b_orig: np.ndarray,
    log_p: np.ndarray,
    basis_exact: np.ndarray,
    basis_exact_filt: np.ndarray,
    X_s2_t0: np.ndarray,
    X_st4_clean: np.ndarray,
    d_spot_all: np.ndarray,
    oof_slow_log: np.ndarray,
    oof_rich_rel: np.ndarray,
    g_vol: np.ndarray,
    c_conf: np.ndarray,
    fixed_w: float,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fit Stage-2 models strictly using data matured before fit_stop, predict on b_orig."""
    tr_post = ds.complete_origins(ds.listing_idx + 5, fit_stop)
    tr_post = tr_post[
        np.isfinite(oof_slow_log[tr_post]).all(axis=1)
        & np.isfinite(oof_rich_rel[tr_post]).all(axis=1)
        & np.isfinite(basis_exact[tr_post]).all(axis=1)
    ]

    tr_t1 = ds.complete_origins(ds.listing_idx + 5, fit_stop, horizon=1)
    tr_t1 = tr_t1[np.isfinite(oof_rich_rel[tr_t1, 0]) & np.isfinite(X_s2_t0[tr_t1]).all(axis=1)]
    y_t1_log = log_p[tr_t1 + 1] - log_p[tr_t1]
    s1_t1_log = np.log1p(np.clip(oof_rich_rel[tr_t1, 0], -0.4, 0.4))
    s1_ev_t1_log = np.log1p(np.clip(oof_rich_rel[b_orig, 0], -0.4, 0.4))

    f_t1 = models.fit_t1_linear(
        X_s2_t0[tr_t1], y_t1_log, s1_t1_log, d_spot_all[tr_t1],
        lam_ridge=1.2, lam_drift=2.0, lam_asym=0.25, lam_chase=0.25,
    )
    p1_ev = s1_ev_t1_log + f_t1.predict(X_s2_t0[b_orig])[:, 0]

    # T+1 chase-penalty switch ablation (lam_chase=0.0, identical training set & features)
    f_t1_nc = models.fit_t1_linear(
        X_s2_t0[tr_t1], y_t1_log, s1_t1_log, d_spot_all[tr_t1],
        lam_ridge=1.2, lam_drift=2.0, lam_asym=0.25, lam_chase=0.0,
    )
    p1_nc_ev = s1_ev_t1_log + f_t1_nc.predict(X_s2_t0[b_orig])[:, 0]

    Y_long_log = log_p[tr_post[:, None] + data.STEPS[1:]] - log_p[tr_post, None]
    fit_4f = models.fit_data_driven_ecm_30(
        basis_exact[tr_post, 1:], Y_long_log,
        X_struct=X_st4_clean[tr_post], slow_oof=oof_slow_log[tr_post, 1:],
        lam_alpha_smooth=0.05, lam_struct_ridge=2.5, lam_struct_smooth=1.2, lam_drift=4.0,
    )
    calm_ev = fit_4f.predict(basis_exact[b_orig, 1:], X_st4_clean[b_orig], oof_slow_log[b_orig, 1:])

    b_raw = basis_exact[b_orig, 1:]
    b_flt = basis_exact_filt[b_orig]
    gv = g_vol[b_orig]
    cc = c_conf[b_orig]

    out_log = {
        "Raw_Matched_Futures_Hybrid": np.column_stack([p1_ev, b_raw]),
        "Hybrid_Simple": np.column_stack([p1_ev, b_raw]),
        "FixedWeight_3.2": np.column_stack([p1_ev, (1.0 - fixed_w) * calm_ev + fixed_w * b_raw]),
        "SingleGate_3.2": np.column_stack([p1_ev, models.apply_dual_gate_forecast(calm_ev, b_raw, gv, cc, amp=0.0, contract=0.0)]),
        "SingleGate_Plus_ConfOnly": np.column_stack([p1_ev, models.apply_dual_gate_forecast(calm_ev, b_raw, gv, cc, amp=0.50, contract=0.15)]),
        "SingleGate_Plus_WashoutOnly": np.column_stack([p1_ev, models.apply_dual_gate_forecast(calm_ev, b_flt, gv, cc, amp=0.0, contract=0.0)]),
        "DualGate_3.2_Ext": np.column_stack([p1_ev, models.apply_dual_gate_forecast(calm_ev, b_flt, gv, cc, amp=0.50, contract=0.15)]),
    }
    return out_log, p1_nc_ev


def _calibrate_aligned_oos_bands(
    pred_log_pub: np.ndarray,    # (n_all, H) post-cap published log-return predictions
    origins_all: np.ndarray,     # (n_all,) date indices
    price: np.ndarray,           # full spot price array
    vol_all: np.ndarray,         # (n_all,) realized 20d vol
    warm_res_z: np.ndarray,      # (n_warm, H) pre-DEV OOS residuals
    *,
    alpha: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling-OOS [P10, P90] intervals aligned to FINAL published (post-cap) point forecasts.
    Works seamlessly even when recent origins have not yet matured (prospective mode!).
    """
    n_all, H = pred_log_pub.shape
    n_price = len(price)
    log_p = np.log(price)
    # Compute realized log returns where matured, NaN where not yet matured
    z_eval = np.full((n_all, H), np.nan, dtype=float)
    for i in range(n_all):
        oi = int(origins_all[i])
        vi = max(float(vol_all[i]), 1e-4)
        for h_idx in range(H):
            ti = oi + h_idx + 1
            if ti < n_price and np.isfinite(price[oi]) and np.isfinite(price[ti]):
                z_eval[i, h_idx] = ((log_p[ti] - log_p[oi]) - pred_log_pub[i, h_idx]) / vi

    lo = np.zeros((n_all, H), dtype=float)
    hi = np.zeros((n_all, H), dtype=float)
    q_lo, q_hi = alpha / 2.0, 1.0 - alpha / 2.0

    for i in range(n_all):
        cur_idx = int(origins_all[i])
        v_i = max(float(vol_all[i]), 1e-4)
        for h_idx in range(H):
            h = h_idx + 1
            matured = np.flatnonzero(origins_all[:i] + h <= cur_idx)
            matured = matured[np.isfinite(z_eval[matured, h_idx])]
            if len(matured) >= 40:
                pool = z_eval[matured, h_idx]
            else:
                pool = np.concatenate([warm_res_z[:, h_idx], z_eval[matured, h_idx]]) if len(matured) > 0 else warm_res_z[:, h_idx]
            lo[i, h_idx] = pred_log_pub[i, h_idx] + float(np.nanquantile(pool, q_lo)) * v_i
            hi[i, h_idx] = pred_log_pub[i, h_idx] + float(np.nanquantile(pool, q_hi)) * v_i
    return lo, hi


def run_unified_predictions(
    ds: data.SpotSeriesDataset,
    target_origins: np.ndarray | None = None,
    *,
    refit_step: int = data.REFIT_STEP,
) -> UnifiedForecastOutput:
    """Single canonical prediction entrypoint for BOTH historical backtest and daily prospective archiving.
    Always runs the exact 20-day refit schedule anchored at DEV_START_DATE through max(target_origins)
    so that any origin gets the BIT-FOR-BIT identical refit date, Stage-1 OOF, Stage-2 weights, and OOS intervals
    whether called from pipeline.py or archive.py!
    """
    ch = features.build_three_channel_features(ds.spot, ds.futures, lag_futures=0)
    X_slow = ch["slow"].to_numpy(dtype=float)
    d_spot_all = ch["meta"]["d_spot_1d"].to_numpy(dtype=float)
    sig_ewma_all = ch["meta"]["sigma_ewma"].to_numpy(dtype=float)
    s1_rich_df, s2_t0_df = features.build_rich_short_features(ds.spot, ds.futures, ds.gfex, ds.industrial, lag_futures=0)
    X_s1_rich = s1_rich_df.to_numpy(dtype=float)
    X_s2_t0 = s2_t0_df.to_numpy(dtype=float)

    price = ds.price
    log_p = np.log(price)
    basis_active = np.log(ds.futures["target"].to_numpy(dtype=float) / price)
    basis_exact = np.log(np.clip(ds.matched_fut, 1e-6, None) / price[:, None])

    g_vol, vol_mix = features.compute_causal_regime_gate(ds.spot, ds.futures["target"], listing_idx=ds.listing_idx)
    c_conf = features.compute_causal_confidence(basis_active, ds.futures["target"])
    w_wash = features.compute_counter_trend_washout_gate(ds.spot, ds.futures["target"])
    X_st4_clean = features.build_four_factor_clean_struct(ds.gfex, ds.fx, g_vol)

    fmat_ema5 = pd.DataFrame(ds.matched_fut, index=ds.dates).ewm(span=5, adjust=False).mean().to_numpy(dtype=float)
    basis_exact_ema5 = np.log(np.clip(fmat_ema5, 1e-6, None) / price[:, None])
    h_ramp = np.clip((np.arange(2, data.HORIZON + 1, dtype=float) - 5.0) / 10.0, 0.0, 1.0)[None, :]
    basis_exact_filt = (1.0 - w_wash[:, None] * h_ramp) * basis_exact[:, 1:] + (w_wash[:, None] * h_ramp) * basis_exact_ema5[:, 1:]

    # Canonical Stage-1 rolling OOS (identical for backtest & archive!)
    oof_slow_log = compute_stage1_rolling_oof(ds, X_slow, use_logret=True, refit_step=refit_step)
    oof_rich_rel = compute_stage1_rolling_oof(ds, X_s1_rich, use_logret=False, refit_step=refit_step)

    dev_idx0 = int(ds.dates.searchsorted(data.DEV_START_DATE))
    test_idx0 = int(ds.dates.searchsorted(data.TEST_START_DATE))
    max_orig = int(np.max(target_origins)) if target_origins is not None else len(price) - 1
    full_origins = np.arange(dev_idx0, max_orig + 1, dtype=int)
    n_full = len(full_origins)

    # Step 1: Select the static outer weight using only ten-day paths that mature before TEST_START_DATE.
    # independent of target_origins so backtest and single-origin archive always share the exact same frozen w_bar!
    dev_strict_origins = np.arange(dev_idx0, test_idx0 - data.HORIZON, dtype=int)
    calm_dev = np.zeros((len(dev_strict_origins), data.HORIZON - 1), dtype=float)
    for b_start in range(0, len(dev_strict_origins), refit_step):
        b_end = min(b_start + refit_step, len(dev_strict_origins))
        b_orig = dev_strict_origins[b_start:b_end]
        fit_stop = int(b_orig[0]) + 1
        tr_post = ds.complete_origins(ds.listing_idx + 5, fit_stop)
        tr_post = tr_post[np.isfinite(oof_slow_log[tr_post]).all(axis=1) & np.isfinite(basis_exact[tr_post]).all(axis=1)]
        Y_long = log_p[tr_post[:, None] + data.STEPS[1:]] - log_p[tr_post, None]
        fit_4f = models.fit_data_driven_ecm_30(
            basis_exact[tr_post, 1:], Y_long,
            X_struct=X_st4_clean[tr_post], slow_oof=oof_slow_log[tr_post, 1:],
            lam_alpha_smooth=0.05, lam_struct_ridge=2.5, lam_struct_smooth=1.2, lam_drift=4.0,
        )
        calm_dev[b_start:b_end] = fit_4f.predict(basis_exact[b_orig, 1:], X_st4_clean[b_orig], oof_slow_log[b_orig, 1:])

    sig_dev = sig_ewma_all[dev_strict_origins][:, None]
    cap_dev = np.maximum(3.0 * sig_dev * np.sqrt(data.STEPS[1:])[None, :], 0.12)
    act_dev_long = ds.actual(dev_strict_origins)[:, 1:]
    lvl_dev = price[dev_strict_origins, None]
    b_dev_long = basis_exact[dev_strict_origins, 1:]
    valid_dev = (
        np.isfinite(ds.observed_price[dev_strict_origins])
        & np.isfinite(act_dev_long).all(axis=1)
        & np.isfinite(b_dev_long).all(axis=1)
    )
    best_w, best_mae = 0.0, np.inf
    if valid_dev.any():
        for w_cand in np.linspace(0.0, 1.0, 21):
            mix_log = (1.0 - w_cand) * calm_dev + w_cand * b_dev_long
            px_long = lvl_dev * np.exp(cap_dev * np.tanh(mix_log / cap_dev))
            mae_c = float(np.mean(np.abs(px_long[valid_dev] - act_dev_long[valid_dev])))
            if mae_c < best_mae:
                best_mae, best_w = mae_c, float(w_cand)

    # Step 2: Run canonical 20-day refit schedule across full_origins
    raw_log = {m: np.zeros((n_full, data.HORIZON), dtype=float) for m in CORE_MODELS}
    t1_nc_log = np.zeros(n_full, dtype=float)
    refit_idx_arr = np.zeros(n_full, dtype=int)

    for b_start in range(0, n_full, refit_step):
        b_end = min(b_start + refit_step, n_full)
        b_orig = full_origins[b_start:b_end]
        fit_stop = int(b_orig[0]) + 1
        refit_idx_arr[b_start:b_end] = int(b_orig[0])

        blk_log, blk_nc = _fit_block_core(
            ds, fit_stop, b_orig, log_p, basis_exact, basis_exact_filt,
            X_s2_t0, X_st4_clean, d_spot_all, oof_slow_log, oof_rich_rel, g_vol, c_conf, best_w,
        )
        for m in CORE_MODELS:
            raw_log[m][b_start:b_end] = blk_log[m]
        t1_nc_log[b_start:b_end] = blk_nc

    # Step 3: Publish point prices. The raw benchmark uses matched futures after T+1.
    lvl_full = price[full_origins]
    sig_full = sig_ewma_all[full_origins][:, None]
    cap_full = np.maximum(3.0 * sig_full * np.sqrt(data.STEPS)[None, :], 0.12)

    pred_price_full, pred_log_pub_full = {}, {}
    for m in CORE_MODELS:
        v = raw_log[m]
        if m == "Raw_Matched_Futures_Hybrid":
            # Share the capped T+1 forecast and publish exact matched futures for the remaining steps.
            v_pub = v.copy()
            v_pub[:, 0] = cap_full[:, 0] * np.tanh(v[:, 0] / cap_full[:, 0])
            px = lvl_full[:, None] * np.exp(v_pub)
            px[:, 1:] = ds.matched_fut[full_origins, 1:]
            pred_price_full[m] = px
            pred_log_pub_full[m] = np.log(px / lvl_full[:, None])
        else:
            v_pub = cap_full * np.tanh(v / cap_full)
            pred_log_pub_full[m] = v_pub
            pred_price_full[m] = lvl_full[:, None] * np.exp(v_pub)

    t1_nc_px_full = lvl_full * np.exp(cap_full[:, 0] * np.tanh(t1_nc_log / cap_full[:, 0]))

    # Step 4: Aligned strict rolling-OOS [P10, P90] intervals from FINAL published predictions
    warm_orig = ds.complete_origins(ds.listing_idx + 5, dev_idx0)
    warm_act_log = np.log(ds.actual(warm_orig) / price[warm_orig, None])
    warm_res_z = (warm_act_log - basis_exact[warm_orig]) / np.clip(vol_mix[warm_orig, None], 1e-4, None)

    p10_full, p90_full = {}, {}
    for m in CORE_MODELS:
        lo_l, hi_l = _calibrate_aligned_oos_bands(
            pred_log_pub_full[m], full_origins, ds.observed_price, vol_mix[full_origins], warm_res_z
        )
        p10_full[m] = lvl_full[:, None] * np.exp(np.clip(lo_l, -0.6, 0.6))
        p90_full[m] = lvl_full[:, None] * np.exp(np.clip(hi_l, -0.6, 0.6))

    # Slice to requested target_origins
    if target_origins is None:
        sel = np.arange(n_full, dtype=int)
    else:
        pos_map = {int(o): idx for idx, o in enumerate(full_origins)}
        sel = np.array([pos_map[int(o)] for o in target_origins], dtype=int)

    return UnifiedForecastOutput(
        origins=full_origins[sel],
        refit_origin_idx=refit_idx_arr[sel],
        pred_price={m: pred_price_full[m][sel] for m in CORE_MODELS},
        pred_log_pub={m: pred_log_pub_full[m][sel] for m in CORE_MODELS},
        oos_p10={m: p10_full[m][sel] for m in CORE_MODELS},
        oos_p90={m: p90_full[m][sel] for m in CORE_MODELS},
        g_vol=g_vol[full_origins[sel]],
        c_conf=c_conf[full_origins[sel]],
        w_wash=w_wash[full_origins[sel]],
        vol_mix=vol_mix[full_origins[sel]],
        fixed_weight_dev=best_w,
        t1_no_chase_price=t1_nc_px_full[sel],
        oof_slow_log=oof_slow_log,
        oof_rich_rel=oof_rich_rel,
    )
