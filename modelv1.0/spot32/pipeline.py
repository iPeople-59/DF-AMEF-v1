"""Spot 3.2 Pipeline (Revised per Complete Acceptance Specification):
- Calls unified engine.run_unified_predictions (identical to archive.py!).
- Compares all 5+2 core mid-horizon models sharing identical T+1:
  Raw_Matched_Futures_Hybrid (PRIMARY BASELINE), Hybrid_Simple (capped), FixedWeight_3.2 (static),
  SingleGate_3.2, SingleGate_Plus_ConfOnly, SingleGate_Plus_WashoutOnly, DualGate_3.2_Ext.
- Primary metric: T+2..T+10 Path MAE (L_t) with 20d (primary) & 40d (sensitivity) moving-block 95% CIs + DM-HLN.
- Exports per-origin loss differences, calendar revision audit, timing manifest, diagnostic breakdowns
  (T+1 chase switch, segment increments, causal volatility tertiles), and aligned post-cap OOS interval audit.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

from . import benchmarks, data, engine, evaluate, features, models


def moving_block_ci(
    diff: np.ndarray, origins: np.ndarray, block: int, draws: int = 2000, seed: int = 42,
) -> tuple[float, float]:
    """Resample trading/quote-session blocks, preserving missing origin slots."""
    if len(diff) < block:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = int(origins[-1] - origins[0]) + 1
    timeline = np.full(n, np.nan)
    timeline[origins - origins[0]] = diff
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(draws, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :n]
    sample = timeline[idx]
    counts = np.isfinite(sample).sum(axis=1)
    means = np.nansum(sample[counts > 0], axis=1) / counts[counts > 0]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _calendar_revision_audit(workspace_root: Path, ds: data.SpotSeriesDataset, eval_origins: np.ndarray) -> pd.DataFrame:
    """Compare weekday-only expiry with the exchange calendar on the same dated labels."""
    p_allc = workspace_root / "dataset/raw/gfex_lc_all_contracts_daily.csv"
    old_px, old_meta = data.build_exact_maturity_matched_futures(
        p_allc, ds.dates, ds.futures["target"],
        pd.bdate_range(ds.gfex_calendar[0], ds.gfex_calendar[-1]), ds.quote_calendar, ds.calendar_publications,
    )
    new_px = ds.matched_fut
    new_meta = ds.matched_meta
    act = ds.actual(eval_origins)

    diff_contract = (old_meta["contract"][eval_origins] != new_meta["contract"][eval_origins])
    diff_px = np.abs(old_px[eval_origins] - new_px[eval_origins]) > 1e-8
    fb_rate_new = float(new_meta["is_fallback"][eval_origins].mean() * 100.0)
    fb_rate_old = float(old_meta["is_fallback"][eval_origins].mean() * 100.0)

    old_t210 = float(np.mean(np.abs(old_px[eval_origins, 1:10] - act[:, 1:10])))
    new_t210 = float(np.mean(np.abs(new_px[eval_origins, 1:10] - act[:, 1:10])))
    return pd.DataFrame([{
        "series": ds.name,
        "origins": len(eval_origins),
        "contract_changed_pct": float(diff_contract.mean() * 100.0),
        "price_changed_pct": float(diff_px.mean() * 100.0),
        "old_fallback_pct": fb_rate_old,
        "new_fallback_pct": fb_rate_new,
        "old_raw_fut_t2_10_mae": old_t210,
        "new_raw_fut_t2_10_mae": new_t210,
        "mae_diff_new_minus_old": new_t210 - old_t210,
    }])


def run_for_series(workspace_root: Path, ds: data.SpotSeriesDataset, refit_step: int = data.REFIT_STEP):
    price = ds.price
    active_f = ds.futures["target"].to_numpy(dtype=float)
    ch = features.build_three_channel_features(ds.spot, ds.futures, lag_futures=0)
    sig_ewma_all = ch["meta"]["sigma_ewma"].to_numpy(dtype=float)
    s1_rich_df, s2_t0_df = features.build_rich_short_features(ds.spot, ds.futures, ds.gfex, ds.industrial, lag_futures=0)
    X_s1_rich = s1_rich_df.to_numpy(dtype=float)
    X_s2_t0 = s2_t0_df.to_numpy(dtype=float)
    X_joint_t0 = np.hstack([X_s1_rich, X_s2_t0])

    dev_idx0 = int(ds.dates.searchsorted(data.DEV_START_DATE))
    test_idx0 = int(ds.dates.searchsorted(data.TEST_START_DATE))
    end_idx = int(ds.dates.searchsorted(data.TEST_END_ORIGIN, side="right"))
    eval_origins = np.arange(dev_idx0, min(end_idx, len(price) - data.HORIZON), dtype=int)
    n_eval = len(eval_origins)

    actual_eval = ds.actual(eval_origins)
    complete_eval = np.isfinite(ds.observed_price[eval_origins]) & np.isfinite(actual_eval).all(axis=1)
    dev_period = (eval_origins + data.HORIZON) < test_idx0
    post_period = eval_origins >= test_idx0
    dev_strict_mask = dev_period & complete_eval
    post_mask = post_period & complete_eval
    all_nonoverlap_mask = dev_strict_mask | post_mask
    # Common qualified origins (zero fallback across T+2..T+10)
    no_fb_t210 = ~ds.matched_meta["is_fallback"][eval_origins, 1:10].any(axis=1)

    # Run canonical unified prediction engine (100% identical to archive.py!)
    uni = engine.run_unified_predictions(ds, eval_origins, refit_step=refit_step)

    levels_eval = price[eval_origins]
    fut_eval = active_f[eval_origins]

    # External benchmarks (for full paper comparison)
    pred_rel_24 = np.empty((n_eval, data.HORIZON), dtype=float)
    ext_price = {
        "RW": np.repeat(levels_eval[:, None], data.HORIZON, axis=1),
        "Pure_Active_Futures": np.repeat(fut_eval[:, None], data.HORIZON, axis=1),
        "Exact_Matched_Futures": ds.matched_fut[eval_origins].copy(),
        "ARIMA_Spot": np.empty((n_eval, data.HORIZON), dtype=float),
        "SVR_RBF_Spot": np.empty((n_eval, data.HORIZON), dtype=float),
        "Nonlinear_HGB_Spot": np.empty((n_eval, data.HORIZON), dtype=float),
        "Wang_PrefixVMD_NN": np.empty((n_eval, data.HORIZON), dtype=float),
        "Huang_SVMD_HLR_MinT": np.empty((n_eval, data.HORIZON), dtype=float),
    }
    asym_lam = np.zeros(data.HORIZON, dtype=float); asym_lam[0] = 0.25
    asym_thr = np.full(data.HORIZON, 0.05, dtype=float); asym_thr[0] = 0.01

    for b_start in range(0, n_eval, refit_step):
        b_end = min(b_start + refit_step, n_eval)
        b_orig = eval_origins[b_start:b_end]
        fit_stop = int(b_orig[0]) + 1
        tr_post = ds.complete_origins(ds.listing_idx + 5, fit_stop)
        tr_post = tr_post[np.isfinite(uni.oof_rich_rel[tr_post]).all(axis=1)]

        Y_tot_rel = ds.relative(tr_post)
        s1_tr_rel = uni.oof_rich_rel[tr_post]
        f_24 = models.fit_convex_linear_24(
            X_s2_t0[tr_post], Y_tot_rel - s1_tr_rel, lam_ridge=3.5, lam_smooth=2.0, lam_drift=6.0, horizon_power=0.75,
            asym_lambda=asym_lam, asym_thresholds=asym_thr, raw_total_rel=Y_tot_rel, base_rel_offset=s1_tr_rel, excess_kappa=0.5,
        )
        pred_rel_24[b_start:b_end] = uni.oof_rich_rel[b_orig] + f_24.predict(X_s2_t0[b_orig])
        ext_price["ARIMA_Spot"][b_start:b_end] = benchmarks.fit_predict_arima_block(price, fit_stop, b_orig)
        ext_price["SVR_RBF_Spot"][b_start:b_end] = benchmarks.fit_predict_svr_block(X_joint_t0, price, tr_post, b_orig)
        ext_price["Nonlinear_HGB_Spot"][b_start:b_end] = benchmarks.fit_predict_hgb_block(X_joint_t0, price, tr_post, b_orig)
        ext_price["Wang_PrefixVMD_NN"][b_start:b_end] = benchmarks.fit_predict_wang_block(price, fit_stop, b_orig)
        ext_price["Huang_SVMD_HLR_MinT"][b_start:b_end] = benchmarks.fit_predict_huang_block(price, fit_stop, b_orig)

    sig_ev = sig_ewma_all[eval_origins][:, None]
    cap = np.maximum(3.0 * sig_ev * np.sqrt(data.STEPS)[None, :], 0.12)
    ext_price["Spot24_AsymLoss"] = levels_eval[:, None] * (1.0 + cap * np.tanh(pred_rel_24 / cap))

    pred_price = {**uni.pred_price, **ext_price}
    model_order = list(engine.CORE_MODELS) + [
        "Exact_Matched_Futures", "Pure_Active_Futures", "RW",
        "Spot24_AsymLoss", "ARIMA_Spot", "SVR_RBF_Spot", "Nonlinear_HGB_Spot",
        "Wang_PrefixVMD_NN", "Huang_SVMD_HLR_MinT",
    ]
    pred_price = {k: pred_price[k] for k in model_order}

    # --- 1. Per-Origin Loss Export (for independent recomputation!) ---
    po_rows = []
    ref_raw_t210 = np.abs(pred_price["Raw_Matched_Futures_Hybrid"][:, 1:10] - actual_eval[:, 1:10]).mean(axis=1)
    for i in range(n_eval):
        sp = "dev_strict" if dev_period[i] else ("post" if post_period[i] else "gap_10d")
        row = {
            "series": ds.name,
            "origin_date": ds.dates[eval_origins[i]].strftime("%Y-%m-%d"),
            "split": sp,
            "complete_quote_path": bool(complete_eval[i]),
            "refit_origin_date": ds.dates[uni.refit_origin_idx[i]].strftime("%Y-%m-%d"),
            "no_fallback_t2_10": bool(no_fb_t210[i]),
            "spot_t0": float(levels_eval[i]),
            "g_vol": float(uni.g_vol[i]),
            "vol_20d": float(uni.vol_mix[i]),
            "contract_h10": str(ds.matched_meta["contract"][eval_origins[i], 9]),
            "ltd_h10": str(ds.matched_meta["ltd"][eval_origins[i], 9]),
            "target_date_h10": str(ds.matched_meta["target_date"][eval_origins[i], 9]),
        }
        for m in engine.CORE_MODELS:
            l_t = float(np.abs(pred_price[m][i, 1:10] - actual_eval[i, 1:10]).mean()) if complete_eval[i] else np.nan
            row[f"L_t2_10_{m}"] = l_t
            if m != "Raw_Matched_Futures_Hybrid":
                row[f"D_vs_RawFut_{m}"] = l_t - float(ref_raw_t210[i])
        po_rows.append(row)
    per_origin_df = pd.DataFrame(po_rows)

    # --- 2. Main Scorecard, Paired DM/CI Tests, and Aligned OOS Interval Audit ---
    windows = [
        ("dev_strict", dev_strict_mask),
        ("post", post_mask),
        ("post_no_fb", post_mask & no_fb_t210),
        ("all_nonoverlap", all_nonoverlap_mask),
    ]
    sc_rows, dm_rows, int_rows = [], [], []

    for w_name, mask in windows:
        act_w = actual_eval[mask]
        lvl_w = levels_eval[mask]
        for m_name, p_arr in pred_price.items():
            pw = p_arr[mask]
            ae = np.abs(pw - act_w)
            is_rw = (m_name == "RW")
            # Change from the midpoint to the endpoint of the same forecast path.
            seg_5_10 = float(np.abs((pw[:, 9] - pw[:, 4]) - (act_w[:, 9] - act_w[:, 4])).mean())
            amp10 = 0.0 if is_rw else float(100.0 * np.mean(np.abs(pw[:, 9] - lvl_w)) / max(np.mean(np.abs(act_w[:, 9] - lvl_w)), 1e-12))
            sc_rows.append({
                "series": ds.name, "window": w_name, "model": m_name, "origins": int(mask.sum()),
                "t1_mae": float(ae[:, 0].mean()),
                "t1_max_err": float(ae[:, 0].max()),
                "t2_10_mae": float(ae[:, 1:10].mean()),
                "path_10d_mae": float(ae[:, :10].mean()),
                "t5_mae": float(ae[:, 4].mean()),
                "t10_mae": float(ae[:, 9].mean()),
                "seg_5_10_mae": seg_5_10,
                "t5_hit_pct": 0.0 if is_rw else float(100.0 * np.mean(np.sign(pw[:, 4] - lvl_w) == np.sign(act_w[:, 4] - lvl_w))),
                "t10_hit_pct": 0.0 if is_rw else float(100.0 * np.mean(np.sign(pw[:, 9] - lvl_w) == np.sign(act_w[:, 9] - lvl_w))),
                "t10_amp_pct": amp10,
            })

        # Aligned post-cap rolling-OOS interval audit across ALL 7 core models
        for m_name in engine.CORE_MODELS:
            lo_w = uni.oos_p10[m_name][mask]
            hi_w = uni.oos_p90[m_name][mask]
            in_b = (act_w >= lo_w) & (act_w <= hi_w)
            int_rows.append({
                "series": ds.name, "window": w_name, "model": m_name, "origins": int(mask.sum()),
                "cov80_t1_pct": float(100.0 * in_b[:, 0].mean()),
                "cov80_t5_pct": float(100.0 * in_b[:, 4].mean()),
                "cov80_t10_pct": float(100.0 * in_b[:, 9].mean()),
                "joint10d_cov_pct": float(100.0 * in_b[:, :10].all(axis=1).mean()),
                "width_t10": float((hi_w[:, 9] - lo_w[:, 9]).mean()),
                "winkler_t5": float(models.winkler_score(act_w[:, 4], lo_w[:, 4], hi_w[:, 4]).mean()),
                "winkler_t10": float(models.winkler_score(act_w[:, 9], lo_w[:, 9], hi_w[:, 9]).mean()),
            })

        # Paired tests: ALL core candidates vs Raw_Matched_Futures_Hybrid (PRIMARY) & Hybrid_Simple & FixedWeight_3.2
        for cand_name in ("Hybrid_Simple", "FixedWeight_3.2", "SingleGate_3.2",
                          "SingleGate_Plus_ConfOnly", "SingleGate_Plus_WashoutOnly", "DualGate_3.2_Ext"):
            cand_ae = np.abs(pred_price[cand_name][mask] - act_w)
            for ref_name in ("Raw_Matched_Futures_Hybrid", "Hybrid_Simple", "FixedWeight_3.2", "RW"):
                if cand_name == ref_name:
                    continue
                ref_ae = np.abs(pred_price[ref_name][mask] - act_w)
                slices = [
                    ("T+1", cand_ae[:, 0], ref_ae[:, 0], 0),
                    ("T+2..10", cand_ae[:, 1:10].mean(axis=1), ref_ae[:, 1:10].mean(axis=1), 9),
                    ("path_10d", cand_ae[:, :10].mean(axis=1), ref_ae[:, :10].mean(axis=1), 9),
                    ("T+10", cand_ae[:, 9], ref_ae[:, 9], 9),
                ]
                for h_lbl, c1, r1, lag in slices:
                    _, dm_p = evaluate.diebold_mariano_hln(c1, r1, lag=lag)
                    diff = c1 - r1
                    ci20_l, ci20_h = moving_block_ci(diff, eval_origins[mask], block=20)
                    ci40_l, ci40_h = moving_block_ci(diff, eval_origins[mask], block=40)
                    cm, rm = float(c1.mean()), float(r1.mean())
                    dm_rows.append({
                        "series": ds.name, "window": w_name, "horizon": h_lbl,
                        "candidate": cand_name, "benchmark": ref_name,
                        "cand_mae": cm, "ref_mae": rm, "mae_diff": float(diff.mean()),
                        "mae_improve_pct": 100.0 * (rm - cm) / max(rm, 1e-12),
                        "dm_hln_l1_p": dm_p,
                        "ci20_lo": ci20_l, "ci20_hi": ci20_h,
                        "ci40_lo": ci40_l, "ci40_hi": ci40_h,
                    })

    # --- 3. Diagnostic Breakdowns: T+1 Chase Switch + Pre-defined Causal Volatility Tertiles ---
    diag_rows = []
    # (a) T+1 chase-penalty switch (lam_chase=0.25 vs 0.0)
    for w_name, mask in [("dev_strict", dev_strict_mask), ("post", post_mask)]:
        e_with = np.abs(pred_price["SingleGate_3.2"][mask, 0] - actual_eval[mask, 0])
        e_no = np.abs(uni.t1_no_chase_price[mask] - actual_eval[mask, 0])
        ci20_l, ci20_h = moving_block_ci(e_with - e_no, eval_origins[mask], block=20)
        diag_rows.append({
            "series": ds.name, "check": "T1_chase_penalty_switch", "subgroup": w_name, "origins": int(mask.sum()),
            "metric_cand": float(e_with.mean()), "metric_ref": float(e_no.mean()),
            "diff": float((e_with - e_no).mean()), "ci20_lo": ci20_l, "ci20_hi": ci20_h,
        })
    # (b) Causal volatility state stratification (thresholds fixed strictly on DEV_STRICT 50th/80th percentiles!)
    v_dev = uni.vol_mix[dev_strict_mask]
    q50, q80 = float(np.quantile(v_dev, 0.50)), float(np.quantile(v_dev, 0.80))
    for w_name, base_m in [("dev_strict", dev_strict_mask), ("post", post_mask), ("all_nonoverlap", all_nonoverlap_mask)]:
        for grp_lbl, g_m in [
            (f"low_vol(<={q50:.4f})", base_m & (uni.vol_mix <= q50)),
            (f"mid_vol({q50:.4f}-{q80:.4f})", base_m & (uni.vol_mix > q50) & (uni.vol_mix <= q80)),
            (f"high_vol(>{q80:.4f})", base_m & (uni.vol_mix > q80)),
        ]:
            if g_m.sum() < 10:
                continue
            c_l = np.abs(pred_price["SingleGate_3.2"][g_m, 1:10] - actual_eval[g_m, 1:10]).mean(axis=1)
            r_l = np.abs(pred_price["Raw_Matched_Futures_Hybrid"][g_m, 1:10] - actual_eval[g_m, 1:10]).mean(axis=1)
            ci20_l, ci20_h = moving_block_ci(c_l - r_l, eval_origins[g_m], block=min(20, max(5, int(g_m.sum() // 3))))
            diag_rows.append({
                "series": ds.name, "check": f"vol_strat_{w_name}", "subgroup": grp_lbl, "origins": int(g_m.sum()),
                "metric_cand": float(c_l.mean()), "metric_ref": float(r_l.mean()),
                "diff": float((c_l - r_l).mean()), "ci20_lo": ci20_l, "ci20_hi": ci20_h,
            })

    cal_diff_df = _calendar_revision_audit(workspace_root, ds, eval_origins[complete_eval])
    return (
        pd.DataFrame(sc_rows), pd.DataFrame(dm_rows), pd.DataFrame(int_rows),
        per_origin_df, cal_diff_df, pd.DataFrame(diag_rows), uni.fixed_weight_dev,
    )


def run(workspace_root: Path, output_dir: Path):
    datasets = data.load_spot_datasets(workspace_root)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_sc, all_dm, all_in, all_po, all_cal, all_dg = [], [], [], [], [], []
    fw_map = {}
    for key, ds in datasets.items():
        print(f"正在运行 Spot 3.2 统一引擎严审回测：{ds.name}...", flush=True)
        sc, dm, iv, po, cal, dg, fw = run_for_series(workspace_root, ds)
        all_sc.append(sc); all_dm.append(dm); all_in.append(iv)
        all_po.append(po); all_cal.append(cal); all_dg.append(dg)
        fw_map[ds.name] = fw

    with TemporaryDirectory(prefix=".spot32-", dir=output_dir) as tmp:
        dev = Path(tmp) / "development"
        dev.mkdir()
        pd.concat(all_sc, ignore_index=True).to_csv(dev / "scorecard_h10.csv", index=False)
        pd.concat(all_dm, ignore_index=True).to_csv(dev / "dm_and_ci_tests_h10.csv", index=False)
        pd.concat(all_in, ignore_index=True).to_csv(dev / "oos_interval_audit.csv", index=False)
        pd.concat(all_po, ignore_index=True).to_csv(dev / "per_origin_losses_h10.csv", index=False)
        pd.concat(all_cal, ignore_index=True).to_csv(dev / "calendar_revision_diff.csv", index=False)
        pd.concat(all_dg, ignore_index=True).to_csv(dev / "diagnostic_breakdown.csv", index=False)
        data.build_data_timing_manifest().to_csv(dev / "data_timing_manifest.csv", index=False)
        (dev / "protocol.json").write_text(json.dumps({
            "version": data.PROTOCOL_VERSION,
            "code_fingerprint": engine.code_fingerprint(),
            "horizon": data.HORIZON,
            "refit_step": data.REFIT_STEP,
            "cutoff_time_cst": data.CUTOFF_TIME_CST,
            "primary_series": "SR155393027_Long2019",
            "robustness_series": "Y0540244_Hist2022",
            "primary_metric": "T+2..T+10 Path MAE (1/9 sum |pred - actual|)",
            "primary_baseline": "Raw_Matched_Futures_Hybrid (unified T+1 + raw exact-calendar matched futures)",
            "primary_ci": "20-day moving-block bootstrap 95% CI (40-day sensitivity)",
            "practical_equivalence_delta_wan": 0.01,
            "gfex_expiry_rule": "announced_10th_exchange_session >= series_target_date (OI>=1000, close else settle)",
            "quote_calendar": "shared GFEX trading sessions for Longzhong and Wind",
            "missing_labels": "unreported quote remains missing; require a complete 10-step path for the common scorecard",
            "split_rule": "dev_strict: T+10 precedes the historical post cutoff; post: origin at or after cutoff",
            "fixed_weight_dev_strict": fw_map,
            "customs_hs25309099_removed": True,
            "interval_calibration": "aligned_post_cap_rolling_oos_volatility_normalized_quantiles",
            "data_hashes": next(iter(datasets.values())).hashes,
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        target = output_dir / "development" / data.PROTOCOL_VERSION.partition("-")[0]
        target.mkdir(parents=True, exist_ok=True)
        for f in dev.iterdir():
            f.replace(target / f.name)
    print("Spot 3.2 统一引擎严审回测完成！")
