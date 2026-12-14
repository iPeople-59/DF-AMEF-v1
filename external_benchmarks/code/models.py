"""Independent rewrite of the old benchmark data interfaces.
Original external estimators and probability adapters are reused.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import warnings
from sklearn.exceptions import ConvergenceWarning
import sys
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.svm import SVR

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "代码工程"))
from run_frozen_benchmark_and_ablation import (
    ALL_STEPS, SHORT_IDX, LATE_IDX, LATE_STEPS, QS_QUANTILE, cu, data, features,
    build_tvecm_features, build_dlinear_features, build_revin_features,
    fit_predict_chrono_mlp, gaussian_params_to_probs6, quantile_grid_to_probs6,
    run_conformal_pid_futures, run_causal_vmd_gbdt,
)
from pool import eligible, kernel_inputs, pid_input


def fit_core(inp: dict, candidates: np.ndarray, full_origins: np.ndarray, tr_start_idx: int):
    """Refit the eight established estimators using only independent raw inputs."""
    price = inp["price"]
    log_p = inp["log_p"]
    n_o = len(full_origins)
    H = data.HORIZON
    warnings.filterwarnings("ignore",category=ConvergenceWarning)
    warnings.filterwarnings("ignore",message="Degrees of freedom <= 0")
    warnings.filterwarnings("ignore",message="All-NaN slice encountered")
    X_tvecm = build_tvecm_features(inp)
    X_dlin = build_dlinear_features(inp)
    X_revin, revin_sd = build_revin_features(inp)

    vol60 = pd.Series(log_p).diff(1).rolling(60, min_periods=10).std().fillna(0.012).clip(lower=0.004).to_numpy(float)
    sigma60_late = vol60[full_origins, None] * np.sqrt(LATE_STEPS[None, :])

    drifts = {k: np.zeros((n_o, H), dtype=float) for k in ["TV_ECM", "Distributional_GBDT", "DLinear", "RevIN_MLP", "Evo_SVR"]}
    dist_log_sig = np.log(np.maximum(vol60[full_origins, None] * np.sqrt(ALL_STEPS[None, :]), 0.005))
    q_preds = np.zeros((n_o, H, len(QS_QUANTILE)), dtype=float)

    evo_grid = [
        (0.5, "scale", 0.005),
        (1.0, "scale", 0.01),
        (3.0, "scale", 0.01),
        (1.0, 0.05, 0.02),
        (5.0, 0.02, 0.005),
    ]

    t_start = time.time()
    for b_s in range(0, n_o, data.REFIT_STEP):
        b_e = min(b_s + data.REFIT_STEP, n_o)
        b_orig = full_origins[b_s:b_e]
        fit_stop = int(b_orig[0]) + 1
        tr = np.arange(tr_start_idx, max(tr_start_idx, fit_stop - H))
        if len(tr) < 40:
            continue

        Y_tr = log_p[tr[:, None] + ALL_STEPS] - log_p[tr, None]
        raw_tr, raw_ev = candidates[tr], candidates[b_orig]
        columns = eligible(raw_tr)
        X_tr, X_ev = raw_tr[:, columns], raw_ev[:, columns]

        # TV-ECM exponential weights (hl=30d)
        ages_tv = (len(tr) - 1) - np.arange(len(tr), dtype=float)
        sw_tv = np.exp(-np.log(2.0) * ages_tv / 30.0)
        sc_tv = features.RobustScaling.fit(X_tvecm[tr])
        Xt_tr, Xt_ev = sc_tv.transform(X_tvecm[tr]), sc_tv.transform(X_tvecm[b_orig])

        # DLinear
        sc_dl = features.RobustScaling.fit(X_dlin[tr])
        Xd_tr, Xd_ev = sc_dl.transform(X_dlin[tr]), sc_dl.transform(X_dlin[b_orig])

        # RevIN-MLP
        Xr_tr, Xr_ev = X_revin[tr], X_revin[b_orig]
        drifts["RevIN_MLP"][b_s:b_e, SHORT_IDX] = fit_predict_chrono_mlp(Xr_tr, Y_tr[:, SHORT_IDX], Xr_ev, seed=42)
        drifts["RevIN_MLP"][b_s:b_e, LATE_IDX] = fit_predict_chrono_mlp(Xr_tr, Y_tr[:, LATE_IDX], Xr_ev, seed=42)

        # Chronological split inside block for Distributional GBDT OOF residuals & Evo-SVR tuning
        val_n = max(12, int(round(0.20 * len(tr))))
        sp = len(tr) - val_n

        for j in range(H):
            y = Y_tr[:, j]
            # 1. TV-ECM
            drifts["TV_ECM"][b_s:b_e, j] = RidgeCV(alphas=cu.ALPHAS_GRID).fit(Xt_tr, y, sample_weight=sw_tv).predict(Xt_ev)

            # 3. Distributional GBDT (mean + heteroscedastic OOF residual log-scale)
            mu_fit = HistGradientBoostingRegressor(
                max_iter=50, max_depth=3, learning_rate=0.05, min_samples_leaf=15, l2_regularization=2.0, random_state=42
            ).fit(X_tr, y)
            drifts["Distributional_GBDT"][b_s:b_e, j] = mu_fit.predict(X_ev)
            # Get clean time-split OOF residuals for scale tree using expanding 3-fold blocked split
            res_log_list, idx_res_list = [], []
            if len(tr) >= 60:
                tscv = TimeSeriesSplit(n_splits=3, gap=int(ALL_STEPS[j]))
                for itr, iva in tscv.split(X_tr):
                    if len(itr) >= 20 and len(iva) >= 4:
                        p_va = HistGradientBoostingRegressor(
                            max_iter=40, max_depth=3, learning_rate=0.05, min_samples_leaf=10, l2_regularization=2.0, random_state=42
                        ).fit(X_tr[itr], y[itr]).predict(X_tr[iva])
                        res_log_list.append(np.log(np.abs(y[iva] - p_va) + 1e-4))
                        idx_res_list.append(iva)
            if res_log_list:
                idx_r = np.concatenate(idx_res_list)
                y_sig = np.concatenate(res_log_list)
                sig_fit = HistGradientBoostingRegressor(
                    max_iter=35, max_depth=2, learning_rate=0.05, min_samples_leaf=12, l2_regularization=3.0, random_state=42
                ).fit(X_tr[idx_r], y_sig)
                dist_log_sig[b_s:b_e, j] = sig_fit.predict(X_ev)

            # 4. CQR-GBDT (9 quantiles)
            for qi, q_val in enumerate(QS_QUANTILE):
                q_preds[b_s:b_e, j, qi] = HistGradientBoostingRegressor(
                    loss="quantile", quantile=float(q_val), max_iter=40, max_depth=3,
                    learning_rate=0.08, min_samples_leaf=15, l2_regularization=2.0, random_state=42,
                ).fit(X_tr, y).predict(X_ev)

            # 5. DLinear
            drifts["DLinear"][b_s:b_e, j] = RidgeCV(alphas=cu.ALPHAS_GRID).fit(Xd_tr, y).predict(Xd_ev)

            # 8. Evo-SVR (chronological validation parameter selection)
            best_cfg = evo_grid[1]
            if sp >= 25:
                best_mse = np.inf
                end = sp - int(ALL_STEPS[j])
                kx, kv = kernel_inputs(raw_tr[:end], raw_tr[sp:], y[:end])
                for cfg in evo_grid:
                    p_va = SVR(kernel="rbf", C=cfg[0], gamma=cfg[1], epsilon=cfg[2]).fit(kx, y[:end]).predict(kv)
                    mse_v = float(np.mean((y[sp:] - p_va) ** 2))
                    if mse_v < best_mse:
                        best_mse = mse_v
                        best_cfg = cfg
            kernel_train, kernel_eval = kernel_inputs(raw_tr, raw_ev, y)
            drifts["Evo_SVR"][b_s:b_e, j] = SVR(kernel="rbf", C=best_cfg[0], gamma=best_cfg[1], epsilon=best_cfg[2]).fit(kernel_train, y).predict(kernel_eval)
        if b_s % (5 * data.REFIT_STEP) == 0:
            print(f"Refit: {b_e}/{n_o} origins; {int(columns.sum())} eligible tree columns", flush=True)

    print(f"    Core 6 external models finished in {time.time() - t_start:.1f}s")

    return drifts, dist_log_sig, q_preds


def fit_models(inp, candidates, anchors, full_origins, tr_start_idx):
    price = inp["price"]
    log_p = inp["log_p"]
    n_o = len(full_origins)
    lvl = price[full_origins,None]
    vol60 = pd.Series(log_p).diff().rolling(60,min_periods=10).std().fillna(.012).clip(lower=.004).to_numpy()
    sigma60_late = vol60[full_origins,None]*np.sqrt(LATE_STEPS[None,:])
    target = full_origins[:,None]+ALL_STEPS
    act_all = np.where(target<len(price),price[np.minimum(target,len(price)-1)],np.nan)
    act_log_all = np.log(act_all/lvl)

    # Shard only the independent expansion-window fits. PID and CQR use the
    # merged, chronologically ordered history to calibrate their outputs.
    blocks = np.arange(0,n_o,data.REFIT_STEP)
    starts = [int(group[0]) for group in np.array_split(blocks,3) if len(group)]
    stops = starts[1:]+[n_o]
    with ProcessPoolExecutor(max_workers=len(starts)) as pool:
        jobs = [pool.submit(fit_core,inp,candidates,full_origins[a:b],tr_start_idx)
                for a,b in zip(starts,stops)]
        parts = [job.result() for job in jobs]
    drifts = {name:np.concatenate([piece[0][name] for piece in parts]) for name in parts[0][0]}
    dist_log_sig = np.concatenate([piece[1] for piece in parts])
    q_preds = np.concatenate([piece[2] for piece in parts])

    # 2. Conformal-PID Futures
    basis_10, anchor_choices = pid_input(anchors, price, full_origins, tr_start_idx, data.REFIT_STEP)
    pid_ctr, pid_sig = run_conformal_pid_futures(basis_10, act_log_all, full_origins, vol60[full_origins])

    # 4. Apply strictly causal Conformalized Quantile Regression (CQR) shift & scale calibration on q_preds[:, LATE_IDX, :]
    q_late = q_preds[:, LATE_IDX, :].copy()
    cqr_lo_raw = q_late[:, :, 1]  # q=0.10
    cqr_hi_raw = q_late[:, :, 7]  # q=0.90
    cqr_med_raw = q_late[:, :, 4] # q=0.50
    q_cal_late = q_late.copy()
    for i in range(n_o):
        orig = full_origins[i]
        for jj, h in enumerate(LATE_STEPS):
            mat = np.where((full_origins + int(h) < orig) & np.isfinite(act_log_all[:, 3 + jj]))[0]
            if len(mat) >= 20:
                m_idx = mat[-60:]
                y_m = act_log_all[m_idx, 3 + jj]
                # CQR nonconformity score: max(q_lo - y, y - q_hi) targeting 80% coverage on [q10, q90]
                scores_cqr = np.maximum(cqr_lo_raw[m_idx, jj] - y_m, y_m - cqr_hi_raw[m_idx, jj])
                delta_cqr = float(np.clip(np.quantile(scores_cqr, 0.80), -0.04, 0.06))
                # Shift symmetrically around median proportionally to distance from median
                half_w = np.maximum(0.5 * (cqr_hi_raw[i, jj] - cqr_lo_raw[i, jj]), 0.008)
                scale_mult = float(np.clip((half_w + delta_cqr) / half_w, 0.70, 1.80))
                bias_med = float(np.clip(np.median(y_m - cqr_med_raw[m_idx, jj]), -0.04, 0.04))
                med_i = q_late[i, jj, 4]
                q_cal_late[i, jj, :] = (med_i + bias_med) + scale_mult * (q_late[i, jj, :] - med_i)

    # 7. Causal VMD-GBDT
    dr_vmd = run_causal_vmd_gbdt(log_p, full_origins)

    # Pack all 8 external models
    ext_pack = {}
    for nm, dr_mat in [
        ("TV_ECM", drifts["TV_ECM"]),
        ("DLinear", drifts["DLinear"]),
        ("RevIN_MLP", drifts["RevIN_MLP"]),
        ("Causal_VMD_GBDT", dr_vmd),
        ("Evo_SVR", drifts["Evo_SVR"]),
    ]:
        dist = gaussian_params_to_probs6(dr_mat[:, LATE_IDX], sigma60_late)
        ext_pack[nm] = {"pred_short_123": lvl * np.exp(dr_mat[:, SHORT_IDX]), "drift_late": dr_mat[:, LATE_IDX], **dist}

    # 2. Conformal-PID Futures
    dist_pid = gaussian_params_to_probs6(pid_ctr[:, LATE_IDX], pid_sig[:, LATE_IDX])
    ext_pack["Conformal_PID_Futures"] = {"pred_short_123": lvl * np.exp(pid_ctr[:, SHORT_IDX]), "drift_late": pid_ctr[:, LATE_IDX], **dist_pid}

    # 3. Distributional GBDT
    sig_dgb = np.clip(np.exp(dist_log_sig[:, LATE_IDX]) * np.sqrt(np.pi / 2.0), 0.004, 0.40)
    dist_dgb = gaussian_params_to_probs6(drifts["Distributional_GBDT"][:, LATE_IDX], sig_dgb)
    ext_pack["Distributional_GBDT"] = {"pred_short_123": lvl * np.exp(drifts["Distributional_GBDT"][:, SHORT_IDX]), "drift_late": drifts["Distributional_GBDT"][:, LATE_IDX], **dist_dgb}

    # 4. CQR-GBDT
    dist_cqr = quantile_grid_to_probs6(q_cal_late)
    dr_cqr_123 = q_preds[:, SHORT_IDX, 4]
    dr_cqr_late = q_cal_late[:, :, 4]
    ext_pack["CQR_GBDT"] = {"pred_short_123": lvl * np.exp(dr_cqr_123), "drift_late": dr_cqr_late, **dist_cqr}
    for nm, p in ext_pack.items():
        np.testing.assert_allclose(p["probs_6bin"].sum(axis=-1), 1.0, rtol=0, atol=1e-8)
        assert np.all(np.isfinite(p["probs_6bin"]))
    return ext_pack, anchor_choices
