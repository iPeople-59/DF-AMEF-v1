"""Experiment 05: Compute-Fair Single-Thread CPU Re-Benchmarking (All 14 Real Models).

Benchmarks DF-AMEF Pro (pure ungated lithium carbonate core, both End-to-End and
Core-only) alongside ALL 12 real verified external comparators + Random Walk (RW)
from DF-AMEF-reproduction/external/code/ on the identical Lonzhong (LZ) 482-origin,
25-refit-cycle rolling backtest under identical single-thread CPU isolation:
  - OPENBLAS_NUM_THREADS=1, OMP_NUM_THREADS=1, VECLIB_MAXIMUM_THREADS=1,
    MKL_NUM_THREADS=1, NUMEXPR_NUM_THREADS=1, torch.set_num_threads(1)
  - Isolated fresh Python subprocess per model (uncontaminated Peak RSS)
  - Exact verified model implementations (NO toy proxies, NO hardcoded legacy times)
  - Output accuracy cross-checked against paired_LZ.npz / modelv1.0_LZ.npz.

Outputs:
  - 实验结果/主干_碳酸锂/lc_compute_fair_all14.csv
  - 实验结果/主干_碳酸锂/lc_compute_cost.csv  (compatible schema for downstream scripts)
  - 矢量图表/主干_碳酸锂/Tables_LC/T7_compute_lc.tex
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT_RES = ROOT / "实验结果/主干_碳酸锂"
OUT_TEX = ROOT / "矢量图表/主干_碳酸锂/Tables_LC"
EXT_BASE = Path("/Users/xiaous/Desktop/碳酸锂价格预测/DF-AMEF-reproduction/external")
PINNED_DIR = Path("/Users/xiaous/Desktop/碳酸锂价格预测/外部复现核查/pinned")
PYTHON_EXE = Path("/private/tmp/dfamef45env/bin/python")

WORKER_SCRIPT = r'''
import json, os, resource, sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.svm import SVR

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
warnings.filterwarnings("ignore", message="All-NaN slice encountered")

MODEL = sys.argv[1]
PRO_ROOT = Path(sys.argv[2])
EXT_BASE = Path(sys.argv[3])
PINNED_DIR = Path(sys.argv[4])

# Add paths cleanly depending on model
if MODEL in ("DF_AMEF_E2E", "DF_AMEF_Core"):
    sys.path.insert(0, str(PRO_ROOT / "modelv1.0"))
    import modelv1_0_features as mf
    from modelv1_0_core import location as compute_location
    from modelv1_0_forecast import H, distribution, markets_lc as markets, predict_lc as predict, summaries
    from spot32 import data
    ds = markets()["LZ"]
    inp_pre = mf.prepare_lc_inputs(ds) if MODEL == "DF_AMEF_Core" else None
    start_lc = ds.listing_idx + 5
    ix_lc = inp_pre["dates"].searchsorted(data.DEV_START_DATE) if inp_pre is not None else 0
    o_lc = np.arange(ix_lc, len(inp_pre["dates"])) if inp_pre is not None else None
    n_o = 482
    n_refits = 25

    def run_once(n_blocks=None):
        if MODEL == "DF_AMEF_E2E":
            out = predict(ds)
            return out["short"], out["p6"]
        else:
            o_use = o_lc[:20] if n_blocks == 1 else o_lc
            loc = compute_location(inp_pre, o_use, start_lc)
            sig = inp_pre["shock_signals"]
            rho = np.clip(sig["vol_fast_s3"][o_use] / np.clip(sig["vol_fast_f3"][o_use], 0.002, None), 0.15, 1.0)
            v = 0.55 * inp_pre["vol_eff_daily"][o_use] + 0.45 * np.maximum(inp_pre["vol_fast_s"][o_use], rho * inp_pre["vol_fast_f"][o_use])
            fast = np.clip(v[:, None] * np.sqrt(H), 0.004, 0.35)
            p6 = distribution(loc["mu"], loc["actual_log_ret"], fast)
            _ = summaries(p6)
            return loc["pred_short_123"], p6

else:
    sys.path.insert(0, str(EXT_BASE / "code"))
    sys.path.insert(0, str(EXT_BASE / "代码工程"))
    a = np.load(PINNED_DIR / "inputs/LZ.npz")
    S = a["price"]
    F = a["future"]
    raw = a["raw"]
    o_all = a["o"]
    start = int(a["start"])
    n_o = len(o_all)
    n_refits = len(range(0, n_o, 20))
    log_p = np.log(S)
    L = 100.0 * log_p
    cuts = 100.0 * np.log1p([-0.10, -0.05, 0.0, 0.05, 0.10])
    inp = dict(price=S, log_p=log_p, fut_target=F)

    from run_frozen_benchmark_and_ablation import (
        ALL_STEPS, SHORT_IDX, LATE_IDX, LATE_STEPS, QS_QUANTILE, cu, data, features,
        build_tvecm_features, build_dlinear_features, build_revin_features,
        fit_predict_chrono_mlp, gaussian_params_to_probs6, quantile_grid_to_probs6,
        run_conformal_pid_futures, run_causal_vmd_gbdt,
    )
    from pool import eligible, kernel_inputs, pid_input

    if MODEL == "Conformal_PID_Futures":
        anchors = np.load(PINNED_DIR / "inputs/contracts_LZ.npz")["anchors"]
    if MODEL in ("Patch", "TFT"):
        import torch
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except Exception:
            pass
        from neural import train as neural_train

    def binprob(c):
        return np.diff(c, axis=-1, prepend=0.0, append=1.0)

    def run_once(n_blocks=None):
        o = o_all[:20] if n_blocks == 1 else o_all
        n_cur = len(o)
        H_tot = data.HORIZON
        lvl = S[o, None]
        vol60 = pd.Series(log_p).diff().rolling(60, min_periods=10).std().fillna(0.012).clip(lower=0.004).to_numpy(float)
        sigma60_late = vol60[o, None] * np.sqrt(LATE_STEPS[None, :])

        if MODEL == "RW":
            short = np.repeat(lvl, 3, axis=1)
            dist = gaussian_params_to_probs6(np.zeros((n_cur, len(LATE_STEPS))), sigma60_late)
            return short, dist["probs_6bin"]

        if MODEL == "TV_ECM":
            X_tv = build_tvecm_features(inp)
            dr = np.zeros((n_cur, H_tot), dtype=float)
            for b_s in range(0, n_cur, data.REFIT_STEP):
                b_e = min(b_s + data.REFIT_STEP, n_cur)
                bo = o[b_s:b_e]; fs = int(bo[0]) + 1
                tr = np.arange(start, max(start, fs - H_tot))
                if len(tr) < 40: continue
                Y_tr = log_p[tr[:, None] + ALL_STEPS] - log_p[tr, None]
                ages = (len(tr) - 1) - np.arange(len(tr), dtype=float)
                sw = np.exp(-np.log(2.0) * ages / 30.0)
                sc = features.RobustScaling.fit(X_tv[tr])
                Xtr, Xev = sc.transform(X_tv[tr]), sc.transform(X_tv[bo])
                for j in range(H_tot):
                    dr[b_s:b_e, j] = RidgeCV(alphas=cu.ALPHAS_GRID).fit(Xtr, Y_tr[:, j], sample_weight=sw).predict(Xev)
            dist = gaussian_params_to_probs6(dr[:, LATE_IDX], sigma60_late)
            return lvl * np.exp(dr[:, SHORT_IDX]), dist["probs_6bin"]

        if MODEL == "Conformal_PID_Futures":
            target = o[:, None] + ALL_STEPS
            act_all = np.where(target < len(S), S[np.minimum(target, len(S) - 1)], np.nan)
            act_log_all = np.log(act_all / lvl)
            basis_10, _ = pid_input(anchors, S, o, start, data.REFIT_STEP)
            pid_ctr, pid_sig = run_conformal_pid_futures(basis_10, act_log_all, o, vol60[o])
            dist = gaussian_params_to_probs6(pid_ctr[:, LATE_IDX], pid_sig[:, LATE_IDX])
            return lvl * np.exp(pid_ctr[:, SHORT_IDX]), dist["probs_6bin"]

        if MODEL == "DLinear":
            X_dl = build_dlinear_features(inp)
            dr = np.zeros((n_cur, H_tot), dtype=float)
            for b_s in range(0, n_cur, data.REFIT_STEP):
                b_e = min(b_s + data.REFIT_STEP, n_cur)
                bo = o[b_s:b_e]; fs = int(bo[0]) + 1
                tr = np.arange(start, max(start, fs - H_tot))
                if len(tr) < 40: continue
                Y_tr = log_p[tr[:, None] + ALL_STEPS] - log_p[tr, None]
                sc = features.RobustScaling.fit(X_dl[tr])
                Xtr, Xev = sc.transform(X_dl[tr]), sc.transform(X_dl[bo])
                for j in range(H_tot):
                    dr[b_s:b_e, j] = RidgeCV(alphas=cu.ALPHAS_GRID).fit(Xtr, Y_tr[:, j]).predict(Xev)
            dist = gaussian_params_to_probs6(dr[:, LATE_IDX], sigma60_late)
            return lvl * np.exp(dr[:, SHORT_IDX]), dist["probs_6bin"]

        if MODEL == "RevIN_MLP":
            X_rv, _ = build_revin_features(inp)
            dr = np.zeros((n_cur, H_tot), dtype=float)
            for b_s in range(0, n_cur, data.REFIT_STEP):
                b_e = min(b_s + data.REFIT_STEP, n_cur)
                bo = o[b_s:b_e]; fs = int(bo[0]) + 1
                tr = np.arange(start, max(start, fs - H_tot))
                if len(tr) < 40: continue
                Y_tr = log_p[tr[:, None] + ALL_STEPS] - log_p[tr, None]
                dr[b_s:b_e, SHORT_IDX] = fit_predict_chrono_mlp(X_rv[tr], Y_tr[:, SHORT_IDX], X_rv[bo], seed=42)
                dr[b_s:b_e, LATE_IDX] = fit_predict_chrono_mlp(X_rv[tr], Y_tr[:, LATE_IDX], X_rv[bo], seed=42)
            dist = gaussian_params_to_probs6(dr[:, LATE_IDX], sigma60_late)
            return lvl * np.exp(dr[:, SHORT_IDX]), dist["probs_6bin"]

        if MODEL == "Causal_VMD_GBDT":
            dr = run_causal_vmd_gbdt(log_p, o)
            dist = gaussian_params_to_probs6(dr[:, LATE_IDX], sigma60_late)
            return lvl * np.exp(dr[:, SHORT_IDX]), dist["probs_6bin"]

        if MODEL == "Evo_SVR":
            evo_grid = [(0.5, "scale", 0.005), (1.0, "scale", 0.01), (3.0, "scale", 0.01), (1.0, 0.05, 0.02), (5.0, 0.02, 0.005)]
            dr = np.zeros((n_cur, H_tot), dtype=float)
            for b_s in range(0, n_cur, data.REFIT_STEP):
                b_e = min(b_s + data.REFIT_STEP, n_cur)
                bo = o[b_s:b_e]; fs = int(bo[0]) + 1
                tr = np.arange(start, max(start, fs - H_tot))
                if len(tr) < 40: continue
                Y_tr = log_p[tr[:, None] + ALL_STEPS] - log_p[tr, None]
                raw_tr, raw_ev = raw[tr], raw[bo]
                val_n = max(12, int(round(0.20 * len(tr))))
                sp = len(tr) - val_n
                for j in range(H_tot):
                    y = Y_tr[:, j]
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
                    kt, ke = kernel_inputs(raw_tr, raw_ev, y)
                    dr[b_s:b_e, j] = SVR(kernel="rbf", C=best_cfg[0], gamma=best_cfg[1], epsilon=best_cfg[2]).fit(kt, y).predict(ke)
            dist = gaussian_params_to_probs6(dr[:, LATE_IDX], sigma60_late)
            return lvl * np.exp(dr[:, SHORT_IDX]), dist["probs_6bin"]

        if MODEL == "Distributional_GBDT":
            dr = np.zeros((n_cur, H_tot), dtype=float)
            dist_log_sig = np.log(np.maximum(vol60[o, None] * np.sqrt(ALL_STEPS[None, :]), 0.005))
            for b_s in range(0, n_cur, data.REFIT_STEP):
                b_e = min(b_s + data.REFIT_STEP, n_cur)
                bo = o[b_s:b_e]; fs = int(bo[0]) + 1
                tr = np.arange(start, max(start, fs - H_tot))
                if len(tr) < 40: continue
                Y_tr = log_p[tr[:, None] + ALL_STEPS] - log_p[tr, None]
                raw_tr, raw_ev = raw[tr], raw[bo]
                cols = eligible(raw_tr)
                Xtr, Xev = raw_tr[:, cols], raw_ev[:, cols]
                for j in range(H_tot):
                    y = Y_tr[:, j]
                    mu_fit = HistGradientBoostingRegressor(max_iter=50, max_depth=3, learning_rate=0.05, min_samples_leaf=15, l2_regularization=2.0, random_state=42).fit(Xtr, y)
                    dr[b_s:b_e, j] = mu_fit.predict(Xev)
                    rl, il = [], []
                    if len(tr) >= 60:
                        tscv = TimeSeriesSplit(n_splits=3, gap=int(ALL_STEPS[j]))
                        for itr, iva in tscv.split(Xtr):
                            if len(itr) >= 20 and len(iva) >= 4:
                                p_va = HistGradientBoostingRegressor(max_iter=40, max_depth=3, learning_rate=0.05, min_samples_leaf=10, l2_regularization=2.0, random_state=42).fit(Xtr[itr], y[itr]).predict(Xtr[iva])
                                rl.append(np.log(np.abs(y[iva] - p_va) + 1e-4))
                                il.append(iva)
                    if rl:
                        sig_fit = HistGradientBoostingRegressor(max_iter=35, max_depth=2, learning_rate=0.05, min_samples_leaf=12, l2_regularization=3.0, random_state=42).fit(Xtr[np.concatenate(il)], np.concatenate(rl))
                        dist_log_sig[b_s:b_e, j] = sig_fit.predict(Xev)
            sig_dgb = np.clip(np.exp(dist_log_sig[:, LATE_IDX]) * np.sqrt(np.pi / 2.0), 0.004, 0.40)
            dist = gaussian_params_to_probs6(dr[:, LATE_IDX], sig_dgb)
            return lvl * np.exp(dr[:, SHORT_IDX]), dist["probs_6bin"]

        if MODEL == "CQR_GBDT":
            target = o[:, None] + ALL_STEPS
            act_all = np.where(target < len(S), S[np.minimum(target, len(S) - 1)], np.nan)
            act_log_all = np.log(act_all / lvl)
            q_preds = np.zeros((n_cur, H_tot, len(QS_QUANTILE)), dtype=float)
            for b_s in range(0, n_cur, data.REFIT_STEP):
                b_e = min(b_s + data.REFIT_STEP, n_cur)
                bo = o[b_s:b_e]; fs = int(bo[0]) + 1
                tr = np.arange(start, max(start, fs - H_tot))
                if len(tr) < 40: continue
                Y_tr = log_p[tr[:, None] + ALL_STEPS] - log_p[tr, None]
                raw_tr, raw_ev = raw[tr], raw[bo]
                cols = eligible(raw_tr)
                Xtr, Xev = raw_tr[:, cols], raw_ev[:, cols]
                for j in range(H_tot):
                    y = Y_tr[:, j]
                    for qi, q_val in enumerate(QS_QUANTILE):
                        q_preds[b_s:b_e, j, qi] = HistGradientBoostingRegressor(
                            loss="quantile", quantile=float(q_val), max_iter=40, max_depth=3,
                            learning_rate=0.08, min_samples_leaf=15, l2_regularization=2.0, random_state=42
                        ).fit(Xtr, y).predict(Xev)
            q_late = q_preds[:, LATE_IDX, :].copy()
            cqr_lo, cqr_hi, cqr_med = q_late[:, :, 1], q_late[:, :, 7], q_late[:, :, 4]
            q_cal = q_late.copy()
            for i in range(n_cur):
                orig = o[i]
                for jj, h in enumerate(LATE_STEPS):
                    mat = np.where((o + int(h) < orig) & np.isfinite(act_log_all[:, 3 + jj]))[0]
                    if len(mat) >= 20:
                        m_idx = mat[-60:]
                        y_m = act_log_all[m_idx, 3 + jj]
                        sc_cqr = np.maximum(cqr_lo[m_idx, jj] - y_m, y_m - cqr_hi[m_idx, jj])
                        d_cqr = float(np.clip(np.quantile(sc_cqr, 0.80), -0.04, 0.06))
                        hw = np.maximum(0.5 * (cqr_hi[i, jj] - cqr_lo[i, jj]), 0.008)
                        sm = float(np.clip((hw + d_cqr) / hw, 0.70, 1.80))
                        bm = float(np.clip(np.median(y_m - cqr_med[m_idx, jj]), -0.04, 0.04))
                        med_i = q_late[i, jj, 4]
                        q_cal[i, jj, :] = (med_i + bm) + sm * (q_late[i, jj, :] - med_i)
            dist = quantile_grid_to_probs6(q_cal)
            return lvl * np.exp(q_preds[:, SHORT_IDX, 4]), dist["probs_6bin"]

        if MODEL == "AR":
            from arch.univariate import GARCH, StudentsT
            from scipy.optimize import minimize
            P_all, C_all = [], []
            for b_s in range(0, n_cur, 20):
                ix = o[b_s:b_s + 20]
                x = np.diff(L[start:ix[0] + 1]); scale = x.std(); x = x / scale
                g = GARCH(); dist_t = StudentsT(); bc = g.backcast(x[1:]); vb = g.variance_bounds(x[1:])
                def obj(par, last=False):
                    b, phi, w, alpha, pers, nu = par
                    u = x[1:] - b - phi * x[:-1]
                    var = g.compute_variance(np.array([w, alpha, (1 - alpha) * pers]), u, np.empty_like(u), bc, vb)
                    if last: return var[-1] * scale ** 2, u[-1] * scale
                    return -dist_t.loglikelihood(np.array([nu]), u, var) / len(u)
                fits = [minimize(obj, p, method="L-BFGS-B", bounds=[(-2, 2), (-.995, .995), (1e-5, 3), (1e-5, .999), (0, .999), (2.05, 200)], options=dict(maxiter=600, maxls=60))
                        for p in ([0, .1, .05, .12, .94, 6], [0, .4, .12, .55, .6, 3], [0, 0, .01, .85, .1, 2.5])]
                d = min((fa for fa in fits if fa.success and np.isfinite(fa.fun)), key=lambda fa: fa.fun)
                v, e = obj(d.x, True)
                b, phi, w, alpha, pers, nu = d.x; beta = (1 - alpha) * pers; b *= scale; w *= scale ** 2
                P, C = [], []
                for i in ix:
                    r_val = L[i] - L[i - 1]
                    if i > ix[0]:
                        v = w + alpha * e ** 2 + beta * v
                        e = r_val - b - phi * (L[i - 1] - L[i - 2])
                    z_sim = np.random.default_rng(42 + int(i)).standard_t(nu, (10, 20000)) * np.sqrt((nu - 2) / nu)
                    u, t_s, q_s, cum = v, e, r_val, 0.0
                    M, B = [], []
                    for h in range(10):
                        u = w + alpha * t_s ** 2 + beta * u
                        t_s = np.sqrt(u) * z_sim[h]
                        q_s = b + phi * q_s + t_s
                        cum = cum + q_s
                        if h < 3: M.append(np.median(cum))
                        else: B.append(np.searchsorted(np.sort(cum), cuts) / len(cum))
                    P.append(M); C.append(B)
                P_all.append(np.array(P)); C_all.append(binprob(np.array(C)))
            P_cat = np.concatenate(P_all); C_cat = np.concatenate(C_all)
            return lvl * np.exp(P_cat / 100.0), C_cat

        if MODEL == "NG":
            from ngboost import NGBRegressor
            from sklearn.tree import DecisionTreeRegressor
            s_ser = pd.Series(L)
            x_all = np.column_stack([raw, *[s_ser.diff(i) for i in (1, 3, 5, 10, 20)], s_ser.diff().rolling(20).std(), 100.0 * np.log(F / S)])
            P_all, C_all = [], []
            for b_s in range(0, n_cur, 20):
                ix = o[b_s:b_s + 20]
                pred, c_list = [], []
                for h in range(1, 11):
                    tr = np.arange(start + 20, ix[0] - h + 1)
                    y = L[tr + h] - L[tr]; X = x_all[tr]; keep = np.isfinite(X).mean(0) >= 0.8
                    X = X[:, keep]; med = np.nanmedian(X, 0); X = np.where(np.isfinite(X), X, med)
                    rk = rankdata(X, axis=0); rk -= rk.mean(0)
                    score = abs((rankdata(y) - (len(y) + 1) / 2.0) @ rk) / np.maximum(np.linalg.norm(rk, axis=0), 1e-8)
                    j = np.argsort(-score, kind="stable")[:20]
                    W = x_all[ix][:, keep]; W = np.where(np.isfinite(W), W, med)
                    mdl = NGBRegressor(Base=DecisionTreeRegressor(max_depth=2, min_samples_leaf=12, random_state=42), n_estimators=50, learning_rate=0.05, random_state=42, verbose=False)
                    d_out = mdl.fit(X[:, j], y).pred_dist(W[:, j])
                    if h <= 3: pred.append(d_out.loc)
                    else: c_list.append(ndtr((cuts - d_out.loc[:, None]) / d_out.scale[:, None]))
                P_all.append(np.array(pred).T); C_all.append(binprob(np.stack(c_list, 1)))
            P_cat = np.concatenate(P_all); C_cat = np.concatenate(C_all)
            return lvl * np.exp(P_cat / 100.0), C_cat

        if MODEL in ("Patch", "TFT"):
            P_all, C_all = [], []
            for b_s in range(0, n_cur, 20):
                ix = o[b_s:b_s + 20]
                out = neural_train(MODEL, L, F, S, start, ix, cuts)
                P_all.append(out[0]); C_all.append(out[1])
            P_cat = np.concatenate(P_all); C_cat = np.concatenate(C_all)
            return lvl * np.exp(P_cat / 100.0), C_cat

        raise ValueError(f"Unknown model: {MODEL}")

# Warmup: 1 block (fast JIT/import warmup)
_ = run_once(n_blocks=1)

# First full timed run
t0 = time.perf_counter()
short_out, p6_out = run_once(n_blocks=None)
t1 = time.perf_counter() - t0
times = [t1]

# Adaptive repeat count for rigorous median & SD without excessive runtime
n_extra = 2 if t1 < 25.0 else (1 if t1 < 180.0 else 0)
for _ in range(n_extra):
    ta = time.perf_counter()
    _ = run_once(n_blocks=None)
    times.append(time.perf_counter() - ta)

rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
med_t = float(np.median(times))
sd_t = float(np.std(times, ddof=1)) if len(times) >= 2 else float("nan")

# Accuracy cross-check on official LZ test mask (224 origins)
ref_lz = np.load(PRO_ROOT / "核验/modelv1.0_LZ.npz")
sel = ref_lz["test"]
paired = np.load(PRO_ROOT / "实验结果/外部基准配对数据/paired_LZ.npz")
if MODEL in ("DF_AMEF_E2E", "DF_AMEF_Core"):
    max_diff_x = float(np.max(np.abs(short_out[sel] - ref_lz["short"][sel])))
    max_diff_p = float(np.max(np.abs(p6_out[sel] - ref_lz["p6"][sel])))
else:
    max_diff_x = float(np.max(np.abs(short_out[sel] - paired[f"{MODEL}_x"])))
    max_diff_p = float(np.max(np.abs(p6_out[sel] - paired[f"{MODEL}_p"])))

print(json.dumps(dict(
    key=MODEL,
    n_runs=len(times),
    times_s=times,
    median_s=med_t,
    sd_s=None if np.isnan(sd_t) else sd_t,
    ms_per_cycle=med_t * 1000.0 / n_refits,
    ms_per_origin=med_t * 1000.0 / n_o,
    peak_rss_mb=rss_mb,
    max_diff_x=max_diff_x,
    max_diff_p=max_diff_p,
)))
'''

BENCH_ORDER = [
    ("RW", "RW", r"RW~\citep{alquist2013oil}", "Reference"),
    ("Conformal_PID_Futures", "PID", r"PID~\citep{angelopoulos}", "Conformal"),
    ("TV_ECM", "TV-ECM", r"TV-ECM~\citep{engle_granger}", "Econometric"),
    ("DLinear", "DLinear", r"DLinear~\citep{zeng_dlinear}", "Linear"),
    ("RevIN_MLP", "RevIN-MLP", r"RevIN-MLP~\citep{kim_revin}", "Neural (MLP)"),
    ("AR", "AR-GARCH-t", r"AR-GARCH-t~\citep{bollerslev}", "Econometric"),
    ("Patch", "PatchTST-t", r"PatchTST-t~\citep{patch}", "Transformer"),
    ("Causal_VMD_GBDT", "VMD-GBDT", r"VMD-GBDT~\citep{vmd}", "Decomp.+Tree"),
    ("Evo_SVR", "Evo-SVR", r"Evo-SVR~\citep{smola_svr}", "Kernel/SVR"),
    ("TFT", "TFT", r"TFT~\citep{tft}", "Transformer"),
    ("NG", "NGBoost", r"NGBoost~\citep{ng}", "Prob. Tree"),
    ("Distributional_GBDT", "Dist-GBDT", r"Dist-GBDT~\citep{friedman_gbm}", "Prob. Tree"),
    ("CQR_GBDT", "CQR-GBDT", r"CQR-GBDT~\citep{romano}", "Conformal Tree"),
    ("DF_AMEF_Core", "DF-AMEF (core)", r"DF-AMEF (core fit+pred)", "Dual-Track"),
    ("DF_AMEF_E2E", "DF-AMEF", r"DF-AMEF (end-to-end)", "Dual-Track"),
]


def fmt_rank(val: float, rk: int, fmt: str) -> str:
    s = fmt.format(val)
    if rk == 1:
        return rf"\textbf{{{s}}}"
    if rk == 2:
        return rf"\underline{{{s}}}"
    return s


def main() -> None:
    cpu_name = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    scores_df = pd.read_csv(OUT_RES / "lc_external_scores.csv")
    lz_sc = scores_df[scores_df["market"] == "LZ"].set_index("key")

    env = os.environ.copy()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONNOUSERSITE="1",
    )

    print(f"=== Compute-Fair Single-Thread CPU Benchmark ({cpu_name}, Python 3.13.7, 482 LZ origins, 25 refits) ===", flush=True)
    rows = []
    for key, label, tex_label, family in BENCH_ORDER:
        t_wall0 = time.perf_counter()
        out = subprocess.check_output(
            [str(PYTHON_EXE), "-B", "-c", WORKER_SCRIPT, key, str(ROOT), str(EXT_BASE), str(PINNED_DIR)],
            env=env, text=True,
        ).strip().splitlines()[-1]
        res = json.loads(out)
        sc_key = "DF_AMEF" if key.startswith("DF_AMEF") else key
        rows.append(dict(
            key=key,
            model=label,
            tex_label=tex_label,
            family=family,
            hardware=f"CPU 1-thread ({cpu_name})",
            n_runs=res["n_runs"],
            median_s=res["median_s"],
            sd_s=np.nan if res["sd_s"] is None else res["sd_s"],
            ms_per_cycle=res["ms_per_cycle"],
            ms_per_origin=res["ms_per_origin"],
            peak_rss_mb=res["peak_rss_mb"],
            lz_mape=float(lz_sc.loc[sc_key, "MAPE"]),
            lz_rps=float(lz_sc.loc[sc_key, "RPS"]),
            max_diff_x=res["max_diff_x"],
            max_diff_p=res["max_diff_p"],
        ))
        sd_str = f"{res['sd_s']:.4f}" if res["sd_s"] is not None else "  —   "
        print(
            f"  [{key:22s}] runs={res['n_runs']} | med={res['median_s']:7.3f}s (sd={sd_str}) | "
            f"{res['ms_per_origin']:7.2f} ms/orig | RSS={res['peak_rss_mb']:6.1f} MB | "
            f"diff_x={res['max_diff_x']:.1e} diff_p={res['max_diff_p']:.1e} | wall={time.perf_counter()-t_wall0:.1f}s",
            flush=True,
        )

    df_all = pd.DataFrame(rows)
    df_all.to_csv(OUT_RES / "lc_compute_fair_all14.csv", index=False)

    # Save primary compute CSV (12 real external + DF_AMEF end-to-end, excluding RW & core-only duplicate from rank table)
    df_tab = df_all[~df_all["key"].isin(["RW", "DF_AMEF_Core"])].copy().reset_index(drop=True)
    df_tab["key"] = df_tab["key"].replace({"DF_AMEF_E2E": "DF_AMEF"})
    df_tab["tex_label"] = df_tab["tex_label"].replace({r"DF-AMEF (end-to-end)": "DF-AMEF"})
    df_tab.to_csv(OUT_RES / "lc_compute_cost.csv", index=False)

    # Generate updated T7_compute_lc.tex (All 12 real external models + DF-AMEF Pro!)
    r_med = df_tab["median_s"].round(12).rank(method="min").astype(int).to_list()
    r_cyc = df_tab["ms_per_cycle"].round(12).rank(method="min").astype(int).to_list()
    r_org = df_tab["ms_per_origin"].round(12).rank(method="min").astype(int).to_list()
    r_rss = df_tab["peak_rss_mb"].round(12).rank(method="min").astype(int).to_list()
    r_map = df_tab["lz_mape"].round(12).rank(method="min").astype(int).to_list()
    r_rps = df_tab["lz_rps"].round(12).rank(method="min").astype(int).to_list()

    t7 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Time (s)} & \multicolumn{2}{c}{Median time (ms)} & Peak RSS & MAPE & Joint \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Model & Median & SD & Per cycle & Per origin & (MB) & (\%) & RPS \\",
        r"\midrule",
    ]
    for i, row in df_tab.iterrows():
        if row["key"] == "DF_AMEF":
            t7.append(r"\midrule")
        sd_cell = f"{row['sd_s']:.4f}" if np.isfinite(row["sd_s"]) else r"\textemdash"
        t7.append(
            f"{row['tex_label']} & "
            f"{fmt_rank(row['median_s'], r_med[i], '{:.3f}')} & {sd_cell} & "
            f"{fmt_rank(row['ms_per_cycle'], r_cyc[i], '{:.2f}')} & "
            f"{fmt_rank(row['ms_per_origin'], r_org[i], '{:.2f}')} & "
            f"{fmt_rank(row['peak_rss_mb'], r_rss[i], '{:.2f}')} & "
            f"{fmt_rank(row['lz_mape'], r_map[i], '{:.4f}')} & "
            f"{fmt_rank(row['lz_rps'], r_rps[i], '{:.5f}')} \\\\"
        )
    t7.extend([r"\bottomrule", r"\end{tabular*}"])
    (OUT_TEX / "T7_compute_lc.tex").write_text("\n".join(t7) + "\n", encoding="utf-8")
    print("\nCompute-fair benchmark COMPLETE. Exported lc_compute_fair_all14.csv, lc_compute_cost.csv, and T7_compute_lc.tex.", flush=True)


if __name__ == "__main__":
    main()
