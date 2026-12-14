"""DF-AMEF modelv1.0 Core Architecture — Pure Battery-Grade Lithium Carbonate Location Engine.

[Code Audit Guide — Paper Sections 3.2 to 3.4]
  100% pure battery-grade lithium carbonate specification. Zero external-commodity branches,
  zero post-processing switches, and strict causal maturity guards at every step:
    - Stage 1 (Exact-Maturity Dual-View Experts, refit every 20 origins):
        * T+1: In-window collinearity pruning + column-pivoted QR full-rank RidgeCV paired
               with full-feature HistGradientBoostingRegressor (training wall: s + 1 <= t_0).
        * T+2..T+3: Direct HistGradientBoostingRegressor per horizon (training wall: s + h <= t_0).
        * T+2..T+10: Structural basis-regime RidgeCV blended with trailing 60d-debiased basis
                     via expanding volatility rank g_t (training wall: s + h <= t_0).
    - Track 1 (Short Horizon T+1..T+3 — Point Price Forecast):
        * Causal EWMA-MAE fusion of [carry-forward T+1, structural basis, direct tree]
          using matured errors only (s + h <= t), followed by smooth bounded saturation.
    - Track 2 (Long Horizon T+4..T+10 — Volatility-Bounded Distributional Location Center):
        * Stage 2: 3-expert base [carry-forward T+1, sign-aligned basis momentum, structural basis].
        * Stage 3a: Horizon-specific term-structure residual RidgeCV (refit every 10 origins,
                    matured wall s + h <= t_0 - 1) clipped by 1-sigma horizon volatility envelope.
        * Stage 3b: Volatility-bounded asymmetric pullback correction.
        * Stage 3c: Cross-market confirmed shock regime router + smooth latent-center saturation.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import qr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV

import modelv1_0_utils as cu
from modelv1_0_features import (
    LATE_IDX,
    LATE_STEPS,
    SHORT_IDX,
    SHORT_STEPS,
    _sigmoid,
    causal_ewma_mae_combine,
)
from spot32 import data, features


def causal_select_fullrank_cols(X_tr: np.ndarray, r_thresh: float = 0.99) -> np.ndarray:
    """In-window collinearity pruning + column-pivoted QR full-rank selection (Paper Section 3.2).

    [Causal Guard] Fitted strictly inside the expanding training matrix X_tr (s + 1 <= t_0).
    Eliminates exact rank deficiency and ensures well-conditioned RidgeCV design matrices.
    """
    n, p = X_tr.shape
    std = np.std(X_tr, axis=0)
    cand = np.flatnonzero(std > 1.0002026e-10)
    if len(cand) == 0:
        return np.arange(min(1, p))
    Xc = X_tr[:, cand]
    Xn = (Xc - Xc.mean(axis=0)) / std[cand]
    C = (Xn.T @ Xn) / max(n, 1)

    # Greedy correlation pruning: drop columns with |r| > 0.99 against already kept columns
    kept_local: list[int] = []
    for i in range(len(cand)):
        if not kept_local or np.max(np.abs(C[i, kept_local])) <= r_thresh:
            kept_local.append(i)
    kept = cand[kept_local]

    # Column-pivoted QR rank verification guaranteeing full column rank
    if len(kept) > 1:
        Xk = X_tr[:, kept]
        Xk = (Xk - Xk.mean(axis=0)) / np.maximum(Xk.std(axis=0), 1.0001213e-10)
        _, R, piv = qr(Xk, mode="economic", pivoting=True)
        diag = np.abs(np.diag(R))
        rank = int(np.sum(diag > 1e-7 * max(diag[0], 1.0004501e-12)))
        kept = np.sort(kept[piv[:rank]])
    return kept


def location(
    inp: dict,
    full_origins: np.ndarray,
    tr_start_idx: int,
    *,
    ts_halflife: float = 40.0,
    ts_refit_step: int = 10,
    ts_gain: float = 0.75,
    ts_clip: float = 0.05,
    enable_hccf_augment: bool = True,
    enable_shock_router: bool = True,
    gbdt_seed: int = 42,
) -> dict[str, np.ndarray]:
    """Run strictly causal DF-AMEF modelv1.0 location estimation for Track 1 and Track 2.

    Returns a dictionary containing:
      - mu               : (n_o, 7) Track 2 latent log-return location centers (T+4..T+10)
      - actual_log_ret   : (n_o, 7) realized Track 2 cumulative log returns (NaN if unmatured)
      - actual_rel_late  : (n_o, 7) realized Track 2 simple relative returns
      - pred_short_123   : (n_o, 3) Track 1 point spot-price forecasts (T+1..T+3)
      - actual_short_123 : (n_o, 3) realized Track 1 spot prices
      - short_pre_log    : (n_o, 3) bounded Track 1 log-return signal prior to final smooth mapping
      - short_cap        : (n_o, 3) Track 1 volatility saturation envelope c_{t,h}
    """
    price = inp["price"]
    log_p = np.log(price)
    n_total = len(price)
    n_o = len(full_origins)
    H = data.HORIZON
    lvl = price[full_origins, None]

    # Realized future prices (used ONLY after maturity s + h <= t for online weights & evaluation)
    actual = np.full((n_o, H), np.nan)
    for idx_o, o in enumerate(full_origins):
        for j, h in enumerate(data.STEPS):
            if int(o) + int(h) < n_total:
                actual[idx_o, j] = price[int(o) + int(h)]
    actual_late = actual[:, LATE_IDX]
    actual_log_ret = np.log(actual_late / lvl)
    actual_rel_late = actual_late / lvl - 1.0

    basis_exact = inp["basis_exact"]
    X_struct = inp["X_struct"]
    g_rank = inp["g_rank"]
    cap_all = np.maximum(3.0 * inp["sig_ewma"][full_origins][:, None] * np.sqrt(data.STEPS)[None, :], 0.10)
    cap_late = cap_all[:, LATE_IDX]

    # ==================================================================
    # STAGE 1: Exact-Maturity Dual-View Experts (Refit every 20 origins)
    # ==================================================================
    # Drop 3 duplicate exchange columns already present in s2_df before wide-set estimation
    X_t1_use = np.delete(inp["X_full_t1"], [-8, -7, -5], axis=1)
    oof_slow_use = inp["oof_slow3"]
    med_roll60 = cu.rolling_causal_median(basis_exact, window=60)
    t1_experts = np.zeros((n_o, 2, 1), dtype=float)
    gb23_pred = np.zeros((n_o, 2), dtype=float)
    e3_all = np.zeros((n_o, H - 1), dtype=float)

    for b_s in range(0, n_o, data.REFIT_STEP):
        b_e = min(b_s + data.REFIT_STEP, n_o)
        b_orig = full_origins[b_s:b_e]
        fit_stop = int(b_orig[0]) + 1  # t_0 + 1; ensures training targets s + h <= t_0

        # 1a. T+1 dual-view learners: QR-pruned RidgeCV + full-feature HistGBDT (wall: s + 1 <= t_0)
        tr_h1 = np.arange(tr_start_idx, max(tr_start_idx, fit_stop - 1))
        if len(tr_h1) >= 40:
            X1_tr_full = np.nan_to_num(X_t1_use[tr_h1])
            X1_ev_full = np.nan_to_num(X_t1_use[b_orig])
            y1 = log_p[tr_h1 + 1] - log_p[tr_h1]
            cols = causal_select_fullrank_cols(X1_tr_full, r_thresh=0.99)
            sc1 = features.RobustScaling.fit(X1_tr_full[:, cols])
            p1_rg = RidgeCV(alphas=cu.ALPHAS_GRID).fit(
                sc1.transform(X1_tr_full[:, cols]), y1
            ).predict(sc1.transform(X1_ev_full[:, cols]))
            p1_gb = HistGradientBoostingRegressor(
                max_iter=60, max_depth=3, learning_rate=0.05,
                min_samples_leaf=15, l2_regularization=2.0, random_state=int(gbdt_seed),
            ).fit(X1_tr_full, y1).predict(X1_ev_full)
            t1_experts[b_s:b_e, 0, 0] = p1_rg
            t1_experts[b_s:b_e, 1, 0] = p1_gb

        # 1b. T+2 & T+3 direct nonlinear trees (exact maturity wall: s + h <= t_0)
        for jj, h_step in enumerate((2, 3)):
            tr_h = np.arange(tr_start_idx, max(tr_start_idx, fit_stop - h_step))
            if len(tr_h) >= 40:
                Xh_tr = np.nan_to_num(X_t1_use[tr_h])
                Xh_ev = np.nan_to_num(X_t1_use[b_orig])
                yh = log_p[tr_h + h_step] - log_p[tr_h]
                gb23_pred[b_s:b_e, jj] = HistGradientBoostingRegressor(
                    max_iter=60, max_depth=3, learning_rate=0.05,
                    min_samples_leaf=15, l2_regularization=2.0, random_state=int(gbdt_seed),
                ).fit(Xh_tr, yh).predict(Xh_ev)

        # 1c. T+2..T+10 structural basis-regime expert e3_all (exact maturity wall: s + h <= t_0)
        g = g_rank[b_orig]
        for j_h in range(1, H):
            h_step = int(data.STEPS[j_h])
            tr_h = np.arange(tr_start_idx, max(tr_start_idx, fit_stop - h_step))
            b_adj = basis_exact[b_orig, j_h] - med_roll60[b_orig, j_h]
            if len(tr_h) >= 40:
                X_c_tr = np.column_stack([basis_exact[tr_h, j_h], oof_slow_use[tr_h, j_h], X_struct[tr_h]])
                X_c_ev = np.column_stack([basis_exact[b_orig, j_h], oof_slow_use[b_orig, j_h], X_struct[b_orig]])
                ok = np.isfinite(X_c_tr).all(axis=1)
                sc_c = features.RobustScaling.fit(X_c_tr[ok])
                yh = log_p[tr_h[ok] + h_step] - log_p[tr_h[ok]]
                y_calm = RidgeCV(alphas=cu.ALPHAS_GRID).fit(
                    sc_c.transform(X_c_tr[ok]), yh
                ).predict(sc_c.transform(np.nan_to_num(X_c_ev)))
                e3_all[b_s:b_e, j_h - 1] = (1.0 - g) * y_calm + g * b_adj
            else:
                e3_all[b_s:b_e, j_h - 1] = b_adj

    # Causal EWMA-MAE combination of T+1 [RidgeCV, HistGBDT] (matured errors: s + 1 <= t)
    actual_t1_log = np.log(actual[:, [0]] / lvl)
    t1_comb, _ = causal_ewma_mae_combine(
        t1_experts, actual_t1_log, full_origins, np.array([1]),
        halflife=20.0, max_window=60, power=4.0,
    )
    t1_log_vec = t1_comb[:, 0]
    carry_t1_log = np.repeat(t1_comb[:, [0]], 7, axis=1)
    e3_short_23 = e3_all[:, :2]    # T+2, T+3
    favg_badj_log = e3_all[:, 2:]  # T+4..T+10

    # ==================================================================
    # TRACK 1 (Short Horizon T+1..T+3): Pure Point-Price Track
    #   Combines [carry-forward T+1, structural basis, direct tree] via
    #   matured EWMA-MAE weights (s + h <= t) + smooth bounded saturation.
    # ==================================================================
    actual_short_123 = actual[:, SHORT_IDX]
    actual_short_log = np.log(actual_short_123 / lvl)
    exp_23 = np.stack([np.repeat(t1_log_vec[:, None], 2, axis=1), e3_short_23, gb23_pred], axis=1)
    comb_23, _ = causal_ewma_mae_combine(
        exp_23, actual_short_log[:, [1, 2]], full_origins, np.array([2, 3]),
        halflife=12.0, max_window=50, power=4.0,
    )
    cap_123 = np.maximum(3.0 * inp["sig_ewma"][full_origins, None] * np.sqrt(SHORT_STEPS[None, :]), 0.06)
    short_pre_log = cap_123 * np.tanh(np.column_stack([t1_log_vec, comb_23]) / cap_123)
    # Two-stage smooth hyperbolic saturation bounds extreme short-horizon moves: c * tanh(tanh(u/c))
    pred_short_123 = lvl * np.exp(cap_123 * np.tanh(short_pre_log / cap_123))

    # ==================================================================
    # TRACK 2 (Long Horizon T+4..T+10): Stage 2 Base + Stage 3a-c
    # ==================================================================
    # Stage 2: 3-expert base [carry-forward T+1, sign-aligned basis momentum, structural basis]
    b_raw_late = basis_exact[full_origins][:, LATE_IDX]
    f5_o = inp["f_ret_5d"][full_origins, None]
    s3_o = inp["s_ret_3d"][full_origins, None]
    agree = (np.sign(b_raw_late) == np.sign(f5_o)) & (np.sign(b_raw_late) == np.sign(s3_o))
    h_sc = (LATE_STEPS[None, :] / 7.0) ** 0.5
    h_slope = (LATE_STEPS[None, :] / 7.0) ** 0.75
    e_aligned = b_raw_late + np.where(agree, 0.25 * h_sc * f5_o, 0.0)

    experts_base = np.stack([carry_t1_log, e_aligned, favg_badj_log], axis=1)
    comb_base_log, _ = causal_ewma_mae_combine(
        experts_base, actual_log_ret, full_origins, LATE_STEPS,
        halflife=12.0, max_window=50, power=4.0,
    )
    base_log = cap_late * np.tanh(comb_base_log / cap_late)

    # Stage 3a: Horizon-specific term-structure residual RidgeCV (refit every 10d, 1-sigma vol-bounded)
    vol20_o = inp["vol20_s"][full_origins]
    sigma_h = vol20_o[:, None] * np.sqrt(LATE_STEPS[None, :])
    base_res = actual_log_ret - base_log
    X_ts = inp["X_term_struct"]
    sig_o = inp.get("shock_signals", None)
    delta_ts = np.zeros((n_o, 7), dtype=float)
    alphas_ts = np.logspace(0.5, 4.0, 20)

    for b_s in range(0, n_o, ts_refit_step):
        b_e = min(b_s + ts_refit_step, n_o)
        b_orig = full_origins[b_s:b_e]
        fit_stop = int(b_orig[0]) + 1
        for jj, h in enumerate(LATE_STEPS):
            if enable_hccf_augment and sig_o is not None:
                if int(h) <= 6:
                    X_h = np.column_stack([X_ts, sig_o["signed_shock"]])
                else:
                    X_h = np.column_stack([X_ts, sig_o["wbill_z20"], sig_o["top20_net_chg5_L7"]])
            else:
                X_h = X_ts
            # [Causal Guard] Strictly matured residuals only: s + h <= t_0 - 1
            mat = np.where((full_origins + int(h) <= fit_stop - 1) & np.isfinite(base_res[:, jj]))[0]
            if len(mat) < 35:
                continue
            tr_o = full_origins[mat]
            y_r = base_res[mat, jj]
            ages = (len(mat) - 1) - np.arange(len(mat), dtype=float)
            sw = np.exp(-np.log(2.0) * ages / float(ts_halflife))
            sc = features.RobustScaling.fit(X_h[tr_o])
            d_raw = RidgeCV(alphas=alphas_ts).fit(
                sc.transform(X_h[tr_o]), y_r, sample_weight=sw
            ).predict(sc.transform(X_h[b_orig]))
            c_lim = np.minimum(ts_clip, sigma_h[b_s:b_e, jj])
            delta_ts[b_s:b_e, jj] = np.clip(d_raw, -c_lim, c_lim)

    # Stage 3b: Volatility-bounded asymmetric pullback correction (Supplement Eqs. S1–S4)
    pb = inp["pb"]
    hv_over_o = pb["hv_overbought"][full_origins, None]
    peak_stall_o = pb["peak_stall"][full_origins, None]
    bull_dip_o = pb["bull_dip"][full_origins, None]
    delta_pb = np.clip((-0.018 * hv_over_o + 0.08 * peak_stall_o + 0.008 * bull_dip_o) * h_sc, -0.05, 0.03)
    pb_lim = np.minimum(ts_clip, sigma_h)
    quiet_log = base_log + ts_gain * delta_ts + np.clip(1.5 * delta_pb, -pb_lim, pb_lim)

    # Stage 3c: Cross-market confirmed shock regime router (Paper Section 3.4)
    if enable_shock_router and sig_o is not None:
        f3 = sig_o["f_ret3"][full_origins, None]
        f5 = sig_o["f_ret5"][full_origins, None]
        s3 = sig_o["s_ret3"][full_origins, None]
        s5 = sig_o["s_ret5"][full_origins, None]
        f_z3 = sig_o["f_z3"][full_origins, None]
        vz = np.maximum(sig_o["vol_z20"][full_origins, None], 0.0)
        vf_f = sig_o["vol_fast_f3"][full_origins, None]
        vs_f = sig_o["vol_slow_f20"][full_origins, None]
        vf_s = sig_o["vol_fast_s3"][full_origins, None]
        vol_ratio_f = vf_f / np.clip(vs_f, 0.002, None)

        # Spot-to-futures volatility pass-through and 3-condition directional confirmation
        rho_pass = np.clip(vf_s / np.clip(vf_f, 0.002, None), 0.15, 1.0)
        fut_consistent = (np.sign(f3) == np.sign(f5)) & (np.abs(f3) > 1e-6)
        spot_confirm = (np.sign(s3) == np.sign(f3)) | (np.sign(s5) == np.sign(f3))
        basis_confirm = (np.sign(b_raw_late) == np.sign(f3)) | (np.abs(s3) > 0.5 * np.abs(f3))
        confirmed = fut_consistent & spot_confirm & basis_confirm

        p_shock_raw = _sigmoid(2.2 * (np.maximum(np.abs(f_z3), vol_ratio_f) - 1.45))
        p_conf = np.where(confirmed, p_shock_raw, 0.15 * p_shock_raw)

        vol_eff_fast = np.maximum(vf_s, rho_pass * vf_f)
        vol_cap_ref = np.maximum(vol_eff_fast, inp["vol20_s"][full_origins, None])
        cap_eff = np.clip(3.2 * vol_cap_ref * np.sqrt(LATE_STEPS[None, :]), 0.03, 0.35)

        fast_anchor, _ = causal_ewma_mae_combine(
            np.stack([e_aligned, favg_badj_log], axis=1),
            actual_log_ret, full_origins, LATE_STEPS,
            halflife=6.0, max_window=30, power=4.0,
        )
        imp_mag = np.clip(0.26 * rho_pass * f3 * h_slope * (1.0 + 0.18 * np.minimum(vz, 2.0)), -0.09, 0.09)
        e_breakout = 0.50 * fast_anchor + 0.50 * (base_log + ts_gain * delta_ts) + np.where(confirmed, imp_mag, 0.0)

        rt_log = (1.0 - p_conf) * quiet_log + p_conf * e_breakout
        final_log, _ = causal_ewma_mae_combine(
            np.stack([quiet_log, rt_log], axis=1),
            actual_log_ret, full_origins, LATE_STEPS,
            halflife=10.0, max_window=40, power=4.0,
        )
    else:
        final_log = quiet_log
        cap_eff = cap_late

    # Smooth saturation of latent location center only (outer-band probabilities remain supported)
    bound = 0.10 * np.sqrt(LATE_STEPS / 10.0)
    cap_eff = np.minimum(1.25 * cap_eff, np.where(final_log >= 0, np.log1p(bound), -np.log1p(-bound)))
    mu = cap_eff * np.tanh(final_log / cap_eff)

    return dict(
        mu=mu,
        actual_log_ret=actual_log_ret,
        actual_rel_late=actual_rel_late,
        pred_short_123=pred_short_123,
        actual_short_123=actual_short_123,
        short_pre_log=short_pre_log,
        short_cap=cap_123,
    )
