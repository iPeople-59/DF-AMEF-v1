"""Strictly causal Walk-Forward baseline, ML, and literature benchmarks for Spot 2.4:
- ARIMA_Spot: Recursive ARIMA(5,1,0) on log spot price (full visible spot history)
- SVR_RBF_Spot: Multi-horizon RBF-kernel SVR on post-listing joint (spot + same-day futures + GFEX) features
- Nonlinear_HGB_Spot: Multi-horizon HistGradientBoostingRegressor (L1) on post-listing joint features
- Wang_PrefixVMD_NN: Strictly causal Prefix-VMD (K=5) + 2-layer MLP (Wang et al. adaptation)
- Huang_SVMD_HLR_MinT: Strictly causal SVMD (K=5) + Hurst grouping + Ridge HLR + MinT reconciliation (Huang et al. adaptation)
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

from . import data, features


VMD_WINDOW = 600  # Strictly causal trailing window for VMD/SVMD (keeps runtime tractable on 1,866-day series)


def causal_vmd(signal: np.ndarray, k: int = 5, alpha: float = 2000.0, max_iter: int = 120) -> np.ndarray:
    """Pure-NumPy VMD on a strictly visible prefix signal (zero lookahead)."""
    n = len(signal)
    pad = n // 2
    mirrored = np.pad(np.asarray(signal, dtype=float), pad, mode="symmetric")
    spec = np.fft.rfft(mirrored)
    freqs = np.fft.rfftfreq(len(mirrored))
    modes = np.zeros((k, len(spec)), dtype=complex)
    total = np.zeros_like(spec)
    centers = np.arange(k, dtype=float) * (0.5 / k)
    denoms = 1.0 + 2.0 * alpha * (freqs - centers[:, None]) ** 2
    pos = freqs > 0
    for _ in range(max_iter):
        delta = 0.0
        for m in range(k):
            prev = modes[m].copy()
            rem = total - prev
            cur = (spec - rem) / denoms[m]
            total = rem + cur
            modes[m] = cur
            diff = cur - prev
            delta += 2.0 * np.vdot(diff, diff).real / len(mirrored)
            w = np.abs(cur) ** 2
            if w.sum() > 0:
                centers[m] = np.dot(freqs[pos], w[pos]) / w.sum()
            denoms[m] = 1.0 + 2.0 * alpha * (freqs - centers[m]) ** 2
        if delta < 1e-6:
            break
    order = np.argsort(centers, kind="stable")
    return np.fft.irfft(modes[order], n=len(mirrored), axis=1).T[pad:pad + n]


def _hurst_rs(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 32 or np.std(x) < 1e-12:
        return 0.5
    lags = [8, 16, 32, 64]
    rs_vals, ns = [], []
    for L in lags:
        if L >= n:
            continue
        m = n // L
        rs_block = []
        for b in range(m):
            seg = x[b * L:(b + 1) * L]
            dev = np.cumsum(seg - seg.mean())
            r = float(np.max(dev) - np.min(dev))
            s = float(np.std(seg, ddof=1))
            if s > 1e-12:
                rs_block.append(r / s)
        if rs_block:
            rs_vals.append(np.mean(rs_block))
            ns.append(L)
    if len(ns) < 2:
        return 0.5
    slope = np.polyfit(np.log(ns), np.log(rs_vals), 1)[0]
    return float(np.clip(slope, 0.05, 0.99))


def fit_predict_arima_block(spot_arr: np.ndarray, fit_stop: int, block_origins: np.ndarray,
                            p_order: int = 5) -> np.ndarray:
    """Strictly causal ARIMA(5,1,0), rolled forward over the configured spot horizon."""
    log_s = np.log(spot_arr)
    dlog = np.diff(log_s[:fit_stop])
    n = len(dlog)
    X_ar = np.column_stack([np.ones(n - p_order)] + [dlog[p_order - 1 - k:n - 1 - k] for k in range(p_order)])
    y_ar = dlog[p_order:]
    reg = np.eye(p_order + 1) * 1e-4
    reg[0, 0] = 0.0
    coef = np.linalg.solve(X_ar.T @ X_ar + reg, X_ar.T @ y_ar)

    preds = np.empty((len(block_origins), data.HORIZON), dtype=float)
    for i, t in enumerate(block_origins):
        t_int = int(t)
        hist = list(np.diff(log_s[t_int - p_order:t_int + 1]))
        cur_log = float(log_s[t_int])
        for h in range(data.HORIZON):
            x_vec = np.r_[1.0, hist[-1:-p_order - 1:-1]]
            nxt_d = float(np.clip(x_vec @ coef, -0.10, 0.10))
            cur_log += nxt_d
            preds[i, h] = float(np.exp(cur_log))
            hist.append(nxt_d)
    return preds


def fit_predict_svr_block(X_joint: np.ndarray, spot_arr: np.ndarray, tr_origins: np.ndarray,
                          block_origins: np.ndarray) -> np.ndarray:
    """Strictly causal RBF-kernel SVR multi-horizon benchmark on post-listing joint features."""
    X_tr_raw = X_joint[tr_origins]
    X_ev_raw = X_joint[block_origins]
    sc = features.RobustScaling.fit(X_tr_raw)
    X_tr = sc.transform(X_tr_raw)
    X_ev = sc.transform(X_ev_raw)
    Y_tr = spot_arr[tr_origins[:, None] + data.STEPS] / spot_arr[tr_origins, None] - 1.0

    preds_rel = np.empty((len(block_origins), data.HORIZON), dtype=float)
    for h_idx in range(data.HORIZON):
        svr = SVR(kernel="rbf", C=0.5, epsilon=0.01, gamma="scale")
        svr.fit(X_tr, Y_tr[:, h_idx])
        preds_rel[:, h_idx] = np.clip(svr.predict(X_ev), -0.45, 0.45)
    return spot_arr[block_origins, None] * (1.0 + preds_rel)


def fit_predict_hgb_block(X_joint: np.ndarray, spot_arr: np.ndarray, tr_origins: np.ndarray,
                          block_origins: np.ndarray) -> np.ndarray:
    """Strictly causal HistGradientBoosting (L1 loss) multi-horizon benchmark on post-listing joint features."""
    X_tr = X_joint[tr_origins]
    X_ev = X_joint[block_origins]
    Y_tr = spot_arr[tr_origins[:, None] + data.STEPS] / spot_arr[tr_origins, None] - 1.0

    preds_rel = np.empty((len(block_origins), data.HORIZON), dtype=float)
    for h_idx in range(data.HORIZON):
        reg = HistGradientBoostingRegressor(
            loss="absolute_error", max_depth=3, learning_rate=0.05,
            max_iter=80, min_samples_leaf=20, l2_regularization=2.0, random_state=42 + h_idx,
        )
        reg.fit(X_tr, Y_tr[:, h_idx])
        preds_rel[:, h_idx] = np.clip(reg.predict(X_ev), -0.45, 0.45)
    return spot_arr[block_origins, None] * (1.0 + preds_rel)


def fit_predict_wang_block(spot_arr: np.ndarray, fit_stop: int, block_origins: np.ndarray) -> np.ndarray:
    """Strictly causal Wang Prefix-VMD (K=5) + 2-layer MLP benchmark on Spot Price."""
    w0 = max(0, fit_stop - VMD_WINDOW)
    sig_tr = spot_arr[w0:fit_stop]
    modes_tr = causal_vmd(sig_tr, k=5)
    lags = (0, 1, 2, 5, 10)
    tr_orig = data.complete_paths(sig_tr, 15, len(sig_tr))

    def make_X(modes: np.ndarray, origs: np.ndarray) -> np.ndarray:
        return np.hstack([modes[origs - L] for L in lags])

    X_tr_raw = make_X(modes_tr, tr_orig)
    sc = features.RobustScaling.fit(X_tr_raw)
    X_tr = sc.transform(X_tr_raw)
    Y_tr = sig_tr[tr_orig[:, None] + data.STEPS]
    y_mean, y_std = float(Y_tr.mean()), max(float(Y_tr.std()), 1e-4)

    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16), activation="relu", alpha=1e-2,
        max_iter=300, random_state=42, early_stopping=False,
    )
    mlp.fit(X_tr, (Y_tr - y_mean) / y_std)

    preds = np.empty((len(block_origins), data.HORIZON), dtype=float)
    for i, t in enumerate(block_origins):
        t_int = int(t)
        s0 = max(0, t_int + 1 - VMD_WINDOW)
        sig_t = spot_arr[s0:t_int + 1]
        modes_t = causal_vmd(sig_t, k=5)
        x_t = sc.transform(make_X(modes_t, np.array([len(sig_t) - 1])))
        preds[i] = np.clip(mlp.predict(x_t)[0] * y_std + y_mean, 1.0, 60.0)
    return preds


def fit_predict_huang_block(spot_arr: np.ndarray, fit_stop: int, block_origins: np.ndarray) -> np.ndarray:
    """Strictly causal Huang SVMD (K=5) + Hurst grouping + Ridge HLR + MinT reconciliation on Spot Price."""
    w0 = max(0, fit_stop - VMD_WINDOW)
    sig_tr = spot_arr[w0:fit_stop]
    modes_tr = causal_vmd(sig_tr, k=5, alpha=2500.0)
    hursts = [_hurst_rs(modes_tr[:, j]) for j in range(5)]
    groups = [[], [], []]
    for j, h_val in enumerate(hursts):
        if h_val >= 0.65:
            groups[0].append(j)
        elif h_val >= 0.45:
            groups[1].append(j)
        else:
            groups[2].append(j)
    active_groups = [g for g in groups if g]
    if len(active_groups) == 1:
        active_groups = [[0, 1], [2, 3], [4]]

    lags = (0, 1, 2, 5, 10)
    tr_orig = data.complete_paths(sig_tr, 15, len(sig_tr))
    G_tr = np.column_stack([modes_tr[:, g].sum(axis=1) for g in active_groups])
    all_series_tr = np.column_stack([sig_tr, G_tr])
    n_ser = all_series_tr.shape[1]

    models_hlr = []
    resid_mat = np.zeros((len(tr_orig), n_ser), dtype=float)
    scalers = []
    for s_idx in range(n_ser):
        ser = all_series_tr[:, s_idx]
        X_s = np.column_stack([ser[tr_orig - L] for L in lags])
        sc = features.RobustScaling.fit(X_s)
        scalers.append(sc)
        X_sc = sc.transform(X_s)
        Y_s = ser[tr_orig[:, None] + data.STEPS]
        reg = Ridge(alpha=5.0).fit(X_sc, Y_s)
        models_hlr.append(reg)
        resid_mat[:, s_idx] = Y_s[:, 0] - reg.predict(X_sc)[:, 0]

    m_bot = len(active_groups)
    S = np.vstack([np.ones((1, m_bot)), np.eye(m_bot)])
    W_diag = np.maximum(np.var(resid_mat, axis=0), 1e-6)
    W_inv = np.diag(1.0 / W_diag)
    P = np.linalg.solve(S.T @ W_inv @ S, S.T @ W_inv)
    reconcile_top = (S @ P)[0]

    preds = np.empty((len(block_origins), data.HORIZON), dtype=float)
    for i, t in enumerate(block_origins):
        t_int = int(t)
        s0 = max(0, t_int + 1 - VMD_WINDOW)
        sig_t = spot_arr[s0:t_int + 1]
        modes_t = causal_vmd(sig_t, k=5, alpha=2500.0)
        G_t = np.column_stack([modes_t[:, g].sum(axis=1) for g in active_groups])
        all_t = np.column_stack([sig_t, G_t])
        last_idx = len(sig_t) - 1
        base_f = np.empty((n_ser, data.HORIZON), dtype=float)
        for s_idx in range(n_ser):
            ser = all_t[:, s_idx]
            x_t = scalers[s_idx].transform(np.array([[ser[last_idx - L] for L in lags]]))
            base_f[s_idx] = models_hlr[s_idx].predict(x_t)[0]
        preds[i] = np.clip(reconcile_top @ base_f, 1.0, 60.0)
    return preds
