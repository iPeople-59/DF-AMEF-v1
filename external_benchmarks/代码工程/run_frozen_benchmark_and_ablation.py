# Standalone extraction of the original estimator helpers.
from dataclasses import dataclass
from types import SimpleNamespace
import time,warnings
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning)
data=SimpleNamespace(HORIZON=10, REFIT_STEP=20, STEPS=np.arange(1,11))
ALL_STEPS=data.STEPS
SHORT_IDX = np.array([0, 1, 2])    # 0-based indices 0..2
LATE_STEPS = np.arange(4, 11)      # Track 2: T+4..T+10 Pure Direction & 6-Bin/3-Bin Probabilities
LATE_IDX = np.arange(3, 10)        # 0-based indices 3..9
TRACK2_MAG_CUTS = (0.05, 0.10)
TRACK2_PRICE_MULTIPLIERS = np.array([
    1 - TRACK2_MAG_CUTS[1], 1 - TRACK2_MAG_CUTS[0], 1.0,
    1 + TRACK2_MAG_CUTS[0], 1 + TRACK2_MAG_CUTS[1],
])
TRACK2_LOG_CUTS = np.log(TRACK2_PRICE_MULTIPLIERS)
QS_QUANTILE = np.array([0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95], dtype=float)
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


cu=SimpleNamespace(vmd_decompose=vmd_decompose,ALPHAS_GRID=ALPHAS_GRID)
features=SimpleNamespace(RobustScaling=RobustScaling)
def gaussian_params_to_probs6(mu_2d: np.ndarray, sigma_2d: np.ndarray) -> dict[str, np.ndarray]:
    """Convert external predictive Gaussian (mu_2d, sigma_2d) in log-return space directly to 6-bin/3-bin."""
    n_o, n_h = mu_2d.shape
    cuts = TRACK2_LOG_CUTS[None, None, :]  # (1, 1, 5)
    sig = np.clip(sigma_2d, 0.004, 0.40)[..., None]
    cdf = np.clip(norm.cdf((cuts - mu_2d[..., None]) / sig), 1e-5, 1.0 - 1e-5)
    b6 = np.empty((n_o, n_h, 6), dtype=float)
    b6[..., 0] = cdf[..., 0]
    b6[..., 1] = np.maximum(cdf[..., 1] - cdf[..., 0], 1e-5)
    b6[..., 2] = np.maximum(cdf[..., 2] - cdf[..., 1], 1e-5)
    b6[..., 3] = np.maximum(cdf[..., 3] - cdf[..., 2], 1e-5)
    b6[..., 4] = np.maximum(cdf[..., 4] - cdf[..., 3], 1e-5)
    b6[..., 5] = np.maximum(1.0 - cdf[..., 4], 1e-5)
    b6 /= b6.sum(axis=-1, keepdims=True)
    p_up = np.clip(b6[..., 3:6].sum(axis=-1), 1e-4, 1.0 - 1e-4)
    dir_is_up = p_up >= 0.5
    c3 = np.where(dir_is_up[..., None], b6[..., 3:6], b6[..., 2::-1])
    c3 /= np.clip(c3.sum(axis=-1, keepdims=True), 1e-8, None)
    return {"probs_6bin": b6, "p_up": p_up, "dir_is_up": dir_is_up, "cond_probs_3bin": c3}


def quantile_grid_to_probs6(q_preds: np.ndarray) -> dict[str, np.ndarray]:
    """Convert 9-quantile predictions (n_o, 7, 9) directly to ordered 6-bin probabilities."""
    n_o, n_h, _ = q_preds.shape
    probs_6bin = np.zeros((n_o, n_h, 6), dtype=float)
    cond3 = np.zeros((n_o, n_h, 3), dtype=float)
    p_up = np.full((n_o, n_h), 0.5, dtype=float)
    cuts = TRACK2_LOG_CUTS

    for i in range(n_o):
        for j in range(n_h):
            qv = np.sort(q_preds[i, j])
            sigma_tail = max(float((qv[-1] - qv[0]) / 3.29), 0.005)
            cdf = np.empty(5, dtype=float)
            for k, c in enumerate(cuts):
                if c <= qv[0]:
                    cdf[k] = float(norm.cdf(norm.ppf(QS_QUANTILE[0]) + (c - qv[0]) / sigma_tail))
                elif c >= qv[-1]:
                    cdf[k] = float(norm.cdf(norm.ppf(QS_QUANTILE[-1]) + (c - qv[-1]) / sigma_tail))
                else:
                    cdf[k] = float(np.interp(c, qv, QS_QUANTILE))
            cdf = np.clip(np.maximum.accumulate(cdf), 1e-5, 1.0 - 1e-5)
            b6 = np.array([
                cdf[0], max(cdf[1] - cdf[0], 1e-5), max(cdf[2] - cdf[1], 1e-5),
                max(cdf[3] - cdf[2], 1e-5), max(cdf[4] - cdf[3], 1e-5), max(1.0 - cdf[4], 1e-5),
            ], dtype=float)
            b6 /= b6.sum()
            probs_6bin[i, j] = b6
            pu = float(np.clip(b6[3:6].sum(), 1e-4, 1.0 - 1e-4))
            p_up[i, j] = pu
            c3 = b6[3:6].copy() if pu >= 0.5 else b6[0:3][::-1].copy()
            c3 /= max(c3.sum(), 1e-8)
            cond3[i, j] = c3
    return {"probs_6bin": probs_6bin, "p_up": p_up, "dir_is_up": p_up >= 0.5, "cond_probs_3bin": cond3}


# =====================================================================
# Part A: 8 Modern (2020-2025) External Models
# =====================================================================
def build_tvecm_features(inp: dict) -> np.ndarray:
    ls = np.log(np.clip(inp["price"], 1e-6, None))
    lf = np.log(np.clip(inp["fut_target"], 1e-6, None))
    ds = pd.Series(ls).diff(1).fillna(0.0)
    df = pd.Series(lf).diff(1).fillna(0.0)
    cols = [ds.shift(k).fillna(0.0).to_numpy(float) for k in range(5)]
    cols += [df.shift(k).fillna(0.0).to_numpy(float) for k in range(5)]
    cols.append(lf - ls)
    return np.nan_to_num(np.column_stack(cols))


def build_dlinear_features(inp: dict, lookback: int = 20, ma_win: int = 5) -> np.ndarray:
    ls = pd.Series(np.log(np.clip(inp["price"], 1e-6, None)))
    trend = ls.rolling(ma_win, min_periods=1).mean()
    seas = ls - trend
    n = len(ls)
    feats = np.zeros((n, 2 * lookback), dtype=float)
    ls_arr, tr_arr, se_arr = ls.to_numpy(float), trend.to_numpy(float), seas.to_numpy(float)
    for k in range(lookback):
        feats[k:, k] = (tr_arr[:n - k] if k > 0 else tr_arr) - ls_arr[k:]
        feats[k:, lookback + k] = se_arr[:n - k] if k > 0 else se_arr
    return np.nan_to_num(feats)


def build_revin_features(inp: dict, lookback: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal RevIN (Kim et al., ICLR 2022) normalization over trailing 20d [spot, futures]."""
    ls = pd.Series(np.log(np.clip(inp["price"], 1e-6, None)))
    lf = pd.Series(np.log(np.clip(inp["fut_target"], 1e-6, None)))
    mu_s = ls.rolling(lookback, min_periods=5).mean().fillna(ls)
    sd_s = ls.rolling(lookback, min_periods=5).std().fillna(0.015).clip(lower=0.005)
    mu_f = lf.rolling(lookback, min_periods=5).mean().fillna(lf)
    sd_f = lf.rolling(lookback, min_periods=5).std().fillna(0.015).clip(lower=0.005)
    ns = (ls - mu_s) / sd_s
    nf = (lf - mu_f) / sd_f
    cols = [ns.shift(k).fillna(0.0).to_numpy(float) for k in range(10)]
    cols += [nf.shift(k).fillna(0.0).to_numpy(float) for k in range(10)]
    return np.nan_to_num(np.column_stack(cols)), sd_s.to_numpy(float)


def fit_predict_chrono_mlp(X_tr: np.ndarray, Y_tr: np.ndarray, X_ev: np.ndarray, seed: int = 42) -> np.ndarray:
    n = len(X_tr)
    val_n = max(12, int(round(0.15 * n)))
    if n <= val_n + 15:
        return np.repeat(Y_tr.mean(axis=0, keepdims=True), len(X_ev), axis=0)
    sp = n - val_n
    X_in, Y_in, X_va, Y_va = X_tr[:sp], Y_tr[:sp], X_tr[sp:], Y_tr[sp:]
    mu, sd = Y_in.mean(axis=0), np.maximum(Y_in.std(axis=0), 1e-6)
    mlp = MLPRegressor(
        hidden_layer_sizes=(32, 16), activation="relu", alpha=1.0,
        learning_rate_init=0.005, max_iter=1, warm_start=True,
        early_stopping=False, shuffle=False, random_state=seed,
    )
    best_loss, best_c, best_b, no_imp = np.inf, None, None, 0
    for _ in range(150):
        mlp.fit(X_in, (Y_in - mu) / sd)
        vloss = float(np.mean((mlp.predict(X_va) - (Y_va - mu) / sd) ** 2))
        if vloss < best_loss - 1e-5:
            best_loss = vloss
            best_c = [c.copy() for c in mlp.coefs_]
            best_b = [b.copy() for b in mlp.intercepts_]
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= 12:
                break
    if best_c is not None:
        mlp.coefs_, mlp.intercepts_ = best_c, best_b
    return mlp.predict(X_ev) * sd + mu


def run_conformal_pid_futures(
    basis_10: np.ndarray, actual_ret_10: np.ndarray, origins: np.ndarray, base_vol60: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Angelopoulos et al. (NeurIPS 2023) Conformal PID controller on matched futures basis.
    Updates bias correction + multiplicative conformal scale strictly on matured residuals (s + h < orig).
    """
    n_o, H = basis_10.shape
    ctr = basis_10.copy()
    sig = base_vol60[:, None] * np.sqrt(ALL_STEPS[None, :])
    decay20 = np.exp(-np.log(2.0) / 20.0)
    res_mat = actual_ret_10 - basis_10

    for i in range(n_o):
        orig = origins[i]
        for j, h in enumerate(ALL_STEPS):
            mat = np.where((origins + int(h) < orig) & np.isfinite(res_mat[:, j]))[0]
            if len(mat) < 10:
                continue
            r_m = res_mat[mat, j]
            ages = (len(mat) - 1) - np.arange(len(mat), dtype=float)
            w = decay20 ** ages
            w /= w.sum()
            bias_int = float(np.sum(w * r_m))
            e_last = float(r_m[-1])
            ctr[i, j] = basis_10[i, j] + 0.55 * bias_int + 0.15 * e_last
            # Online PID conformal scale adaptation targeting 1-sigma (0.6827) coverage
            s_base = float(sig[i, j])
            errs_abs = np.abs(r_m[-40:] - bias_int) / np.maximum(s_base, 1e-4)
            q68 = float(np.quantile(errs_abs, 0.6827)) if len(errs_abs) >= 10 else 1.0
            sig[i, j] = float(np.clip(s_base * np.clip(q68, 0.5, 2.5), 0.004, 0.40))
    return ctr, sig


def run_causal_vmd_gbdt(
    log_p: np.ndarray, origins: np.ndarray, K: int = 4, lags: int = 5, refit_step: int = data.REFIT_STEP
) -> np.ndarray:
    """Strictly causal expanding (0..o) VMD at EVERY origin + nonlinear HistGBDT readout
    refitted every REFIT_STEP=20 trading days on strictly matured IMF labels (Zhao et al. 2024 ASC style).
    """
    t0 = time.time()
    H = data.HORIZON
    n_o = len(origins)
    pred_log_px = np.zeros((n_o, H), dtype=float)
    for b_s in range(0, n_o, refit_step):
        b_e = min(b_s + refit_step, n_o)
        o0 = int(origins[b_s])
        seg0 = log_p[:o0 + 1]
        me0 = float(seg0.mean())
        L0 = len(seg0)
        if L0 < 50:
            for io in range(b_s, b_e):
                pred_log_px[io] = log_p[int(origins[io])]
            continue
        u0 = cu.vmd_decompose(seg0 - me0, K=K, max_iter=100)
        tr0 = np.arange(lags, L0 - H)
        models_kj = [[None] * H for _ in range(K)]
        for k in range(K):
            uk = u0[k]
            X_tr = np.column_stack([uk[tr0 - l] for l in range(lags)])
            Y_tr = uk[tr0[:, None] + ALL_STEPS] - uk[tr0, None]
            for j in range(H):
                models_kj[k][j] = HistGradientBoostingRegressor(
                    max_iter=20, max_depth=2, max_bins=64, learning_rate=0.10,
                    min_samples_leaf=15, l2_regularization=2.0, random_state=42,
                ).fit(X_tr, Y_tr[:, j])
        for io in range(b_s, b_e):
            o = int(origins[io])
            seg = log_p[:o + 1]
            me = float(seg.mean())
            L = len(seg)
            u = u0 if o == o0 else cu.vmd_decompose(seg - me, K=K, max_iter=100)
            sp = np.full(H, me, dtype=float)
            for k in range(K):
                uk = u[k]
                x_ev = np.array([[uk[L - 1 - l] for l in range(lags)]])
                for j in range(H):
                    sp[j] += uk[L - 1] + float(models_kj[k][j].predict(x_ev)[0])
            pred_log_px[io] = sp
    lvl = np.exp(log_p[origins, None])
    print(f"    Causal_VMD_GBDT finished {n_o} origins in {time.time() - t0:.1f}s")
    return np.log(np.exp(pred_log_px) / lvl)
