"""Spot 3.0 Pure-Linear Convex Models (H=15, Core Focus T+1..T+10):
1. fit_data_driven_ecm_30: Statistics-driven unpenalized dominance anchor alpha_h in [0, 1]
   (ZERO L2 shrinkage toward T+0!) + parsimonious linear structural residual (wbill_z20 + term_spread_chg5d + slow OOF).
2. fit_t1_linear: Dedicated T+1 pure-linear head with C1 tail-underestimation + C1 false-chase penalties.
3. fit_stage1_slow_linear & fit_convex_linear_24 & fit_tail_classifier for apples-to-apples controls.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from . import features

TAIL_EPS = 0.05


def _huber_val_grad(r: np.ndarray, delta: float):
    abs_r = np.abs(r)
    quad = abs_r <= delta
    val = np.where(quad, 0.5 * r * r, delta * (abs_r - 0.5 * delta))
    grad = np.where(quad, r, delta * np.sign(r))
    return val, grad


def _smooth_pos_hinge_val_grad(u: np.ndarray, eps: float = TAIL_EPS):
    pos = u > 0.0
    quad = pos & (u <= eps)
    lin = u > eps
    val = np.where(quad, 0.5 * u * u / eps, np.where(lin, u - 0.5 * eps, 0.0))
    grad = np.where(quad, u / eps, np.where(lin, 1.0, 0.0))
    return val, grad


@dataclass(frozen=True)
class LinearFit:
    scaler: features.RobustScaling
    weights: np.ndarray
    t_scale: float

    def predict(self, X_raw: np.ndarray) -> np.ndarray:
        X = np.column_stack([np.ones(len(X_raw)), self.scaler.transform(X_raw)])
        return X @ self.weights


@dataclass(frozen=True)
class DataDrivenECMFit:
    alpha_h: np.ndarray               # (H_long,) statistics-driven futures dominance weights in [0, 1]
    scaler_struct: features.RobustScaling | None
    weights_struct: np.ndarray | None # (p_s + 1, H_long)
    gamma_slow: np.ndarray | None     # (H_long,) weight on Stage-1 slow OOF

    def predict(self, basis: np.ndarray, X_struct: np.ndarray | None = None,
                slow_oof: np.ndarray | None = None) -> np.ndarray:
        # basis: (n,) or (n, H_long)
        if basis.ndim == 1:
            out = basis[:, None] * self.alpha_h[None, :]
        else:
            out = basis * self.alpha_h[None, :]
        if self.weights_struct is not None and self.scaler_struct is not None and X_struct is not None:
            Xs = np.column_stack([np.ones(len(X_struct)), self.scaler_struct.transform(X_struct)])
            out = out + Xs @ self.weights_struct
        if self.gamma_slow is not None and slow_oof is not None:
            out = out + slow_oof * self.gamma_slow[None, :]
        return out


def fit_data_driven_ecm_30(basis: np.ndarray, Y_log: np.ndarray, *,
                           X_struct: np.ndarray | None = None,
                           slow_oof: np.ndarray | None = None,
                           lam_alpha_smooth: float = 0.05,
                           lam_struct_ridge: float = 1.5,
                           lam_struct_smooth: float = 1.0,
                           lam_drift: float = 4.0) -> DataDrivenECMFit:
    """Statistics-driven dominance anchor alpha_h in [0, 1] (ZERO shrinkage toward 0!) + linear structural residual.
    Model:
      y_hat_{t,h} = alpha_h * basis_{t,h} + intercept_h + w_h^T x_struct_t + gamma_h * slow_oof_{t,h}
    """
    n, h_count = Y_log.shape
    b_mat = basis[:, None] * np.ones((1, h_count)) if basis.ndim == 1 else np.asarray(basis, dtype=float)
    sig_h = np.maximum(np.sqrt(np.mean(Y_log ** 2, axis=0)), 1e-4)  # per-horizon scale!

    use_struct = X_struct is not None and X_struct.shape[1] > 0
    use_slow = slow_oof is not None

    if use_struct:
        sc_s = features.RobustScaling.fit(X_struct)
        Xs_aug = np.column_stack([np.ones(n), sc_s.transform(X_struct)])
        ps = Xs_aug.shape[1]
    else:
        sc_s, Xs_aug, ps = None, None, 0

    n_a = h_count
    n_s = ps * h_count if use_struct else 0
    n_g = h_count if use_slow else 0

    def obj_and_grad(theta: np.ndarray):
        alpha = theta[:n_a]
        pred = b_mat * alpha[None, :]
        if use_struct:
            W = theta[n_a:n_a + n_s].reshape(ps, h_count)
            pred = pred + (Xs_aug @ W) * sig_h[None, :]
        if use_slow:
            gam = theta[n_a + n_s:]
            pred = pred + slow_oof * gam[None, :]

        res = (pred - Y_log) / sig_h[None, :]
        v, g = _huber_val_grad(res, 1.0)
        loss = float(v.sum() / (n * h_count))
        grad_pred = (g / sig_h[None, :]) / (n * h_count)

        # Gradient for alpha (ZERO L2 penalty toward 0! Only light cross-horizon smoothness)
        grad_a = np.sum(grad_pred * b_mat, axis=0)
        if lam_alpha_smooth > 0.0 and h_count > 1:
            da = alpha[1:] - alpha[:-1]
            loss += 0.5 * lam_alpha_smooth * float(np.dot(da, da)) / h_count
            grad_a[1:] += lam_alpha_smooth * da / h_count
            grad_a[:-1] -= lam_alpha_smooth * da / h_count

        grads = [grad_a]

        if use_struct:
            grad_W = (Xs_aug.T @ (grad_pred * sig_h[None, :]))
            b0 = W[0:1, :]
            loss += 0.5 * lam_drift * float(np.sum(b0 * b0)) / h_count
            grad_W[0:1, :] += lam_drift * b0 / h_count
            Wf = W[1:, :]
            loss += 0.5 * lam_struct_ridge * float(np.sum(Wf * Wf)) / h_count
            grad_W[1:, :] += lam_struct_ridge * Wf / h_count
            if lam_struct_smooth > 0.0 and h_count > 1:
                dW = W[:, 1:] - W[:, :-1]
                loss += 0.5 * lam_struct_smooth * float(np.sum(dW * dW)) / h_count
                grad_W[:, 1:] += lam_struct_smooth * dW / h_count
                grad_W[:, :-1] -= lam_struct_smooth * dW / h_count
            grads.append(grad_W.ravel())

        if use_slow:
            grad_g = np.sum(grad_pred * slow_oof, axis=0)
            loss += 0.5 * 0.5 * float(np.dot(gam, gam)) / h_count
            grad_g += 0.5 * gam / h_count
            grads.append(grad_g)

        return float(loss), np.concatenate(grads)

    x0 = np.zeros(n_a + n_s + n_g, dtype=float)
    x0[:n_a] = 0.5  # neutral starting point (50/50 spot vs futures)
    bounds = [(0.0, 1.0)] * n_a + [(None, None)] * n_s + [(0.0, 1.5)] * n_g

    res = minimize(obj_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 600})
    a_opt = res.x[:n_a]
    W_opt = (res.x[n_a:n_a + n_s].reshape(ps, h_count) * sig_h[None, :]) if use_struct else None
    g_opt = res.x[n_a + n_s:] if use_slow else None
    return DataDrivenECMFit(a_opt, sc_s, W_opt, g_opt)


def fit_stage1_slow_linear(X_slow: np.ndarray, Y_logret: np.ndarray, *,
                           lam_ridge: float = 4.0, lam_smooth: float = 2.0, lam_drift: float = 6.0,
                           horizon_power: float = 0.5) -> LinearFit:
    sc = features.RobustScaling.fit(X_slow)
    X_aug = np.column_stack([np.ones(len(X_slow)), sc.transform(X_slow)])
    n, p = X_aug.shape
    h_count = Y_logret.shape[1]
    t_scale = max(float(np.sqrt(np.mean(Y_logret ** 2))), 1e-4)
    Z = Y_logret / t_scale
    h_pen = (np.arange(1, h_count + 1, dtype=float) ** horizon_power)[None, :]

    def obj_and_grad(flat_b: np.ndarray):
        B = flat_b.reshape(p, h_count)
        v, g = _huber_val_grad(X_aug @ B - Z, 1.0)
        loss = v.sum() / (n * h_count)
        grad_B = X_aug.T @ (g / (n * h_count))
        b0 = B[0:1, :]
        loss += 0.5 * lam_drift * np.sum(b0 * b0) / h_count
        grad_B[0:1, :] += lam_drift * b0 / h_count
        W = B[1:, :]
        pen = lam_ridge * h_pen
        loss += 0.5 * np.sum(pen * W * W) / h_count
        grad_B[1:, :] += (pen * W) / h_count
        if lam_smooth > 0.0 and h_count > 1:
            dB = B[:, 1:] - B[:, :-1]
            loss += 0.5 * lam_smooth * np.sum(dB * dB) / h_count
            grad_B[:, 1:] += lam_smooth * dB / h_count
            grad_B[:, :-1] -= lam_smooth * dB / h_count
        return float(loss), grad_B.ravel()

    res = minimize(obj_and_grad, np.zeros(p * h_count), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 500})
    return LinearFit(sc, res.x.reshape(p, h_count) * t_scale, t_scale)


def fit_t1_linear(X_t1: np.ndarray, y_tot_1: np.ndarray, s1_oof_1: np.ndarray, d_spot_0: np.ndarray, *,
                  lam_ridge: float = 3.5, lam_drift: float = 6.0,
                  lam_asym: float = 0.25, asym_thr: float = 0.01, excess_kappa: float = 0.5,
                  lam_chase: float = 0.25, chase_shock_thr: float = 0.02,
                  chase_cont_thr: float = 0.01, chase_tol: float = 0.0025) -> LinearFit:
    sc = features.RobustScaling.fit(X_t1)
    X_aug = np.column_stack([np.ones(len(X_t1)), sc.transform(X_t1)])
    n, p = X_aug.shape
    y_res = y_tot_1 - s1_oof_1
    sig1 = max(float(np.sqrt(np.mean(y_tot_1 ** 2))), 1e-4)
    z_res, z_tot, z_off = y_res / sig1, y_tot_1 / sig1, s1_oof_1 / sig1

    abs_r = np.abs(y_tot_1)
    w_asym = np.where(abs_r >= asym_thr, 1.0 + excess_kappa * np.maximum(abs_r / asym_thr - 1.0, 0.0), 0.0)
    sgn_r = np.sign(y_tot_1)
    s_d = np.sign(d_spot_0)
    chase_mask = (np.abs(d_spot_0) >= chase_shock_thr) & ((s_d * y_tot_1) < chase_cont_thr)
    chase_w = chase_mask.astype(float)
    chase_floor = (np.maximum(0.0, s_d * y_tot_1) + chase_tol) / sig1

    def obj_and_grad(w_vec: np.ndarray):
        pred = X_aug @ w_vec
        v_h, g_h = _huber_val_grad(pred - z_res, 1.0)
        loss = float(v_h.mean())
        grad_pred = g_h / n
        z_hat_tot = z_off + pred
        if lam_asym > 0.0:
            v_a, g_a = _smooth_pos_hinge_val_grad(sgn_r * (z_tot - z_hat_tot), eps=TAIL_EPS)
            loss += float(lam_asym * np.mean(w_asym * v_a))
            grad_pred += -(lam_asym / n) * (w_asym * sgn_r * g_a)
        if lam_chase > 0.0 and np.any(chase_mask):
            v_c, g_c = _smooth_pos_hinge_val_grad(s_d * z_hat_tot - chase_floor, eps=TAIL_EPS)
            loss += float(lam_chase * np.mean(chase_w * v_c))
            grad_pred += (lam_chase / n) * (chase_w * s_d * g_c)
        grad_w = X_aug.T @ grad_pred
        loss += 0.5 * lam_drift * (w_vec[0] ** 2) + 0.5 * lam_ridge * float(np.dot(w_vec[1:], w_vec[1:]))
        grad_w[0] += lam_drift * w_vec[0]
        grad_w[1:] += lam_ridge * w_vec[1:]
        return float(loss), grad_w

    res = minimize(obj_and_grad, np.zeros(p), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 500})
    return LinearFit(sc, (res.x * sig1)[:, None], sig1)


def fit_convex_linear_24(X_raw: np.ndarray, Y_rel: np.ndarray, *,
                         lam_ridge: float = 2.0, lam_smooth: float = 1.5, lam_drift: float = 4.0,
                         horizon_power: float = 0.5,
                         asym_lambda: np.ndarray | None = None,
                         asym_thresholds: np.ndarray | None = None,
                         raw_total_rel: np.ndarray | None = None,
                         base_rel_offset: np.ndarray | None = None,
                         excess_kappa: float = 0.5) -> LinearFit:
    sc = features.RobustScaling.fit(X_raw)
    X_aug = np.column_stack([np.ones(len(X_raw)), sc.transform(X_raw)])
    n, p = X_aug.shape
    h_count = Y_rel.shape[1]
    t_scale = max(float(np.sqrt(np.mean(Y_rel ** 2))), 1e-4)
    Z = Y_rel / t_scale
    Z_diff = np.diff(Z, axis=1, prepend=0.0)
    h_pen = (np.arange(1, h_count + 1, dtype=float) ** horizon_power)[None, :]
    use_asym = (asym_lambda is not None) and np.any(asym_lambda > 0.0)
    if use_asym:
        r_ref = Y_rel if raw_total_rel is None else raw_total_rel
        z_ref = r_ref / t_scale
        z_off = np.zeros_like(Z) if base_rel_offset is None else (base_rel_offset / t_scale)
        c_vec = asym_thresholds[None, :]
        abs_r = np.abs(r_ref)
        w_tail = np.where(abs_r >= c_vec, 1.0 + excess_kappa * np.maximum(abs_r / np.maximum(c_vec, 1e-6) - 1.0, 0.0), 0.0)
        sgn_r = np.sign(r_ref)
        lam_a = asym_lambda[None, :]

    def obj_and_grad(flat_b: np.ndarray):
        B = flat_b.reshape(p, h_count)
        pred = X_aug @ B
        v_lvl, g_lvl = _huber_val_grad(pred - Z, 1.0)
        loss = v_lvl.sum() / (n * h_count)
        grad_pred = g_lvl / (n * h_count)
        pred_diff = np.diff(pred, axis=1, prepend=0.0)
        v_df, g_df = _huber_val_grad(pred_diff - Z_diff, 0.30)
        loss += 0.50 * v_df.sum() / (n * h_count)
        adj = g_df.copy()
        adj[:, :-1] -= g_df[:, 1:]
        grad_pred += 0.50 * adj / (n * h_count)
        if use_asym:
            u = sgn_r * (z_ref - (z_off + pred))
            v_a, g_a = _smooth_pos_hinge_val_grad(u, eps=TAIL_EPS)
            weighted = lam_a * w_tail
            loss += np.sum(weighted * v_a) / (n * h_count)
            grad_pred += -(weighted * sgn_r * g_a) / (n * h_count)
        grad_B = X_aug.T @ grad_pred
        b0 = B[0:1, :]
        loss += 0.5 * lam_drift * np.sum(b0 * b0) / h_count
        grad_B[0:1, :] += lam_drift * b0 / h_count
        W = B[1:, :]
        pen = lam_ridge * h_pen
        loss += 0.5 * np.sum(pen * W * W) / h_count
        grad_B[1:, :] += (pen * W) / h_count
        if lam_smooth > 0.0 and h_count > 1:
            dB = B[:, 1:] - B[:, :-1]
            loss += 0.5 * lam_smooth * np.sum(dB * dB) / h_count
            grad_B[:, 1:] += lam_smooth * dB / h_count
            grad_B[:, :-1] -= lam_smooth * dB / h_count
        return float(loss), grad_B.ravel()

    res = minimize(obj_and_grad, np.zeros(p * h_count), jac=True, method="L-BFGS-B",
                   options={"ftol": 1e-12, "gtol": 1e-9, "maxiter": 600})
    return LinearFit(sc, res.x.reshape(p, h_count) * t_scale, t_scale)


@dataclass(frozen=True)
class TailClassifier:
    scaler: features.RobustScaling
    clf: LogisticRegression
    classes: tuple[int, ...]

    def predict_probs(self, X_raw: np.ndarray) -> np.ndarray:
        raw_p = self.clf.predict_proba(self.scaler.transform(X_raw))
        out = np.zeros((len(X_raw), 3), dtype=float)
        cls_map = {-1: 0, 0: 1, 1: 2}
        for j, c in enumerate(self.classes):
            out[:, cls_map[int(c)]] = raw_p[:, j]
        return out


def fit_tail_classifier(X_raw: np.ndarray, y_rel_h: np.ndarray, threshold: float, C: float = 0.25) -> TailClassifier:
    y_cls = np.where(y_rel_h >= threshold, 1, np.where(y_rel_h <= -threshold, -1, 0))
    sc = features.RobustScaling.fit(X_raw)
    clf = LogisticRegression(C=C, max_iter=500, random_state=42)
    clf.fit(sc.transform(X_raw), y_cls)
    return TailClassifier(sc, clf, tuple(int(c) for c in clf.classes_))


def apply_dual_gate_forecast(
    pred_log_calm: np.ndarray,
    basis_matched_long: np.ndarray,
    g_ev: np.ndarray,
    c_ev: np.ndarray,
    *,
    amp: float = 0.50,
    contract: float = 0.15,
) -> np.ndarray:
    """Blend the baseline branches with the historical confidence ramp after T+5."""
    h_long = np.arange(2, 2 + pred_log_calm.shape[1], dtype=float)
    h_ramp = np.clip((h_long - 5.0) / 10.0, 0.0, 1.0)[None, :]
    g = g_ev[:, None]
    c = c_ev[:, None]
    mult_hi = (1.0 - contract * (1.0 - c) * h_ramp) + amp * c * h_ramp
    return (1.0 - g) * pred_log_calm + g * (mult_hi * basis_matched_long)


def fit_factor_price_tanh_simplex(
    factors_tr: list[np.ndarray],
    factors_ev: list[np.ndarray],
    basis_tr: np.ndarray,
    basis_ev: np.ndarray,
    y_tr: np.ndarray,
    *,
    ridge: float = 0.25,
    scale: float = 2.0,
    rel_l2: float = 0.02,
) -> np.ndarray:
    """Shallow-Nonlinear Factor-to-Price Mapping (tanh) -> Non-Negative Simplex Influence Weights.
    Returns predicted log-return vector for evaluation block at a single horizon.
    """
    alpha_h = float(np.clip((basis_tr @ y_tr) / (basis_tr @ basis_tr + 1e-8), 0.0, 1.0))
    K = len(factors_tr)
    P_tr = np.zeros((len(y_tr), K + 1), dtype=float)
    P_ev = np.zeros((len(basis_ev), K + 1), dtype=float)
    P_tr[:, 0] = alpha_h * basis_tr
    P_ev[:, 0] = alpha_h * basis_ev

    for k in range(K):
        x_t = factors_tr[k]
        x_e = factors_ev[k]
        ok = np.isfinite(x_t) & np.isfinite(y_tr)
        if ok.sum() < 20:
            continue
        xv, yv = x_t[ok], y_tr[ok]
        mu_x, sd_x = float(np.mean(xv)), float(np.std(xv))
        if sd_x < 1e-10:
            continue
        f_t = np.tanh(((xv - mu_x) / sd_x) / scale)
        yc = yv - float(np.mean(yv))
        b = float((f_t @ yc) / (f_t @ f_t + ridge * len(f_t)))
        P_tr[:, k + 1] = b * np.tanh(((np.nan_to_num(x_t, nan=mu_x) - mu_x) / sd_x) / scale)
        P_ev[:, k + 1] = b * np.tanh(((np.nan_to_num(x_e, nan=mu_x) - mu_x) / sd_x) / scale)

    y_var = float(np.var(y_tr)) + 1e-10
    lam = rel_l2 * y_var
    w0 = np.full(K + 1, 1.0 / (K + 1))

    def obj(w):
        res = P_tr @ w - y_tr
        return float(np.mean(res * res) + lam * np.sum(w * w))

    def jac(w):
        res = P_tr @ w - y_tr
        return (2.0 / len(y_tr)) * (P_tr.T @ res) + 2.0 * lam * w

    res = minimize(
        obj, w0, jac=jac, method="SLSQP",
        bounds=[(0.0, 1.0)] * (K + 1),
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
        options={"ftol": 1e-12, "maxiter": 250},
    )
    w = np.clip(res.x, 0.0, 1.0)
    w = w / w.sum() if w.sum() > 1e-12 else w0
    return P_ev @ w


def compute_dynamic_prediction_bands(
    pred_log_tr: np.ndarray,
    Y_log_tr: np.ndarray,
    vol_tr: np.ndarray,
    pred_log_ev: np.ndarray,
    vol_ev: np.ndarray,
    g_ev: np.ndarray,
    c_ev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal Dynamic Prediction Space [P10, P90] in log-return space:
    Normalizes past residuals by realized volatility sigma_t, takes empirical 10th/90th quantiles,
    and scales evaluation bands by sigma_ev * (1 + 0.15*g_ev - 0.10*(1-g_ev)*(1-c_ev)).
    """
    H = Y_log_tr.shape[1]
    res_tr = Y_log_tr - pred_log_tr
    v_tr = np.clip(vol_tr[:, None], 1e-4, None)
    z_res = res_tr / v_tr

    q10 = np.nanquantile(z_res, 0.10, axis=0)
    q90 = np.nanquantile(z_res, 0.90, axis=0)

    # Adaptive space scale: widens in high-vol regime, contracts in calm/low-vol regime
    v_ev = np.clip(vol_ev[:, None], 1e-4, None)
    space_mult = 1.0 + 0.12 * g_ev[:, None] - 0.08 * (1.0 - g_ev[:, None]) * (1.0 - c_ev[:, None])
    lo_log = pred_log_ev + q10[None, :] * v_ev * space_mult
    hi_log = pred_log_ev + q90[None, :] * v_ev * space_mult
    return lo_log, hi_log


def calibrate_strict_oos_bands(
    pred_log_all: np.ndarray,
    actual_log_all: np.ndarray,
    eval_origins: np.ndarray,
    vol_eval: np.ndarray,
    warm_res_z: np.ndarray,
    *,
    alpha: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal rolling-OOS volatility-normalized [P10, P90] intervals (ZERO in-sample residuals).
    Uses unscaled volatility-normalized OOS quantiles (empirically superior Winkler score vs gate-inflated bands).
    """
    n_eval, H = pred_log_all.shape
    lo = np.zeros((n_eval, H), dtype=float)
    hi = np.zeros((n_eval, H), dtype=float)
    z_eval = (actual_log_all - pred_log_all) / np.clip(vol_eval[:, None], 1e-4, None)
    q_lo, q_hi = alpha / 2.0, 1.0 - alpha / 2.0

    for i in range(n_eval):
        cur_idx = eval_origins[i]
        v_i = max(float(vol_eval[i]), 1e-4)
        for h_idx in range(H):
            h = h_idx + 1
            matured = np.flatnonzero(eval_origins[:i] + h <= cur_idx)
            if len(matured) >= 40:
                pool = z_eval[matured, h_idx]
            else:
                pool = np.concatenate([warm_res_z[:, h_idx], z_eval[matured, h_idx]]) if len(matured) > 0 else warm_res_z[:, h_idx]
            lo[i, h_idx] = pred_log_all[i, h_idx] + float(np.nanquantile(pool, q_lo)) * v_i
            hi[i, h_idx] = pred_log_all[i, h_idx] + float(np.nanquantile(pool, q_hi)) * v_i
    return lo, hi


def winkler_score(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.20) -> np.ndarray:
    """Winkler Interval Score for (1 - alpha) prediction interval (lower is better)."""
    return (hi - lo) + (2.0 / alpha) * np.maximum(0.0, lo - y_true) + (2.0 / alpha) * np.maximum(0.0, y_true - hi)
