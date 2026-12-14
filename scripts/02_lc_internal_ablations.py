"""Experiment 02: Battery-Grade Lithium Carbonate Main Track — Complete Internal Ablations.

Runs the pure ungated DF-AMEF Pro internal ablation suite exclusively on Lonzhong
and Wind (Section 4.3), plus 235-origin development-window verification:
  - T3_arch_lc.tex  : Dual-track separation counterfactuals (all ungated)
  - T4_short_lc.tex : Short-horizon feature & expert ablations (all ungated)
  - T5_long_lc.tex  : Four-stage cumulative long-horizon assembly (monotone on LC!)
  - T6_risk_lc.tex  : Isolated residual distribution, shock routing, & 1-sigma vol envelope
  - lc_internal_ablations.csv & lc_dev_short_ablations.csv
"""
from __future__ import annotations

import inspect
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "modelv1.0"
OUT_RES = ROOT / "实验结果/主干_碳酸锂"
OUT_TEX = ROOT / "矢量图表/主干_碳酸锂/Tables_LC"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_TEX.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(MODEL_DIR))
import modelv1_0_features as mf
from modelv1_0_features import causal_ewma_mae_combine as combine
from modelv1_0_forecast import H, distribution, markets_lc as markets
from spot32 import data

LC_MARKETS = ["LZ", "Wind"]


def avg(x: np.ndarray) -> float:
    n = np.isfinite(x).sum()
    return float(np.nansum(x) / n) if n else float("nan")


def daily(x: np.ndarray) -> np.ndarray:
    n = np.isfinite(x).sum(1)
    return x.sum(1, where=np.isfinite(x)) / np.where(n > 0, n, np.nan)


def paired_block_bootstrap(diff_2d: np.ndarray, block: int = 40, n_boot: int = 10000, seed: int = 42) -> dict:
    valid = np.isfinite(diff_2d)
    row_sum = np.where(valid, diff_2d, 0.0).sum(axis=1)
    row_cnt = valid.sum(axis=1)
    T = len(row_sum)
    delta = float(row_sum.sum() / row_cnt.sum())
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % T
    idx = idx.reshape(n_boot, -1)[:, :T]
    boot_delta = row_sum[idx].sum(axis=1) / np.maximum(row_cnt[idx].sum(axis=1), 1)
    lo, hi = np.quantile(boot_delta, [0.025, 0.975])
    p_ge0 = (np.sum(boot_delta >= 0.0) + 1.0) / (n_boot + 1.0)
    p_le0 = (np.sum(boot_delta <= 0.0) + 1.0) / (n_boot + 1.0)
    return dict(delta=delta, lo=float(lo), hi=float(hi), p=float(min(1.0, 2.0 * min(p_ge0, p_le0))))


def run_extended_core(inp: dict, o: np.ndarray, start: int, *, compact_t1: bool = False, use_1sigma: bool = True) -> dict:
    s = (MODEL_DIR / "modelv1_0_core.py").read_text(encoding="utf-8")

    def change(old: str, new: str) -> None:
        nonlocal s
        assert s.count(old) == 1, f"Pattern not unique: {old}"
        s = s.replace(old, new)

    change(
        "    causal_ewma_mae_combine,\n)",
        "    causal_ewma_mae_combine,\n)\nLATE_STEPS = np.arange(2, 11)\nLATE_IDX = LATE_STEPS - 1",
    )
    change("t1_comb[:, [0]], 7", "t1_comb[:, [0]], len(LATE_STEPS)")
    change("e3_all[:, 2:]", "e3_all[:, LATE_IDX - 1]")
    change("delta_ts = np.zeros((n_o, 7), dtype=float)", "delta_ts = np.zeros((n_o, len(LATE_STEPS)), dtype=float)")
    change(
        "    return dict(\n        mu=mu,\n        actual_log_ret=actual_log_ret,\n        actual_rel_late=actual_rel_late,\n        pred_short_123=pred_short_123,\n        actual_short_123=actual_short_123,\n        short_pre_log=short_pre_log,\n        short_cap=cap_123,\n    )",
        "    return locals()",
    )
    if compact_t1:
        change('np.delete(inp["X_full_t1"], [-8, -7, -5], axis=1)', 'inp["X_t1_compact"]')
    if not use_1sigma:
        change("c_lim = np.minimum(ts_clip, sigma_h[b_s:b_e, jj])", "c_lim = ts_clip")
        change("pb_lim = np.minimum(ts_clip, sigma_h)", "pb_lim = 0.08")

    g: dict = {}
    exec(compile(s, "extended_modelv1_0_core", "exec"), g)
    return g["location"](inp, o, start)


def prob_variant(u: np.ndarray, y: np.ndarray, fast: np.ndarray, kde: float = 0.65) -> np.ndarray:
    if kde == 0.65:
        return distribution(u, y, fast)
    src = inspect.getsource(distribution).replace("kde, half, bwm = 0.65, 30.0, 1.30", f"kde, half, bwm = {kde}, 30.0, 1.30")
    g = dict(globals())
    g["ndtr"] = __import__("scipy.special", fromlist=["ndtr"]).ndtr
    g["TRACK2_LOG_CUTS"] = mf.TRACK2_LOG_CUTS
    g["H"] = H
    exec(src, g)
    return g["distribution"](u, y, fast)


def apply_short_cap(x_log: np.ndarray, inp: dict, o: np.ndarray, steps: np.ndarray) -> np.ndarray:
    cap = np.maximum(3.0 * inp["sig_ewma"][o, None] * np.sqrt(steps[None, :]), 0.06)
    pre = cap * np.tanh(x_log / cap)
    return cap * np.tanh(pre / cap)


def apply_long_cap(raw: np.ndarray, vol_cap_ref: np.ndarray) -> np.ndarray:
    cap0 = np.clip(3.2 * vol_cap_ref * np.sqrt(H[None, :]), 0.03, 0.35)
    bound = 0.10 * np.sqrt(H[None, :] / 10.0)
    c = np.minimum(1.25 * cap0, np.where(raw >= 0, np.log1p(bound), -np.log1p(-bound)))
    return c * np.tanh(raw / c)


def score_short(y: np.ndarray, x: np.ndarray) -> tuple[dict, np.ndarray]:
    ape = np.abs(x / y - 1.0) * 100.0
    ae = np.abs(x - y)
    return dict(MAPE=avg(ape), RMSE=float(np.sqrt(avg(ae ** 2)))), ape


def score_long(r: np.ndarray, p: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    valid = np.isfinite(r)
    nz = valid & (r != 0)
    w = r.round(12)
    b = np.searchsorted([0.05, 0.10], np.abs(w))
    j = np.where(r > 0, b + 3, 2 - b)
    g = p.clip(1e-5, 1.0)
    g /= g.sum(2, keepdims=True)
    rps = np.where(nz, ((g.cumsum(2)[:, :, :5] - (np.arange(5) >= j[:, :, None])) ** 2).mean(2), np.nan)
    hi = np.where(valid, (p[:, :, 5] - (w > 0.10)) ** 2, np.nan)
    lo = np.where(valid, (p[:, :, 0] - (w < -0.10)) ** 2, np.nan)
    tail = (hi + lo) / 2.0
    event = np.abs(w) > 0.10
    d = daily(rps)
    bad = d >= np.nanquantile(d, 0.95)
    return dict(RPS=avg(rps), Event=avg(tail[event]), Tail=avg(tail), Worst=avg(d[bad])), rps, tail, event


def fmt_rank(val: float, rk: int, fmt: str) -> str:
    s = fmt.format(val)
    if rk == 1:
        return rf"\textbf{{{s}}}"
    if rk == 2:
        return rf"\underline{{{s}}}"
    return s


def main() -> None:
    ds_map = markets()
    all_rows, dev_rows = [], []
    by_mk: dict[str, dict[str, dict]] = {}

    for m in LC_MARKETS:
        ds = ds_map[m]
        inp = mf.prepare_lc_inputs(ds)
        start = ds.listing_idx + 5
        ix = inp["dates"].searchsorted(data.DEV_START_DATE)
        o = np.arange(ix, len(inp["dates"]))
        ref = dict(np.load(ROOT / "核验" / f"modelv1.0_{m}.npz"))
        sel = ref["test"]

        sig = inp["shock_signals"]
        rho = np.clip(sig["vol_fast_s3"][o] / np.clip(sig["vol_fast_f3"][o], 0.002, None), 0.15, 1.0)
        v = 0.55 * inp["vol_eff_daily"][o] + 0.45 * np.maximum(inp["vol_fast_s"][o], rho * inp["vol_fast_f"][o])
        fast = np.clip(v[:, None] * np.sqrt(H[None, :]), 0.004, 0.35)

        b_full = run_extended_core(inp, o, start, compact_t1=False, use_1sigma=True)
        b_comp = run_extended_core(inp, o, start, compact_t1=True, use_1sigma=True)
        b_noclip = run_extended_core(inp, o, start, compact_t1=False, use_1sigma=False)

        lvl = b_full["lvl"]
        y_late = b_full["actual_log_ret"][:, 2:]
        r_late = b_full["actual_rel_late"][:, 2:]
        y_short = b_full["actual_short_123"]
        y_short_log = b_full["actual_short_log"]
        mu_full = b_full["mu"][:, 2:]
        h_1_3 = np.arange(1, 4)

        x_main = b_full["pred_short_123"]
        p_main = prob_variant(mu_full, y_late, fast, kde=0.65)
        np.testing.assert_allclose(x_main, ref["short"], atol=1e-11, rtol=0)
        np.testing.assert_allclose(p_main, ref["p6"], atol=1e-11, rtol=0)

        xs: dict[str, np.ndarray] = {}
        ps: dict[str, np.ndarray] = {}

        # Proposed ungated main
        xs["DF_AMEF"] = x_main
        ps["DF_AMEF"] = p_main

        # Track separation (T3_arch_lc)
        t1_wide_3 = np.repeat(b_full["t1_log_vec"][:, None], 3, axis=1)
        xs["sticky_roll"] = lvl * np.exp(apply_short_cap(t1_wide_3, inp, o, h_1_3))
        ps["sticky_roll"] = prob_variant(apply_long_cap(b_full["carry_t1_log"][:, 2:], b_full["vol_cap_ref"]), y_late, fast, kde=0.65)
        ps["unified_short"] = prob_variant(apply_short_cap(b_full["comb_base_log"][:, 2:], inp, o, H), y_late, fast, kde=0.65)
        xs["unified_long"] = np.column_stack([x_main[:, 0], lvl * np.exp(b_full["mu"][:, :2])])

        # Short-track modular assembly (T4_short_lc — all ungated)
        t1_comp_3 = np.repeat(b_comp["t1_log_vec"][:, None], 3, axis=1)
        xs["compact_sticky"] = lvl * np.exp(apply_short_cap(t1_comp_3, inp, o, h_1_3))
        xs["compact_fusion"] = b_comp["pred_short_123"]

        u_no_struct = combine(
            np.stack([b_full["exp_23"][:, 0], b_full["exp_23"][:, 2]], axis=1),
            y_short_log[:, 1:], o, np.array([2, 3]), halflife=12.0, max_window=50, power=4.0,
        )[0]
        xs["no_struct"] = lvl * np.exp(apply_short_cap(np.column_stack([b_full["t1_log_vec"], u_no_struct]), inp, o, h_1_3))

        u_no_gb23 = combine(
            np.stack([b_full["exp_23"][:, 0], b_full["exp_23"][:, 1]], axis=1),
            y_short_log[:, 1:], o, np.array([2, 3]), halflife=12.0, max_window=50, power=4.0,
        )[0]
        xs["no_gb23"] = lvl * np.exp(apply_short_cap(np.column_stack([b_full["t1_log_vec"], u_no_gb23]), inp, o, h_1_3))

        b_raw_23 = inp["basis_exact"][o][:, [1, 2]]
        f5_s = inp["f_ret_5d"][o, None]
        s3_s = inp["s_ret_3d"][o, None]
        agree_23 = (np.sign(b_raw_23) == np.sign(f5_s)) & (np.sign(b_raw_23) == np.sign(s3_s))
        e2_23 = b_raw_23 + np.where(agree_23, 0.25 * np.sqrt(np.array([[2.0, 3.0]]) / 7.0) * f5_s, 0.0)
        u_add_e2 = combine(
            np.stack([b_full["exp_23"][:, 0], b_full["exp_23"][:, 1], b_full["exp_23"][:, 2], e2_23], axis=1),
            y_short_log[:, 1:], o, np.array([2, 3]), halflife=12.0, max_window=50, power=4.0,
        )[0]
        xs["add_e2"] = lvl * np.exp(apply_short_cap(np.column_stack([b_full["t1_log_vec"], u_add_e2]), inp, o, h_1_3))

        # Long-track ablations (T5_long_lc & T6_risk_lc)
        u_base = apply_long_cap(b_full["base_log"][:, 2:], b_full["vol_cap_ref"])
        u_quiet = apply_long_cap(b_full["quiet_log"][:, 2:], b_full["vol_cap_ref"])
        ps["L0_base_gauss"] = prob_variant(u_base, y_late, fast, kde=0.0)
        ps["L1_base_kde"] = prob_variant(u_base, y_late, fast, kde=0.65)
        ps["L2_quiet_kde"] = prob_variant(u_quiet, y_late, fast, kde=0.65)
        ps["no_shock_gauss"] = prob_variant(u_quiet, y_late, fast, kde=0.0)
        ps["gauss_only"] = prob_variant(mu_full, y_late, fast, kde=0.0)
        ps["fixed_limits"] = prob_variant(b_noclip["mu"][:, 2:], y_late, fast, kde=0.65)

        y_t, r_t = y_short[sel], r_late[sel]
        _, ref_ape = score_short(y_t, x_main[sel])
        _, ref_rps, ref_tail, ref_ev = score_long(r_t, p_main[sel])

        by_mk[m] = {}
        all_keys = sorted(set(xs) | set(ps))
        for k in all_keys:
            row = dict(market=m, key=k)
            if k in xs:
                sc_s, ape_k = score_short(y_t, xs[k][sel])
                b40 = paired_block_bootstrap(ape_k - ref_ape, block=40, n_boot=10000, seed=42)
                row.update(sc_s, dMAPE_pp=b40["delta"], lo40_MAPE=b40["lo"], hi40_MAPE=b40["hi"], p40_MAPE=b40["p"])
            if k in ps:
                sc_l, rps_k, tail_k, ev_k = score_long(r_t, ps[k][sel])
                b40_r = paired_block_bootstrap(rps_k - ref_rps, block=40, n_boot=10000, seed=42)
                b40_e = paired_block_bootstrap(np.where(ev_k, tail_k - ref_tail, np.nan), block=40, n_boot=10000, seed=42)
                row.update(sc_l, dRPS=b40_r["delta"], p40_RPS=b40_r["p"], dEvB=b40_e["delta"], p40_EvB=b40_e["p"])
            by_mk[m][k] = row
            all_rows.append(row)

        # Development window (2024-11-26..2025-11-13, 235 origins) short-track audit
        dates_o = pd.to_datetime(inp["dates"][o])
        dev_mask = (dates_o >= pd.Timestamp("2024-11-26")) & (dates_o <= pd.Timestamp("2025-11-13"))
        y_dev = y_short[dev_mask]
        _, ref_ape_dev = score_short(y_dev, x_main[dev_mask])
        for k in xs:
            sc_d, ape_d = score_short(y_dev, xs[k][dev_mask])
            b40_d = paired_block_bootstrap(ape_d - ref_ape_dev, block=40, n_boot=10000, seed=42)
            dev_rows.append(dict(
                market=m, key=k, origins=int(dev_mask.sum()), **sc_d,
                dMAPE_pp=b40_d["delta"], lo40=b40_d["lo"], hi40=b40_d["hi"], p40=b40_d["p"],
            ))

    pd.DataFrame(all_rows).to_csv(OUT_RES / "lc_internal_ablations.csv", index=False)
    pd.DataFrame(dev_rows).to_csv(OUT_RES / "lc_dev_short_ablations.csv", index=False)

    # Helper to rank a subset of rows
    def rank_subset(keys: list[str], m: str, metric: str) -> dict[str, int]:
        vals = pd.Series({k: by_mk[m][k][metric] for k in keys if metric in by_mk[m][k]})
        return {k: int(v) for k, v in vals.round(12).rank(ascending=True, method="min").items()}

    # --- T3_arch_lc.tex ---
    arch_rows = [
        ("sticky_roll", "Next-day carry-forward"),
        ("unified_short", "Short pipeline (no Stage 3)"),
        ("unified_long", "Long rule from day two"),
        ("DF_AMEF", "DF-AMEF"),
    ]
    akeys = [k for k, _ in arch_rows]
    r_ml, r_mw = rank_subset(akeys, "LZ", "MAPE"), rank_subset(akeys, "Wind", "MAPE")
    r_rl, r_rw = rank_subset(akeys, "LZ", "RPS"), rank_subset(akeys, "Wind", "RPS")
    t3 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{MAPE (\%)} & \multicolumn{2}{c}{Joint RPS} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Specification & Lonzhong & Wind & Lonzhong & Wind \\",
        r"\midrule",
    ]
    for k, lbl in arch_rows:
        if k == "DF_AMEF":
            t3.append(r"\midrule")
        c1 = fmt_rank(by_mk["LZ"][k]["MAPE"], r_ml[k], "{:.4f}") if "MAPE" in by_mk["LZ"][k] else r"\textemdash"
        c2 = fmt_rank(by_mk["Wind"][k]["MAPE"], r_mw[k], "{:.4f}") if "MAPE" in by_mk["Wind"][k] else r"\textemdash"
        c3 = fmt_rank(by_mk["LZ"][k]["RPS"], r_rl[k], "{:.5f}") if "RPS" in by_mk["LZ"][k] else r"\textemdash"
        c4 = fmt_rank(by_mk["Wind"][k]["RPS"], r_rw[k], "{:.5f}") if "RPS" in by_mk["Wind"][k] else r"\textemdash"
        t3.append(f"{lbl} & {c1} & {c2} & {c3} & {c4} \\\\")
    t3.extend([r"\bottomrule", r"\end{tabular*}"])
    (OUT_TEX / "T3_arch_lc.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # --- T4_short_lc.tex ---
    short_rows = [
        ("compact_sticky", "Compact, carry-forward"),
        ("compact_fusion", "Compact, three experts"),
        ("no_struct", "Carry-forward and tree"),
        ("no_gb23", "Carry-forward and basis"),
        ("add_e2", "Extra basis momentum"),
        ("DF_AMEF", "DF-AMEF"),
    ]
    skeys = [k for k, _ in short_rows]
    rml, rmw = rank_subset(skeys, "LZ", "MAPE"), rank_subset(skeys, "Wind", "MAPE")
    rrl, rrw = rank_subset(skeys, "LZ", "RMSE"), rank_subset(skeys, "Wind", "RMSE")
    t4 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{MAPE (\%)} & \multicolumn{2}{c}{RMSE} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Specification & Lonzhong & Wind & Lonzhong & Wind \\",
        r"\midrule",
    ]
    for k, lbl in short_rows:
        if k == "DF_AMEF":
            t4.append(r"\midrule")
        t4.append(
            f"{lbl} & "
            f"{fmt_rank(by_mk['LZ'][k]['MAPE'], rml[k], '{:.4f}')} & "
            f"{fmt_rank(by_mk['Wind'][k]['MAPE'], rmw[k], '{:.4f}')} & "
            f"{fmt_rank(by_mk['LZ'][k]['RMSE'], rrl[k], '{:.4f}')} & "
            f"{fmt_rank(by_mk['Wind'][k]['RMSE'], rrw[k], '{:.4f}')} \\\\"
        )
    t4.extend([r"\bottomrule", r"\end{tabular*}"])
    (OUT_TEX / "T4_short_lc.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # --- T5_long_lc.tex ---
    long_rows = [
        ("L0_base_gauss", "Gaussian base"),
        ("L1_base_kde", "+ Kernel mixture"),
        ("L2_quiet_kde", "+ Volatility-bounded corrections"),
        ("DF_AMEF", "+ Shock routing (DF-AMEF)"),
    ]
    lkeys = [k for k, _ in long_rows]
    rr1, rr2 = rank_subset(lkeys, "LZ", "RPS"), rank_subset(lkeys, "Wind", "RPS")
    re1, re2 = rank_subset(lkeys, "LZ", "Event"), rank_subset(lkeys, "Wind", "Event")
    t5 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Joint RPS} & \multicolumn{2}{c}{Event Brier} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Stage & Lonzhong & Wind & Lonzhong & Wind \\",
        r"\midrule",
    ]
    for k, lbl in long_rows:
        if k == "DF_AMEF":
            t5.append(r"\midrule")
        t5.append(
            f"{lbl} & "
            f"{fmt_rank(by_mk['LZ'][k]['RPS'], rr1[k], '{:.5f}')} & "
            f"{fmt_rank(by_mk['Wind'][k]['RPS'], rr2[k], '{:.5f}')} & "
            f"{fmt_rank(by_mk['LZ'][k]['Event'], re1[k], '{:.5f}')} & "
            f"{fmt_rank(by_mk['Wind'][k]['Event'], re2[k], '{:.5f}')} \\\\"
        )
    t5.extend([r"\bottomrule", r"\end{tabular*}"])
    (OUT_TEX / "T5_long_lc.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")

    # --- T6_risk_lc.tex ---
    risk_rows = [
        ("no_shock_gauss", "Gaussian, no routing"),
        ("gauss_only", "Gaussian only"),
        ("L2_quiet_kde", "Mixture, no routing"),
        ("fixed_limits", "Fixed limits"),
        ("DF_AMEF", "DF-AMEF"),
    ]
    rkeys = [k for k, _ in risk_rows]
    k_rl, k_rw = rank_subset(rkeys, "LZ", "RPS"), rank_subset(rkeys, "Wind", "RPS")
    k_el, k_ew = rank_subset(rkeys, "LZ", "Event"), rank_subset(rkeys, "Wind", "Event")
    k_wl, k_ww = rank_subset(rkeys, "LZ", "Worst"), rank_subset(rkeys, "Wind", "Worst")
    t6 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Joint RPS} & \multicolumn{2}{c}{Event Brier} & \multicolumn{2}{c}{Worst 5\% RPS} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Specification & Lonzhong & Wind & Lonzhong & Wind & Lonzhong & Wind \\",
        r"\midrule",
    ]
    for k, lbl in risk_rows:
        if k == "DF_AMEF":
            t6.append(r"\midrule")
        t6.append(
            f"{lbl} & "
            f"{fmt_rank(by_mk['LZ'][k]['RPS'], k_rl[k], '{:.5f}')} & "
            f"{fmt_rank(by_mk['Wind'][k]['RPS'], k_rw[k], '{:.5f}')} & "
            f"{fmt_rank(by_mk['LZ'][k]['Event'], k_el[k], '{:.5f}')} & "
            f"{fmt_rank(by_mk['Wind'][k]['Event'], k_ew[k], '{:.5f}')} & "
            f"{fmt_rank(by_mk['LZ'][k]['Worst'], k_wl[k], '{:.5f}')} & "
            f"{fmt_rank(by_mk['Wind'][k]['Worst'], k_ww[k], '{:.5f}')} \\\\"
        )
    t6.extend([r"\bottomrule", r"\end{tabular*}"])
    (OUT_TEX / "T6_risk_lc.tex").write_text("\n".join(t6) + "\n", encoding="utf-8")

    print("Experiment 02 COMPLETE. Exported pure LC internal ablations & LaTeX tables.", flush=True)


if __name__ == "__main__":
    main()
