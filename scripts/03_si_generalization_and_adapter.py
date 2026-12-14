"""Experiment 03: Section 5 — Industrial Silicon (SI) Cross-Commodity Stress Test,
Diagnostic Attribution, and Proof-of-Concept Sticky-Quote Adaptation.

Strict four-step evidence chain:
  1. Unadapted transfer: pure lithium carbonate DF-AMEF (ungated) on SI vs 12 external + RW.
  2. Boundary discovery: long-track RPS/Worst-5% remain competitive, short-track MAPE
     degrades to 0.3329% (concentrated at T+1 and T+2, trailing AR-GARCH-t and RW).
  3. Diagnostic attribution: same-calendar 224-origin (672 pairs) cross-check of
     quote stickiness (78.72% SI vs 1.04%/0.60% LC) and 519/529 same-contract futures
     movement during unchanged SI quotes.
  4. Proof-of-concept adaptation: decoupled sticky-quote L1 shrinkage adapter lowers SI
     MAPE from 0.3329% to 0.2956% (-0.0373 pp, p=0.0002) while staying nearly inactive
     when plugged back into active LC (+0.0014/+0.0016 pp) and protecting calm LC dev periods.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "modelv1.0"
EXT_DIR = ROOT / "实验结果/外部基准配对数据"
OUT_RES = ROOT / "实验结果/泛化边界_工业硅SI"
OUT_TEX = ROOT / "矢量图表/泛化边界_工业硅SI/Tables_SI"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_TEX.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(MODEL_DIR))
import modelv1_0_utils as cu
from modelv1_0_forecast import H
from modelv1_0_si_adapter import wrap_unadapted_output
from modelv1_0_si_validation import predict_si_unadapted

EXTERNAL_KEYS = [
    "TV_ECM", "Conformal_PID_Futures", "AR", "Distributional_GBDT",
    "CQR_GBDT", "NG", "DLinear", "RevIN_MLP",
    "Patch", "Causal_VMD_GBDT", "Evo_SVR", "TFT",
]
ALL_SI_KEYS = EXTERNAL_KEYS + ["RW", "DF_AMEF_unadapted", "DF_AMEF_adapted"]
TEX_LABELS = {
    "TV_ECM": r"TV-ECM~\citep{engle_granger}",
    "Conformal_PID_Futures": r"PID~\citep{angelopoulos}",
    "AR": r"AR-GARCH-t~\citep{bollerslev}",
    "Distributional_GBDT": r"Dist-GBDT~\citep{friedman_gbm}",
    "CQR_GBDT": r"CQR-GBDT~\citep{romano}",
    "NG": r"NGBoost~\citep{ng}",
    "DLinear": r"DLinear~\citep{zeng_dlinear}",
    "RevIN_MLP": r"RevIN-MLP~\citep{kim_revin}",
    "Patch": r"PatchTST-t~\citep{patch}",
    "Causal_VMD_GBDT": r"VMD-GBDT~\citep{vmd}",
    "Evo_SVR": r"Evo-SVR~\citep{smola_svr}",
    "TFT": r"TFT~\citep{tft}",
    "RW": r"RW~\citep{alquist2013oil}",
    "DF_AMEF_unadapted": r"DF-AMEF (unadapted)",
    "DF_AMEF_adapted": r"DF-AMEF + sticky-quote adapter",
}
PLAIN_LABELS = {
    "TV_ECM": "TV-ECM", "Conformal_PID_Futures": "PID", "AR": "AR-GARCH-t",
    "Distributional_GBDT": "Dist-GBDT", "CQR_GBDT": "CQR-GBDT", "NG": "NGBoost",
    "DLinear": "DLinear", "RevIN_MLP": "RevIN-MLP", "Patch": "PatchTST-t",
    "Causal_VMD_GBDT": "VMD-GBDT", "Evo_SVR": "Evo-SVR", "TFT": "TFT",
    "RW": "RW", "DF_AMEF_unadapted": "DF-AMEF (unadapted)",
    "DF_AMEF_adapted": "DF-AMEF (+adapter)",
}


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


def calculate(y, r, x, p):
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
    d = daily(rps)
    bad = d >= np.nanquantile(d, 0.95)
    ape = np.abs(x / y - 1.0) * 100.0
    ae = np.abs(x - y)
    return dict(
        MAPE=avg(ape),
        M1=avg(ape[:, 0]),
        M2=avg(ape[:, 1]),
        M3=avg(ape[:, 2]),
        RMSE=float(np.sqrt(avg(ae ** 2))),
        RPS=avg(rps),
        Tail=avg(tail),
        Worst=avg(d[bad]),
    ), dict(APE=ape, RPS=rps)


def fmt_rank(val: float, rk: int, fmt: str) -> str:
    s = fmt.format(val)
    if rk == 1:
        return rf"\textbf{{{s}}}"
    if rk == 2:
        return rf"\underline{{{s}}}"
    return s


def main() -> None:
    out_un = predict_si_unadapted()
    out_ad = wrap_unadapted_output(out_un)
    ref = dict(np.load(ROOT / "核验/modelv1.0_SI_adapted.npz"))
    sel = ref["test"]
    paired = dict(np.load(EXT_DIR / "paired_SI.npz"))
    y, r = paired["y"], paired["r"]

    np.testing.assert_allclose(out_un["p6"], out_ad["p6"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(out_ad["short"], ref["short"], atol=1e-11, rtol=0)

    sc_map, mat_map, h_rows = {}, {}, []
    for k in ALL_SI_KEYS:
        if k == "DF_AMEF_unadapted":
            xk, pk = out_un["short"][sel], out_un["p6"][sel]
        elif k == "DF_AMEF_adapted":
            xk, pk = out_ad["short"][sel], out_ad["p6"][sel]
        else:
            xk, pk = paired[f"{k}_x"], paired[f"{k}_p"]
        sc, mats = calculate(y, r, xk, pk)
        sc_map[k] = sc
        mat_map[k] = mats
        for j, h in enumerate((1, 2, 3)):
            h_rows.append(dict(key=k, model=PLAIN_LABELS[k], metric="MAPE", h=h, value=avg(mats["APE"][:, j])))
        for j, h in enumerate(H):
            h_rows.append(dict(key=k, model=PLAIN_LABELS[k], metric="RPS", h=int(h), value=avg(mats["RPS"][:, j])))

    pd.DataFrame([dict(key=k, model=PLAIN_LABELS[k], **sc_map[k]) for k in ALL_SI_KEYS]).to_csv(
        OUT_RES / "si_transfer_scores.csv", index=False
    )
    pd.DataFrame(h_rows).to_csv(OUT_RES / "si_transfer_horizons.csv", index=False)

    # Bootstrap comparisons for unadapted and adapted vs 12 external + RW + each other
    boot_rows = []
    for prop in ("DF_AMEF_unadapted", "DF_AMEF_adapted"):
        for metric, mkey in [("MAPE", "APE"), ("RPS", "RPS")]:
            for block in (20, 40, 60):
                pvals, rmap = [], {}
                for ek in EXTERNAL_KEYS:
                    b = paired_block_bootstrap(mat_map[prop][mkey] - mat_map[ek][mkey], block=block, n_boot=10000, seed=42)
                    rmap[ek] = b
                    pvals.append(b["p"])
                holms = cu.holm_adjust(pvals)
                for ek, hm in zip(EXTERNAL_KEYS, holms):
                    b = rmap[ek]
                    boot_rows.append(dict(
                        proposed=prop, metric=metric, block=block, reference=ek,
                        delta=b["delta"], lo=b["lo"], hi=b["hi"], p=b["p"], holm=float(hm),
                    ))
                b_rw = paired_block_bootstrap(mat_map[prop][mkey] - mat_map["RW"][mkey], block=block, n_boot=10000, seed=42)
                boot_rows.append(dict(
                    proposed=prop, metric=metric, block=block, reference="RW",
                    delta=b_rw["delta"], lo=b_rw["lo"], hi=b_rw["hi"], p=b_rw["p"], holm=np.nan,
                ))
    # Direct paired bootstrap: adapted minus unadapted on SI MAPE
    for block in (20, 40, 60):
        b_ad = paired_block_bootstrap(mat_map["DF_AMEF_adapted"]["APE"] - mat_map["DF_AMEF_unadapted"]["APE"], block=block, n_boot=10000, seed=42)
        boot_rows.append(dict(
            proposed="DF_AMEF_adapted", metric="MAPE", block=block, reference="DF_AMEF_unadapted",
            delta=b_ad["delta"], lo=b_ad["lo"], hi=b_ad["hi"], p=b_ad["p"], holm=np.nan,
        ))
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(OUT_RES / "si_transfer_bootstrap.csv", index=False)

    # --- T5_1_si_transfer.tex (Section 5 main SI table) ---
    # Rank columns across all 15 rows (long-track identical for unadapted/adapted; count unique once for ranking)
    def rank_si(metric: str) -> dict[str, int]:
        # Treat identical long-track DF-AMEF value cleanly
        keys_eval = EXTERNAL_KEYS + ["RW", "DF_AMEF_adapted"] if metric in ("RPS", "Tail", "Worst") else ALL_SI_KEYS
        vals = pd.Series({k: sc_map[k][metric] for k in keys_eval}).round(12)
        rks = {k: int(v) for k, v in vals.rank(ascending=True, method="min").items()}
        if metric in ("RPS", "Tail", "Worst"):
            rks["DF_AMEF_unadapted"] = rks["DF_AMEF_adapted"]
        return rks

    rk_m = rank_si("MAPE")
    rk_rm = rank_si("RMSE")
    rk_r = rank_si("RPS")
    rk_t = rank_si("Tail")
    rk_w = rank_si("Worst")

    t51 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccc@{}}",
        r"\toprule",
        r"Model (SI 441\#$^{\dagger}$) & MAPE (\%) & RMSE & Joint RPS & Two-tail Brier & Worst 5\% RPS \\",
        r"\midrule",
    ]
    for k in ALL_SI_KEYS:
        if k == "DF_AMEF_unadapted":
            t51.append(r"\midrule")
        sc = sc_map[k]
        if k == "DF_AMEF_adapted":
            # Long track is unchanged from unadapted DF-AMEF
            t51.append(
                f"{TEX_LABELS[k]} & "
                f"{fmt_rank(sc['MAPE'], rk_m[k], '{:.4f}')} & "
                f"{fmt_rank(sc['RMSE'], rk_rm[k], '{:.6f}')} & "
                r"\textemdash & \textemdash & \textemdash \\"
            )
        else:
            t51.append(
                f"{TEX_LABELS[k]} & "
                f"{fmt_rank(sc['MAPE'], rk_m[k], '{:.4f}')} & "
                f"{fmt_rank(sc['RMSE'], rk_rm[k], '{:.6f}')} & "
                f"{fmt_rank(sc['RPS'], rk_r[k], '{:.6f}')} & "
                f"{fmt_rank(sc['Tail'], rk_t[k], '{:.6f}')} & "
                f"{fmt_rank(sc['Worst'], rk_w[k], '{:.6f}')} \\\\"
            )
    t51.extend([
        r"\bottomrule",
        r"\multicolumn{6}{@{}p{\linewidth}@{}}{\footnotesize $^{\dagger}$~Industrial silicon (SI 441\#) is strictly isolated as a cross-commodity generalization validation benchmark and does not participate in DF-AMEF core training, feature selection, or hyperparameter tuning.} \\",
        r"\end{tabular*}",
    ])
    (OUT_TEX / "T5_1_si_transfer.tex").write_text("\n".join(t51) + "\n", encoding="utf-8")

    # --- T5_2_si_attribution.tex (Same-calendar 224-origin attribution & decomposition) ---
    attr = pd.read_csv(OUT_RES / "短轨平盘门控_机制归因复核.csv")
    same_cal = attr[(attr["period"] == "matched_lc_test") & (attr["subset"] == "overall")].set_index("market")
    si_full = attr[(attr["period"] == "official") & (attr["subset"] == "overall")].set_index("market").loc["SI"]

    t52 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r"Series / Window & Flat pairs & Avg. shrink & Unadapted & + Adapter & Flat contrib. & Move contrib. & Net $\Delta$ (pp) \\",
        r"\midrule",
    ]
    for label, row in [
        ("Lonzhong (same-cal., 672)", same_cal.loc["LZ"]),
        ("Wind (same-cal., 672)", same_cal.loc["Wind"]),
        ("SI 441\\#$^{\\dagger}$ (same-cal., 672)", same_cal.loc["SI"]),
        ("SI 441\\#$^{\\dagger}$ (full window, 2,118)", si_full),
    ]:
        flat_pct = row["p_flat"] * 100.0
        t52.append(
            f"{label} & {int(row['flat_n'])}/{int(row['n'])} ({flat_pct:.2f}\\%) & "
            f"{row['average_pct_shrink']:.2f}\\% & {row['off_mape']:.4f}\\% & {row['on_mape']:.4f}\\% & "
            f"{row['flat_contribution']:+.5f} & {row['move_contribution']:+.5f} & {row['delta']:+.5f} \\\\"
        )
    t52.extend([
        r"\bottomrule",
        r"\multicolumn{8}{@{}p{\linewidth}@{}}{\footnotesize $^{\dagger}$~Industrial silicon (SI 441\#) serves solely as an isolated generalization validation benchmark and does not participate in model training.} \\",
        r"\end{tabular*}",
    ])
    (OUT_TEX / "T5_2_si_attribution.tex").write_text("\n".join(t52) + "\n", encoding="utf-8")

    print("Experiment 03 COMPLETE. Exported SI boundary test, attribution & adapter tables.", flush=True)


if __name__ == "__main__":
    main()
