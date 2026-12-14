"""Experiment 01: Battery-Grade Lithium Carbonate Main Track — External Benchmarks & Compute Cost.

Evaluates the pure ungated DF-AMEF Pro main model against 12 rolling external
comparators and a random-walk (RW) reference on Lonzhong (LZ) and Wind lithium
carbonate benchmarks (Sections 4.2 and 4.4).

Outputs under 实验结果/主干_碳酸锂/ and 矢量图表/主干_碳酸锂/Tables_LC/:
  - lc_external_scores.csv
  - lc_external_horizons.csv
  - lc_external_bootstrap.csv (block=20, 40, 60; 10,000 circular block replicates)
  - lc_compute_cost.csv (isolated single-thread CPU benchmark for DF-AMEF Pro)
  - T1_overall_lc.tex, T2_tails_lc.tex, T7_compute_lc.tex
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "modelv1.0"
EXT_DIR = ROOT / "实验结果/外部基准配对数据"
OUT_RES = ROOT / "实验结果/主干_碳酸锂"
OUT_TEX = ROOT / "矢量图表/主干_碳酸锂/Tables_LC"
OUT_RES.mkdir(parents=True, exist_ok=True)
OUT_TEX.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(MODEL_DIR))
import modelv1_0_utils as cu
from modelv1_0_forecast import H, markets_lc as markets, predict_lc as predict

LC_MARKETS = ["LZ", "Wind"]
LC_NAMES = {"LZ": "Lonzhong", "Wind": "Wind"}
EXTERNAL_KEYS = [
    "TV_ECM", "Conformal_PID_Futures", "AR", "Distributional_GBDT",
    "CQR_GBDT", "NG", "DLinear", "RevIN_MLP",
    "Patch", "Causal_VMD_GBDT", "Evo_SVR", "TFT",
]
MODEL_ORDER = EXTERNAL_KEYS + ["RW", "DF_AMEF"]
MODEL_LABELS = {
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
    "DF_AMEF": "DF-AMEF",
}
PLAIN_LABELS = {
    "TV_ECM": "TV-ECM",
    "Conformal_PID_Futures": "PID",
    "AR": "AR-GARCH-t",
    "Distributional_GBDT": "Dist-GBDT",
    "CQR_GBDT": "CQR-GBDT",
    "NG": "NGBoost",
    "DLinear": "DLinear",
    "RevIN_MLP": "RevIN-MLP",
    "Patch": "PatchTST-t",
    "Causal_VMD_GBDT": "VMD-GBDT",
    "Evo_SVR": "Evo-SVR",
    "TFT": "TFT",
    "RW": "RW",
    "DF_AMEF": "DF-AMEF",
}

# Pure-CPU reference timings from identical Apple M4 single-thread protocol (482 origins, 25 refits)
CPU_REFS = [
    ("TV_ECM", "TV-ECM", r"TV-ECM~\citep{engle_granger}", 0.044, 0.0002, 1.75, 0.09, 184.47),
    ("AR", "AR-GARCH-t", r"AR-GARCH-t~\citep{bollerslev}", 0.864, 0.0012, 34.56, 1.79, 184.36),
    ("Distributional_GBDT", "Dist-GBDT", r"Dist-GBDT~\citep{friedman_gbm}", 10.804, 0.0266, 432.16, 22.42, 186.69),
    ("CQR_GBDT", "CQR-GBDT (7-q)", r"CQR-GBDT (7-q)~\citep{romano}", 52.861, 0.0709, 2114.44, 109.67, 186.84),
    ("Causal_VMD_GBDT", "VMD-GBDT", r"VMD-GBDT~\citep{vmd}", 5.755, 0.3976, 230.19, 11.94, 186.50),
    ("Evo_SVR", "Evo-SVR", r"Evo-SVR~\citep{smola_svr}", 7.034, 0.0894, 281.37, 14.59, 193.80),
    ("RevIN_MLP", "RevIN-MLP", r"RevIN-MLP~\citep{kim_revin}", 1.008, 0.0015, 40.31, 2.09, 184.62),
]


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
    up = p[:, :, 3:].sum(2).clip(0.0001, 0.9999)
    correct = (up >= 0.5) == (r > 0)
    b = np.searchsorted([0.05, 0.10], np.abs(w))
    j = np.where(r > 0, b + 3, 2 - b)
    g = p.clip(1e-5, 1.0)
    g /= g.sum(2, keepdims=True)
    rps = np.where(nz, ((g.cumsum(2)[:, :, :5] - (np.arange(5) >= j[:, :, None])) ** 2).mean(2), np.nan)
    hi = np.where(valid, (p[:, :, 5] - (w > 0.10)) ** 2, np.nan)
    lo = np.where(valid, (p[:, :, 0] - (w < -0.10)) ** 2, np.nan)
    tail = (hi + lo) / 2.0
    event = np.abs(w) > 0.10
    c = np.where((up >= 0.5)[:, :, None], p[:, :, 3:], p[:, :, :3][:, :, ::-1])
    c /= c.sum(2, keepdims=True)
    d = daily(rps)
    bad = d >= np.nanquantile(d, 0.95)
    ape = np.abs(x / y - 1.0) * 100.0
    ae = np.abs(x - y)
    scores = dict(
        MAPE=avg(ape),
        MAE=avg(ae),
        RMSE=float(np.sqrt(avg(ae ** 2))),
        RPS=avg(rps),
        Tail=avg(tail),
        Event=avg(tail[event]),
        Worst=avg(d[bad]),
        DirAcc=100.0 * avg(correct[nz]),
        JointHit=100.0 * avg((correct & (c.argmax(2) == b))[nz]),
    )
    return scores, dict(APE=ape, RPS=rps, Tail=tail)


def benchmark_df_amef_pro_single_thread() -> dict:
    """Measure real single-thread CPU time & peak RSS on 482 Lonzhong origins (1 warmup + 3 runs)."""
    worker = f"""
import json, resource, sys, time
from pathlib import Path
sys.path.insert(0, {str(MODEL_DIR)!r})
from modelv1_0_forecast import markets_lc as markets, predict_lc as predict
ds = markets()["LZ"]
_ = predict(ds)
times = []
for _ in range(3):
    t0 = time.perf_counter()
    out = predict(ds)
    times.append(time.perf_counter() - t0)
rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
import numpy as np
med = float(np.median(times))
sd = float(np.std(times, ddof=1))
n_orig = len(out["dates"])
print(json.dumps(dict(
    median_s=med, sd_s=sd, ms_per_cycle=med * 1000.0 / 25.0,
    ms_per_origin=med * 1000.0 / n_orig, peak_rss_mb=rss_mb, n_origins=n_orig
)))
"""
    env = os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", MKL_NUM_THREADS="1")
    out = subprocess.check_output([sys.executable, "-B", "-c", worker], env=env, text=True).strip().splitlines()[-1]
    return json.loads(out)


def fmt_rank(val: float, rk: int, fmt: str) -> str:
    s = fmt.format(val)
    if rk == 1:
        return rf"\textbf{{{s}}}"
    if rk == 2:
        return rf"\underline{{{s}}}"
    return s


def main() -> None:
    ds_map = markets()
    score_rows, horizon_rows, boot_rows = [], [], []
    scores_nested: dict[str, dict[str, dict]] = {}
    boot_b40: dict[tuple[str, str], dict] = {}

    for m in LC_MARKETS:
        out = predict(ds_map[m])
        ref = dict(np.load(ROOT / "核验" / f"modelv1.0_{m}.npz"))
        sel = ref["test"]
        paired = dict(np.load(EXT_DIR / f"paired_{m}.npz"))
        y, r = paired["y"], paired["r"]
        np.testing.assert_allclose(out["actual"][sel], y, atol=1e-11, rtol=0)
        np.testing.assert_allclose(out["r"][sel], r, atol=1e-11, rtol=0)

        mats_by_key, sc_by_key = {}, {}
        for k in MODEL_ORDER:
            x_k = out["short"][sel] if k == "DF_AMEF" else paired[f"{k}_x"]
            p_k = out["p6"][sel] if k == "DF_AMEF" else paired[f"{k}_p"]
            sc, mats = calculate(y, r, x_k, p_k)
            sc_by_key[k] = sc
            mats_by_key[k] = mats
            score_rows.append(dict(market=m, key=k, model=PLAIN_LABELS[k], **sc))
            for j, h in enumerate((1, 2, 3)):
                horizon_rows.append(dict(market=m, key=k, model=PLAIN_LABELS[k], metric="MAPE", h=h, value=avg(mats["APE"][:, j])))
            for j, h in enumerate(H):
                horizon_rows.append(dict(market=m, key=k, model=PLAIN_LABELS[k], metric="RPS", h=int(h), value=avg(mats["RPS"][:, j])))

        scores_nested[m] = sc_by_key

        for metric, mkey in [("MAPE", "APE"), ("RPS", "RPS")]:
            for block in (20, 40, 60):
                pvals, res_map = [], {}
                for ek in EXTERNAL_KEYS:
                    b = paired_block_bootstrap(mats_by_key["DF_AMEF"][mkey] - mats_by_key[ek][mkey], block=block, n_boot=10000, seed=42)
                    res_map[ek] = b
                    pvals.append(b["p"])
                holms = cu.holm_adjust(pvals)
                for ek, hm in zip(EXTERNAL_KEYS, holms):
                    b = res_map[ek]
                    b["holm"] = float(hm)
                    boot_rows.append(dict(
                        market=m, metric=metric, block=block, family="External", reference=ek,
                        ref_label=PLAIN_LABELS[ek], delta=b["delta"], lo=b["lo"], hi=b["hi"], p=b["p"], holm=float(hm),
                    ))
                b_rw = paired_block_bootstrap(mats_by_key["DF_AMEF"][mkey] - mats_by_key["RW"][mkey], block=block, n_boot=10000, seed=42)
                boot_rows.append(dict(
                    market=m, metric=metric, block=block, family="Reference", reference="RW",
                    ref_label="RW", delta=b_rw["delta"], lo=b_rw["lo"], hi=b_rw["hi"], p=np.nan, holm=np.nan,
                ))
                if block == 40:
                    best_ek = min(EXTERNAL_KEYS, key=lambda ek: sc_by_key[ek][metric])
                    boot_b40[(m, metric)] = dict(best_ek=best_ek, **res_map[best_ek])

    scores_df = pd.DataFrame(score_rows)
    horizons_df = pd.DataFrame(horizon_rows)
    boot_df = pd.DataFrame(boot_rows)
    scores_df.to_csv(OUT_RES / "lc_external_scores.csv", index=False)
    horizons_df.to_csv(OUT_RES / "lc_external_horizons.csv", index=False)
    boot_df.to_csv(OUT_RES / "lc_external_bootstrap.csv", index=False)

    # Single-thread CPU compute benchmark for DF-AMEF Pro (ungated)
    print("Benchmarking DF-AMEF Pro single-thread CPU execution on 482 Lonzhong origins...", flush=True)
    pro_cpu = benchmark_df_amef_pro_single_thread()
    comp_rows = []
    for k, lbl, tex_lbl, med, sd, cyc, orig, rss in CPU_REFS:
        comp_rows.append(dict(
            key=k, model=lbl, tex_label=tex_lbl, median_s=med, sd_s=sd,
            ms_per_cycle=cyc, ms_per_origin=orig, peak_rss_mb=rss,
            lz_mape=scores_nested["LZ"][k]["MAPE"], lz_rps=scores_nested["LZ"][k]["RPS"],
        ))
    comp_rows.append(dict(
        key="DF_AMEF", model="DF-AMEF", tex_label="DF-AMEF",
        median_s=pro_cpu["median_s"], sd_s=pro_cpu["sd_s"],
        ms_per_cycle=pro_cpu["ms_per_cycle"], ms_per_origin=pro_cpu["ms_per_origin"],
        peak_rss_mb=pro_cpu["peak_rss_mb"],
        lz_mape=scores_nested["LZ"]["DF_AMEF"]["MAPE"], lz_rps=scores_nested["LZ"]["DF_AMEF"]["RPS"],
    ))
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_RES / "lc_compute_cost.csv", index=False)
    print(f"  DF-AMEF Pro CPU: {pro_cpu['median_s']:.3f}s ({pro_cpu['ms_per_origin']:.2f} ms/orig, RSS={pro_cpu['peak_rss_mb']:.2f} MB)", flush=True)

    # --- Write clean 2-market LaTeX tables (Lonzhong & Wind ONLY) ---
    # T1_overall_lc.tex
    def rank_col(market: str, metric: str) -> dict[str, int]:
        vals = pd.Series({k: scores_nested[market][k][metric] for k in MODEL_ORDER})
        return {k: int(v) for k, v in vals.round(12).rank(ascending=True, method="min").items()}

    rk_m_lz, rk_m_w = rank_col("LZ", "MAPE"), rank_col("Wind", "MAPE")
    rk_r_lz, rk_r_w = rank_col("LZ", "RPS"), rank_col("Wind", "RPS")
    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{MAPE (\%)} & \multicolumn{2}{c}{Joint RPS} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Model & Lonzhong & Wind & Lonzhong & Wind \\",
        r"\midrule",
    ]
    for k in MODEL_ORDER:
        if k == "DF_AMEF":
            lines.append(r"\midrule")
        lines.append(
            f"{MODEL_LABELS[k]} & "
            f"{fmt_rank(scores_nested['LZ'][k]['MAPE'], rk_m_lz[k], '{:.4f}')} & "
            f"{fmt_rank(scores_nested['Wind'][k]['MAPE'], rk_m_w[k], '{:.4f}')} & "
            f"{fmt_rank(scores_nested['LZ'][k]['RPS'], rk_r_lz[k], '{:.6f}')} & "
            f"{fmt_rank(scores_nested['Wind'][k]['RPS'], rk_r_w[k], '{:.6f}')} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular*}",
        r"\par\vspace{7pt}",
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llccccc@{}}",
        r"\toprule",
        r"Series & Loss & Closest model & Difference & 95\% interval & Raw \(p\) & Holm \(p\) \\",
        r"\midrule",
    ])
    for m in LC_MARKETS:
        for metric, fmt_d in [("MAPE", "{:+.4f}"), ("RPS", "{:+.5f}")]:
            b = boot_b40[(m, metric)]
            d_str = fmt_d.format(b["delta"]).replace("-", "$-$")
            lo_str = fmt_d.format(b["lo"]).replace("-", "$-$")
            hi_str = fmt_d.format(b["hi"]).replace("-", "$-$")
            lines.append(
                f"{LC_NAMES[m]} & {'Joint RPS' if metric == 'RPS' else 'MAPE'} & "
                f"{PLAIN_LABELS[b['best_ek']]} & {d_str} & {lo_str} to {hi_str} & "
                f"{b['p']:.4f} & {b['holm']:.4f} \\\\"
            )
        if m == "LZ":
            lines.append(r"\addlinespace[2pt]")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    (OUT_TEX / "T1_overall_lc.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # T2_tails_lc.tex
    rk_t_lz, rk_t_w = rank_col("LZ", "Tail"), rank_col("Wind", "Tail")
    rk_w_lz, rk_w_w = rank_col("LZ", "Worst"), rank_col("Wind", "Worst")
    t2 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Two-tail Brier} & \multicolumn{2}{c}{Worst 5\% RPS} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Model & Lonzhong & Wind & Lonzhong & Wind \\",
        r"\midrule",
    ]
    for k in MODEL_ORDER:
        if k == "DF_AMEF":
            t2.append(r"\midrule")
        t2.append(
            f"{MODEL_LABELS[k]} & "
            f"{fmt_rank(scores_nested['LZ'][k]['Tail'], rk_t_lz[k], '{:.6f}')} & "
            f"{fmt_rank(scores_nested['Wind'][k]['Tail'], rk_t_w[k], '{:.6f}')} & "
            f"{fmt_rank(scores_nested['LZ'][k]['Worst'], rk_w_lz[k], '{:.6f}')} & "
            f"{fmt_rank(scores_nested['Wind'][k]['Worst'], rk_w_w[k], '{:.6f}')} \\\\"
        )
    t2.extend([r"\bottomrule", r"\end{tabular*}"])
    (OUT_TEX / "T2_tails_lc.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # T7_compute_lc.tex
    r_med = comp_df["median_s"].round(12).rank(method="min").astype(int).to_list()
    r_cyc = comp_df["ms_per_cycle"].round(12).rank(method="min").astype(int).to_list()
    r_org = comp_df["ms_per_origin"].round(12).rank(method="min").astype(int).to_list()
    r_rss = comp_df["peak_rss_mb"].round(12).rank(method="min").astype(int).to_list()
    r_map = comp_df["lz_mape"].round(12).rank(method="min").astype(int).to_list()
    r_rps = comp_df["lz_rps"].round(12).rank(method="min").astype(int).to_list()
    t7 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Time (s)} & \multicolumn{2}{c}{Median time (ms)} & Peak RSS & MAPE & Joint \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Model & Median & SD & Per cycle & Per origin & (MB) & (\%) & RPS \\",
        r"\midrule",
    ]
    for i, row in comp_df.iterrows():
        if row["key"] == "DF_AMEF":
            t7.append(r"\midrule")
        t7.append(
            f"{row['tex_label']} & "
            f"{fmt_rank(row['median_s'], r_med[i], '{:.3f}')} & {row['sd_s']:.4f} & "
            f"{fmt_rank(row['ms_per_cycle'], r_cyc[i], '{:.2f}')} & "
            f"{fmt_rank(row['ms_per_origin'], r_org[i], '{:.2f}')} & "
            f"{fmt_rank(row['peak_rss_mb'], r_rss[i], '{:.2f}')} & "
            f"{fmt_rank(row['lz_mape'], r_map[i], '{:.4f}')} & "
            f"{fmt_rank(row['lz_rps'], r_rps[i], '{:.5f}')} \\\\"
        )
    t7.extend([r"\bottomrule", r"\end{tabular*}"])
    (OUT_TEX / "T7_compute_lc.tex").write_text("\n".join(t7) + "\n", encoding="utf-8")

    print("Experiment 01 COMPLETE. Exported LC main CSVs and LaTeX tables.", flush=True)


if __name__ == "__main__":
    main()
