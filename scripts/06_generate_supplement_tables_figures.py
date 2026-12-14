"""Experiment 06: Generate All Supplementary LaTeX Tables (S2-S16) and Supplementary Vector Figures (FigS1-FigS3).

Follows the exact publication standard of the historical ESWA submission package
(论文提交包/manuscript/supplementary/), updated for the pure ungated DF-AMEF Pro
model, with explicit special marking (†) and explanatory notes on EVERY table that
includes Industrial Silicon (SI), clarifying that SI is completely isolated as a
cross-commodity generalization validation benchmark and does NOT participate in
model training, feature selection, or hyperparameter tuning.

Outputs:
  矢量图表/补充材料/Tables_Supp/
    - S2_dir_mag.tex, S3_extreme_tails.tex, S4_dir_cond.tex, S5_mae_rmse.tex, S6_joint_hc.tex
    - S7_LZ40.tex, S8_LZ20.tex, S9_Wind40.tex, S10_Wind20.tex
    - S11_SI40_unadapted.tex, S11b_SI40_adapted.tex, S12_SI20_unadapted.tex, S12b_SI20_adapted.tex
    - S13_dev_short_ablations.tex, S15_ridge_rank.tex, S16_block_sensitivity.tex
  矢量图表/补充材料/
    - FigS1_lc_calibration_boundary.{pdf,svg}
    - FigS2_lc_tail_roc.{pdf,svg}
    - FigS3_lc_risk_ablation.{pdf,svg}
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "modelv1.0"
EXT_DIR = ROOT / "实验结果/外部基准配对数据"
RES_LC = ROOT / "实验结果/主干_碳酸锂"
RES_SI = ROOT / "实验结果/泛化边界_工业硅SI"
OUT_SUPP = ROOT / "矢量图表/补充材料"
OUT_TEX = OUT_SUPP / "Tables_Supp"
OUT_TEX.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(MODEL_DIR))
import modelv1_0_core as core
import modelv1_0_features as mf
import modelv1_0_forecast as forecast
import modelv1_0_si_validation as si_val
import modelv1_0_utils as cu
from spot32 import data

mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 8.0,
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
    "svg.hashsalt": "df_amef_pro_supp_v1",
    "axes.unicode_minus": False,
})

INK = "#161b21"
NAVY = "#175a80"
TEAL = "#2b7a64"
ORANGE = "#b8561e"
RED = "#a8322d"
SLATE = "#586978"
GRID = "#dfe5ea"
W_IN = 516.0 / 72.0

EXTERNAL_KEYS = [
    "TV_ECM", "Conformal_PID_Futures", "AR", "Distributional_GBDT",
    "CQR_GBDT", "NG", "DLinear", "RevIN_MLP",
    "Patch", "Causal_VMD_GBDT", "Evo_SVR", "TFT",
]
MODEL_ORDER = EXTERNAL_KEYS + ["RW", "DF_AMEF"]
LABELS = {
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
    "DF_AMEF": "DF-AMEF (core)",
    "DF_AMEF_adapted": "DF-AMEF (+adapter)",
}

SI_FOOTNOTE = (
    r"\multicolumn{7}{@{}p{\linewidth}@{}}{\footnotesize "
    r"$^{\dagger}$~Industrial silicon (SI) is strictly isolated as a cross-commodity generalization "
    r"validation benchmark; SI data never participate in DF-AMEF core training, feature selection, "
    r"or hyperparameter tuning.} \\"
)


def avg(x: np.ndarray) -> float:
    n = np.isfinite(x).sum()
    return float(np.nansum(x) / n) if n else float("nan")


def daily(x: np.ndarray) -> np.ndarray:
    n = np.isfinite(x).sum(1)
    return x.sum(1, where=np.isfinite(x)) / np.where(n > 0, n, np.nan)


def full_metrics(y: np.ndarray, r: np.ndarray, x: np.ndarray, p: np.ndarray) -> tuple[dict, dict]:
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
    direction = np.where(nz, (up - (r > 0)) ** 2, np.nan)
    hi = np.where(valid, (p[:, :, 5] - (w > 0.10)) ** 2, np.nan)
    lo = np.where(valid, (p[:, :, 0] - (w < -0.10)) ** 2, np.nan)
    tail = (hi + lo) / 2.0
    mag = p[:, :, 3:] + p[:, :, :3][:, :, ::-1]
    c = np.where((up >= 0.5)[:, :, None], p[:, :, 3:], p[:, :, :3][:, :, ::-1])
    c /= c.sum(2, keepdims=True)

    def cr(a):
        return ((a.cumsum(2)[:, :, :2] - (np.arange(2) >= b[:, :, None])) ** 2).mean(2)

    conf = nz & (np.abs(up - 0.5) >= 0.15)
    ape = np.abs(x / y - 1.0) * 100.0
    ae = np.abs(x - y)
    sc = dict(
        MAPE=avg(ape), MAE=avg(ae), RMSE=float(np.sqrt(avg(ae ** 2))),
        RPS=avg(rps), Dir=avg(direction), MagRPS=avg(cr(mag)[nz]),
        Up=avg(hi), Down=avg(lo), Tail=avg(tail),
        DirAcc=100.0 * avg(correct[nz]),
        CondRPS=avg(cr(c)[nz & correct]),
        JointHit=100.0 * avg((correct & (c.argmax(2) == b))[nz]),
        HCAcc=100.0 * avg(correct[conf]) if conf.sum() > 0 else float("nan"),
        HCCov=100.0 * conf.sum() / nz.sum(),
    )
    return sc, dict(APE=ape, RPS=rps)


def paired_block_bootstrap(diff_2d: np.ndarray, block: int = 40, origin_weight: bool = False, n_boot: int = 10000, seed: int = 42) -> dict:
    valid = np.isfinite(diff_2d)
    if origin_weight:
        row_cnt_raw = valid.sum(axis=1)
        row_sum = np.where(row_cnt_raw > 0, np.where(valid, diff_2d, 0.0).sum(axis=1) / np.maximum(row_cnt_raw, 1), 0.0)
        row_cnt = (row_cnt_raw > 0).astype(float)
    else:
        row_sum = np.where(valid, diff_2d, 0.0).sum(axis=1)
        row_cnt = valid.sum(axis=1).astype(float)
    T = len(row_sum)
    delta = float(row_sum.sum() / row_cnt.sum())
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(T / block))
    starts = rng.integers(0, T, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % T
    idx = idx.reshape(n_boot, -1)[:, :T]
    boot_delta = row_sum[idx].sum(axis=1) / np.maximum(row_cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(boot_delta, [0.025, 0.975])
    p_ge0 = (np.sum(boot_delta >= 0.0) + 1.0) / (n_boot + 1.0)
    p_le0 = (np.sum(boot_delta <= 0.0) + 1.0) / (n_boot + 1.0)
    return dict(delta=delta, lo=float(lo), hi=float(hi), p=float(min(1.0, 2.0 * min(p_ge0, p_le0))))


def fmt_rank(val: float, rk: int, fmt: str) -> str:
    if not np.isfinite(val):
        return r"\textemdash"
    s = fmt.format(val)
    if rk == 1:
        return rf"\textbf{{{s}}}"
    if rk == 2:
        return rf"\underline{{{s}}}"
    return s


def save_vec(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "svg"):
        fig.savefig(OUT_SUPP / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.06, metadata={"Creator": "DF-AMEF Pro study"})
    plt.close(fig)
    print(f"  [Saved] 补充材料/{stem}.{{pdf,svg}}", flush=True)


def write_3market_table(path: Path, m1_title: str, m1_key: str, m1_fmt: str, m1_asc: bool,
                        m2_title: str, m2_key: str, m2_fmt: str, m2_asc: bool,
                        scores: dict[str, dict[str, dict]], include_si_adapted: bool = False) -> None:
    keys = MODEL_ORDER + (["DF_AMEF_adapted"] if include_si_adapted else [])

    def get_ranks(m: str, key: str, asc: bool) -> dict[str, int]:
        eval_keys = [k for k in keys if k in scores[m] and np.isfinite(scores[m][k][key])]
        vals = pd.Series({k: scores[m][k][key] for k in eval_keys}).round(12)
        return {k: int(v) for k, v in vals.rank(ascending=asc, method="min").items()}

    r1 = {m: get_ranks(m, m1_key, m1_asc) for m in ("LZ", "Wind", "SI")}
    r2 = {m: get_ranks(m, m2_key, m2_asc) for m in ("LZ", "Wind", "SI")}

    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{6}{c}@{}}",
        r"\toprule",
        rf" & \multicolumn{{3}}{{c}}{{{m1_title}}} & \multicolumn{{3}}{{c}}{{{m2_title}}} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Model & Lonzhong & Wind & Silicon$^{\dagger}$ & Lonzhong & Wind & Silicon$^{\dagger}$ \\",
        r"\midrule",
    ]
    for k in keys:
        if k == "DF_AMEF":
            lines.append(r"\midrule")
        row_cells = []
        for m, rk_map, mk, fm in [
            ("LZ", r1["LZ"], m1_key, m1_fmt),
            ("Wind", r1["Wind"], m1_key, m1_fmt),
            ("SI", r1["SI"], m1_key, m1_fmt),
            ("LZ", r2["LZ"], m2_key, m2_fmt),
            ("Wind", r2["Wind"], m2_key, m2_fmt),
            ("SI", r2["SI"], m2_key, m2_fmt),
        ]:
            if k not in scores[m]:
                row_cells.append(r"\textemdash")
            else:
                v = scores[m][k][mk]
                rk = rk_map.get(k, 99)
                row_cells.append(fmt_rank(v, rk, fm))
        lines.append(f"{LABELS[k]} & " + " & ".join(row_cells) + r" \\")
    lines.extend([r"\bottomrule", SI_FOOTNOTE, r"\end{tabular*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_paired_table(path: Path, mats: dict[str, dict], prop_key: str, block: int, origin_weight: bool, is_si: bool = False) -> None:
    res = {}
    for metric, mkey in [("MAPE", "APE"), ("RPS", "RPS")]:
        pvals, rmap = [], {}
        for ek in EXTERNAL_KEYS:
            b = paired_block_bootstrap(mats[prop_key][mkey] - mats[ek][mkey], block=block, origin_weight=origin_weight)
            rmap[ek] = b
            pvals.append(b["p"])
        holms = cu.holm_adjust(pvals)
        for ek, hm in zip(EXTERNAL_KEYS, holms):
            rmap[ek]["holm"] = float(hm)
        rmap["RW"] = paired_block_bootstrap(mats[prop_key][mkey] - mats["RW"][mkey], block=block, origin_weight=origin_weight)
        rmap["RW"]["holm"] = np.nan
        res[metric] = rmap

    lines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{2}{ccr}@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Short-track MAPE (pp)} & \multicolumn{3}{c}{Long-track Joint RPS} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Model & Difference & 95\% interval & Adj.\ \(p\) & Difference & 95\% interval & Adj.\ \(p\) \\",
        r"\midrule",
    ]
    for k in EXTERNAL_KEYS + ["RW"]:
        bm, br = res["MAPE"][k], res["RPS"][k]
        dm = f"{bm['delta']:+.4f}".replace("-", "$-$")
        im = f"{bm['lo']:+.4f} to {bm['hi']:+.4f}".replace("-", "$-$")
        pm = f"{bm['holm']:.4f}" if np.isfinite(bm["holm"]) else r"\textemdash"
        dr = f"{br['delta']:+.5f}".replace("-", "$-$")
        ir = f"{br['lo']:+.5f} to {br['hi']:+.5f}".replace("-", "$-$")
        pr = f"{br['holm']:.4f}" if np.isfinite(br["holm"]) else r"\textemdash"
        lines.append(f"{LABELS[k]} & {dm} & {im} & {pm} & {dr} & {ir} & {pr} \\\\")
    lines.extend([
        r"\midrule",
        rf"{LABELS[prop_key]} & Ref. & \textemdash & \textemdash & Ref. & \textemdash & \textemdash \\",
        r"\bottomrule",
    ])
    if is_si:
        lines.append(SI_FOOTNOTE)
    lines.append(r"\end{tabular*}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_figs1_calibration_boundary(pro_map: dict, paired_map: dict) -> None:
    """Fig S1: Directional reliability deciles & boundary-level Joint RPS reduction (LZ vs PID, Wind vs CQR-GBDT)."""
    fig, axs = plt.subplots(2, 2, figsize=(W_IN, 4.35))
    comps = [("LZ", "Lonzhong", "Conformal_PID_Futures", "PID"), ("Wind", "Wind", "CQR_GBDT", "CQR-GBDT")]
    b_labels = ["-10%", "-5%", "0%", "+5%", "+10%"]

    for col_i, (m, mname, comp_k, comp_lbl) in enumerate(comps):
        r = paired_map[m]["r"]
        sel = pro_map[m]["test"]
        p_pro = pro_map[m]["p6"][sel]
        p_cmp = paired_map[m][f"{comp_k}_p"]
        nz = np.isfinite(r) & (r != 0)
        y_up = (r[nz] > 0).astype(float)

        # Top row: Directional reliability (deciles)
        ax_top = axs[0, col_i]
        ax_top.plot([0, 1], [0, 1], ls="--", color=SLATE, lw=0.9, label="Perfect calibration")
        for p_arr, lbl, col, mk in [
            (p_pro, "DF-AMEF (core)", NAVY, "o"),
            (p_cmp, comp_lbl, ORANGE, "s"),
        ]:
            pu = p_arr[:, :, 3:].sum(2).clip(0.0001, 0.9999)[nz]
            order = np.argsort(pu)
            bins = np.array_split(order, 10)
            x_m = [pu[b].mean() for b in bins]
            y_m = [y_up[b].mean() for b in bins]
            ax_top.plot(x_m, y_m, color=col, marker=mk, lw=1.35, ms=4.2, label=lbl)
        ax_top.set_xlim(0.0, 1.0)
        ax_top.set_ylim(0.0, 1.0)
        ax_top.set_xlabel("Predicted rise probability", fontsize=7.5)
        ax_top.set_ylabel("Observed rise frequency", fontsize=7.5)
        ax_top.set_title(f"({'a' if col_i == 0 else 'b'}) {mname}: directional reliability", fontsize=7.9, fontweight="bold")
        ax_top.grid(True, color=GRID, lw=0.45)
        ax_top.legend(loc="upper left", fontsize=6.4, frameon=True, facecolor="white", edgecolor=GRID)
        for sp in ("top", "right"):
            ax_top.spines[sp].set_visible(False)

        # Bottom row: Boundary-level RPS reduction (Pro minus Comp, negative = Pro better)
        ax_bot = axs[1, col_i]
        w = r.round(12)
        b_idx = np.searchsorted([0.05, 0.10], np.abs(w))
        j_cat = np.where(r > 0, b_idx + 3, 2 - b_idx)

        def bnd_mse(p_arr):
            g = p_arr.clip(1e-5, 1.0)
            g /= g.sum(2, keepdims=True)
            cdf = g.cumsum(2)[:, :, :5]
            ind = (np.arange(5)[None, None, :] >= j_cat[:, :, None]).astype(float)
            sq = (cdf - ind) ** 2
            return np.array([sq[:, :, k][nz].mean() for k in range(5)])

        diff_bnd = (bnd_mse(p_pro) - bnd_mse(p_cmp)) / 5.0  # contribution to Joint RPS
        cols_bar = [TEAL if v < 0 else RED for v in diff_bnd]
        bars = ax_bot.bar(np.arange(5), diff_bnd, width=0.55, color=cols_bar, edgecolor=INK, lw=0.45)
        ax_bot.axhline(0, color=INK, lw=0.7)
        for b_rect, v in zip(bars, diff_bnd):
            va = "top" if v < 0 else "bottom"
            off = -0.0003 if v < 0 else 0.0003
            ax_bot.text(b_rect.get_x() + b_rect.get_width() / 2, v + off, f"{v:+.4f}",
                        ha="center", va=va, fontsize=6.0, color=INK)
        ax_bot.set_xticks(np.arange(5))
        ax_bot.set_xticklabels(b_labels, fontsize=7.0)
        ax_bot.set_ylabel("Boundary RPS diff. (Pro − Comp)", fontsize=7.4)
        ax_bot.set_title(f"({'c' if col_i == 0 else 'd'}) {mname}: boundary RPS gain vs. {comp_lbl}", fontsize=7.9, fontweight="bold")
        ax_bot.grid(axis="y", color=GRID, lw=0.45)
        ymin, ymax = ax_bot.get_ylim()
        ax_bot.set_ylim(ymin * 1.18, max(ymax * 1.25, 0.0025))
        for sp in ("top", "right"):
            ax_bot.spines[sp].set_visible(False)

    fig.tight_layout(h_pad=1.1, w_pad=1.1)
    save_vec(fig, "FigS1_lc_calibration_boundary")


def roc_curve_auc(y_true: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-scores, kind="mergesort")
    y_s = y_true[order]
    s_s = scores[order]
    distinct = np.where(np.diff(s_s))[0]
    thresh_idx = np.r_[distinct, y_s.size - 1]
    tps = np.cumsum(y_s)[thresh_idx]
    fps = (1 + thresh_idx) - tps
    tps = np.r_[0.0, tps]
    fps = np.r_[0.0, fps]
    tpr = tps / max(tps[-1], 1.0)
    fpr = fps / max(fps[-1], 1.0)
    auc = float(np.trapezoid(tpr, fpr))
    return fpr, tpr, auc


def plot_figs2_tail_roc(pro_map: dict, paired_map: dict) -> None:
    """Fig S2: ROC curves for >+10% rises and <-10% declines on Lonzhong and Wind."""
    fig, axs = plt.subplots(1, 2, figsize=(W_IN, 2.75))
    for col_i, (m, mname, comp_k, comp_lbl) in enumerate([
        ("LZ", "Lonzhong", "Conformal_PID_Futures", "PID"),
        ("Wind", "Wind", "CQR_GBDT", "CQR-GBDT"),
    ]):
        ax = axs[col_i]
        r = paired_map[m]["r"]
        valid = np.isfinite(r)
        w = r[valid].round(12)
        y_up = (w > 0.10).astype(float)
        y_dn = (w < -0.10).astype(float)
        sel = pro_map[m]["test"]
        p_pro = pro_map[m]["p6"][sel][valid]
        p_cmp = paired_map[m][f"{comp_k}_p"][valid]

        ax.plot([0, 1], [0, 1], ls=":", color=SLATE, lw=0.85, label="Chance (AUC = 0.500)")
        for y_t, sc_p, lbl_base, col, ls in [
            (y_up, p_pro[:, 5], "DF-AMEF (>+10% rise)", NAVY, "-"),
            (y_dn, p_pro[:, 0], "DF-AMEF (<-10% fall)", TEAL, "-"),
            (y_up, p_cmp[:, 5], f"{comp_lbl} (>+10% rise)", ORANGE, "--"),
            (y_dn, p_cmp[:, 0], f"{comp_lbl} (<-10% fall)", RED, ":"),
        ]:
            fpr, tpr, auc = roc_curve_auc(y_t, sc_p)
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.3, label=f"{lbl_base} ({auc:.3f})")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("False positive rate", fontsize=7.5)
        ax.set_ylabel("True positive rate", fontsize=7.5)
        ax.set_title(f"({'a' if col_i == 0 else 'b'}) {mname}: extreme tail ROC (>10% moves)", fontsize=7.9, fontweight="bold")
        ax.grid(True, color=GRID, lw=0.45)
        ax.legend(loc="lower right", fontsize=5.9, frameon=True, facecolor="white", edgecolor=GRID)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    fig.tight_layout(w_pad=1.0)
    save_vec(fig, "FigS2_lc_tail_roc")


def plot_figs3_risk_ablation() -> None:
    """Fig S3: Visual summary of Table 6 (isolated risk, shock router, KDE, and 1-sigma vol envelope ablations)."""
    df = pd.read_csv(RES_LC / "lc_internal_ablations.csv")
    specs = [
        ("no_shock_gauss", "Gauss,\nno rout."),
        ("gauss_only", "Gauss\nonly"),
        ("L2_quiet_kde", "KDE,\nno rout."),
        ("fixed_limits", "Fixed\nlimits"),
        ("DF_AMEF", "DF-AMEF\n(core)"),
    ]
    fig, axs = plt.subplots(1, 3, figsize=(W_IN, 2.50))
    x = np.arange(len(specs))
    w = 0.36
    for ax, (met, ylab, ttl) in zip(axs, [
        ("RPS", "Joint RPS", "(a) Joint RPS"),
        ("Event", "Event Brier", "(b) Event Brier (>10%)"),
        ("Worst", "Worst-5% RPS", "(c) Worst-5% daily RPS"),
    ]):
        v_lz = [float(df[(df["market"] == "LZ") & (df["key"] == k)][met].iloc[0]) for k, _ in specs]
        v_w = [float(df[(df["market"] == "Wind") & (df["key"] == k)][met].iloc[0]) for k, _ in specs]
        ax.bar(x - w / 2, v_lz, w, color=NAVY, edgecolor=INK, lw=0.4, label="Lonzhong")
        ax.bar(x + w / 2, v_w, w, color=ORANGE, edgecolor=INK, lw=0.4, label="Wind")
        lo_v = min(v_lz + v_w)
        hi_v = max(v_lz + v_w)
        pad = (hi_v - lo_v) * 0.35
        ax.set_ylim(max(0.0, lo_v - pad), hi_v + pad * 1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in specs], fontsize=6.0)
        ax.set_ylabel(ylab, fontsize=7.4)
        ax.set_title(ttl, fontsize=7.8, fontweight="bold")
        ax.grid(axis="y", color=GRID, lw=0.45)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", edgecolor=GRID)
    fig.tight_layout(w_pad=0.9)
    save_vec(fig, "FigS3_lc_risk_ablation")


def main() -> None:
    print("Generating updated Supplementary Tables (S2-S16, SI specially marked †) & Vector Figures (FigS1-FigS3)...", flush=True)
    pro_map = {
        "LZ": dict(np.load(ROOT / "核验/modelv1.0_LZ.npz")),
        "Wind": dict(np.load(ROOT / "核验/modelv1.0_Wind.npz")),
        "SI": dict(np.load(ROOT / "核验/modelv1.0_SI_unadapted.npz")),
        "SI_ad": dict(np.load(ROOT / "核验/modelv1.0_SI_adapted.npz")),
    }
    paired_map = {m: dict(np.load(EXT_DIR / f"paired_{m}.npz")) for m in ("LZ", "Wind", "SI")}

    scores: dict[str, dict[str, dict]] = {"LZ": {}, "Wind": {}, "SI": {}}
    mats: dict[str, dict[str, dict]] = {"LZ": {}, "Wind": {}, "SI": {}}

    for m in ("LZ", "Wind", "SI"):
        y, r = paired_map[m]["y"], paired_map[m]["r"]
        sel = pro_map[m]["test"]
        for k in MODEL_ORDER:
            xk = pro_map[m]["short"][sel] if k == "DF_AMEF" else paired_map[m][f"{k}_x"]
            pk = pro_map[m]["p6"][sel] if k == "DF_AMEF" else paired_map[m][f"{k}_p"]
            sc, mt = full_metrics(y, r, xk, pk)
            scores[m][k] = sc
            mats[m][k] = mt
        if m == "SI":
            sc_a, mt_a = full_metrics(y, r, pro_map["SI_ad"]["short"][sel], pro_map["SI_ad"]["p6"][sel])
            scores["SI"]["DF_AMEF_adapted"] = sc_a
            mats["SI"]["DF_AMEF_adapted"] = mt_a

    # Tables S2-S6 (with SI specially marked †)
    write_3market_table(OUT_TEX / "S2_dir_mag.tex", "Directional Brier", "Dir", "{:.6f}", True,
                        "Magnitude RPS", "MagRPS", "{:.6f}", True, scores)
    write_3market_table(OUT_TEX / "S3_extreme_tails.tex", "Upper-tail Brier ($>+10\\%$)", "Up", "{:.6f}", True,
                        "Lower-tail Brier ($<-10\\%$)", "Down", "{:.6f}", True, scores)
    write_3market_table(OUT_TEX / "S4_dir_cond.tex", "Directional accuracy (\\%)", "DirAcc", "{:.2f}", False,
                        "Conditional 3-band RPS", "CondRPS", "{:.6f}", True, scores)
    write_3market_table(OUT_TEX / "S5_mae_rmse.tex", "MAE (10,000 CNY/t)", "MAE", "{:.5f}", True,
                        "RMSE (10,000 CNY/t)", "RMSE", "{:.5f}", True, scores, include_si_adapted=True)
    write_3market_table(OUT_TEX / "S6_joint_hc.tex", "Joint hit rate (\\%)", "JointHit", "{:.2f}", False,
                        "High-confidence dir.\\ acc.\\ (\\%)", "HCAcc", "{:.2f}", False, scores)

    # Tables S7-S12: Paired block-bootstrap tables
    write_paired_table(OUT_TEX / "S7_LZ40.tex", mats["LZ"], "DF_AMEF", block=40, origin_weight=False, is_si=False)
    write_paired_table(OUT_TEX / "S8_LZ20.tex", mats["LZ"], "DF_AMEF", block=20, origin_weight=True, is_si=False)
    write_paired_table(OUT_TEX / "S9_Wind40.tex", mats["Wind"], "DF_AMEF", block=40, origin_weight=False, is_si=False)
    write_paired_table(OUT_TEX / "S10_Wind20.tex", mats["Wind"], "DF_AMEF", block=20, origin_weight=True, is_si=False)
    write_paired_table(OUT_TEX / "S11_SI40_unadapted.tex", mats["SI"], "DF_AMEF", block=40, origin_weight=False, is_si=True)
    write_paired_table(OUT_TEX / "S11b_SI40_adapted.tex", mats["SI"], "DF_AMEF_adapted", block=40, origin_weight=False, is_si=True)
    write_paired_table(OUT_TEX / "S12_SI20_unadapted.tex", mats["SI"], "DF_AMEF", block=20, origin_weight=True, is_si=True)
    write_paired_table(OUT_TEX / "S12b_SI20_adapted.tex", mats["SI"], "DF_AMEF_adapted", block=20, origin_weight=True, is_si=True)

    # Table S13_dev_short_ablations.tex (235-origin LC development window)
    dev_df = pd.read_csv(RES_LC / "lc_dev_short_ablations.csv")
    dev_order = [
        ("compact_sticky", "Compact, carry-forward"),
        ("compact_fusion", "Compact, three experts"),
        ("no_struct", "Carry-forward and tree"),
        ("no_gb23", "Carry-forward and basis"),
        ("add_e2", "Extra basis momentum"),
        ("DF_AMEF", "DF-AMEF (core)"),
    ]
    dlines = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Lonzhong (235 dev.\ origins)} & \multicolumn{3}{c}{Wind (235 dev.\ origins)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Specification & MAPE (\%) & $\Delta$ vs.\ core & $p_{40}$ & MAPE (\%) & $\Delta$ vs.\ core & $p_{40}$ \\",
        r"\midrule",
    ]
    for k, lbl in dev_order:
        if k == "DF_AMEF":
            dlines.append(r"\midrule")
        rl = dev_df[(dev_df["market"] == "LZ") & (dev_df["key"] == k)].iloc[0]
        rw = dev_df[(dev_df["market"] == "Wind") & (dev_df["key"] == k)].iloc[0]
        if k == "DF_AMEF":
            dlines.append(f"{lbl} & \\textbf{{{rl['MAPE']:.4f}}} & Ref. & \\textemdash & \\textbf{{{rw['MAPE']:.4f}}} & Ref. & \\textemdash \\\\")
        else:
            dl = f"{rl['dMAPE_pp']:+.4f}".replace("-", "$-$")
            dw = f"{rw['dMAPE_pp']:+.4f}".replace("-", "$-$")
            dlines.append(f"{lbl} & {rl['MAPE']:.4f} & {dl} & {rl['p40']:.4f} & {rw['MAPE']:.4f} & {dw} & {rw['p40']:.4f} \\\\")
    dlines.extend([r"\bottomrule", r"\end{tabular*}"])
    (OUT_TEX / "S13_dev_short_ablations.tex").write_text("\n".join(dlines) + "\n", encoding="utf-8")

    # Table S15_ridge_rank.tex (strictly audited full-rank table with SI †)
    ds_map = forecast.markets_lc()
    ds_map["SI"] = None
    s15 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccc@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Before selection} & \multicolumn{3}{c}{After selection} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
        r"Series & Refits & Columns & Rank & Columns & Full-rank refits & Condition number \\",
        r"\midrule",
    ]
    for m, slbl in [("LZ", "Lonzhong"), ("Wind", "Wind"), ("SI", r"Silicon$^{\dagger}$")]:
        ds = ds_map[m]
        inp = mf.prepare_lc_inputs(ds) if ds else si_val.load_si_validation_inputs()
        start = ds.listing_idx + 5 if ds else 5
        ix = inp["dates"].searchsorted(data.DEV_START_DATE if ds else pd.Timestamp("2024-01-02"))
        o = np.arange(ix, len(inp["dates"]))
        X_use = np.delete(inp["X_full_t1"], [-8, -7, -5], axis=1)
        n_ref, raw_r, sel_c, conds = 0, [], [], []
        for b_s in range(0, len(o), data.REFIT_STEP):
            bo = o[b_s:min(b_s + data.REFIT_STEP, len(o))]
            tr = np.arange(start, max(start, int(bo[0])))
            if len(tr) < 40:
                continue
            n_ref += 1
            X1 = np.nan_to_num(X_use[tr])
            std = X1.std(axis=0); nz = std > 1e-10
            Xn = (X1[:, nz] - X1[:, nz].mean(0)) / std[nz]
            sr = np.linalg.svd(Xn, compute_uv=False)
            raw_r.append(int(np.sum(sr > 1e-7 * max(sr[0], 1e-12))))
            cols = core.causal_select_fullrank_cols(X1, r_thresh=0.99)
            sel_c.append(len(cols))
            Xk = X1[:, cols]; Xk = (Xk - Xk.mean(0)) / np.maximum(Xk.std(0), 1e-10)
            ss = np.linalg.svd(Xk, compute_uv=False)
            conds.append(float(ss[0] / ss[-1]))
        s15.append(f"{slbl} & {n_ref} & {X_use.shape[1]} & {min(raw_r)} & {min(sel_c)}--{max(sel_c)} & {n_ref} & {min(conds):.1f}--{max(conds):.1f} \\\\")
    s15.extend([r"\bottomrule", SI_FOOTNOTE, r"\end{tabular*}"])
    (OUT_TEX / "S15_ridge_rank.tex").write_text("\n".join(s15) + "\n", encoding="utf-8")

    # Table S16_block_sensitivity.tex (origin-weighted Holm-significant counts at block=20, 40, 60)
    s16 = [
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcccccccc@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c}{MAPE (Holm $p<0.05$ out of 12)} & \multicolumn{4}{c}{Joint RPS (Holm $p<0.05$ out of 12)} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r"Block & LZ & Wind & SI$^{\dagger}$ (unad.) & SI$^{\dagger}$ (+ad.) & LZ & Wind & SI$^{\dagger}$ (unad.) & SI$^{\dagger}$ (+ad.) \\",
        r"\midrule",
    ]
    for blk in (20, 40, 60):
        cnts = {}
        for m, pk in [("LZ", "DF_AMEF"), ("Wind", "DF_AMEF"), ("SI_u", "DF_AMEF"), ("SI_a", "DF_AMEF_adapted")]:
            mk = "SI" if m.startswith("SI") else m
            for met, mkey in [("MAPE", "APE"), ("RPS", "RPS")]:
                pvals = [paired_block_bootstrap(mats[mk][pk][mkey] - mats[mk][ek][mkey], block=blk, origin_weight=True)["p"] for ek in EXTERNAL_KEYS]
                holms = cu.holm_adjust(pvals)
                cnts[(m, met)] = int(sum(h < 0.05 for h in holms))
        s16.append(
            f"{blk} & {cnts[('LZ','MAPE')]} & {cnts[('Wind','MAPE')]} & {cnts[('SI_u','MAPE')]} & {cnts[('SI_a','MAPE')]} & "
            f"{cnts[('LZ','RPS')]} & {cnts[('Wind','RPS')]} & {cnts[('SI_u','RPS')]} & {cnts[('SI_a','RPS')]} \\\\"
        )
    s16.extend([
        r"\bottomrule",
        r"\multicolumn{9}{@{}p{\linewidth}@{}}{\footnotesize $^{\dagger}$~Industrial silicon (SI) is an isolated cross-commodity generalization validation benchmark (unad.\ = unadapted core; +ad.\ = post-diagnostic sticky-quote adapter) that does not participate in model training.} \\",
        r"\end{tabular*}",
    ])
    (OUT_TEX / "S16_block_sensitivity.tex").write_text("\n".join(s16) + "\n", encoding="utf-8")

    # Vector figures FigS1, FigS2, FigS3
    plot_figs1_calibration_boundary(pro_map, paired_map)
    plot_figs2_tail_roc(pro_map, paired_map)
    plot_figs3_risk_ablation()
    print("Experiment 06 COMPLETE. Exported all Supplementary Tables & Vector Figures.", flush=True)


if __name__ == "__main__":
    main()
