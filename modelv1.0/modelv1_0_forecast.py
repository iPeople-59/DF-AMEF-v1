"""DF-AMEF modelv1.0 Entry Point — Pure Battery-Grade Lithium Carbonate Forecasting.

[Code Audit Guide — Paper Section 3.4 Stage 4 & Main Interface]
  - Pure lithium carbonate entry point (`markets_lc()` loads Lonzhong & Wind ONLY).
  - Implements Stage 4 causal empirical KDE--Gaussian residual mixture over the six
    ordered return bands (< -10%, -10%..-5%, -5%..0%, 0%..+5%, +5%..+10%, > +10%).
  - Exposes `predict_from_inputs(...)` so any external generalization validation series
    can be passed directly into the identical unmodified core without retuning.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr

from modelv1_0_core import location as compute_location
from modelv1_0_features import TRACK2_LOG_CUTS, prepare_lc_inputs
from spot32 import data

HERE = Path(__file__).resolve().parent
H = np.arange(4, 11)  # Track 2 horizons: T+4..T+10


def markets_lc() -> dict:
    """Load battery-grade lithium carbonate datasets: Lonzhong (LZ) and Wind."""
    ds = data.load_spot_datasets(HERE.parent / "数据")
    return dict(LZ=ds["SR155393027"], Wind=ds["Y0540244"])


def truncate(ds, n: int):
    """Strictly truncate a lithium carbonate SpotSeriesDataset to its first n trading days."""
    return replace(
        ds,
        dates=ds.dates[:n],
        spot=ds.spot.iloc[:n],
        observed_spot=ds.observed_spot.iloc[:n],
        industrial=ds.industrial.iloc[:n] if ds.industrial is not None else None,
        futures=ds.futures.iloc[:n],
        gfex=ds.gfex.iloc[:n],
        matched_fut=ds.matched_fut[:n],
        matched_meta={k: v[:n] for k, v in ds.matched_meta.items()},
        fx=ds.fx.iloc[:n],
    )


def distribution(mu: np.ndarray, y: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Stage 4: Causal empirical kernel--Gaussian residual mixture over six return bands.

    [Causal Guard]
      For origin `t` and horizon `h`, the empirical KDE residual pool admits ONLY
      standardized residuals from origins `s <= t - h - 1` (strictly matured with a
      1-session safety buffer; up to 90 most recent residuals with 30-day exponential decay).
    """
    kde, half, bwm = 0.65, 30.0, 1.30
    zres = (y - mu) / sd
    cuts = (TRACK2_LOG_CUTS - mu[:, :, None]) / sd[:, :, None]
    cdf = ndtr(cuts).clip(1e-5, 1.0 - 1e-5)

    for j, h in enumerate(H):
        ids = np.arange(h + 15, len(mu))
        if not len(ids):
            continue
        # Strictly matured residual indices: t - h - 90 .. t - h - 1
        rows = ids[:, None] - h - np.arange(90, 0, -1)
        valid = rows >= 0
        x = np.where(valid, zres[rows.clip(0), j], 0.0).clip(-5.0, 5.0)
        assert np.isfinite(x).all()
        w = valid * (np.exp(-np.log(2.0) / half) ** np.arange(89, -1, -1))
        w = w / w.sum(1, keepdims=True)
        # Weighted median centering of standardized residuals
        order = np.where(valid, x, np.inf).argsort(axis=1, kind="stable")
        sw = np.take_along_axis(w, order, axis=1)
        mids = sw.cumsum(1) - sw / 2.0
        pos = (mids < 0.5).sum(1)
        row = np.arange(len(x))
        t_interp = (0.5 - mids[row, pos - 1]) / (mids[row, pos] - mids[row, pos - 1])
        med = x[row, order[row, pos - 1]] * (1.0 - t_interp) + x[row, order[row, pos]] * t_interp
        x = x - med[:, None]
        # Effective-sample-size Silverman bandwidth
        bw = bwm * 1.06 * np.maximum(np.sqrt((w * x ** 2).sum(1)), 0.30) * ((w * w).sum(1) ** 0.2)
        k = ndtr((cuts[ids, j, :, None] - x[:, None, :]) / bw[:, None, None])
        cdf[ids, j] = kde * np.einsum("ijk,ik->ij", k, w).clip(1e-5, 1.0 - 1e-5) + (1.0 - kde) * cdf[ids, j]

    p = np.diff(cdf, axis=-1, prepend=0.0, append=1.0).clip(1e-5, None)
    p /= p.sum(-1, keepdims=True)
    assert np.isfinite(p).all() and np.max(np.abs(p.sum(-1) - 1.0)) < 1.0004502e-12
    return p


def summaries(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Derive coherent rise probability P(r > 0) and conditional three-band magnitude vector."""
    pu = p[:, :, 3:].sum(2).clip(1e-4, 1.0 - 1e-4)
    bins = np.where((pu >= 0.5)[:, :, None], p[:, :, 3:], p[:, :, :3][:, :, ::-1])
    return pu, bins / bins.sum(2, keepdims=True)


def predict_from_inputs(inp: dict, *, start_idx: int, start_date: pd.Timestamp) -> dict:
    """Run unmodified DF-AMEF modelv1.0 core directly on a pre-aligned causal input dictionary."""
    ix = inp["dates"].searchsorted(start_date)
    o = np.arange(ix, len(inp["dates"]))
    loc = compute_location(inp, o, start_idx)
    sig = inp["shock_signals"]
    rho = np.clip(sig["vol_fast_s3"][o] / np.clip(sig["vol_fast_f3"][o], 0.002, None), 0.15, 1.0)
    v = 0.55 * inp["vol_eff_daily"][o] + 0.45 * np.maximum(inp["vol_fast_s"][o], rho * inp["vol_fast_f"][o])
    fast = np.clip(v[:, None] * np.sqrt(H), 0.004, 0.35)
    p = distribution(loc["mu"], loc["actual_log_ret"], fast)
    pu, cond3 = summaries(p)
    return dict(
        short=loc["pred_short_123"],
        short_pre_log=loc["short_pre_log"],
        short_cap=loc["short_cap"],
        origins=o,
        lvl=inp["price"][o, None],
        p6=p,
        p_up=pu,
        cond3=cond3,
        dates=inp["dates"][o].to_numpy(),
        actual=loc["actual_short_123"],
        r=loc["actual_rel_late"],
        center=loc["mu"],
        vol20=inp["vol20_s"][o],
    )


def predict_lc(ds) -> dict:
    """Run strictly causal DF-AMEF modelv1.0 forecasts for a lithium carbonate dataset (LZ or Wind)."""
    inp = prepare_lc_inputs(ds)
    return predict_from_inputs(inp, start_idx=ds.listing_idx + 5, start_date=data.DEV_START_DATE)
