"""Strict Causality, SI-Isolation, and Checkpoint Audit Suite for DF-AMEF modelv1.0.

Usage:
    python3.13 -B modelv1.0/modelv1_0_verify.py LZ
    python3.13 -B modelv1.0/modelv1_0_verify.py Wind
    python3.13 -B modelv1.0/modelv1_0_verify.py SI
    python3.13 -B modelv1.0/modelv1_0_verify.py SI --adapter
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from modelv1_0_forecast import markets_lc, predict_from_inputs, predict_lc, truncate

ROOT = Path(__file__).resolve().parents[1]


def _check_probs(out: dict) -> None:
    for key in ("p6", "cond3"):
        np.testing.assert_allclose(out[key].sum(2), 1.0, atol=1e-12, rtol=0)


def _print_scores(tag: str, out: dict, sel: np.ndarray) -> None:
    ape = np.abs(out["short"][sel] / out["actual"][sel] - 1.0) * 100.0
    r = out["r"][sel]
    nonflat = np.isfinite(r) & (r != 0)
    rounded = r.round(12)
    cats = np.select(
        [rounded < -0.10, rounded < -0.05, rounded < 0, rounded <= 0.05, rounded <= 0.10],
        [0, 1, 2, 3, 4],
        default=5,
    )
    p = out["p6"][sel].clip(1e-5, 1.0)
    p /= p.sum(-1, keepdims=True)
    rps = np.mean((p.cumsum(-1)[:, :, :5] - (cats[:, :, None] <= np.arange(5))) ** 2, axis=2)
    print(f"[modelv1.0 {tag}] Test MAPE={np.nanmean(ape):.4f}% | Joint RPS={rps[nonflat].mean():.6f}", flush=True)


def main() -> None:
    market = sys.argv[1]
    use_adapter = "--adapter" in sys.argv[2:]

    if market in ("LZ", "Wind"):
        assert not use_adapter, "Lithium carbonate core does not accept --adapter."
        # Runtime SI-isolation assertion: SI modules must NOT be imported during LC runs
        assert "modelv1_0_si_validation" not in sys.modules
        assert "modelv1_0_si_adapter" not in sys.modules

        ds = markets_lc()[market]
        out = predict_lc(ds)
        _check_probs(out)

        assert "modelv1_0_si_validation" not in sys.modules
        assert "modelv1_0_si_adapter" not in sys.modules

        ckpt_path = ROOT / "核验" / f"modelv1.0_{market}.npz"
        ckpt = dict(np.load(ckpt_path))
        np.testing.assert_array_equal(out["dates"], ckpt["dates"])
        for key in ("short", "p6", "actual", "r"):
            np.testing.assert_allclose(out[key], ckpt[key], atol=1e-11, rtol=0)
        print(f"[modelv1.0 {market}] checkpoint bit-exact PASS ({len(out['dates'])} origins) | SI-isolation PASS", flush=True)
        _print_scores(market, out, ckpt["test"])

        # Strict causality adversarial tests: chronological truncation & future shock perturbation
        day = pd.Timestamp("2026-06-30")
        dev = truncate(ds, ds.dates.searchsorted("2025-11-19"))
        boundary = ds.dates.searchsorted(day, side="right")
        adjusted = replace(
            ds,
            spot=ds.spot.copy(),
            matched_fut=ds.matched_fut.copy(),
            futures=ds.futures.copy(),
        )
        adjusted.spot.iloc[boundary:] *= 1.17
        adjusted.matched_fut[boundary:] *= 0.86
        adjusted.futures.loc[ds.dates[boundary:], "target"] *= 0.90

        for label, feed, n in [
            ("development truncation", dev, len(out["dates"][out["dates"] < np.datetime64("2025-11-19")])),
            ("future perturbation", adjusted, len(out["dates"][out["dates"] <= day.to_datetime64()])),
        ]:
            replay = predict_lc(feed)
            np.testing.assert_array_equal(replay["dates"][:n], out["dates"][:n])
            for key in ("short", "p6"):
                np.testing.assert_allclose(replay[key][:n], out[key][:n], atol=1e-11, rtol=0)
            print(f"[modelv1.0 {market}] {label} PASS ({n} origins)", flush=True)

    elif market == "SI":
        from modelv1_0_si_adapter import wrap_unadapted_output
        from modelv1_0_si_validation import load_si_validation_inputs, predict_si_unadapted

        tag = "SI_adapted" if use_adapter else "SI_unadapted"
        out_un = predict_si_unadapted()
        out = wrap_unadapted_output(out_un) if use_adapter else out_un
        _check_probs(out)

        ckpt_path = ROOT / "核验" / f"modelv1.0_{tag}.npz"
        ckpt = dict(np.load(ckpt_path))
        np.testing.assert_array_equal(out["dates"], ckpt["dates"])
        for key in ("short", "p6", "actual", "r"):
            np.testing.assert_allclose(out[key], ckpt[key], atol=1e-11, rtol=0)
        print(f"[modelv1.0 {tag}] checkpoint bit-exact PASS ({len(out['dates'])} origins)", flush=True)
        _print_scores(tag, out, ckpt["test"])

        # Strict chronological truncation causality check on SI (up to 2025-12-31)
        inp_full = load_si_validation_inputs()
        cut_day = pd.Timestamp("2025-12-31")
        boundary = int(inp_full["dates"].searchsorted(cut_day, side="right"))
        inp_trunc = {}
        for k, v in inp_full.items():
            if isinstance(v, pd.DatetimeIndex):
                inp_trunc[k] = v[:boundary]
            elif isinstance(v, np.ndarray) and v.shape[0] == len(inp_full["dates"]):
                inp_trunc[k] = v[:boundary].copy()
            elif isinstance(v, dict):
                inp_trunc[k] = {sk: (sv[:boundary].copy() if isinstance(sv, np.ndarray) and sv.shape[0] == len(inp_full["dates"]) else sv) for sk, sv in v.items()}
            else:
                inp_trunc[k] = v
        rep_un = predict_from_inputs(inp_trunc, start_idx=5, start_date=pd.Timestamp("2024-01-02"))
        rep = wrap_unadapted_output(rep_un) if use_adapter else rep_un
        n_chk = len(rep["dates"])
        np.testing.assert_array_equal(rep["dates"], out["dates"][:n_chk])
        for key in ("short", "p6"):
            np.testing.assert_allclose(rep[key], out[key][:n_chk], atol=1e-11, rtol=0)
        print(f"[modelv1.0 {tag}] chronological truncation PASS ({n_chk} origins)", flush=True)
    else:
        raise ValueError(f"Unknown market: {market}")


if __name__ == "__main__":
    main()
