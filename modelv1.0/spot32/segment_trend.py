"""Test whether directly learning future path increments reduces long-step lag."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import data, engine, features
from .linear_leads import RAW, SINGLE, _fit_structural_terms
from .pipeline import moving_block_ci


SEGMENTS = ((5, slice(5, data.HORIZON)),)
FUTURES_SEGMENTS = "Futures_Segments"
STRUCTURAL_SEGMENTS = "Learned_Structural_Segments"
UNCAPPED = "SingleGate_Without_Long_Cap"


def build_segment_path(
    short_path: np.ndarray, futures: np.ndarray, residuals: np.ndarray,
) -> np.ndarray:
    """Accumulate each segment from its starting price forecast issued at T+0."""
    path = short_path.copy()
    for start, steps in SEGMENTS:
        anchor = path[:, [start - 1]]
        market_growth = futures[:, steps] / futures[:, [start - 1]]
        path[:, steps] = anchor * market_growth * np.exp(residuals[:, steps])
    return path


def _fit_segment_breakdowns(
    ds: data.SpotSeriesDataset, reference: engine.UnifiedForecastOutput,
) -> np.ndarray:
    _, vol_mix = features.compute_causal_regime_gate(
        ds.spot, ds.futures["target"], listing_idx=ds.listing_idx,
    )
    vol = np.maximum(vol_mix, 1e-4)
    log_futures = np.log(ds.matched_fut)
    log_spot = np.log(ds.spot)
    active = np.log(ds.futures["target"])
    price_controls = np.column_stack([
        log_spot.diff(), active.diff(), log_spot.diff(5), log_spot.to_numpy() - log_futures[:, 4],
    ])
    structure = features.build_four_factor_clean_struct(ds.gfex, ds.fx, np.zeros(len(ds.dates)))

    corrections = np.zeros((len(reference.origins), data.HORIZON))
    for refit in np.unique(reference.refit_origin_idx):
        rows = np.flatnonzero(reference.refit_origin_idx == refit)
        origins = reference.origins[rows]
        train = ds.complete_origins(ds.listing_idx + 5, int(refit) + 1)
        train = train[np.isfinite(log_futures[train, 4:]).all(axis=1)]
        relative_to_term_curve = np.log(ds.actual(train)) - log_futures[train]
        scaler = features.RobustScaling.fit(price_controls[train])
        xp_train = scaler.transform(price_controls[train])
        xp_eval = scaler.transform(price_controls[origins])
        for start, steps in SEGMENTS:
            residual = (relative_to_term_curve[:, steps] - relative_to_term_curve[:, [start - 1]]) / vol[train, None]
            for col, horizon in enumerate(range(steps.start, steps.stop)):
                terms, _ = _fit_structural_terms(
                    xp_train, structure[train], residual[:, col], xp_eval, structure[origins],
                )
                corrections[rows, horizon] = terms.sum(axis=1) * vol[origins]
    return corrections


def _uncap_long_steps(ds: data.SpotSeriesDataset, reference: engine.UnifiedForecastOutput) -> np.ndarray:
    ch = features.build_three_channel_features(ds.spot, ds.futures)
    sig = ch["meta"]["sigma_ewma"].to_numpy()[reference.origins, None]
    cap = np.maximum(3.0 * sig * np.sqrt(data.STEPS), 0.12)
    published = reference.pred_log_pub[SINGLE]
    pre_cap = cap * np.arctanh(np.clip(published / cap, -1.0 + 1e-12, 1.0 - 1e-12))
    path = reference.pred_price[SINGLE].copy()
    path[:, 5:] = ds.price[reference.origins, None] * np.exp(pre_cap[:, 5:])
    return path


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def compare_series(ds: data.SpotSeriesDataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    first = int(ds.dates.searchsorted(data.DEV_START_DATE))
    split = int(ds.dates.searchsorted(data.TEST_START_DATE))
    end = int(ds.dates.searchsorted(data.TEST_END_ORIGIN, side="right"))
    origins = np.arange(first, min(end, len(ds.price) - data.HORIZON))
    reference = engine.run_unified_predictions(ds, origins)
    truth = ds.actual(origins)
    spot = ds.observed_price[origins]
    complete = np.isfinite(spot) & np.isfinite(truth).all(axis=1)
    dev = complete & (origins + data.HORIZON < split)
    post = complete & (origins >= split)
    short = reference.pred_price[SINGLE]
    futures = reference.pred_price[RAW]
    corrections = _fit_segment_breakdowns(ds, reference)
    forecasts = {
        RAW: futures,
        SINGLE: short,
        UNCAPPED: _uncap_long_steps(ds, reference),
        FUTURES_SEGMENTS: build_segment_path(short, futures, np.zeros_like(short)),
        STRUCTURAL_SEGMENTS: build_segment_path(short, futures, corrections),
    }
    bands = (
        ("T+2..10_level", slice(1, 10), None),
        ("T+10_level", slice(9, 10), None),
        ("T+5_to_T+10_change", slice(9, 10), 4),
    )
    rows = []
    diagnostics = []
    for window, mask in (("dev_strict", dev), ("post", post)):
        actual = truth[mask]
        current = spot[mask, None]
        for band, steps, segment_start in bands:
            y = actual[:, steps]
            x = {name: path[mask, steps] for name, path in forecasts.items()}
            if segment_start is None:
                observed_move = y - current
                moves = {name: pred - current for name, pred in x.items()}
            else:
                y = y - actual[:, [segment_start]]
                x = {name: pred - forecasts[name][mask, segment_start, None] for name, pred in x.items()}
                observed_move = y
                moves = x
            abs_actual = np.abs(observed_move)
            baseline_loss = np.abs(x[SINGLE] - y).mean(axis=1)
            market_loss = np.abs(x[FUTURES_SEGMENTS] - y).mean(axis=1)
            for name, pred in x.items():
                loss = np.abs(pred - y).mean(axis=1)
                change = moves[name]
                diff = loss - baseline_loss
                added_structure = loss - market_loss
                lo20, hi20 = moving_block_ci(diff, origins[mask], 20)
                lo40, hi40 = moving_block_ci(diff, origins[mask], 40)
                lo20_mkt, hi20_mkt = moving_block_ci(added_structure, origins[mask], 20)
                rows.append({
                    "series": ds.name, "window": window, "quantity": band, "model": name, "origins": int(mask.sum()),
                    "mae": float(loss.mean()), "max_abs_error": float(np.abs(pred - y).max()),
                    "direction_hit_pct": float(100 * np.mean(np.sign(change) == np.sign(observed_move))),
                    "amplitude_ratio_pct": float(100 * np.abs(change).mean() / abs_actual.mean()),
                    "median_abs_pred_move": float(np.median(np.abs(change))),
                    "median_abs_actual_move": float(np.median(abs_actual)),
                    "diff_vs_single_gate": float(diff.mean()), "ci20_low": lo20, "ci20_high": hi20,
                    "ci40_low": lo40, "ci40_high": hi40,
                    "diff_vs_futures_segments": float(added_structure.mean()),
                    "ci20_vs_futures_segments_low": lo20_mkt, "ci20_vs_futures_segments_high": hi20_mkt,
                })
        adjacent = mask[1:] & mask[:-1] & (np.diff(origins) == 1)
        for step in (5, 10):
            idx = step - 1
            actual_change = np.diff(truth[:, idx])[adjacent]
            spot_change = np.diff(spot)[adjacent]
            futures_change = np.diff(futures[:, idx])[adjacent]
            same_contract = ds.matched_meta["contract"][origins[mask], 4] == ds.matched_meta["contract"][origins[mask], 9]
            for name, px in forecasts.items():
                issued_change = np.diff(px[:, idx])[adjacent]
                diagnostics.append({
                    "series": ds.name, "window": window, "model": name, "horizon": step,
                    "origin_pairs": int(adjacent.sum()), "eligible_origins": int(mask.sum()),
                    "same_contract_t5_t10_origins": int(same_contract.sum()),
                    "futures_gate_median": float(np.median(reference.g_vol[mask])),
                    "corr_forecast_change_to_t0_spot_change": _correlation(issued_change, spot_change),
                    "corr_forecast_change_to_t0_matched_futures_change": _correlation(issued_change, futures_change),
                    "corr_forecast_change_to_target_spot_change": _correlation(issued_change, actual_change),
                })
    return pd.DataFrame(rows), pd.DataFrame(diagnostics)


def run(workspace: Path, destination: Path) -> None:
    scores, diagnostics = [], []
    for ds in data.load_spot_datasets(workspace).values():
        print(f"复算 T+5 至 T+10 涨跌 {ds.name}", flush=True)
        score, diagnostic = compare_series(ds)
        scores.append(score)
        diagnostics.append(diagnostic)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".segment-trend-", dir=destination) as tmp:
        for name, table in (("segment_trend_scorecard.csv", scores), ("long_horizon_diagnostics.csv", diagnostics)):
            temp = Path(tmp) / name
            pd.concat(table, ignore_index=True).to_csv(temp, index=False)
            temp.replace(destination / name)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    run(project.parent, project / "development" / data.PROTOCOL_VERSION.partition("-")[0])
