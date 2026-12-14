"""Audit ordered price history and few-shot calibration for second-week direction."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from . import data, engine, features
from .episode_adaptation import SUPPORT_SIZE, select_support
from .pipeline import moving_block_ci


LOOKBACKS = (20, 40)
CHUNKS = 4
SPAN = max(LOOKBACKS) + data.HORIZON + 1
RIDGE = 0.10
MIN_FIT = 50
H5 = 4
SHARED = "ordered_history"
SELECTIONS = ("recent_episodes", "similar_episodes")


def chunk_changes(paths: np.ndarray) -> np.ndarray:
    step = (paths.shape[1] - 1) // CHUNKS
    return np.diff(paths[:, ::step], axis=1)


def normalized_shape(paths: np.ndarray) -> np.ndarray:
    """Keep signed chunks and normalize each path by its total daily price movement."""
    movements = np.abs(np.diff(paths, axis=1)).sum(axis=1)
    chunks = chunk_changes(paths)
    result = np.divide(chunks, movements[:, None], out=np.zeros_like(chunks), where=movements[:, None] > 1e-12)
    result[~np.isfinite(movements)] = np.nan
    return result


def history_features(ds: data.SpotSeriesDataset, contracts: pd.DataFrame) -> tuple[np.ndarray, ...]:
    """Use the same contract for all futures observations in one historical path."""
    day = np.arange(len(ds.dates))
    index = day[:, None] - np.arange(max(LOOKBACKS), -1, -1)
    grid_dates = ds.dates.to_numpy()[np.maximum(index, 0)]
    rows = contracts.index.get_indexer(grid_dates.ravel()).reshape(index.shape)
    chosen = contracts.columns.get_indexer(ds.matched_meta["contract"][:, H5])
    quoted = (index >= 0) & (rows >= 0) & (chosen[:, None] >= 0)
    fut = np.where(quoted, contracts.to_numpy()[rows, chosen[:, None]], np.nan)
    same_day = np.isclose(fut[:, -1], ds.matched_fut[:, H5], rtol=0, atol=1e-8)
    fut[~same_day | ds.matched_meta["is_fallback"][:, H5]] = np.nan
    x = np.log(ds.price)
    s = np.where(index >= 0, x[np.maximum(index, 0)], np.nan)
    f = np.log(fut)

    _, vol = features.compute_causal_regime_gate(ds.spot, ds.futures.target, ds.listing_idx)
    spot_prior = s[:, -1] - s[:, -21]
    fut_prior = f[:, -1] - f[:, -21]
    spot_window = s[:, -21:]
    lo, hi = spot_window.min(axis=1), spot_window.max(axis=1)
    position = np.divide(x - lo, hi - lo, out=np.full_like(x, .5), where=(hi - lo) > 1e-12)
    controls = np.column_stack([
        x, f[:, -1] - x, np.log(np.maximum(vol, 1e-4)),
        np.log(ds.matched_fut[:, -1] / ds.matched_fut[:, H5]),
        s[:, -1] - s[:, -2], f[:, -1] - f[:, -2], spot_prior, fut_prior, position,
    ])
    path_windows = [paths[:, -(length + 1):] for length in LOOKBACKS for paths in (s, f)]
    chunks = np.stack([normalized_shape(window) for window in path_windows], axis=1)
    raw_chunks = np.stack([chunk_changes(window) for window in path_windows], axis=1)
    return controls, chunks, raw_chunks, spot_prior


def shape_logit(x: np.ndarray, z: np.ndarray, future_x: np.ndarray, future_z: np.ndarray,
                y: np.ndarray, control_logits: np.ndarray) -> np.ndarray:
    """Estimate one regularized shape score beyond the shared control prediction."""
    scale = features.RobustScaling.fit(z)
    z_fit, z_eval = scale.transform(z), scale.transform(future_z)
    design = np.column_stack([np.ones(len(x)), x])
    future = np.column_stack([np.ones(len(future_x)), future_x])
    projection = np.linalg.lstsq(design, z_fit, rcond=1e-8)[0]
    unique = z_fit - design @ projection
    probability = expit(control_logits)
    weights = probability * (1.0 - probability)
    ridge = RIDGE * len(x) * np.eye(z.shape[1])
    coefficients = np.linalg.solve(unique.T @ (weights[:, None] * unique) + ridge, unique.T @ (y - probability))
    return (z_eval - future @ projection) @ coefficients


def shared_probabilities(controls: np.ndarray, chunks: np.ndarray, raw_chunks: np.ndarray, y: np.ndarray,
                         listing: int, end: int) -> dict[str, np.ndarray]:
    features_ok = np.isfinite(controls).all(axis=1) & np.isfinite(chunks).all(axis=(1, 2))
    history_ok = features_ok & np.isfinite(y)
    origin = np.arange(len(y))
    panels = {"unordered_history": np.sort(chunks, axis=2), SHARED: chunks, "unscaled_ordered_history": raw_chunks}
    scores = {key: np.full(len(y), np.nan) for key in ("price_and_summary", *panels)}
    for refit in range(listing, end, data.REFIT_STEP):
        train = history_ok & (origin + data.HORIZON <= refit)
        evaluate = features_ok & (origin >= refit) & (origin < min(end, refit + data.REFIT_STEP))
        if train.sum() < MIN_FIT or np.unique(y[train]).size < 2 or not evaluate.any():
            continue
        scale = features.RobustScaling.fit(controls[train])
        x, future_x = scale.transform(controls[train]), scale.transform(controls[evaluate])
        clf = LogisticRegression(C=1.0 / (RIDGE * len(x))).fit(x, y[train])
        fitted_control, future_control = clf.decision_function(x), clf.decision_function(future_x)
        scores["price_and_summary"][evaluate] = future_control
        for name, panel in panels.items():
            flat = panel.reshape(len(panel), -1)
            change = shape_logit(x, flat[train], future_x, flat[evaluate], y[train], fitted_control)
            scores[name][evaluate] = future_control + change
    return scores


def calibrate_offset(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit one shrunken local log-odds offset around the shared model."""
    offset = 0.0
    for _ in range(6):
        p = expit(logits + offset)
        gradient = (p - y).sum() + len(y) * offset
        curvature = (p * (1.0 - p)).sum() + len(y)
        offset -= gradient / curvature
    return float(offset)


def local_probabilities(shared: np.ndarray, y: np.ndarray, controls: np.ndarray, chunks: np.ndarray,
                        origins: np.ndarray) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    full = np.flatnonzero(np.isfinite(shared) & np.isfinite(y))
    output = {name: shared.copy() for name in SELECTIONS}
    supports = {name: np.full((len(y), SUPPORT_SIZE), -1, dtype=int) for name in SELECTIONS}
    flat = chunks.reshape(len(y), -1)
    for origin in origins[np.isfinite(shared[origins])]:
        past = full[full <= origin - SPAN]
        if len(past) < SUPPORT_SIZE:
            continue
        x_scale = features.RobustScaling.fit(controls[past])
        z_scale = features.RobustScaling.fit(flat[past])
        x = x_scale.transform(controls[past]) - x_scale.transform(controls[[origin]])
        z = z_scale.transform(flat[past]) - z_scale.transform(flat[[origin]])
        distance = np.square(x).mean(axis=1) + np.square(z).mean(axis=1)
        rankings = {"recent_episodes": past[::-1], "similar_episodes": past[np.argsort(distance, kind="stable")]}
        for name, ranking in rankings.items():
            support = select_support(origin, ranking, span=SPAN)
            if len(support) == SUPPORT_SIZE:
                output[name][origin] += calibrate_offset(shared[support], y[support])
                supports[name][origin] = support
    return output, supports


def compare_series(ds: data.SpotSeriesDataset, contracts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    first = ds.dates.searchsorted(data.DEV_START_DATE)
    split = ds.dates.searchsorted(data.TEST_START_DATE)
    end = min(ds.dates.searchsorted(data.TEST_END_ORIGIN, side="right"), len(ds.dates) - data.HORIZON)
    origins = np.arange(first, end)
    daily = np.arange(end)
    truth = ds.actual(daily)
    change = truth[:, -1] - truth[:, H5]
    observed = np.isfinite(ds.observed_price[:end])
    y = np.where(observed & np.isfinite(change) & (change != 0.0), (change < 0).astype(float), np.nan)
    controls, chunks, raw_chunks, prior = (arr[:end] for arr in history_features(ds, contracts))
    logits = shared_probabilities(controls, chunks, raw_chunks, y, ds.listing_idx, end)
    local, supports = local_probabilities(logits[SHARED], y, controls, chunks, origins)
    scores = {name: expit(raw) for name, raw in {**logits, **local}.items()}
    base = engine.run_unified_predictions(ds, origins).pred_price["SingleGate_3.2"]
    base_change = base[:, -1] - base[:, H5]
    detail = pd.DataFrame({
        "series": ds.name, "origin_date": ds.dates[origins], "prior_spot_up": prior[origins] > 0,
        "actual_week2_yuan": change[origins] * 1e4, "base_week2_yuan": base_change * 1e4,
        **{f"p_down_{name}": arr[origins] for name, arr in scores.items()},
    })
    for name, indices in supports.items():
        detail[f"{name}_origins"] = [
            ",".join(ds.dates[row].strftime("%Y-%m-%d")) if (row >= 0).all() else "" for row in indices[origins]
        ]

    rows = []
    overall = observed[origins] & np.isfinite(truth[origins]).all(axis=1) & np.isfinite(y[origins])
    complete = overall & np.isfinite(scores[SHARED][origins])
    windows = {"dev_strict": origins + data.HORIZON < split, "historical_post": origins >= split}
    comparisons = {"unordered_history": "price_and_summary", SHARED: "unordered_history", "unscaled_ordered_history": SHARED,
                   "recent_episodes": SHARED, "similar_episodes": SHARED}
    for window, time in windows.items():
        for cohort, state in (("all", np.ones(len(origins), dtype=bool)), ("after_20d_rise", prior[origins] > 0)):
            keep = complete & time & state
            t = origins[keep]
            actual = y[t].astype(bool)
            if not actual.any() or actual.all():
                continue
            base_hit = 50 * ((base_change[keep][actual] < 0).mean() + (base_change[keep][~actual] > 0).mean())
            for name, pred in scores.items():
                p = pred[t]
                model = comparisons.get(name, name)
                per_origin = (p - actual) ** 2
                difference = per_origin - (scores[model][t] - actual) ** 2
                lo, hi = moving_block_ci(difference, t, 40)
                rows.append({
                    "series": ds.name, "window": window, "cohort": cohort, "model": name, "origins": len(t),
                    "available_origins": int((overall & time & state).sum()), "fell": int(actual.sum()),
                    "adapted_origins": int((supports[name][t, 0] >= 0).sum()) if name in supports else 0,
                    "brier": per_origin.mean(), "auc": roc_auc_score(actual, p),
                    "direction_balanced_pct": 50 * ((p[actual] > .5).mean() + (p[~actual] < .5).mean()),
                    "base_direction_balanced_pct": base_hit,
                    "comparison": model, "brier_difference": difference.mean(),
                    "ci40_lo": lo, "ci40_hi": hi,
                })
    return pd.DataFrame(rows), detail


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    paths = project.parent / "dataset/raw/gfex_lc_all_contracts_daily.csv"
    raw = pd.read_csv(paths, parse_dates=["date"])
    raw["contract"] = raw.contract.str.upper()
    raw["quote"] = raw.close.where(np.isfinite(raw.close) & (raw.close > 0), raw.settlement) / 1e4
    contracts = raw.pivot(index="date", columns="contract", values="quote")
    output = project / "development" / data.PROTOCOL_VERSION.partition("-")[0] / "factor_audit"
    output.mkdir(parents=True, exist_ok=True)
    tables = []
    for dataset in data.load_spot_datasets(project.parent).values():
        print(f"检验历史走势表示和少样本调整 {dataset.name}", flush=True)
        tables.append(compare_series(dataset, contracts))
    with TemporaryDirectory(prefix=".cycle-", dir=output) as staging:
        for name, group in zip(("cycle_learning_scores.csv", "cycle_learning_origins.csv"), zip(*tables)):
            target = Path(staging) / name
            pd.concat(group, ignore_index=True).to_csv(target, index=False)
            target.replace(output / name)
