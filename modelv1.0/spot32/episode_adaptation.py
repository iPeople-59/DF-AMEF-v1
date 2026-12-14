"""Compare few-shot corrections selected from completed, nonoverlapping price histories."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from . import data, engine
from .pipeline import moving_block_ci


LOOKBACK = 20
BLOCK = 5
SUPPORT_SIZE = 4
SHRINKAGE = 0.5
SPAN = LOOKBACK + data.HORIZON + 1
WEEK_ONE = 5
BASE = "SingleGate_3.2"
SELECTIONS = ("random", "recent", "unordered", "ordered")


def trajectory(log_spot: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """Record four consecutive weekly changes for each of the two observed series."""
    reference = np.column_stack([log_spot, basis])
    changes = np.full((len(reference), 2, LOOKBACK // BLOCK), np.nan)
    ends = np.arange(LOOKBACK, len(reference))[:, None] - np.arange(LOOKBACK, -1, -BLOCK)
    changes[LOOKBACK:] = np.diff(reference[ends], axis=1).transpose(0, 2, 1)
    return changes


def select_support(current_origin: int, ranked_origins: np.ndarray, *, span: int = SPAN) -> np.ndarray:
    """Space input and outcome windows apart, including the query's input window."""
    selected = []
    for candidate in ranked_origins:
        if candidate <= current_origin - span and all(abs(candidate - earlier) >= span for earlier in selected):
            selected.append(candidate)
            if len(selected) == SUPPORT_SIZE:
                break
    return np.array(selected, dtype=int)


def rank_by_distance(changes: np.ndarray, origin: int, past: np.ndarray, scale: np.ndarray) -> np.ndarray:
    distance = np.square((changes[past] - changes[origin]) / scale[:, None]).mean(axis=(1, 2))
    return past[np.argsort(distance, kind="stable")]


def forecasts_by_support(
    origins: np.ndarray, changes: np.ndarray, baseline: np.ndarray,
    residual: np.ndarray, eligible: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, list[dict]]:
    unordered = np.sort(changes, axis=2)
    forecasts = {name: baseline.copy() for name in SELECTIONS}
    usable_path = np.isfinite(changes).all(axis=(1, 2))
    eligible_history = eligible & usable_path[origins] & np.isfinite(residual).all(axis=1)
    used = np.zeros(len(origins), dtype=bool)
    records = []
    for j, origin in enumerate(origins):
        past = origins[eligible_history & (origins <= origin - SPAN)]
        if len(past) < SUPPORT_SIZE or not usable_path[origin]:
            continue
        scale = np.maximum(np.quantile(np.abs(changes[past]), 0.75, axis=(0, 2)), 1e-5)
        rankings = {
            "random": np.random.default_rng(42 + origin).permutation(past),
            "recent": past[::-1],
            "unordered": rank_by_distance(unordered, origin, past, scale),
            "ordered": rank_by_distance(changes, origin, past, scale),
        }
        selected = {name: select_support(origin, ranking) for name, ranking in rankings.items()}
        if any(len(support) != SUPPORT_SIZE for support in selected.values()):
            continue
        used[j] = True
        for name, support in selected.items():
            rows = np.searchsorted(origins, support)
            correction = SHRINKAGE * np.median(residual[rows], axis=0)
            forecasts[name][j, WEEK_ONE:] *= np.exp(correction)
            for rank, (old, vec) in enumerate(zip(support, residual[rows]), 1):
                records.append({
                    "origin": int(origin), "model": name, "support": int(old), "rank": rank,
                    "candidates": len(past), "support_t10_log_error": vec[-1],
                })
    return {BASE: baseline, **forecasts}, used, records


def compare_series(ds: data.SpotSeriesDataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    first = ds.dates.searchsorted(data.DEV_START_DATE)
    split = ds.dates.searchsorted(data.TEST_START_DATE)
    last = min(ds.dates.searchsorted(data.TEST_END_ORIGIN, side="right"), len(ds.dates) - data.HORIZON)
    origins = np.arange(first, last)
    actual = ds.actual(origins)
    baseline = engine.run_unified_predictions(ds, origins).pred_price[BASE]
    log_spot = np.log(ds.price)
    basis = np.log(ds.matched_fut[:, WEEK_ONE - 1]) - log_spot
    changes = trajectory(log_spot, basis)

    ten_observed = np.isfinite(ds.observed_price[origins]) & np.isfinite(actual).all(axis=1)
    eligible = np.isfinite(ds.observed_price[origins])
    future = slice(WEEK_ONE, None)
    week_anchor = slice(WEEK_ONE - 1, WEEK_ONE)
    residual = np.log(actual[:, future] / actual[:, week_anchor])
    residual -= np.log(baseline[:, future] / baseline[:, week_anchor])
    forecasts, used, records = forecasts_by_support(origins, changes, baseline, residual, eligible)

    scores = []
    windows = {"dev_strict": origins + data.HORIZON < split, "historical_post": origins >= split}
    comparisons = {"unordered": "recent", "ordered": "unordered"}
    for window, time in windows.items():
        include = ten_observed & used & time
        y = actual[include] * 1e4
        y_delta = y[:, -1] - y[:, WEEK_ONE - 1]
        up, down = y_delta > 0, y_delta < 0
        y_step = np.diff(y[:, WEEK_ONE - 1:], axis=1)
        week_losses = {}
        current_scores = []
        for name, path in forecasts.items():
            p = path[include] * 1e4
            p_delta = p[:, -1] - p[:, WEEK_ONE - 1]
            p_step = np.diff(p[:, WEEK_ONE - 1:], axis=1)
            week_losses[name] = np.abs(y_delta - p_delta)
            current_scores.append({
                "series": ds.name, "window": window, "model": name, "origins": int(include.sum()),
                "complete_origins": int((ten_observed & time).sum()),
                "week2_mae_yuan": week_losses[name].mean(),
                "week2_direction_balanced_pct": 50 * ((p_delta[up] > 0).mean() + (p_delta[down] < 0).mean()),
                "week2_daily_change_mae_yuan": np.abs(p_step - y_step).mean(),
                "week2_amplitude_ratio_pct": 100 * np.abs(p_delta).mean() / np.abs(y_delta).mean(),
                "t10_mae_yuan": np.abs(p[:, -1] - y[:, -1]).mean(),
                "h10_path_mae_yuan": np.abs(p - y).mean(),
            })
        for score in current_scores:
            name = score["model"]
            comparator = comparisons.get(name, BASE)
            delta = week_losses[name] - week_losses[comparator]
            lo, hi = moving_block_ci(delta, origins[include], 40)
            score.update(comparator=comparator, week2_mae_difference_yuan=delta.mean(), ci40_lo=lo, ci40_hi=hi)
            scores.append(score)

    support = pd.DataFrame(records)
    support["series"] = ds.name
    support["origin_date"] = ds.dates[support.pop("origin")].strftime("%Y-%m-%d")
    starts = support.pop("support").to_numpy(dtype=int)
    support["support_date"] = ds.dates[starts].strftime("%Y-%m-%d")
    support["support_start"] = ds.dates[starts - LOOKBACK].strftime("%Y-%m-%d")
    support["support_end"] = ds.dates[starts + data.HORIZON].strftime("%Y-%m-%d")
    return pd.DataFrame(scores), support


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    output = project / "development" / data.PROTOCOL_VERSION.partition("-")[0] / "factor_audit"
    output.mkdir(parents=True, exist_ok=True)
    tables = []
    for dataset in data.load_spot_datasets(project.parent).values():
        print(f"检验历史行情样本对第二周路径的增量 {dataset.name}", flush=True)
        tables.append(compare_series(dataset))
    with TemporaryDirectory(prefix=".episodes-", dir=output) as staging:
        for name, group in zip(("episode_adaptation_scores.csv", "episode_adaptation_support.csv"), zip(*tables)):
            result = Path(staging) / name
            pd.concat(group, ignore_index=True).to_csv(result, index=False)
            result.replace(output / name)
