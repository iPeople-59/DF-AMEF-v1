"""Test low-dimensional state adaptation of the second week of a frozen spot path."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from . import data, engine, features
from .factor_audit import RIDGE_PER_ORIGIN, test_effects, window_block_weights


WEEK_ONE = 5
BASE = "SingleGate_3.2"
RAW = "Raw_Matched_Futures_Hybrid"
MIN_ADAPT_ORIGINS = 40
COMPARATORS = {
    "shared_momentum": BASE,
    "state_adaptation": "shared_momentum",
    "weighted_state_adaptation": "state_adaptation",
}


def apply_second_week_adjustment(base: np.ndarray, log_adjustment: np.ndarray) -> np.ndarray:
    """Share one estimated five-day log adjustment across the second-week steps."""
    week_two_fraction = (data.STEPS[WEEK_ONE:] - WEEK_ONE) / (data.HORIZON - WEEK_ONE)
    path = base.copy()
    path[:, WEEK_ONE:] *= np.exp(log_adjustment[:, None] * week_two_fraction)
    return path


def sample_weights(context: np.ndarray, disagreement: np.ndarray) -> np.ndarray:
    """Raise the weight of sparsely covered states and origins with greater model disagreement."""
    scaled = features.RobustScaling.fit(context).transform(context)
    density = np.exp(-0.5 * cdist(scaled, scaled, metric="sqeuclidean")).sum(axis=1)
    diversity = np.sqrt(np.median(density) / density)
    disagreement_rank = rankdata(disagreement) / len(disagreement)
    return np.clip(diversity * (0.5 + disagreement_rank), 0.5, 2.0)


def rolling_adjustments(
    origins: np.ndarray, refits: np.ndarray, context: np.ndarray,
    disagreement: np.ndarray, error: np.ndarray,
) -> dict[str, np.ndarray]:
    """Fit only to errors of historical T+0 forecasts whose T+10 outcome has matured."""
    corrections = {name: np.full(len(origins), np.nan) for name in COMPARATORS}
    available = np.isfinite(error) & np.isfinite(disagreement) & np.isfinite(context).all(axis=1)
    for refit in np.unique(refits):
        train = available & (origins + data.HORIZON <= refit)
        apply = (refits == refit) & np.isfinite(context).all(axis=1)
        if train.sum() < MIN_ADAPT_ORIGINS or not apply.any():
            continue
        train_context, eval_context = context[train], context[apply]
        scale = features.RobustScaling.fit(train_context[:, :1])
        z_train = scale.transform(train_context[:, :1])[:, 0]
        z_eval = scale.transform(eval_context[:, :1])[:, 0]
        state_center = np.median(train_context[:, 1])
        x_train = np.column_stack([z_train, z_train * (train_context[:, 1] - state_center)])
        x_eval = np.column_stack([z_eval, z_eval * (eval_context[:, 1] - state_center)])

        weighted = sample_weights(train_context, disagreement[train])
        for name, columns, weights in (
            ("shared_momentum", slice(0, 1), np.ones(train.sum())),
            ("state_adaptation", slice(None), np.ones(train.sum())),
            ("weighted_state_adaptation", slice(None), weighted),
        ):
            fit = Ridge(alpha=RIDGE_PER_ORIGIN * weights.sum(), fit_intercept=False)
            fit.fit(x_train[:, columns], error[train], sample_weight=weights)
            corrections[name][apply] = fit.predict(x_eval[:, columns])
    return corrections


def compare_series(ds: data.SpotSeriesDataset) -> pd.DataFrame:
    first = int(ds.dates.searchsorted(data.DEV_START_DATE))
    split = int(ds.dates.searchsorted(data.TEST_START_DATE))
    last = int(ds.dates.searchsorted(data.TEST_END_ORIGIN, side="right"))
    origins = np.arange(first, min(last, len(ds.dates) - data.HORIZON))
    actual = ds.actual(origins)
    reference = engine.run_unified_predictions(ds, origins)
    base, raw = (reference.pred_price[name] for name in (BASE, RAW))
    hist_spot, _ = features.build_rich_short_features(ds.spot, ds.futures, ds.gfex, ds.industrial)
    context = np.column_stack([hist_spot["s_ret_5d"].to_numpy()[origins], reference.g_vol])

    log_growth = lambda price: np.log(price[:, -1] / price[:, WEEK_ONE - 1])
    base_growth = log_growth(base)
    disagreement = np.abs(base_growth - log_growth(raw))
    complete = np.isfinite(ds.observed_price[origins]) & np.isfinite(actual).all(axis=1)
    error = np.where(complete, log_growth(actual) - base_growth, np.nan)
    changes = rolling_adjustments(origins, reference.refit_origin_idx, context, disagreement, error)
    forecasts = {
        BASE: base, RAW: raw,
        **{name: apply_second_week_adjustment(base, correction) for name, correction in changes.items()},
    }
    eligible = complete & np.isfinite(changes["state_adaptation"])
    rows = []
    windows = {"dev_strict": origins + data.HORIZON < split, "historical_post": origins >= split}
    for window, time_mask in windows.items():
        include = eligible & time_mask
        obs = actual[include] * 1e4
        week_change = obs[:, -1] - obs[:, WEEK_ONE - 1]
        resamples = window_block_weights(origins[include])
        losses = {}
        metrics = {}
        for name, prediction in forecasts.items():
            pred = prediction[include] * 1e4
            change = pred[:, -1] - pred[:, WEEK_ONE - 1]
            losses[name] = np.column_stack([
                np.abs(change - week_change), np.abs(pred[:, -1] - obs[:, -1]), np.abs(pred - obs).mean(axis=1),
            ])
            up, down = week_change > 0, week_change < 0
            metrics[name] = {
                "week2_balanced_direction_pct": 50 * ((change[up] > 0).mean() + (change[down] < 0).mean()),
                "week2_amplitude_ratio_pct": 100 * np.abs(change).mean() / np.abs(week_change).mean(),
            }
        for name, loss in losses.items():
            comparator = COMPARATORS.get(name, BASE)
            gain = test_effects(losses[comparator] - loss, resamples)
            for i, target in enumerate(("week2_change", "t10_quote", "full_path")):
                rows.append({
                    "series": ds.name, "window": window, "origins": int(include.sum()), "target": target,
                    "model": name, "comparator": comparator, "mae_yuan": loss[:, i].mean(),
                    **metrics[name], **{key: values[i] for key, values in gain.items()},
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    output = project / "development" / data.PROTOCOL_VERSION.partition("-")[0] / "factor_audit"
    output.mkdir(parents=True, exist_ok=True)
    tables = []
    for dataset in data.load_spot_datasets(project.parent).values():
        print(f"复算第二周少样本状态修正 {dataset.name}", flush=True)
        tables.append(compare_series(dataset))
    pd.concat(tables, ignore_index=True).to_csv(output / "small_sample_adaptation.csv", index=False)
