"""Audit the predictive content of observable prices over the active forecast horizon."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

from . import data, engine, features
from .pipeline import moving_block_ci


HORIZON = data.HORIZON
CHECK_STEPS = (1, 5, HORIZON)
STEPS = data.STEPS
BLOCKS = (20, 40)
RIDGE_PER_ORIGIN = 0.10
HOLD = "Spot_Hold"
ACTIVE = "Active_Futures"
MATCHED = "Matched_Futures"
HISTORY = "Spot_History"
BASIS = "Calibrated_Basis"
JOINT = "Spot_And_Futures_History"
DRIFT = "Historical_Mean_Return"


def matching_quotes(
    ds: data.SpotSeriesDataset, market: pd.DataFrame, origins: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Use the nearest liquid contract covering each target, with a same-day quote."""
    market = market.copy()
    market["price"] = market.close.where(market.close > 0, market.settlement) / 1e4
    expiry = {
        month: data.gfex_last_trading_day(200000 + int(month), ds.gfex_calendar)
        for month in market.deliv_month.unique()
    }
    market["expiry"] = market.deliv_month.map(expiry)
    quoted = market[market.price.gt(0)].pivot(index="date", columns="deliv_month", values="price")
    liquid = market[market.volume.gt(0) & market.open_interest.ge(1000) & market.price.gt(0)].sort_values("expiry")
    sessions = {date: day for date, day in liquid.groupby("date")}
    price = np.full((len(origins), HORIZON), np.nan)
    prior = np.full_like(price, np.nan)
    contracts = np.full(price.shape, "", dtype=object)
    for row, origin in enumerate(origins):
        as_of = ds.dates[origin]
        if as_of not in sessions:
            continue
        target = ds.dates[origin + STEPS]
        known_year = max((y for y, published in ds.calendar_publications.items() if published <= as_of), default=0)
        day = sessions[as_of]
        day = day[day.expiry.dt.year.le(known_year)]
        band = np.searchsorted(day.expiry.to_numpy(), target.to_numpy())
        covered = (target.year <= known_year) & (band < len(day))
        matches = day.iloc[band[covered]]
        price[row, covered] = matches.price.to_numpy()
        contracts[row, covered] = [f"LC{int(m)}" for m in matches.deliv_month]
        previous_session = ds.gfex_calendar.get_loc(as_of) - 5
        if previous_session >= 0:
            lag_date = ds.gfex_calendar[previous_session]
            if lag_date in quoted.index:
                prior[row, covered] = quoted.loc[lag_date].reindex(matches.deliv_month).to_numpy()

    prefix = ~ds.matched_meta["is_fallback"][origins] & np.isfinite(ds.matched_fut[origins])
    np.testing.assert_allclose(price[:, :data.HORIZON][prefix], ds.matched_fut[origins][prefix], atol=1e-12, rtol=0)
    return price, prior, contracts


def rolling_predictions(
    origins: np.ndarray, start: int, actual: np.ndarray, spot: np.ndarray, futures: np.ndarray,
    active: np.ndarray, spot_history: np.ndarray, future_momentum: np.ndarray, eligible: np.ndarray,
) -> dict[str, np.ndarray]:
    """Refit every 20 quote sessions with target labels already matured at each refit."""
    basis = np.log(futures / spot[:, None])
    forward_return = np.log(actual / spot[:, None])
    preds = {
        HOLD: np.broadcast_to(spot[:, None], actual.shape),
        ACTIVE: np.broadcast_to(active[:, None], actual.shape),
        MATCHED: futures,
        **{name: np.full_like(actual, np.nan) for name in (DRIFT, HISTORY, BASIS, JOINT)},
    }
    for refit in range(start, int(origins[-1]) + 1, data.REFIT_STEP):
        eval_rows = np.flatnonzero(eligible & (origins >= refit) & (origins < refit + data.REFIT_STEP))
        if not len(eval_rows):
            continue
        for step in STEPS:
            col = step - 1
            available = np.column_stack((spot_history, basis[:, col], future_momentum[:, col]))
            train = (origins + step <= refit) & np.isfinite(forward_return[:, col]) & np.isfinite(available).all(axis=1)
            y = forward_return[train, col]
            preds[DRIFT][eval_rows, col] = spot[eval_rows] * np.exp(y.mean())
            for name, explanation in ((HISTORY, spot_history), (BASIS, basis[:, [col]]), (JOINT, available)):
                scaler = features.RobustScaling.fit(explanation[train])
                fit = Ridge(alpha=RIDGE_PER_ORIGIN * len(y)).fit(scaler.transform(explanation[train]), y)
                preds[name][eval_rows, col] = spot[eval_rows] * np.exp(fit.predict(scaler.transform(explanation[eval_rows])))
    return preds


def block_resamples(origins: np.ndarray, block: int, draws: int = 2000) -> np.ndarray:
    """Preserve calendar gaps when resampling overlapping origins."""
    n = int(origins[-1] - origins[0]) + 1
    timeline = np.full(n, -1)
    timeline[origins - origins[0]] = np.arange(len(origins))
    starts = np.random.default_rng(42).integers(0, n - block + 1, size=(draws, int(np.ceil(n / block))))
    indices = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(draws, -1)[:, :n]
    return timeline[indices]


def _row_correlations(xx: np.ndarray, yy: np.ndarray) -> np.ndarray:
    xc = xx - np.nanmean(xx, axis=1, keepdims=True)
    yc = yy - np.nanmean(yy, axis=1, keepdims=True)
    norms = np.sqrt(np.nansum(xc ** 2, axis=1) * np.nansum(yc ** 2, axis=1))
    return np.divide(np.nansum(xc * yc, axis=1), norms, out=np.full_like(norms, np.nan), where=norms > 0)


def correlation_ci(x: np.ndarray, y: np.ndarray, resamples: np.ndarray) -> tuple[float, float]:
    return tuple(np.nanquantile(_row_correlations(np.r_[x, np.nan][resamples], np.r_[y, np.nan][resamples]), [.025, .975]))


def _partial_corr(x: np.ndarray, y: np.ndarray, spot: np.ndarray) -> np.ndarray:
    """Partial correlation with the current log spot level removed in each block draw."""
    xy = _row_correlations(x, y)
    xs = _row_correlations(x, spot)
    ys = _row_correlations(y, spot)
    return (xy - xs * ys) / np.sqrt((1 - xs ** 2) * (1 - ys ** 2))


def associations(
    spot: np.ndarray, futures: np.ndarray, actual: np.ndarray, spot_history: np.ndarray,
    future_momentum: np.ndarray, volatility: np.ndarray, origins: np.ndarray,
) -> list[dict]:
    def row(step, target_name, predictor_name, x, y, blocks):
        return {
            "horizon": step, "target": target_name, "predictor": predictor_name, "origins": len(x),
            "pearson": np.corrcoef(x, y)[0, 1], "spearman": spearmanr(x, y).statistic,
            **{f"ci{block}_{end}": value for block, indices in blocks.items()
               for end, value in zip(("lo", "hi"), correlation_ci(x, y, indices))},
        }

    blocks = {block: block_resamples(origins, block) for block in BLOCKS}
    rows = []
    for h in CHECK_STEPS:
        col = h - 1
        future_spot = actual[:, col]
        log_return = np.log(future_spot / spot)
        basis = np.log(futures[:, col] / spot)
        log_spot = np.log(spot)
        for name, values in (
            ("T0_spot_level", spot), ("T0_matched_futures_level", futures[:, col]),
        ):
            rows.append(row(h, "future_spot_level", name, values, future_spot, {}))
        for name, values in (
            ("T0_matched_basis", basis),
            ("T0_spot_return_1", spot_history[:, 0]),
            ("T0_spot_return_5", spot_history[:, 1]),
            ("T0_same_contract_return_5", future_momentum[:, col]),
        ):
            rows.append(row(h, "future_cumulative_log_return", name, values, log_return, blocks))
        if h == HORIZON:
            partial = {
                "horizon": h, "target": "future_cumulative_log_return", "predictor": "T0_basis_partial_on_T0_log_spot",
                "origins": len(spot), "pearson": _partial_corr(basis[None], log_return[None], log_spot[None])[0],
            }
            for block, indices in blocks.items():
                draws = _partial_corr(np.r_[basis, np.nan][indices], np.r_[log_return, np.nan][indices],
                                      np.r_[log_spot, np.nan][indices])
                partial[f"ci{block}_lo"], partial[f"ci{block}_hi"] = np.nanquantile(draws, [.025, .975])
            rows.append(partial)
        rows.append(row(h, "absolute_cumulative_log_return", "T0_spot_volatility_20", volatility, np.abs(log_return), blocks))
    late_return = np.log(actual[:, 9] / actual[:, 4])
    for name, values in (
        ("T0_matched_curve_T5_to_T10", np.log(futures[:, 9] / futures[:, 4])),
        ("T0_matched_basis", np.log(futures[:, 9] / spot)),
        ("T0_spot_return_5", spot_history[:, 1]),
        ("T0_same_contract_return_5", future_momentum[:, 9]),
    ):
        rows.append(row(HORIZON, "future_T5_to_T10_log_return", name, values, late_return, blocks))
    return rows


def scores(
    spot: np.ndarray, actual: np.ndarray, preds: dict[str, np.ndarray], origins: np.ndarray,
) -> list[dict]:
    def quantities(path):
        catalog = {f"T+{h}_quote": (path[:, [h - 1]], path[:, [h - 1]] - spot[:, None]) for h in CHECK_STEPS}
        late = path[:, [9]] - path[:, [4]]
        last_daily = np.diff(path[:, 4:10], axis=1)
        catalog["T+5_to_T+10_change"] = (late, late)
        catalog["T+6_to_T+10_daily_changes"] = (last_daily, last_daily)
        return catalog

    actual_values = quantities(actual)
    forecast_values = {name: quantities(path) for name, path in preds.items()}
    blocks = {block: block_resamples(origins, block) for block in BLOCKS}
    rows = []
    for quantity, (y, change) in actual_values.items():
        losses = {name: np.abs(path[quantity][0] - y).mean(axis=1) for name, path in forecast_values.items()}
        for model, loss in losses.items():
            forecast_move = forecast_values[model][quantity][1]
            up = change > 0
            down = change < 0
            moving = up | down
            correct = np.sign(forecast_move) == np.sign(change)
            row = {
                "quantity": quantity, "model": model, "origins": len(loss), "mae_yuan_per_ton": 1e4 * loss.mean(),
                "mean_absolute_forecast_move_yuan": 1e4 * np.abs(forecast_move).mean(),
                "mean_absolute_actual_move_yuan": 1e4 * np.abs(change).mean(),
                "median_absolute_forecast_move_yuan": 1e4 * np.median(np.abs(forecast_move)),
                "median_absolute_actual_move_yuan": 1e4 * np.median(np.abs(change)),
                "forecast_flat_fraction": (forecast_move == 0).mean(),
                "actual_up_count": int(up.sum()), "actual_down_count": int(down.sum()),
                "direction_on_nonflat_actual_pct": 100 * correct[moving].mean(),
                "balanced_direction_pct": 50 * (correct[up].mean() + correct[down].mean()),
                "corr_forecast_move_to_actual": (
                    np.corrcoef(forecast_move.ravel(), change.ravel())[0, 1] if np.std(forecast_move) else np.nan
                ),
            }
            if quantity in ("T+10_quote", "T+5_to_T+10_change"):
                for block, indices in blocks.items():
                    ups = np.r_[up.sum(axis=1), 0][indices].sum(axis=1)
                    downs = np.r_[down.sum(axis=1), 0][indices].sum(axis=1)
                    correct_up = np.r_[(correct & up).sum(axis=1), 0][indices].sum(axis=1)
                    correct_down = np.r_[(correct & down).sum(axis=1), 0][indices].sum(axis=1)
                    valid = (ups > 0) & (downs > 0)
                    draw_direction = 50 * (correct_up[valid] / ups[valid] + correct_down[valid] / downs[valid])
                    row[f"balanced_direction_ci{block}_lo_pct"], row[f"balanced_direction_ci{block}_hi_pct"] = np.quantile(
                        draw_direction, [.025, .975],
                    )
            for name in (HOLD, MATCHED, HISTORY):
                diff = (loss - losses[name]) * 1e4
                row[f"mae_diff_vs_{name}_yuan"] = diff.mean()
                for block in BLOCKS:
                    lo, hi = moving_block_ci(diff, origins, block)
                    row[f"diff_vs_{name}_ci{block}_lo_yuan"] = lo
                    row[f"diff_vs_{name}_ci{block}_hi_yuan"] = hi
            rows.append(row)
    return rows


def compare_series(ds: data.SpotSeriesDataset, market: pd.DataFrame) -> tuple:
    start = int(ds.dates.searchsorted(data.DEV_START_DATE))
    end = min(int(ds.dates.searchsorted(data.TEST_END_ORIGIN, side="right")), len(ds.dates) - HORIZON)
    origins = np.arange(ds.listing_idx + HORIZON, end)
    targets = origins[:, None] + STEPS
    spot = ds.observed_price[origins]
    actual = ds.observed_price[targets]
    futures, prior, contracts = matching_quotes(ds, market, origins)
    active = ds.futures.target.to_numpy()[origins]
    log_spot = np.log(ds.observed_spot)
    history = np.column_stack((log_spot.diff().to_numpy()[origins], log_spot.diff(5).to_numpy()[origins]))
    volatility = log_spot.diff().rolling(20, min_periods=15).std().to_numpy()[origins]
    future_momentum = np.log(futures / prior)
    complete = np.isfinite(spot) & np.isfinite(actual).all(axis=1)
    market_complete = np.isfinite(futures).all(axis=1)
    has_history = np.isfinite(future_momentum).all(axis=1) & np.isfinite(history).all(axis=1) & np.isfinite(volatility)
    eligible = complete & market_complete & has_history & np.isfinite(active)
    preds = rolling_predictions(origins, start, actual, spot, futures, active, history, future_momentum, eligible)

    stat_tables, score_tables, path_tables, coverage = [], [], [], []
    for window, period in (
        ("dev_strict", (origins >= start) & (ds.dates[origins + HORIZON] < data.TEST_START_DATE)),
        ("historical_post", ds.dates[origins] >= data.TEST_START_DATE),
    ):
        mask = period & eligible
        metadata = {"series": ds.name, "window": window}
        subset = {name: predicted[mask] for name, predicted in preds.items()}
        assert all(np.isfinite(path).all() for path in subset.values())
        stat_tables.append(pd.DataFrame(associations(
            spot[mask], futures[mask], actual[mask], history[mask], future_momentum[mask], volatility[mask], origins[mask],
        )).assign(**metadata))
        score_tables.append(pd.DataFrame(scores(spot[mask], actual[mask], subset, origins[mask])).assign(**metadata))
        path_tables.append(pd.DataFrame({
            **metadata, "origin_date": np.repeat(ds.dates[origins[mask]].strftime("%Y-%m-%d"), HORIZON),
            "target_date": ds.dates.to_numpy()[targets[mask]].astype("datetime64[D]").astype(str).ravel(),
            "horizon": np.tile(STEPS, mask.sum()), "spot_at_origin": np.repeat(spot[mask], HORIZON),
            "actual_spot": actual[mask].ravel(), "matched_contract": contracts[mask].ravel(),
            **{name: predicted.ravel() for name, predicted in subset.items()},
        }))
        disjoint, last = 0, -1
        for origin in origins[mask]:
            if origin >= last:
                disjoint += 1
                last = int(origin + HORIZON)
        coverage.append({
            **metadata, "candidate_origins": int(period.sum()), "complete_spot_paths": int((period & complete).sum()),
            "with_same_day_futures_and_history": int(mask.sum()), "max_disjoint_20_day_paths": disjoint,
            "first_origin": str(ds.dates[origins[mask][0]].date()),
            "last_origin": str(ds.dates[origins[mask][-1]].date()),
            "last_label": str(ds.dates[origins[mask][-1] + HORIZON].date()),
        })
    return tuple(pd.concat(tables, ignore_index=True) for tables in (stat_tables, score_tables, path_tables)) + (coverage,)


def run(workspace: Path, output: Path) -> None:
    datasets = data.load_spot_datasets(workspace)
    market = pd.read_csv(workspace / "dataset/raw/gfex_lc_all_contracts_daily.csv", parse_dates=["date"])
    dfs = ([], [], [])
    coverage = []
    for ds in datasets.values():
        print(f"核算 T+10 的价格预测力 {ds.name}", flush=True)
        corr, score, paths, windows = compare_series(ds, market)
        for collection, table in zip(dfs, (corr, score, paths)):
            collection.append(table)
        coverage.extend(windows)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".predictability-", dir=output) as temp:
        staging = Path(temp)
        for name, tables in zip(("signal_associations.csv", "forecast_scores.csv", "origin_forecasts.csv"), dfs):
            pd.concat(tables, ignore_index=True).to_csv(staging / name, index=False)
        protocol = {
            "input_protocol": data.PROTOCOL_VERSION,
            "input_code_fingerprint": engine.code_fingerprint(),
            "cutoff": data.CUTOFF_TIME_CST,
            "horizon": HORIZON,
            "origin_forecasts_price_unit": "10000 CNY per metric tonne",
            "refit_every_quote_sessions": data.REFIT_STEP,
            "primary_check": "T+10 endpoint MAE vs current spot and matched futures, with T+5 to T+10 increments",
            "contract_rule": "same-day positive price, traded volume, OI >= 1000, earliest expiry covering each target",
            "matched_futures_recent_return": "same contract, five exchange sessions",
            "fit_rule": "linear ridge with fixed alpha = 0.10 × training origins and quote-session-mature labels",
            "confidence_intervals": "paired moving-block 95% intervals, block lengths 20 and 40 quote sessions",
            "coverage": coverage,
            "input_sha256": next(iter(datasets.values())).hashes,
        }
        (staging / "audit_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for path in staging.iterdir():
            path.replace(output / path.name)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    run(project.parent, project / "development" / data.PROTOCOL_VERSION.partition("-")[0] / "predictability")
