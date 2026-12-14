"""Test T+0 factor relationships and out-of-sample value at each trading-day horizon."""

import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t

from . import data, engine, features
from .predictability_audit import block_resamples


RIDGE_PER_ORIGIN = 0.10
RIDGE_GRID = (0.003, 0.01, 0.03, RIDGE_PER_ORIGIN, 0.30)
TUNING_VARIANTS = ("prices_history_and_state", "prices_history_by_state", "common_quote_plus_basis")
BLOCKS = (20, 40)
BLOCK_DRAWS = 19999
HAC_LAG = 20
REEXPRESSIONS = {
    "log_matched_futures": "log_active_futures + matched_term_premium",
    "matched_basis": "log_matched_futures - log_spot",
    "fut_minus_spot_pct": "exp(log_active_futures - log_spot) - 1",
    "fut_minus_spot_5d": "fut_ret_5d - s_ret_5d",
}
HISTORY_GROUPS = {"spot_cycle", "spot_momentum", "spot_volatility"}
CYCLE_COLUMNS = ("s_ltm_slope5", "s_mtm_cycle", "s_mtm_curv")


def factor_panel(ds: data.SpotSeriesDataset) -> tuple[pd.DataFrame, dict[str, str]]:
    spot, futures = features.build_rich_short_features(ds.spot, ds.futures, ds.gfex, ds.industrial)
    gfex = ds.gfex
    log_spot = np.log(ds.spot)
    log_futures = np.log(ds.futures.target)
    g_vol, _ = features.compute_causal_regime_gate(ds.spot, ds.futures.target, ds.listing_idx)
    sigma = features.build_three_channel_features(ds.spot, ds.futures)["meta"]["sigma_ewma"]
    pos_gated = (1.0 - g_vol) * gfex["top20_net_ratio_chg_5d"].fillna(0.0)
    fx_gated = (1.0 - g_vol) * np.log(ds.fx.clip(lower=1e-6)).diff(10).fillna(0.0)
    parts = {
        "price_level": pd.DataFrame({"log_spot": log_spot, "log_active_futures": log_futures}),
        "spot_cycle": spot[list(CYCLE_COLUMNS)],
        "spot_momentum": spot[[c for c in spot if c.startswith("s_ret_") or c in ("s_stm_resid", "s_streak3")]],
        "spot_volatility": spot[["s_vol_spike"]].assign(sigma_ewma=sigma),
        "industrial_spread": spot[[c for c in spot if c.startswith("ind_")]],
        "basis_history": futures[[c for c in futures if c.startswith("fut_minus_spot") or c == "fut_ema5_minus_spot"]],
        "futures_momentum": futures[[c for c in futures if c.startswith("fut_ret_") or c == "fut_settle_gap"]],
        "futures_activity": futures[["fut_oi_chg_5d", "fut_vol_ratio_20d", "dom_oi_share"]],
        "term_curve": futures[["term_spread_dom_vs_far_chg5d"]],
        "warehouse": futures[["wbill_z20", "wbill_log_chg_5d", "wbill_diff_ratio"]],
        "positions": futures[["top20_net_long_ratio", "top20_net_ratio_chg_5d"]].assign(top20_gated=pos_gated),
        "fx": pd.DataFrame({"fx_ret10_gated": fx_gated}, index=ds.dates),
        "volatility_state": pd.DataFrame({"g_vol": g_vol}, index=ds.dates),
        "price_gates": pd.DataFrame({
            "c_conf": features.compute_causal_confidence((log_futures - log_spot).to_numpy(), ds.futures.target),
            "w_wash": features.compute_counter_trend_washout_gate(ds.spot, ds.futures.target),
        }, index=ds.dates),
    }
    panel = pd.concat(parts.values(), axis=1)
    group = {name: key for key, frame in parts.items() for name in frame}
    return panel, group


def quote_predictions(
    train_x: np.ndarray, train_log_quote: np.ndarray, eval_x: np.ndarray, subsets: dict[str, np.ndarray],
    *, ridge_per_origin: float = RIDGE_PER_ORIGIN,
) -> dict[str, np.ndarray]:
    """Fit regularized log quote levels with an intercept and freely estimated price coefficients."""
    scale = features.RobustScaling.fit(train_x)
    x = scale.transform(train_x)
    mean_x = x.mean(axis=0)
    center = x - mean_x
    future = scale.transform(eval_x) - mean_x
    mean_y = train_log_quote.mean()
    gram = center.T @ center + ridge_per_origin * len(x) * np.eye(x.shape[1])
    covariance = center.T @ (train_log_quote - mean_y)
    return {
        name: np.exp(mean_y + future[:, cols] @ np.linalg.solve(gram[np.ix_(cols, cols)], covariance[cols]))
        for name, cols in subsets.items()
    }


def standardize(x: np.ndarray) -> np.ndarray:
    sd = x.std(axis=0)
    return np.divide(x - x.mean(axis=0), sd, out=np.zeros_like(x), where=sd > 1e-12)


def conditional_associations(x: np.ndarray, y: np.ndarray, origins: np.ndarray) -> tuple[np.ndarray, ...]:
    """OLS partial slopes for net log returns, with Newey–West errors on the quote-session axis."""
    x = standardize(x)
    y = y - y.mean()
    n, k = x.shape
    slot = origins - origins[0]
    timeline = np.zeros(int(slot[-1]) + 1)
    vif = np.full(k, np.nan)
    beta = np.full(k, np.nan)
    p = np.full(k, np.nan)
    for j in range(k):
        col = x[:, j]
        if col @ col <= 1e-12:
            continue
        others = np.delete(x, j, axis=1)
        coef, _, rank, _ = np.linalg.lstsq(others, np.column_stack([col, y]), rcond=1e-9)
        unique, outcome = (np.column_stack([col, y]) - others @ coef).T
        variance = unique @ unique
        if variance <= n * 1e-10:
            vif[j] = np.inf
            continue
        vif[j] = (col @ col) / variance
        beta[j] = (unique @ outcome) / variance
        timeline[slot] = unique * (outcome - beta[j] * unique)
        lag = min(HAC_LAG, len(timeline) - 1)
        cov = timeline @ timeline + 2 * sum(
            (1 - gap / (lag + 1)) * (timeline[gap:] @ timeline[:-gap]) for gap in range(1, lag + 1)
        )
        dof = n - rank - 2
        if dof > 0 and cov > 0:
            se = np.sqrt(cov * n / dof) / variance
            p[j] = 2 * student_t.sf(abs(beta[j] / se), dof)
    return vif, beta, p


def holm(values: pd.Series) -> np.ndarray:
    p = values.to_numpy(dtype=float)
    order = np.flatnonzero(np.isfinite(p))
    order = order[np.argsort(p[order])]
    adjusted = np.full(len(p), np.nan)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(order), 0, -1)))
    return adjusted


def window_block_weights(origins: np.ndarray) -> dict[int, np.ndarray]:
    resampling = {}
    for block in BLOCKS:
        draws = block_resamples(origins, block, draws=BLOCK_DRAWS)
        weights = np.stack([np.bincount(row[row >= 0], minlength=len(origins)) for row in draws])
        totals = weights.sum(axis=1)
        resampling[block] = weights[totals > 0] / totals[totals > 0, None]
    return resampling


def test_effects(delta: np.ndarray, resampling: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
    mean = delta.mean(axis=0)
    stats = {"mae_gain_yuan": mean}
    for block, weights in resampling.items():
        sample_means = weights @ delta
        lo, hi = np.quantile(sample_means, [.025, .975], axis=0)
        stats[f"ci{block}_lo_yuan"], stats[f"ci{block}_hi_yuan"] = lo, hi
        if block == BLOCKS[-1]:
            extremes = np.count_nonzero(np.abs(sample_means - mean) >= np.abs(mean), axis=0)
            stats["block_p"] = (1 + extremes) / (1 + len(sample_means))
    return stats


def compare_regularization(
    series: str, origins: np.ndarray, windows: dict[str, np.ndarray], truth: np.ndarray,
    paths: dict[str, dict[float, np.ndarray]], *, test_weights: dict[int, np.ndarray] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pick one strength for all ten horizons on the earlier window, then hold it fixed."""
    development, test = windows["dev_strict"], windows["historical_post"]
    test_weights = test_weights if test_weights is not None else window_block_weights(origins[test])
    selection, performance = [], []
    for model, forecasts in paths.items():
        loss = {ridge: 1e4 * np.abs(path - truth) for ridge, path in forecasts.items()}
        dev_mae = {ridge: err[development].mean() for ridge, err in loss.items()}
        selected = min(dev_mae, key=lambda ridge: (dev_mae[ridge], -ridge))
        for ridge, error in dev_mae.items():
            selection.append({
                "series": series, "model": model, "ridge_per_origin": ridge, "selected": ridge == selected,
                "origins": int(development.sum()), "dev_path_mae_yuan": error,
            })
        fixed_loss, selected_loss = loss[RIDGE_PER_ORIGIN][test], loss[selected][test]
        delta = fixed_loss - selected_loss
        stats = test_effects(np.column_stack([delta.mean(axis=1), delta]), test_weights)
        for j, target in enumerate(("path", *[f"t{h}" for h in data.STEPS])):
            fixed_mae = fixed_loss.mean() if j == 0 else fixed_loss[:, j - 1].mean()
            selected_mae = selected_loss.mean() if j == 0 else selected_loss[:, j - 1].mean()
            performance.append({
                "series": series, "model": model, "target": target, "origins": int(test.sum()),
                "fixed_ridge": RIDGE_PER_ORIGIN, "selected_ridge": selected, "fixed_mae_yuan": fixed_mae,
                "selected_mae_yuan": selected_mae, **{key: values[j] for key, values in stats.items()},
            })
    return pd.DataFrame(selection), pd.DataFrame(performance)


def _choices(frame: pd.DataFrame, groups: dict[str, str]) -> tuple[dict[str, np.ndarray], list[tuple]]:
    groups_in_fit = np.array([groups[name] for name in frame])
    all_columns = np.flatnonzero(~np.isin(groups_in_fit, ["interaction", "decomposed_price"]))
    prices = groups_in_fit == "price_level"
    history = np.isin(groups_in_fit, sorted(HISTORY_GROUPS))
    ordinary = prices | history
    with_state = ordinary | (groups_in_fit == "volatility_state")
    variants = {
        "all_factors": all_columns,
        "price_levels": np.flatnonzero(prices),
        "prices_plus_spot_history": np.flatnonzero(ordinary),
        "prices_plus_history_without_cycle": np.flatnonzero(ordinary & (groups_in_fit != "spot_cycle")),
        "prices_history_and_state": np.flatnonzero(with_state),
        "prices_history_by_state": np.flatnonzero(with_state | (groups_in_fit == "interaction")),
        "common_quote": np.array([frame.columns.get_loc("quote_midpoint")]),
        "common_quote_plus_basis": np.flatnonzero(groups_in_fit == "decomposed_price"),
    }
    contrasts = [
        ("history_test", "spot_history", "price_levels", "prices_plus_spot_history"),
        ("history_test", "spot_cycle", "prices_plus_history_without_cycle", "prices_plus_spot_history"),
        ("history_test", "history_changes_by_volatility", "prices_history_and_state", "prices_history_by_state"),
        ("price_decomposition", "basis_beyond_common_level", "common_quote", "common_quote_plus_basis"),
    ]
    for i in all_columns:
        name = frame.columns[i]
        tag = f"without_{name}"
        variants[tag] = all_columns[all_columns != i]
        contrasts.append(("factor", name, tag, "all_factors"))
    for group in np.unique(groups_in_fit[all_columns]):
        tag = f"without_group_{group}"
        variants[tag] = all_columns[groups_in_fit[all_columns] != group]
        contrasts.append(("group", group, tag, "all_factors"))
    return variants, contrasts


def compare_series(ds: data.SpotSeriesDataset) -> tuple:
    base, groups = factor_panel(ds)
    groups.update(
        log_matched_futures="price_level", matched_basis="term_curve", matched_term_premium="term_curve",
        quote_midpoint="decomposed_price", quote_basis="decomposed_price",
        **{f"{c}_by_state": "interaction" for c in CYCLE_COLUMNS},
    )
    first = int(ds.dates.searchsorted(data.DEV_START_DATE))
    split = int(ds.dates.searchsorted(data.TEST_START_DATE))
    end = min(int(ds.dates.searchsorted(data.TEST_END_ORIGIN, side="right")), len(ds.dates) - data.HORIZON)
    origins = np.arange(first, end)
    spot = ds.observed_price
    log_spot = np.log(spot)
    matched = np.log(ds.matched_fut)
    truth = ds.actual(origins)
    covered = np.isfinite(matched[origins]).all(axis=1)
    complete = covered & np.isfinite(spot[origins]) & np.isfinite(truth).all(axis=1)
    complete &= np.isfinite(base.to_numpy()[origins]).all(axis=1)
    engine_output = engine.run_unified_predictions(ds, origins)
    windows = {
        "dev_strict": complete & (origins + data.HORIZON < split),
        "historical_post": complete & (origins >= split),
    }
    block_weights = {window: window_block_weights(origins[mask]) for window, mask in windows.items()}
    grid_paths = {name: {ridge: np.full_like(truth, np.nan) for ridge in RIDGE_GRID} for name in TUNING_VARIANTS}
    performance, gains, associations, pairs = [], [], [], []
    for h in data.STEPS:
        panel = base.assign(
            log_matched_futures=matched[:, h - 1],
            matched_basis=matched[:, h - 1] - base.log_spot,
            matched_term_premium=matched[:, h - 1] - base.log_active_futures,
            **{f"{c}_by_state": base[c] * base.g_vol for c in CYCLE_COLUMNS},
        )
        observed_cols = panel.drop(columns=[f"{c}_by_state" for c in CYCLE_COLUMNS])
        fit_panel = panel.drop(columns=list(REEXPRESSIONS)).assign(
            quote_midpoint=(panel.log_spot + panel.log_matched_futures) / 2.0,
            quote_basis=panel.matched_basis,
        )
        raw = fit_panel.to_numpy()
        known = np.isfinite(raw).all(axis=1) & np.isfinite(spot)
        variants, contrasts = _choices(fit_panel, groups)
        tuning_subsets = {name: variants[name] for name in TUNING_VARIANTS}
        trained = {name: np.full(len(origins), np.nan) for name in variants}
        for refit in range(first, end, data.REFIT_STEP):
            rows = np.flatnonzero(complete & (origins >= refit) & (origins < refit + data.REFIT_STEP))
            if not len(rows):
                continue
            train = np.flatnonzero(known[:refit - h + 1])
            train = train[(train >= ds.listing_idx + 5) & np.isfinite(log_spot[train + h])]
            train_x, train_y = raw[train], log_spot[train + h]
            eval_x = raw[origins[rows]]
            for name, prediction in quote_predictions(train_x, train_y, eval_x, variants).items():
                trained[name][rows] = prediction
            for ridge in RIDGE_GRID:
                if ridge == RIDGE_PER_ORIGIN:
                    for name in TUNING_VARIANTS:
                        grid_paths[name][ridge][rows, h - 1] = trained[name][rows]
                    continue
                for name, prediction in quote_predictions(
                    train_x, train_y, eval_x, tuning_subsets, ridge_per_origin=ridge,
                ).items():
                    grid_paths[name][ridge][rows, h - 1] = prediction
        public = ("all_factors", "price_levels", "prices_plus_spot_history", "prices_plus_history_without_cycle",
                  "prices_history_and_state", "prices_history_by_state", "common_quote", "common_quote_plus_basis")
        forecasts = {
            **{name: trained[name] for name in public},
            "previous_structure": engine_output.pred_price["SingleGate_3.2"][:, h - 1],
            "spot_hold": spot[origins],
            "matched_futures": ds.matched_fut[origins, h - 1],
        }
        for window, mask in windows.items():
            y = truth[mask, h - 1]
            t0 = spot[origins[mask]]
            moving = y != t0
            info = {"series": ds.name, "window": window, "horizon": int(h), "origins": int(mask.sum())}
            for name, array in forecasts.items():
                pred = array[mask]
                performance.append({
                    **info, "model": name, "mae_yuan_per_ton": 1e4 * np.abs(pred - y).mean(),
                    "direction_pct": 100 * (np.sign(pred[moving] - t0[moving]) == np.sign(y[moving] - t0[moving])).mean(),
                })
            differences = np.column_stack([
                1e4 * (np.abs(trained[less][mask] - y) - np.abs(trained[more][mask] - y))
                for _, _, less, more in contrasts
            ])
            stats = test_effects(differences, block_weights[window])
            for j, (family, name, less, more) in enumerate(contrasts):
                gains.append({
                    **info, "family": family, "factor": name, "comparison_without": less, "comparison_with": more,
                    **{key: values[j] for key, values in stats.items()},
                })

            x = observed_cols.to_numpy()[origins[mask]]
            net = np.log(y / t0)
            zx = standardize(x)
            ranked = standardize(rankdata(x, axis=0))
            yc = net - net.mean()
            corr = (zx.T @ yc) / (len(yc) * yc.std())
            raw_vif, _, _ = conditional_associations(x, net, origins[mask])
            keep = np.flatnonzero(~observed_cols.columns.isin(REEXPRESSIONS))
            vif, beta, p = (np.full(x.shape[1], np.nan) for _ in range(3))
            vif[keep], beta[keep], p[keep] = conditional_associations(x[:, keep], net, origins[mask])
            for j, name in enumerate(observed_cols):
                associations.append({
                    **info, "factor": name, "group": groups[name], "pearson_net_change": corr[j],
                    "raw_vif": raw_vif[j], "vif": vif[j],
                    "conditional_log_return_per_sd": beta[j], "conditional_hac_p": p[j],
                    "design": "all_factors", "used_in_neutral_fit": name not in REEXPRESSIONS,
                    "reexpression": REEXPRESSIONS.get(name, ""),
                })
            price_names = ["quote_midpoint", "quote_basis"]
            price_x = fit_panel[price_names].to_numpy()[origins[mask]]
            price_corr = standardize(price_x).T @ yc / (len(yc) * yc.std())
            price_vif, price_beta, price_p = conditional_associations(price_x, net, origins[mask])
            for j, name in enumerate(price_names):
                associations.append({
                    **info, "factor": name, "group": groups[name], "design": "common_quote_plus_basis",
                    "pearson_net_change": price_corr[j], "raw_vif": np.nan, "vif": price_vif[j],
                    "conditional_log_return_per_sd": price_beta[j], "conditional_hac_p": price_p[j],
                    "used_in_neutral_fit": True, "reexpression": "",
                })
            if h == data.HORIZON:
                pearson = zx.T @ zx / len(x)
                spearman = ranked.T @ ranked / len(x)
                for j, k in combinations(range(x.shape[1]), 2):
                    if x[:, j].std() > 1e-12 and x[:, k].std() > 1e-12:
                        pairs.append({
                            **info, "factor_a": observed_cols.columns[j], "factor_b": observed_cols.columns[k],
                            "pearson": pearson[j, k], "spearman": spearman[j, k],
                        })
    comparisons = tuple(pd.DataFrame(rows) for rows in (performance, gains, associations, pairs))
    tuning = compare_regularization(
        ds.name, origins, windows, truth, grid_paths, test_weights=block_weights["historical_post"],
    )
    return (*comparisons, *tuning)


def run(workspace: Path, destination: Path) -> None:
    datasets = data.load_spot_datasets(workspace)
    tables = []
    for ds in datasets.values():
        print(f"逐步检验候选因子与历史状态 {ds.name}", flush=True)
        tables.append(compare_series(ds))
    scores, gains, associations, pairs, grid, tuned = (pd.concat(group, ignore_index=True) for group in zip(*tables))
    gains["holm_p"] = gains.groupby(["series", "window", "family"])["block_p"].transform(holm)
    associations["holm_p"] = associations.groupby(["series", "window", "design"])["conditional_hac_p"].transform(holm)
    files = {
        "model_comparison.csv": scores, "factor_contributions.csv": gains,
        "factor_associations.csv": associations, "factor_pairwise.csv": pairs,
        "regularization_selection.csv": grid, "regularization_comparison.csv": tuned,
    }
    protocols = {
        "protocol": data.PROTOCOL_VERSION, "horizon": data.HORIZON, "cutoff_cst": data.CUTOFF_TIME_CST,
        "target": "future log quote for rolling predictions; cumulative spot log change for association tests",
        "fit": "same penalty per standardized column, free intercept, mature labels at each refit",
        "state_test": "spot trend proxies interact with the causal volatility state, with the same price inputs",
        "price_decomposition": "geometric midpoint of current spot and maturity-matched futures, plus their log basis; "
                               "estimate both coefficients freely and test the incremental basis effect",
        "inference": "raw VIF before deduplication; conditional VIF and HAC(20) slopes after deduplication; "
                     "paired moving-block loss tests at 20 and 40 sessions with Holm adjustment within each test family",
        "bootstrap_draws": BLOCK_DRAWS,
        "positive_gain": "removing the named factor or history block increases paired MAE",
        "reexpressions": REEXPRESSIONS, "ridge_per_origin": RIDGE_PER_ORIGIN,
        "regularization_grid": RIDGE_GRID,
        "regularization_selection": "one strength across all horizons per series and model; "
                                    "minimize full-path MAE on dev_strict OOS forecasts with matured labels; "
                                    "compare frozen strength to 0.10 on historical_post",
        "active_code_fingerprint": engine.code_fingerprint(),
    }
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".factors-", dir=destination) as temp:
        staging = Path(temp)
        for name, table in files.items():
            table.to_csv(staging / name, index=False)
        (staging / "factor_protocol.json").write_text(json.dumps(protocols, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for file in staging.iterdir():
            file.replace(destination / file.name)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    run(project.parent, project / "development" / data.PROTOCOL_VERSION.partition("-")[0] / "factor_audit")
