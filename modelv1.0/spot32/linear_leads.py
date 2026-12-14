"""Compare additive price and structural corrections around the matched futures quote."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge

from . import data, engine, features
from .pipeline import moving_block_ci


RIDGE_PER_ORIGIN = 0.10
TERMS = (
    "bias", "spot_vs_matched_futures", "spot_momentum_5",
    "warehouse_receipts_z20", "term_spread_change_5", "fx_return_10", "top20_net_position_change_5",
)
RAW = "Raw_Matched_Futures_Hybrid"
SINGLE = "SingleGate_3.2"
PRICE = "Linear_Price_Correction"
STRUCTURE = "Linear_Price_And_Structure"
BANDS = {
    "T+1": (slice(0, 1), None), "T+2..5": (slice(1, 5), None),
    "T+6..10": (slice(5, 10), None),
    "T+2..10": (slice(1, 10), None), "T+5": (slice(4, 5), None),
    "T+10": (slice(9, 10), None),
    "T+5_to_T+10_change": (slice(9, 10), 4),
}


def _fit_structural_terms(
    xp: np.ndarray, structural_train: np.ndarray, residual: np.ndarray,
    xp_eval: np.ndarray, structural_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    structural_scale = features.RobustScaling.fit(structural_train)
    xs = structural_scale.transform(structural_train)
    xs_eval = structural_scale.transform(structural_eval)
    projection = LinearRegression().fit(xp, xs)
    structural_fit = Ridge(alpha=RIDGE_PER_ORIGIN * len(residual), fit_intercept=False).fit(
        xs - projection.predict(xp), residual,
    )
    return (xs_eval - projection.predict(xp_eval)) * structural_fit.coef_, structural_fit.coef_


def fit_lead_terms(
    price_train: np.ndarray, structural_train: np.ndarray, log_residual: np.ndarray,
    price_eval: np.ndarray, structural_eval: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit each factor's contribution to log(spot target / matched futures)."""
    price_scale = features.RobustScaling.fit(price_train)
    xp = price_scale.transform(price_train)
    xp_eval = price_scale.transform(price_eval)
    price_fit = Ridge(alpha=RIDGE_PER_ORIGIN * len(log_residual)).fit(xp, log_residual)
    structural_terms, structural_weights = _fit_structural_terms(
        xp, structural_train, log_residual - price_fit.predict(xp), xp_eval, structural_eval,
    )

    return (
        np.column_stack([np.full(len(price_eval), price_fit.intercept_), xp_eval * price_fit.coef_, structural_terms]),
        np.r_[price_fit.intercept_, price_fit.coef_, structural_weights],
    )


def _rolling_terms(
    ds: data.SpotSeriesDataset, reference: engine.UnifiedForecastOutput,
) -> tuple[np.ndarray, pd.DataFrame]:
    log_spot = np.log(ds.spot)
    log_futures = np.log(ds.matched_fut)
    gap = log_spot.to_numpy()[:, None] - log_futures
    momentum = log_spot.diff(5).to_numpy()
    structure = features.build_four_factor_clean_struct(ds.gfex, ds.fx, np.zeros(len(ds.dates)))

    terms = np.zeros((len(reference.origins), data.HORIZON, len(TERMS)))
    coefficients = []
    for refit in np.unique(reference.refit_origin_idx):
        positions = np.flatnonzero(reference.refit_origin_idx == refit)
        origins = reference.origins[positions]
        train = ds.complete_origins(ds.listing_idx + 5, int(refit) + 1)
        train = train[np.isfinite(log_futures[train, 1:]).all(axis=1)]
        residual = np.log(ds.actual(train)) - log_futures[train]
        for h in range(1, data.HORIZON):
            price_features = np.column_stack([gap[:, h], momentum])
            terms[positions, h], weights = fit_lead_terms(
                price_features[train], structure[train], residual[:, h],
                price_features[origins], structure[origins],
            )
            coefficients.append({
                "series": ds.name, "refit_date": ds.dates[refit].strftime("%Y-%m-%d"),
                "horizon": h + 1, "train_origins": len(train),
                "last_train_target": ds.dates[train[-1] + data.HORIZON].strftime("%Y-%m-%d"),
                **dict(zip(TERMS, weights)),
            })
    return terms, pd.DataFrame(coefficients)


def compare_series(ds: data.SpotSeriesDataset) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score all models on common complete paths with the same T+1 forecast."""
    first = int(ds.dates.searchsorted(data.DEV_START_DATE))
    split = int(ds.dates.searchsorted(data.TEST_START_DATE))
    end = int(ds.dates.searchsorted(data.TEST_END_ORIGIN, side="right"))
    origins = np.arange(first, min(end, len(ds.dates) - data.HORIZON))
    actual = ds.actual(origins)
    observed_origin = ds.observed_price[origins]
    complete = np.isfinite(observed_origin) & np.isfinite(actual).all(axis=1)
    period = np.where(origins >= split, "post", np.where(origins + data.HORIZON < split, "dev_strict", "gap_10d"))

    reference = engine.run_unified_predictions(ds, origins)
    terms, coefficients = _rolling_terms(ds, reference)
    raw = reference.pred_price[RAW]
    price_signal = terms[:, :, 1:3].sum(axis=2)
    price_correction = terms[:, :, 0] + price_signal
    structural_correction = terms[:, :, 3:].sum(axis=2)
    forecasts = {
        RAW: raw,
        SINGLE: reference.pred_price[SINGLE],
        PRICE: raw * np.exp(price_correction),
        STRUCTURE: raw * np.exp(price_correction + structural_correction),
    }

    rows = []
    for window in ("dev_strict", "post"):
        mask = (period == window) & complete
        truth = actual[mask]
        spot = observed_origin[mask, None]
        for band, (steps, start) in BANDS.items():
            target = truth[:, steps]
            predicted = {name: path[mask, steps] for name, path in forecasts.items()}
            price_term = price_signal[mask, steps]
            structure_term = structural_correction[mask, steps]
            if start is None:
                actual_move = target - spot
                predicted_move = {name: value - spot for name, value in predicted.items()}
            else:
                target = target - truth[:, [start]]
                predicted = {name: value - forecasts[name][mask, start, None] for name, value in predicted.items()}
                actual_move, predicted_move = target, predicted
                price_term = price_term - price_signal[mask, start, None]
                structure_term = structure_term - structural_correction[mask, start, None]
            absolute_errors = {name: np.abs(value - target) for name, value in predicted.items()}
            losses = {name: errors.mean(axis=1) for name, errors in absolute_errors.items()}
            for name, value in predicted.items():
                change = predicted_move[name]
                row = {
                    "series": ds.name, "window": window, "horizon": band, "model": name, "origins": int(mask.sum()),
                    "mae": float(losses[name].mean()),
                    "max_point_error": float(absolute_errors[name].max()),
                    "net_direction_hit_pct": float(100 * (np.sign(change) == np.sign(actual_move)).mean()),
                    "net_amplitude_ratio_pct": float(100 * np.abs(change).mean() / np.abs(actual_move).mean()),
                    "mean_abs_correction_to_futures": float(np.abs(value - predicted[RAW]).mean()),
                    "mean_abs_price_signal_log_pct": (
                        float(100 * np.abs(price_term).mean()) if name in (PRICE, STRUCTURE) else np.nan
                    ),
                    "mean_abs_structural_signal_log_pct": (
                        float(100 * np.abs(structure_term).mean()) if name == STRUCTURE else np.nan
                    ),
                }
                for baseline, label in ((RAW, "raw"), (PRICE, "price_only")):
                    if label == "price_only" and name != STRUCTURE:
                        continue
                    diff = losses[name] - losses[baseline]
                    row[f"mae_diff_vs_{label}"] = float(diff.mean())
                    for block in (20, 40):
                        lo, hi = moving_block_ci(diff, origins[mask], block=block)
                        row[f"ci{block}_vs_{label}_lo"] = lo
                        row[f"ci{block}_vs_{label}_hi"] = hi
                rows.append(row)

    detail = pd.DataFrame({
        "series": ds.name,
        "origin_date": np.repeat(ds.dates[origins].strftime("%Y-%m-%d"), data.HORIZON),
        "refit_date": np.repeat(ds.dates[reference.refit_origin_idx].strftime("%Y-%m-%d"), data.HORIZON),
        "target_date": ds.matched_meta["target_date"][origins].ravel(),
        "horizon": np.tile(data.STEPS, len(origins)),
        "window": np.repeat(period, data.HORIZON),
        "complete_quote_path": np.repeat(complete, data.HORIZON),
        "spot_t0": np.repeat(observed_origin, data.HORIZON),
        "actual": actual.ravel(),
        "matched_contract": ds.matched_meta["contract"][origins].ravel(),
        "contract_quote_date": ds.matched_meta["contract_quote_date"][origins].ravel(),
        "used_fallback": ds.matched_meta["is_fallback"][origins].ravel(),
        **{name: price.ravel() for name, price in forecasts.items()},
        **{f"log_term_{name}": terms[:, :, j].ravel() for j, name in enumerate(TERMS)},
    })
    return pd.DataFrame(rows), detail, coefficients


def run(workspace: Path, destination: Path) -> None:
    tables = {}
    for ds in data.load_spot_datasets(workspace).values():
        print(f"复算线性因子拆分 {ds.name}", flush=True)
        scorecard, detail, coefficients = compare_series(ds)
        for name, frame in (
            ("linear_leads_scorecard.csv", scorecard),
            ("linear_leads_predictions_h10.csv", detail),
            ("linear_leads_coefficients.csv", coefficients),
        ):
            tables.setdefault(name, []).append(frame)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".linear-leads-", dir=destination) as temporary:
        for name, frames in tables.items():
            pd.concat(frames, ignore_index=True).to_csv(Path(temporary) / name, index=False)
        for path in Path(temporary).iterdir():
            path.replace(destination / path.name)


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[2]
    run(project.parent, project / "development" / data.PROTOCOL_VERSION.partition("-")[0])
