"""Spot inputs, announced forecast calendars, and maturity-matched contracts."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


HORIZON = 10
STEPS = np.arange(1, HORIZON + 1)
FUTURES_LISTING_DATE = pd.Timestamp("2023-07-21")
DEV_START_DATE = pd.Timestamp("2024-11-26")
TEST_START_DATE = pd.Timestamp("2025-11-19")
TEST_END_ORIGIN = pd.Timestamp("2026-10-23")
REFIT_STEP = 20
CUTOFF_TIME_CST = "17:00+08:00"
PROTOCOL_VERSION = "3.2.3-10-trading-days"
CALENDAR_PATH = Path(__file__).with_name("cn_market_calendar.json")


def checksum(path: Path) -> str:
    return sha256(Path(path).read_bytes()).hexdigest()


def complete_paths(price: np.ndarray, start: int, stop: int, horizon: int = HORIZON) -> np.ndarray:
    if stop - start <= horizon:
        return np.empty(0, dtype=int)
    windows = sliding_window_view(np.asarray(price, dtype=float)[start:stop], horizon + 1)
    return np.flatnonzero((np.isfinite(windows) & (windows > 0.0)).all(axis=1)) + start


def load_panel(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["date"], float_precision="round_trip").set_index("date")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.hasnans or not df.index.is_unique or not df.index.is_monotonic_increasing:
        raise ValueError(f"日期索引必须有效、唯一且递增：{path}")
    return df


def build_trading_calendar() -> tuple[pd.DatetimeIndex, dict[int, pd.Timestamp]]:
    """Build the GFEX trading sessions from published holiday and exchange notices."""
    rules = json.loads(CALENDAR_PATH.read_text(encoding="utf-8"))
    publications = {}
    trading_days = pd.DatetimeIndex([])
    for year, rule in sorted(rules.items()):
        days = pd.bdate_range(f"{year}-01-01", f"{year}-12-31")
        for closure in rule["closed"]:
            first, _, last = closure.partition("/")
            days = days.difference(pd.date_range(f"{year}-{first}", f"{year}-{last or first}"))
        days = days.difference([pd.Timestamp(f"{year}-{row['date']}") for row in rule.get("market_closures", [])])
        trading_days = trading_days.append(days)
        publications[int(year)] = pd.Timestamp(rule["published_on"])
    return trading_days, publications


def gfex_last_trading_day(ym: int, trading_cal: pd.DatetimeIndex) -> pd.Timestamp:
    """Return the tenth scheduled exchange session of the delivery month, if covered."""
    y, m = divmod(int(ym), 100)
    month_days = trading_cal[(trading_cal.year == y) & (trading_cal.month == m)]
    return month_days[9] if len(month_days) >= 10 else pd.NaT


def build_exact_maturity_matched_futures(
    all_contracts_path: Path,
    dates: pd.DatetimeIndex,
    active_fut: pd.Series,
    trading_cal: pd.DatetimeIndex,
    quote_cal: pd.DatetimeIndex,
    calendar_publications: dict[int, pd.Timestamp],
    min_oi: float = 1000.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Match dated spot targets to the as-of futures curve and retain fallback provenance."""
    raw = pd.read_csv(all_contracts_path, parse_dates=["date"])
    raw["ym"] = 200000 + raw["deliv_month"].astype(int)
    has_close = np.isfinite(raw["close"]) & (raw["close"] > 0)
    raw["px"] = np.where(has_close, raw["close"], raw["settlement"]) / 10000.0
    raw["px_field"] = np.where(has_close, "close", "settlement")
    ltd_map = {int(ym): gfex_last_trading_day(int(ym), trading_cal) for ym in raw["ym"].unique()}
    raw["ltd"] = raw["ym"].map(ltd_map)

    grouped = {dt: g for dt, g in raw.groupby("date")}
    contract_dates = pd.DatetimeIndex(sorted(grouped))
    n = len(dates)
    H = len(STEPS)
    out = np.full((n, H), np.nan, dtype=float)
    meta_contract = np.full((n, H), "", dtype=object)
    meta_ltd = np.full((n, H), "", dtype=object)
    meta_tgt = np.full((n, H), "", dtype=object)
    meta_vol = np.full((n, H), np.nan, dtype=float)
    meta_oi = np.full((n, H), np.nan, dtype=float)
    meta_field = np.full((n, H), "", dtype=object)
    meta_quote = np.full((n, H), "", dtype=object)
    meta_fb = np.zeros((n, H), dtype=bool)
    act_arr = active_fut.to_numpy(dtype=float)
    target_start = quote_cal.searchsorted(dates, side="right")
    years, publication_dates = zip(*sorted(calendar_publications.items()))
    year_index = pd.DatetimeIndex(publication_dates).searchsorted(dates, side="right")
    known_years = np.asarray((years[0] - 1, *years))[year_index]
    source_indices = contract_dates.searchsorted(dates, side="right") - 1

    for i, dt in enumerate(dates):
        known_year = known_years[i]
        next_days = quote_cal[target_start[i]:target_start[i] + H]
        next_days = next_days[next_days.year <= known_year]
        meta_tgt[i, :len(next_days)] = next_days.strftime("%Y-%m-%d")
        if source_indices[i] < 0:
            meta_fb[i] = True
            continue
        quote_dt = contract_dates[source_indices[i]]
        g = grouped[quote_dt]
        prior_quote = quote_dt < dt
        g_valid = g[
            (g["volume"] > 0) & np.isfinite(g["px"]) & (g["px"] > 0) & (g["ltd"].dt.year <= known_year)
        ].sort_values("ltd")
        for h_idx, tgt_dt in enumerate(next_days):
            covering = g_valid[g_valid["ltd"] >= tgt_dt]
            if covering.empty:
                out[i, h_idx] = float(act_arr[i])
                meta_contract[i, h_idx] = "ACTIVE_FB"
                meta_field[i, h_idx] = "active_close_fb"
                meta_fb[i, h_idx] = True
                continue
            liquid = covering[covering["open_interest"] >= min_oi]
            low_oi = liquid.empty
            row = covering.sort_values("open_interest", ascending=False).iloc[0] if low_oi else liquid.iloc[0]
            out[i, h_idx] = float(row["px"])
            meta_contract[i, h_idx] = f"LC{int(row['deliv_month'])}"
            meta_ltd[i, h_idx] = row["ltd"].strftime("%Y-%m-%d")
            meta_vol[i, h_idx] = float(row["volume"])
            meta_oi[i, h_idx] = float(row["open_interest"])
            meta_field[i, h_idx] = str(row["px_field"]) + ("_low_oi_fb" if low_oi else "")
            meta_quote[i, h_idx] = quote_dt.strftime("%Y-%m-%d")
            meta_fb[i, h_idx] = prior_quote or low_oi

    meta = {
        "contract": meta_contract,
        "ltd": meta_ltd,
        "target_date": meta_tgt,
        "volume": meta_vol,
        "open_interest": meta_oi,
        "price_field": meta_field,
        "contract_quote_date": meta_quote,
        "is_fallback": meta_fb,
    }
    return out, meta


def build_data_timing_manifest() -> pd.DataFrame:
    """Explicit Beijing-time (CST) data availability manifest for Spot 3.2 (cutoff = 17:00 CST)."""
    calm_branch = f"T+2..{HORIZON} calm 4-factor branch"
    rows = [
        ("Longzhong Spot (SR155393027)", "battery, industrial", "12:00 CST (T)", "0d", "ffill on exchange holiday", "Primary spot target & T+1/Stage-1 input"),
        ("Wind Spot (Y0540244)", "target", "12:00 CST (T)", "0d", "ffill on exchange holiday", "Robustness spot quote benchmark"),
        ("GFEX Active Futures (Wind)", "target (close), settlement, open_interest, all_contract_volume", "15:00 CST (T)", "0d", "ffill on non-trading day", "Active basis, T+1 head, volatility gate"),
        ("GFEX All Contracts Daily", "close, settlement, volume, open_interest, deliv_month", "15:00 CST (T)", "0d", "fallback flagged in meta", "Exact maturity-matched futures anchor (ltd >= target_date, OI>=1000)"),
        ("GFEX Warehouse Receipts", "wbill_qty, wbill_diff, wbill_z20, wbill_log_chg_5d", "16:30 CST (T)", "0d", "0-fill pre-first-receipt", f"T+1 head & {calm_branch}"),
        ("GFEX Term Structure", "term_spread_dom_vs_far_chg5d, dom_oi_share", "15:00 CST (T)", "0d", "0-fill initial 5d", f"T+1 head & {calm_branch}"),
        ("GFEX Top-20 Positions", "top20_net_long_ratio, top20_net_ratio_chg_5d", "16:30 CST (T)", "0d", "0-fill initial 5d", f"T+1 head & {calm_branch} (attenuated by 1-g_t)"),
        ("CFETS USDCNY FX", "usdcny_cfets -> fx_ret_10d", "16:30 CST (T)", "0d", "ffill on FX holiday", f"{calm_branch} (attenuated by 1-g_t)"),
        ("China Customs HS 25309099", "ore_imp_px_mom (REMOVED in 3.2)", "N/A (Removed)", "N/A", "Excluded from 3.2", "Removed due to mixed unclassified minerals & non-exact release date"),
    ]
    return pd.DataFrame(rows, columns=["source", "fields", "available_time_cst", "lag", "missing_handling", "role_in_spot32"])


@dataclass(frozen=True)
class SpotSeriesDataset:
    name: str
    dates: pd.DatetimeIndex
    spot: pd.Series
    observed_spot: pd.Series
    industrial: pd.Series | None
    futures: pd.DataFrame
    gfex: pd.DataFrame
    matched_fut: np.ndarray          # (n_dates, HORIZON) exact-calendar maturity-matched futures (万元/吨)
    matched_meta: dict[str, np.ndarray]
    fx: pd.Series                    # CFETS USDCNY exchange rate
    gfex_calendar: pd.DatetimeIndex
    quote_calendar: pd.DatetimeIndex
    calendar_publications: dict[int, pd.Timestamp]
    listing_idx: int
    hashes: dict[str, str]

    @property
    def price(self) -> np.ndarray:
        return self.spot.to_numpy(dtype=float)

    @property
    def observed_price(self) -> np.ndarray:
        return self.observed_spot.to_numpy(dtype=float)

    def complete_origins(self, start: int, stop: int, horizon: int = HORIZON) -> np.ndarray:
        return complete_paths(self.observed_price, start, stop, horizon)

    def actual(self, origins: np.ndarray) -> np.ndarray:
        return self.observed_price[origins[:, None] + STEPS]

    def relative(self, origins: np.ndarray) -> np.ndarray:
        return self.actual(origins) / self.observed_price[origins, None] - 1.0


def load_spot_datasets(workspace_root: Path) -> dict[str, SpotSeriesDataset]:
    ws = Path(workspace_root)
    p_long = ws / "论文复现/Wang_碳酸锂/data/隆众现货_20261125/现货日度_万元每吨.csv"
    p_ind = ws / "dataset/raw/industry_panel.csv"
    p_fut = ws / "dataset/raw/raw_observations.csv"
    p_gfex = ws / "dataset/processed/gfex_microstructure_panel.csv"
    p_allc = ws / "dataset/raw/gfex_lc_all_contracts_daily.csv"

    hashes = {p.name: checksum(p) for p in (p_long, p_ind, p_fut, p_gfex, p_allc, CALENDAR_PATH)}
    gfex_cal, calendar_publications = build_trading_calendar()
    fut_raw = load_panel(p_fut).loc[:, ["target", "settlement", "open_interest", "all_contract_volume"]]
    gfex_raw = load_panel(p_gfex)
    ind_full = load_panel(p_ind)
    fx_raw = ind_full["usdcny_cfets"].astype(float)
    end_dt = fut_raw.index[-1]

    lz = load_panel(p_long)
    datasets = {}
    series_specs = (
        ("SR155393027", "SR155393027_Long2019", lz, "battery"),
        ("Y0540244", "Y0540244_Hist2022", ind_full, "target"),
    )
    for key, name, panel, column in series_specs:
        early_quotes = panel.index[(panel.index < gfex_cal[0]) & (panel.index.dayofweek < 5)]
        quote_cal = early_quotes.append(gfex_cal[gfex_cal >= panel.index[0]])
        dates = quote_cal[quote_cal <= min(end_dt, panel.index[-1])]
        observed = panel[column].astype(float).reindex(dates)
        observed = observed.where(np.isfinite(observed) & (observed > 0))
        futures = fut_raw.reindex(dates).ffill()
        matched, meta = build_exact_maturity_matched_futures(
            p_allc, dates, futures["target"], gfex_cal, quote_cal, calendar_publications,
        )
        datasets[key] = SpotSeriesDataset(
            name=name,
            dates=dates,
            spot=observed.ffill(),
            observed_spot=observed,
            industrial=panel["industrial"].reindex(dates).ffill() if key == "SR155393027" else None,
            futures=futures,
            gfex=gfex_raw.reindex(dates).ffill(),
            matched_fut=matched,
            matched_meta=meta,
            fx=fx_raw.reindex(dates).ffill(),
            gfex_calendar=gfex_cal,
            quote_calendar=quote_cal,
            calendar_publications=calendar_publications,
            listing_idx=int(dates.searchsorted(FUTURES_LISTING_DATE)),
            hashes=hashes,
        )
    return datasets
