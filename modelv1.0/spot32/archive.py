"""Archive one ten-session path per forecast origin using the shared Spot engine."""

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from . import data, engine

CST = timezone(timedelta(hours=8))
PROTOCOL_VERSION = data.PROTOCOL_VERSION
ARCHIVE_MODELS = (
    "Raw_Matched_Futures_Hybrid",
    "Hybrid_Simple",
    "FixedWeight_3.2",
    "SingleGate_3.2",
    "DualGate_3.2_Ext",
)


def archive_origin(
    workspace_root: Path,
    archive_dir: Path,
    *,
    origin_date: str | None = None,
    record_type: str = "prospective_live",
) -> pd.DataFrame:
    """Generate and append the full trading-day path for the selected forecast origin."""
    datasets = data.load_spot_datasets(workspace_root)
    if origin_date is None:
        quote_days = [ds.observed_spot.dropna().index for ds in datasets.values()]
        shared = quote_days[0]
        for days in quote_days[1:]:
            shared = shared.intersection(days)
        if shared.empty:
            raise ValueError("两个报价口径没有共同的可起报交易日")
        origin_date = shared[-1].strftime("%Y-%m-%d")
    ts = pd.Timestamp(origin_date)
    archive_dir = Path(archive_dir)
    archive_dir.mkdir(parents=True, exist_ok=True)
    log_path = archive_dir / "prospective_forecasts_log.csv"

    existing = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    # Migrate any legacy pre-3.2.1 rows (lacking protocol_version / horizon) to separate legacy backup
    if len(existing) > 0 and "protocol_version" not in existing.columns:
        legacy_path = archive_dir / "legacy_320_historical_backfill.csv"
        existing["record_type"] = "historical_backfill"
        existing.to_csv(legacy_path, index=False)
        existing = pd.DataFrame()

    now_cst = datetime.now(CST).isoformat(timespec="seconds")
    code_fp = engine.code_fingerprint()
    new_rows = []

    for key, ds in datasets.items():
        matches = np.flatnonzero(ds.dates == ts)
        if len(matches) == 0:
            raise ValueError(f"Origin date {origin_date} not found in {ds.name}")
        o_idx = int(matches[0])

        o_str = ds.dates[o_idx].strftime("%Y-%m-%d")
        if not np.isfinite(ds.observed_price[o_idx]):
            raise ValueError(f"起报日 {o_str} 缺少 {ds.name} 的实际现货报价")
        if not ds.matched_meta["target_date"][o_idx].all():
            raise ValueError(f"{o_str} 的已公布日历无法确定 {ds.name} 的全部 {data.HORIZON} 个目标日")
        data_fp = json.dumps(ds.hashes, sort_keys=True)
        uni = engine.run_unified_predictions(ds, np.array([o_idx], dtype=int))
        refit_str = ds.dates[int(uni.refit_origin_idx[0])].strftime("%Y-%m-%d")

        for m in ARCHIVE_MODELS:
            for h_idx, h in enumerate(data.STEPS):
                # Enforce uniqueness per (protocol_version, series, model, origin_date, horizon)
                if len(existing) > 0:
                    dup = (
                        (existing["protocol_version"] == PROTOCOL_VERSION)
                        & (existing["series"] == ds.name)
                        & (existing["model"] == m)
                        & (existing["origin_date"] == o_str)
                        & (existing["horizon"] == int(h))
                    )
                    if dup.any():
                        continue
                new_rows.append({
                    "protocol_version": PROTOCOL_VERSION,
                    "record_type": record_type,
                    "series": ds.name,
                    "model": m,
                    "origin_date": o_str,
                    "cutoff_time_cst": f"{o_str}T{data.CUTOFF_TIME_CST}",
                    "archived_at_cst": now_cst,
                    "refit_origin_date": refit_str,
                    "horizon": int(h),
                    "target_date": str(ds.matched_meta["target_date"][o_idx, h_idx]),
                    "spot_t0": float(ds.price[o_idx]),
                    "pred_price": float(uni.pred_price[m][0, h_idx]),
                    "p10_price": float(uni.oos_p10[m][0, h_idx]),
                    "p90_price": float(uni.oos_p90[m][0, h_idx]),
                    "selected_contract": str(ds.matched_meta["contract"][o_idx, h_idx]),
                    "contract_quote_date": str(ds.matched_meta["contract_quote_date"][o_idx, h_idx]),
                    "contract_ltd": str(ds.matched_meta["ltd"][o_idx, h_idx]),
                    "contract_volume": float(ds.matched_meta["volume"][o_idx, h_idx]),
                    "contract_oi": float(ds.matched_meta["open_interest"][o_idx, h_idx]),
                    "price_field": str(ds.matched_meta["price_field"][o_idx, h_idx]),
                    "is_fallback": bool(ds.matched_meta["is_fallback"][o_idx, h_idx]),
                    "g_vol": float(uni.g_vol[0]),
                    "c_conf": float(uni.c_conf[0]),
                    "code_sha256": code_fp,
                    "data_fingerprint": data_fp,
                })
        print(f"[ARCHIVED:{record_type}] {ds.name} @ {o_str} (refit={refit_str}, T+1={uni.pred_price['SingleGate_3.2'][0,0]:.4f})")

    if not new_rows:
        return existing
    out_df = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    out_df.to_csv(log_path, index=False)
    return out_df


if __name__ == "__main__":
    ws = Path(__file__).resolve().parents[3]
    out = Path(__file__).resolve().parents[2] / "prospective_archive" / PROTOCOL_VERSION.partition("-")[0]
    # Latest date in frozen snapshot is 2026-11-20 -> tag explicitly as historical_backfill!
    archive_origin(ws, out, origin_date=None, record_type="historical_backfill")
