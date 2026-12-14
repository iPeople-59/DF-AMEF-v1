"""Point-in-time raw candidate pools; no proposed-model feature arrays."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()


def contracts(path, dates):
    source = read(path).reset_index().sort_values(["date", "deliv_month", "contract"])
    source["slot"] = source.groupby("date").cumcount() + 1
    source["quote"] = source.close.where(source.close.gt(0), source.settlement).where(
        lambda col: col.gt(0)
    ) / 10000
    names = ["deliv_month", "open", "high", "low", "close", "settlement", "last_settlement",
             "volume", "open_interest", "oi_change", "turnover_wan", "quote"]
    wide = source.pivot(index="date", columns="slot", values=names).reindex(dates)
    anchors = wide["quote"].to_numpy()
    wide.columns = [f"contract{slot}_{field}" for field, slot in wide]
    return wide, anchors


def raw_panel(series, dates, price, future):
    fields = [pd.Series(price, index=dates, name="own_spot"),
              pd.Series(future, index=dates, name="active_close")]
    root = ROOT / "dataset/raw"
    def previous(df):
        return df.reindex(dates - pd.Timedelta(days=1), method="ffill").set_axis(dates)
    if series != "Silicon":
        exchange, anchor = contracts(root / "gfex_lc_all_contracts_daily.csv", dates)
        fields.append(exchange)
        active = read(root / "raw_observations.csv").drop(columns="target")
        fields.append(active.reindex(dates).add_prefix("active_"))
        industry = read(root / "industry_panel.csv")
        fields.append(industry[["target","usdcny_cfets"]].reindex(dates).ffill().add_prefix("wind_"))
        fields.append(previous(industry[["copper_fut_active_close","csi300","ssec","cn_government_yield_10y"]]))
        spot_file = ROOT / "论文复现/Wang_碳酸锂/data/隆众现货_20261125/现货日度_万元每吨.csv"
        fields.append(read(spot_file).select_dtypes("number").reindex(dates).ffill().add_prefix("lz_"))
        for source in ("LC0", "SC0"):
            fields.append(previous(read(root / f"sina_{source}_daily.csv")).add_prefix(source+"_"))
        wh = read(root / "gfex_lc_warehouse_receipts_raw.csv")
        wh.loc[wh.index < "2023-12-06"] = np.nan
        holds = read(root / "gfex_lc_top20_positions_raw.csv").drop(columns="dom_contract")
        holds.loc[holds.index < "2023-11-10"] = np.nan
    else:
        si = HERE.parent / "数据_工业硅SI/工业硅_SI_数据包"
        exchange = si / "exchange_sources"
        panel, anchor = contracts(exchange / "gfex_si_all_contracts_daily.csv", dates)
        fields.append(panel)
        market = read(exchange / "gfex_si_market_daily.csv").select_dtypes("number")
        fields.append(market.reindex(dates).add_prefix("market_"))
        wh = read(exchange / "gfex_si_warehouse_receipts_daily.csv")
        wh = wh[["wbill_qty","last_wbill_qty","wbill_diff","active_warehouses"]].where(wh["wbill_published"])
        holds = read(exchange / "gfex_si_top20_positions_daily.csv")
        long = ["top20_long_qty","top20_long_chg","top20_long_members","top5_long_qty"]
        short = ["top20_short_qty","top20_short_chg","top20_short_members","top5_short_qty"]
        holds = pd.concat([holds[long].where(holds.rank_long_published),
                           holds[short].where(holds.rank_short_published)],axis=1)
        fields.append(read(si / "工业硅_美元兑人民币_1630.csv")[["usdcny_cfets"]].reindex(dates).ffill())
        spot_sources = si / "spot_sources"
        grades = read(spot_sources / "cnal_si441_with_grade.csv")
        fields.append(grades["grade_yuan"].where(grades.grade_available_by_17)
                      .reindex(dates).ffill().rename("cnal_aux_grade"))
        smm = read(spot_sources / "smm_east_china_spot_observed.csv").reset_index()
        published = pd.to_datetime(smm.source_published_at_cst, format="mixed", utc=True, errors="coerce")
        # Interpret date-only publication at its end; use the next session.
        local = published.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        minute = smm.source_publication_precision.eq("minute") & local.sub(local.dt.normalize()).le(pd.Timedelta(hours=17))
        smm["available"] = pd.concat([local.dt.normalize().where(minute,local.dt.normalize()+pd.Timedelta(days=1)),
                                     smm.date],axis=1).max(axis=1).where(local.notna())
        for key, group in smm.dropna(subset=["available"]).groupby("series_id"):
            group = group.sort_values(["available","date"])
            group = group[group.date.eq(group.date.cummax())].drop_duplicates("available",keep="last")
            cols = ["price_cny_per_tonne","low_cny_per_tonne","high_cny_per_tonne"]
            quotes = group.set_index("available")[cols].reindex(dates,method="ffill").add_prefix(key+"_")
            fields.append(quotes)

    fields.extend([wh.reindex(dates).add_prefix("warehouse_"),holds.reindex(dates).add_prefix("position_")])
    x = pd.concat(fields, axis=1).replace([np.inf,-np.inf],np.nan)
    base = x.copy()
    x = pd.concat([base, base.shift().add_suffix("__lag1"), base.diff().add_suffix("__change1")],axis=1)
    assert x.columns.is_unique and x.index.equals(dates)
    return x, np.column_stack([future, anchor])


def eligible(train, minimum=30):
    return (np.isfinite(train).sum(axis=0) >= minimum) & (
        np.nan_to_num(np.nanstd(train, axis=0), nan=0.) > 0.0
    )


def kernel_inputs(train, test, y):
    """Screen by absolute training Spearman correlation, impute and scale in fold."""
    mask = eligible(train, min(30, len(train)//2))
    matrix = train[:,mask]
    rho = np.zeros(matrix.shape[1])
    finite = np.isfinite(matrix)
    patterns, group = np.unique(finite.T, axis=0, return_inverse=True)
    for number, rows in enumerate(patterns):
        cols = np.flatnonzero(group == number)
        xr = rankdata(matrix[np.ix_(rows, cols)], axis=0)
        yr = rankdata(y[rows])
        xr -= xr.mean(0)
        yr -= yr.mean()
        denom = np.sqrt(np.sum(xr*xr,axis=0)*np.sum(yr*yr))
        rho[cols] = np.divide(np.abs(yr @ xr), denom, out=np.zeros(len(cols)), where=denom>0)
    selected = np.argsort(-np.round(rho, 14), kind="stable")[:24]
    x, z = matrix[:,selected], test[:,mask][:,selected]
    mid = np.nanmedian(x,axis=0)
    spread = np.nanquantile(x,.75,axis=0)-np.nanquantile(x,.25,axis=0)
    spread = np.where(spread>1e-10,spread,1.)
    return tuple(np.clip((np.where(np.isfinite(a),a,mid)-mid)/spread,-10,10) for a in (x,z))


def pid_input(prices, spot, origins, train_start, refit_step):
    """Select a raw contract slot on matured training residuals for each horizon."""
    safe = np.where(np.isfinite(prices)&(prices>0),prices,np.nan)
    basis = np.log(safe/spot[:,None])
    out = np.empty((len(origins),10))
    choices = []
    for left in range(0,len(origins),refit_step):
        right = min(left+refit_step,len(origins))
        first = origins[left]
        block = origins[left:right]
        for j,h in enumerate(range(1,11)):
            train = np.arange(max(train_start,first-h-120),first-h+1)
            realized = np.log(spot[train+h]/spot[train])
            errs = realized[:,None]-basis[train]
            # Availability and quality are assessed before applying to evaluation dates.
            count = np.isfinite(errs).sum(0)
            centered = errs-np.nanmedian(errs,axis=0)
            risk = np.nanmean(np.abs(centered),axis=0)
            score = np.where(count>=max(30,.85*len(train)),risk,np.inf)
            slot = int(np.argmin(score))
            chosen = basis[block,slot]
            out[left:right,j] = np.where(np.isfinite(chosen),chosen,basis[block,0])
            choices.append((int(first),h,slot))
    return out, choices
