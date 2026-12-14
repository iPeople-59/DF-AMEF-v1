"""Rebuild features from source CSVs alone. Calendar files contain no forecasts."""
from pathlib import Path
import numpy as np, pandas as pd
import hashlib, json, zipfile, sys, tempfile, shutil
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'code'))
import pool

def digest(a):
    if a.dtype.kind=='f':
        a=np.where(np.isnan(a),np.nan,a)
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def read(p):
    return pd.read_csv(p,parse_dates=['date'],float_precision='round_trip').set_index('date')

def prepare(archive,extra,out):
    expected=json.loads((base/'inputs.json').read_text())
    out.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory() as tmp,zipfile.ZipFile(archive) as z:
        pool.ROOT=Path(tmp)
        pool.HERE=pool.ROOT/'code'
        for name in z.namelist():
            if not name.endswith('.csv'): continue
            for prefix in ['optimal model N/Z4.5_正式冻结/数据/','optimal model N/实验/复现资料/']:
                if name.startswith(prefix):
                    dest=pool.ROOT/name[len(prefix):]
                    if not dest.resolve().is_relative_to(pool.ROOT.resolve()): raise ValueError(name)
                    dest.parent.mkdir(parents=True,exist_ok=True)
                    dest.write_bytes(z.read(name))
        raw=pool.ROOT/'dataset/raw'
        for fn in ['gfex_lc_top20_positions_raw.csv','gfex_lc_warehouse_receipts_raw.csv','sina_LC0_daily.csv','sina_SC0_daily.csv']:
            shutil.copyfile(extra/fn,raw/fn)
        for k,name in zip(['LZ','Wind','SI'],['Lonzhong','Wind','Silicon']):
            dates=pd.DatetimeIndex((base/(k+'.dates')).read_text().splitlines(),dtype='datetime64[ns]')
            if k=='SI':
                ds=pd.read_csv(pool.ROOT/'数据_工业硅SI/工业硅_SI_数据包/工业硅_建模总表_日度.csv',parse_dates=['date']).set_index('date').loc[dates]
                p=ds.spot_yuan.to_numpy()/1e4
                F=ds.dom_quote_yuan.to_numpy()/1e4
                start=5
            else:
                obs=read(pool.ROOT/'论文复现/Wang_碳酸锂/data/隆众现货_20261125/现货日度_万元每吨.csv').battery if k=='LZ' else read(raw/'industry_panel.csv').target
                p=obs.where(obs>0).reindex(dates).ffill().values
                F=read(raw/'raw_observations.csv').target.reindex(dates).ffill().values
                start=dates.searchsorted('2023-07-21')+5
            o=np.arange(dates.searchsorted('2024-01-02' if k=='SI' else '2024-11-26'),len(dates))
            x,anchors=pool.raw_panel(name,dates,p,F)
            a=dict(price=p,dates=dates.values,future=F,o=o,start=np.asarray(start),raw=x.to_numpy(float),columns=np.array(x.columns,dtype=str))
            for field,val in dict(a,anchors=anchors).items():
                if digest(val)!=expected[k][field]:
                    raise ValueError(f'{k} input mismatch: {field}')
            np.savez_compressed(out/k,**a)
            np.savez_compressed(out/('contracts_'+k),anchors=anchors)
            print(k,x.shape,len(o),'all input hashes match')
if __name__=='__main__':
    prepare(*map(Path,sys.argv[1:]))
