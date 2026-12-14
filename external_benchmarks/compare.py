"""Only the evaluation stage can read frozen outputs."""
from pathlib import Path
import csv, io, sys, zipfile, hashlib
import numpy as np
import pandas as pd
MODELS='TV_ECM Conformal_PID_Futures AR Distributional_GBDT CQR_GBDT NG DLinear RevIN_MLP Patch Causal_VMD_GBDT Evo_SVR TFT'.split()
MARKETS=['LZ','Wind','SI']
def compare(archive,work):
    root=Path(__file__).resolve().parents[1]
    if hashlib.sha256(archive.read_bytes()).hexdigest()!=(root/'archive.sha256').read_text().strip():
        raise ValueError('Wrong research archive')
    table=pd.read_csv(root/'实验汇总/scores.csv',float_precision='round_trip').set_index(['market','key'])
    rows=[]
    with zipfile.ZipFile(archive) as z:
        for k in MARKETS:
            query=next(f for f in z.namelist() if '/E01_' in f and f.endswith('/paired_'+k+'.npz'))
            d=dict(np.load(io.BytesIO(z.read(query))))
            a=dict(np.load(work/'inputs'/(k+'.npz')))
            origins=a['o']
            dates=a['dates'][origins].astype('datetime64[D]')
            ix=np.isin(dates,d['date'].astype('datetime64[D]'))
            np.testing.assert_array_equal(dates[ix],d['date'].astype('datetime64[D]'))
            y=np.r_[a['price'],np.full(10,np.nan)][origins[ix,None]+np.arange(1,11)]
            r=y[:,3:]/a['price'][origins[ix],None]-1
            np.testing.assert_allclose(y[:,:3],d['y'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(r,d['r'],rtol=0,atol=1e-12)
            mag=np.searchsorted([.05,.1],abs(r.round(12)))
            j=np.where(r>0,3+mag,2-mag)
            for m in MODELS:
                pred=dict(np.load(work/'runs'/f'{m}_{k}.npz'))
                np.testing.assert_array_equal(pred['o'],origins)
                x,p=pred['point'][ix],pred['prob'][ix]
                if not (np.all(x>0) and np.all(p>=0) and np.all(np.isfinite(x))): raise ValueError(m)
                np.testing.assert_allclose(p.sum(-1),1,rtol=0,atol=1e-12)
                gaps=[np.max(abs(v-d[m+s])) for v,s in [(x,'_x'),(p,'_p')]]
                for suffix in (['_42','_2025'] if m in ('Patch','TFT') else [])+(['_grid'] if m=='TFT' else []):
                    for col,key in [('point','_x'),('prob','_p')]:
                        np.testing.assert_allclose(pred[col+suffix][ix],d[m+suffix+key],rtol=0,atol=1e-12)
                q=p.clip(1e-5,1)
                q/=q.sum(-1,keepdims=True)
                rps=((q.cumsum(-1)[:,:,:5]-(np.arange(5)>=j[:,:,None]))**2).mean(-1)
                scores=[np.nanmean(100*abs(x/y[:,:3]-1)),rps[np.isfinite(r)&(r!=0)].mean()]
                errors=abs(np.array(scores)-table.loc[(k,m),['MAPE','RPS']].to_numpy(float))
                rows.append([k,m,int(ix.sum()),*gaps,*scores,*errors,'PASS' if np.max([*gaps,*errors])<=1e-12 else 'FAIL'])
    with (work/'comparison.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('market model origins max_price_error max_probability_error MAPE RPS MAPE_abs_error RPS_abs_error result'.split())
        w.writerows(rows)
    if any(row[-1]!='PASS' for row in rows):raise ValueError('See comparison.csv')
    print('PASS',len(rows),'series-model pairs. Maximum price and probability errors:',np.max([r[3:5] for r in rows],axis=0))
if __name__=='__main__':
    compare(*map(Path,sys.argv[1:]))
