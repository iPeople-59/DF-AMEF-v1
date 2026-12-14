"""Recover per-refit decisions from the same raw training data and validate their predictions."""
from pathlib import Path
import ast,sys
import pandas as pd
import numpy as np
from sklearn.svm import SVR
from sklearn.linear_model import RidgeCV
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base/'code'))
from models import build_tvecm_features,build_dlinear_features,features,cu,gaussian_params_to_probs6
from pool import pid_input,eligible,kernel_inputs

def trace(work):
    rows=[]
    ar=[]
    for k in ('LZ','Wind','SI'):
        d=dict(np.load(work/'inputs'/f'{k}.npz'))
        spot,o,F,X=d['price'],d['o'],d['future'],d['raw']
        p=np.log(spot)
        s=int(d['start'])
        cols=list(d['columns'])+['log_change_'+str(h) for h in (1,3,5,10,20)]+['vol20','basis_log_pct']
        anchors=np.load(work/'inputs'/f'contracts_{k}.npz')['anchors']
        slots={(i,h):slot for i,h,slot in pid_input(anchors,spot,o,s,20)[1]}
        ng={}
        for line in (work/'logs'/('NG_'+k)).read_text().splitlines():
            if line.startswith('fit '):
                _,h,_,_,_,i,sel=line.split(' ',6)
                ng[int(i),int(h)]='|'.join(cols[j] for j in ast.literal_eval(sel))
        for line in (work/'logs'/('AR_'+k)).read_text().splitlines():
            if line.startswith('fit '):
                _,_,i,rest=line.split(' ',3)
                pars,scale,success=rest.rsplit(' ',2)
                b,phi,w,alpha,pers,nu=ast.literal_eval(pars)
                ar.append([k,str(d['dates'][int(i)])[:10],b,phi,w,alpha,(1-alpha)*pers,nu,scale,success])
        inp=dict(price=spot,fut_target=F)
        tv=build_tvecm_features(inp)
        dl=build_dlinear_features(inp)
        grid=[(.5,'scale',.005),(1.,'scale',.01),(3.,'scale',.01),(1.,.05,.02),(5.,.02,.005)]
        predictions={m:np.empty((len(o),10)) for m in ['DLinear','TV_ECM','Evo_SVR']}
        for i in range(0,len(o),20):
            ev=o[i:i+20]
            t=int(ev[0])
            tr=np.arange(s,t-9)
            cut=len(tr)-max(12,round(.20*len(tr)))
            raw=X[tr]
            mask=eligible(raw)
            mats={}
            for key,mat in [('DLinear',dl),('TV_ECM',tv)]:
                sc=features.RobustScaling.fit(mat[tr])
                mats[key]=sc.transform(mat[tr]),sc.transform(mat[ev])
            for h in range(1,11):
                y=p[tr+h]-p[tr]
                alphas=[]
                for key,(x,z) in mats.items():
                    sw=np.exp(-np.log(2.)*np.arange(len(tr)-1,-1,-1,dtype=float)/30.) if key=='TV_ECM' else None
                    reg=RidgeCV(alphas=cu.ALPHAS_GRID).fit(x,y,sample_weight=sw)
                    alphas.append(reg.alpha_)
                    predictions[key][i:i+20,h-1]=reg.predict(z)
                end=cut-h
                x,z=kernel_inputs(raw[:end],raw[cut:],y[:end])
                def fit(cfg,x,y,z):
                    return SVR(kernel='rbf',C=cfg[0],gamma=cfg[1],epsilon=cfg[2]).fit(x,y).predict(z)
                cfg=min(grid,key=lambda c:np.mean((y[cut:]-fit(c,x,y[:end],z))**2))
                x,z=kernel_inputs(raw,X[ev],y)
                predictions['Evo_SVR'][i:i+20,h-1]=fit(cfg,x,y,z)
                rows.append([k,str(d['dates'][t])[:10],h,*alphas,*cfg,slots[t,h],mask.sum(),ng[t,h]])
            print(k,i,flush=True)
        np.savez_compressed(work/('trace_'+k),**predictions)
    pd.DataFrame(rows,columns='market first_origin h DLinear_alpha TV_ECM_alpha SVR_C SVR_gamma SVR_epsilon PID_slot tree_columns NG_columns'.split()).to_csv(work/'choices.csv',index=False)
    pd.DataFrame(ar,columns='market first_origin b_scaled phi omega_scaled alpha beta nu scale converged_starts'.split()).to_csv(work/'ar.csv',index=False)
def check(work):
    for k in ('LZ','Wind','SI'):
        d=np.load(work/'inputs'/f'{k}.npz')
        x,o=d['price'],d['o']
        vol=pd.Series(np.log(x)).diff().rolling(60,min_periods=10).std().fillna(.012).clip(lower=.004).to_numpy()[o,None]*np.sqrt(np.arange(4,11))
        for m,mu in np.load(work/('trace_'+k+'.npz')).items():
            v=np.load(work/'runs'/f'{m}_{k}.npz')
            np.testing.assert_allclose(x[o,None]*np.exp(mu[:,:3]),v['point'],atol=1e-12,rtol=0)
            np.testing.assert_allclose(gaussian_params_to_probs6(mu[:,3:],vol)['probs_6bin'],v['prob'],atol=1e-12,rtol=0)
    print('PASS ridge and SVR choice replay')
if __name__=='__main__':
    work=Path(sys.argv[1])
    trace(work)
    check(work)
