from pathlib import Path
import numpy as np,sys,time,pandas as pd
from scipy.special import ndtr
from scipy.stats import rankdata
root=Path(__file__).resolve().parents[1]
k,m=sys.argv[1:3]
a=np.load(root/'inputs'/f'{k}.npz')
S,F,o,start=a['price'],a['future'],a['o'],int(a['start'])
assert np.all(np.diff(o)==1) and np.all(S[start:]>0)
L=100*np.log(S);cuts=100*np.log1p([-.10,-.05,0,.05,.10])
def binprob(c):return np.diff(c,axis=-1,prepend=0,append=1)
def ng(ix):
 from ngboost import NGBRegressor
 from sklearn.tree import DecisionTreeRegressor
 x=a['raw'];s=pd.Series(L)
 # select independently within each matured training prefix
 x=np.column_stack([x,*[s.diff(i) for i in (1,3,5,10,20)],s.diff().rolling(20).std(),100*np.log(F/S)])
 pred=[];c=[]
 for h in range(1,11):
  tr=np.arange(start+20,ix[0]-h+1)
  y=L[tr+h]-L[tr];X=x[tr]; keep=np.isfinite(X).mean(0)>=.8
  X=X[:,keep];med=np.nanmedian(X,0);X=np.where(np.isfinite(X),X,med)
  r=rankdata(X,axis=0);r-=r.mean(0)
  score=abs((rankdata(y)-(len(y)+1)/2)@r)/np.maximum(np.linalg.norm(r,axis=0),1e-8)
  j=np.argsort(-score,kind='stable')[:20]
  W=x[ix][:,keep]; W=np.where(np.isfinite(W),W,med)
  model=NGBRegressor(Base=DecisionTreeRegressor(max_depth=2,min_samples_leaf=12,random_state=42),n_estimators=50,learning_rate=.05,random_state=42,verbose=False)
  d=model.fit(X[:,j],y).pred_dist(W[:,j])
  print('fit',h,tr[0],tr[-1],tr[-1]+h,ix[0],np.flatnonzero(keep)[j].tolist(),flush=True)
  if h<=3:pred.append(d.loc)
  else:c.append(ndtr((cuts-d.loc[:,None])/d.scale[:,None]))
 return np.array(pred).T,binprob(np.stack(c,1))
def archfit(ix):
 from arch.univariate import GARCH,StudentsT
 from scipy.optimize import minimize
 x=np.diff(L[start:ix[0]+1]);scale=x.std();x=x/scale
 g=GARCH();dist=StudentsT();bc=g.backcast(x[1:]);vb=g.variance_bounds(x[1:])
 def obj(par,last=False):
  b,phi,w,alpha,pers,nu=par;u=x[1:]-b-phi*x[:-1]
  var=g.compute_variance(np.array([w,alpha,(1-alpha)*pers]),u,np.empty_like(u),bc,vb)
  if last:return var[-1]*scale**2,u[-1]*scale
  return -dist.loglikelihood(np.array([nu]),u,var)/len(u)
 fits=[minimize(obj,p,method='L-BFGS-B',bounds=[(-2,2),(-.995,.995),(1e-5,3),(1e-5,.999),(0,.999),(2.05,200)],options=dict(maxiter=600,maxls=60)) for p in ([0,.1,.05,.12,.94,6],[0,.4,.12,.55,.6,3],[0,0,.01,.85,.1,2.5])]
 d=min((a for a in fits if a.success and np.isfinite(a.fun)),key=lambda a:a.fun)
 v,e=obj(d.x,True)
 b,phi,w,alpha,pers,nu=d.x;beta=(1-alpha)*pers;b*=scale;w*=scale**2
 print('fit',start,ix[0],d.x.tolist(),scale,sum(a.success for a in fits),flush=True)
 P=[];C=[]
 for i in ix:
  r=L[i]-L[i-1]
  if i>ix[0]:
   v=w+alpha*e**2+beta*v;e=r-b-phi*(L[i-1]-L[i-2])
  z=np.random.default_rng(42+int(i)).standard_t(nu,(10,20000))*np.sqrt((nu-2)/nu)
  u,t,q,cum=v,e,r,0;M=[];B=[]
  for h in range(10):
   u=w+alpha*t**2+beta*u;t=np.sqrt(u)*z[h];q=b+phi*q+t;cum=cum+q
   if h<3:M.append(np.median(cum))
   else:B.append(np.searchsorted(np.sort(cum),cuts)/len(cum))
  P.append(M);C.append(B)
 return np.array(P),binprob(np.array(C))
if m in ['TFT','Patch']:
 from neural import train
def run():
 res=[];t=time.time()
 for i in range(0,len(o),20):
  ix=o[i:i+20]
  if m=='NG':out=ng(ix)
  elif m=='AR':out=archfit(ix)
  else:out=train(m,L,F,S,start,ix,cuts)
  for j,q in enumerate(out):
   assert np.isfinite(q).all()
   if j%2:assert q.min()>-1e-12 and np.max(abs(q.sum(-1)-1))<1e-10
  res.append(out);print('block',k,m,i,len(ix),round(time.time()-t,2),flush=True)
  if len(sys.argv)>3:return
 out=[np.concatenate(g) for g in zip(*res)]
 data={'o':o}
 for i,key in enumerate(['','_42','_2025','_grid']):
  if 2*i>=len(out):break
  data['point'+key]=S[o,None]*np.exp(out[2*i]/100);data['prob'+key]=out[2*i+1]
 np.savez_compressed(root/'runs'/f'{m}_{k}',**data)
run()
