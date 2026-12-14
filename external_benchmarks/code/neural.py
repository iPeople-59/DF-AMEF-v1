import torch as t,numpy as np
from torch import nn
from torch.nn import functional as f
from scipy.special import stdtr
t.set_num_threads(1)
t.use_deterministic_algorithms(True)
D=16;W=32
Q=np.array([.01,.025,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.975,.99])
class Patch(nn.Module):
 def __init__(self):
  super().__init__()
  self.proj=nn.Linear(8,D);self.pos=nn.Parameter(t.randn(7,D)*.02)
  self.enc=nn.TransformerEncoderLayer(D,2,32,.1,'gelu',batch_first=True,norm_first=True)
  self.out=nn.Sequential(nn.LayerNorm(D),nn.Flatten(),nn.Linear(7*D,30))
 def forward(self,x):
  a=self.out(self.enc(self.proj(x.unfold(-1,8,4))+self.pos)).view(-1,10,3)
  return t.distributions.StudentT(2.05+f.softplus(a[:,:,2]),a[:,:,0],.02+f.softplus(a[:,:,1]))
class Gate(nn.Module):
 def __init__(self):
  super().__init__();self.g=nn.Sequential(nn.Linear(D,2*D),nn.GLU());self.norm=nn.LayerNorm(D)
 def forward(self,x,skip):return self.norm(skip+self.g(x))
class GRN(nn.Module):
 def __init__(self):
  super().__init__();self.ff=nn.Sequential(nn.Linear(D,D),nn.ELU(),nn.Linear(D,D));self.add=Gate()
 def forward(self,x):return self.add(self.ff(x),x)
class TFT(nn.Module):
 def __init__(self):
  super().__init__()
  self.value=nn.Parameter(t.randn(5,D)*.2);self.offset=nn.Parameter(t.randn(5,D)*.2)
  self.weights=nn.Sequential(nn.Linear(5,D),GRN(),nn.Linear(D,5),nn.Softmax(-1))
  self.transform=GRN();self.future=nn.Embedding(10,D)
  self.enc=nn.LSTM(D,D,batch_first=True);self.dec=nn.LSTM(D,D,batch_first=True)
  self.local=Gate();self.enrich=GRN();self.att=nn.MultiheadAttention(D,1,.1,batch_first=True)
  self.gate=Gate();self.post=GRN();self.final=Gate();self.out=nn.Linear(D,len(Q))
 def forward(self,x):
  v=self.transform(self.offset+self.value*x.unsqueeze(-1))
  h=(self.weights(x).unsqueeze(-1)*v).sum(2)
  u=self.future(t.arange(10)).expand(len(x),-1,-1)
  a,state=self.enc(h);b,_=self.dec(u,state)
  y=self.local(t.cat([a,b],1),t.cat([h,u],1));z=self.enrich(y)
  att=self.att(z[:,W:],z,z,attn_mask=t.ones(10,W+10,dtype=t.bool).triu(W+1),need_weights=False)[0]
  return self.out(self.final(self.post(self.gate(att,z[:,W:])),y[:,W:]))
def inv(q,levels,cuts):
 # linear interpolation; extrapolate using the two outer quantiles and truncate to unit interval
 out=[]
 for row in q.reshape(-1,len(levels)):
  r=np.maximum.accumulate(row+np.arange(len(row))*1e-8)
  j=np.searchsorted(r,cuts).clip(1,len(r)-1)
  out.append(np.clip(levels[j-1]+(cuts-r[j-1])*(levels[j]-levels[j-1])/(r[j]-r[j-1]),0,1))
 return np.diff(np.reshape(out,(len(q),7,5)),axis=2,prepend=0,append=1)
def train(m,L,F,S,start,ix,cuts):
 tr=np.arange(start+W,ix[0]-10+1);ids=np.r_[tr,ix]
 window=ids[:,None]+np.arange(1-W,1)
 hist=L[window];vol=np.diff(hist,axis=1).std(1).clip(.15)
 scale=vol[:,None]*np.sqrt(np.arange(1,11))
 y=t.Tensor((L[tr[:,None]+np.arange(1,11)]-L[tr,None])/scale[:len(tr)])
 if m=='Patch':
  x=t.Tensor((hist-hist[:,-1:])/vol[:,None,None].reshape(-1,1))
 else:
  lf=100*np.log(F)
  B=np.column_stack([np.diff(L,prepend=L[0]),np.diff(lf,prepend=lf[0]),lf-L,L-np.roll(L,3),lf-np.roll(lf,3)])
  B=B.copy();B[:start+3]=0
  ref=B[start+3:ix[0]+1];assert np.isfinite(ref).all()
  x=t.Tensor(((B[window]-ref.mean(0))/ref.std(0).clip(.01)).clip(-6,6))
 assert t.isfinite(x).all() and t.isfinite(y).all()
 print('fit',tr[0],tr[-1],tr[-1]+10,ix[0],flush=True)
 points=[];probs=[];sparse=[]
 for seed in [42,2025]:
  t.manual_seed(seed)
  net=Patch() if m=='Patch' else TFT()
  opt=t.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
  for epoch in range(14):
   for j in t.randperm(len(tr)).split(96):
    opt.zero_grad();d=net(x[j])
    if m=='Patch':loss=-d.log_prob(y[j]).mean()
    else:
     e=y[j,:,None]-d;loss=(e*(t.Tensor(Q)-(e<0).float())).mean()
    assert t.isfinite(loss)
    loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
  net.eval()
  with t.no_grad():
   d=net(x[len(tr):]);sc=scale[len(tr):]
   if m=='Patch':
    mu=d.loc.numpy()*sc;sd=d.scale.numpy()*sc
    c=stdtr(d.df.numpy()[:,3:,None],(cuts-mu[:,3:,None])/sd[:,3:,None])
    probs.append(np.diff(c,axis=-1,prepend=0,append=1));points.append(mu[:,:3])
   else:
    q=np.sort(d.numpy(),axis=2)*sc[:,:,None]
    points.append(q[:,:3,7]);probs.append(inv(q[:,3:],Q,cuts))
    sel=[0,3,5,7,9,11,14];sparse.append(inv(q[:,3:,sel],Q[sel],cuts))
 res=[np.mean(points,0),np.mean(probs,0),points[0],probs[0],points[1],probs[1]]
 if sparse:res.extend([res[0],np.mean(sparse,0)])
 return res
