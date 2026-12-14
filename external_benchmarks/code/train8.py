import sys,numpy as np
from models import fit_models
if __name__=='__main__':
 k=sys.argv[1]
 a=np.load('inputs/'+k+'.npz')
 x=a['price']
 results,choices=fit_models(dict(price=x,log_p=np.log(x),fut_target=a['future']),a['raw'],np.load('inputs/contracts_'+k+'.npz')['anchors'],a['o'],int(a['start']))
 for key,v in results.items():
  np.savez_compressed('runs/'+key+'_'+k,point=v['pred_short_123'],prob=v['probs_6bin'],o=a['o'])
