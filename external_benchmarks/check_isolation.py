"""Regression guards for the external-only source tree and optional training inputs."""
from pathlib import Path
import ast, hashlib, json,sys
import numpy as np
base=Path(__file__).resolve().parent
def code_check():
    sources=[base/'prepare.py',base/'trace.py',*base.glob('code/*.py'),*base.glob('代码工程/*.py')]
    allowed={'pathlib','numpy','pandas','scipy','sklearn','ngboost','arch','torch','models','neural','sys','time','warnings','dataclasses','types','concurrent','pool','run_frozen_benchmark_and_ablation','hashlib','json','zipfile','tempfile','shutil','ast'}
    for src in sources:
        txt=src.read_text()
        tree=ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node,(ast.ImportFrom,ast.Import)):
                names=[node.module] if isinstance(node,ast.ImportFrom) else [i.name for i in node.names]
                for name in names:
                    if name.split('.')[0] not in allowed:raise ValueError((src,name))
        for token in ['X_full_t1','X_t1_vif5','basis_exact','sig_ewma','z43_engine','paired_','Z45_x','Z45_p']:
            if token in txt:raise ValueError((src,token))
    print('PASS external training import and feature guards')
def inputs_check(folder):
    expected=json.loads((base/'inputs.json').read_text())
    for k,manifest in expected.items():
        d=dict(np.load(folder/(k+'.npz')))
        d.update(np.load(folder/f'contracts_{k}.npz'))
        if set(d)!={'price','dates','future','o','start','raw','columns','anchors'}:raise ValueError(k)
        for key,x in d.items():
            if x.dtype.kind=='f': x=np.where(np.isnan(x),np.nan,x)
            if hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()!=manifest[key]:raise ValueError((k,key))
        print(k,'PASS input allowlist and hashes')
if __name__=='__main__':
    code_check()
    if len(sys.argv)>1:inputs_check(Path(sys.argv[1]))
