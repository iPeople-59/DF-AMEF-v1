"""Run the external study without reading any forecast as a training input."""
from pathlib import Path
import os,sys,subprocess,shutil,argparse,importlib.metadata as meta
from prepare import prepare
from check_isolation import code_check,inputs_check
from compare import compare,MARKETS
base=Path(__file__).resolve().parent
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('raw',type=Path)
    parser.add_argument('work',type=Path,help='New empty working directory outside Git')
    parser.add_argument('--smoke',action='store_true',help='Train on first LZ block only, then stop')
    args=parser.parse_args()
    for item in (base/'requirements.txt').read_text().splitlines():
        pkg,ver=item.split('==')
        if meta.version(pkg)!=ver:raise RuntimeError('Requires '+item)
    work=args.work.resolve()
    if work.is_relative_to(base.parent):raise ValueError('Choose a private work path outside Git')
    work.mkdir(parents=True,exist_ok=False)
    for name in ('code','代码工程'):
        shutil.copytree(base/name,work/name,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ('runs','logs'):(work/name).mkdir()
    code_check()
    prepare(args.archive,args.raw,work/'inputs')
    inputs_check(work/"inputs")
    if args.smoke:
        import numpy as np
        path=work/'inputs/LZ.npz'
        a=dict(np.load(path))
        a['o']=a['o'][:20]
        np.savez_compressed(path,**a)
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1',PYTHONNOUSERSITE='1')
    for k in MARKETS[:1] if args.smoke else MARKETS:
        for m in ['AR','NG','Patch','TFT','eight']:
            print(k,m,flush=True)
            cmd=['code/train8.py',k] if m=='eight' else ['code/fit.py',k,m]
            with (work/'logs'/f'{m}_{k}').open('w') as log:
                subprocess.run([sys.executable,'-B',*cmd],env=env,cwd=work,stdout=log,stderr=subprocess.STDOUT,check=True)
    if args.smoke:
        if len(list((work/'runs').glob('*.npz')))!=12:raise RuntimeError('Incomplete smoke test')
        print('First-block training PASS. No test scores computed.')
    else:compare(args.archive,work)
if __name__=='__main__': main()
