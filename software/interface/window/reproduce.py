"""Quick check from paired records, or reproduce the controls, sweep and direct projection."""
from pathlib import Path
import argparse, hashlib, sys, subprocess
import numpy as np
root=Path(__file__).resolve().parent
if not __debug__: raise RuntimeError('Enable assertions.')
def command(file,*args):
    subprocess.run([sys.executable,'-B','-u',file,*args],check=True,cwd=root)
def fingerprints():
    result=[]
    for i in range(1,5):
        h=hashlib.sha256()
        with np.load(root/'results'/f'paired_{i}.npz',allow_pickle=False) as z:
            for name in sorted(z.files):
                if name!='meta':
                    h.update(name.encode())
                    h.update(z[name].tobytes())
        result.append(h.hexdigest())
    return result
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--full',action='store_true',help='Replay the four groups in this extracted directory.')
    cli.add_argument('--workers',type=int,default=2,choices=[1,2])
    args=cli.parse_args()
    if args.full:
        hashes=fingerprints()
        command('model.py')
        command('checks.py')
        command('run.py','--workers',str(args.workers))
        assert fingerprints()==hashes
        command('direct.py','--workers',str(args.workers))
    command('analyse.py','--check')
