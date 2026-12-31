"""Recalculate point A from included outcomes or replay the paired simulations."""
from pathlib import Path
from subprocess import run
import sys, argparse, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parent
if not __debug__: raise RuntimeError('Do not disable assertions.')

def execute(*args):
    run([sys.executable,'-B','-u',*args],cwd=ROOT,check=True)

def observations():
    hashes=[]
    for name in sorted((ROOT/'results').glob('paired_*.npz')):
        with np.load(name,allow_pickle=False) as z:
            h=hashlib.sha256()
            for field in sorted(z.files):
                if field!='meta':
                    h.update(field.encode())
                    h.update(z[field].tobytes())
            hashes.append(h.hexdigest())
    assert len(hashes)==4
    return hashes

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--full',action='store_true',help='Regenerate the four production batches in this directory')
    ap.add_argument('--controls',action='store_true',help='Replay original full-width and 3072-bit benchmarks first')
    args=ap.parse_args()
    if args.controls:
        execute(str(ROOT.parents[2]/'readout'/'forward.py'))
        execute('control31.py')
    if args.full:
        old=observations()
        execute('checks.py','--sparse')
        execute('run.py')
        assert observations()==old
    from analyse import analyze, render
    result=analyze()
    for name,s in render(result).items():
        assert (ROOT/'results'/name).read_text(encoding='utf-8')==s
    tests=json.loads((ROOT/'controls'/'sparse.json').read_text(encoding='utf-8'))
    assert tests['windows']==result['meta'][0]['bits']
    assert tests['prefix_differences']==0 and tests['window_chain_tests']==256
    print('h    errors     risk %  simultaneous interval %   decision changes')
    for row in result['rows']:
        print(f"{row['h']}   {row['errors']:6d}    {100*row['risk']:.4f}  "
              f"[{100*row['risk_lo']:.4f}, {100*row['risk_hi']:.4f}]   {row.get('changed_decisions','-')}")
    print('PASS: all four paired batches, 200,000 blocks, nine simultaneous intervals.')
