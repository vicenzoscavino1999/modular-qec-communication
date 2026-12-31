"""Independent replay of the archived full strip for T=n=31 and all window sizes."""
from pathlib import Path
import csv, sys, json
ROOT=Path(__file__).resolve().parent
SRC=ROOT.parents[2]/'readout'
sys.path.insert(0,str(SRC/'commitment'))
import commit
import numpy as np

def replay():
    with (SRC/'commitment'/'results.csv').open(encoding='utf8',newline='') as f:
        exp={int(x['h']):x for x in csv.DictReader(f) if int(x['n'])==31}
    # Redirect the archive's npz output into the experiment directory.
    commit.HERE=ROOT/'controls'
    (commit.HERE/'data').mkdir(exist_ok=True,parents=True)
    print(commit.simulate(31))
    with np.load(commit.HERE/'data'/'31.npz',allow_pickle=False) as f:
        meta=json.loads(str(f['meta']))
        ref=f['reference']
        truth=f['truth']
        assert len(ref)==100000
        for j,h in enumerate(commit.HS):
            row=exp[h]
            y=f['compact'][j]
            actual={k:meta['counts'][j][k] for k in ['early','late','total','raw_total','raw_late','raw_early']}
            actual.update(reference=sumdiff(ref,truth),errors=sumdiff(y,truth),packet_changed=int(f['packet_changed'][j].sum()),
                          changed=sumdiff(y,ref), raw_disagreements=sumdiff(y,f['raw'][j]),
                          blocks_with_residual=int(f['carry_nonzero'][j].sum()))
            assert all(v==int(row[k]) for k,v in actual.items()),actual
            print(h,actual, flush=True)
    print('PASS full strip, all four windows and raw controls.')

def sumdiff(x,y):
    return int(np.count_nonzero(x!=y))

if __name__=='__main__':
    replay()
