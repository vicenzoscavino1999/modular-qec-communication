"""Fixed-size paired window simulation. Run model.py and checks.py first."""
from model import ROOT, Memory, np, pt, DIGEST, cfg, HASH, pairs
from protocol import Experiment
import sys, json, argparse, time, hashlib
from concurrent.futures import ProcessPoolExecutor
OUT=ROOT/'results'

def group(indices):
    start=time.perf_counter()
    m=Memory()
    exp=Experiment(m)
    assert [r.count for r in exp.routes]==json.loads((ROOT/'checks.json').read_text())['budgets']
    for i in indices:
        seed=cfg['groups'][i]
        size=cfg['blocks_per_group']
        y=np.empty(size,dtype=np.uint8)
        arr=np.empty((len(pairs),5,size),dtype=np.uint8)
        h=hashlib.sha256()
        print('Start',i+1,'seed',seed,flush=True)
        end=0
        for j,shot in enumerate(m.sample(seed,size,cfg['batch'])):
            a,ap,b,bp,label=shot
            for field in shot:
                h.update(np.packbits(field,bitorder='little').tobytes())
            lo=end
            end+=len(label)
            y[lo:end]=label
            arr[:,:,lo:end]=exp.evaluate(a,ap,b,bp)
            if (j+1)%24==0 or end==size:
                print('Group',i+1,'paired',end,'elapsed',int(time.perf_counter()-start),flush=True)
        assert end==size and np.array_equal(arr[:,1],arr[:,2])
        assert not ((arr[:,1]!=arr[:,0]) & (arr[:,3]==0)).any()
        meta=dict(design=DIGEST,observations=h.hexdigest(),seed=seed,hidden=seed+1,blocks=size,
                  circuit=HASH,python=sys.version.split()[0],stim=pt.stim.__version__,pymatching=pt.pymatching.__version__,
                  scipy=pt.scipy.__version__,numpy=np.__version__,pairs=pairs)
        np.savez_compressed(OUT/f'paired_{i+1}.npz',meta=json.dumps(meta,sort_keys=True),truth=y,
                            single=arr[:,0],compact=arr[:,1],forwarded=arr[:,2],changed=arr[:,3],carry=arr[:,4])

if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--workers',type=int,default=2,choices=[1,2,3,4])
    n=arg.parse_args().workers
    assert len(cfg['groups'])*cfg['blocks_per_group']==cfg['total_blocks']==400000
    assert json.loads((ROOT/'control_reference.json').read_text())['single_errors']==[1054,444,359,345,382,185,147,198,84]
    assert json.loads((ROOT/'checks.json').read_text())['route_block_checks']==360
    assert len({s+k for s in cfg['groups'] for k in (0,1)})==8
    assert set(cfg['groups']).isdisjoint(json.loads((ROOT/'baseline'/'design.json').read_text())['seeds_stim'])
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=n) as pool:
        jobs=[pool.submit(group,list(range(i,4,n))) for i in range(n)]
        for job in jobs:job.result()
    print('All paired blocks completed',flush=True)
