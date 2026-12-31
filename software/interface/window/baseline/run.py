"""Point A: run all four fixed seeds with the same paired blocks for every h."""
import argparse, hashlib, time, json
from concurrent.futures import ProcessPoolExecutor
from circuit import ROOT, np, sys, pt, HASH, commit, W, T, N
from window import Experiment

DESIGN=ROOT/'design.json'
SHA='739c396d22879e16df2fbda6263eda39d327614d0d265fb821136ee725569ff6'
cfg=json.loads(DESIGN.read_text(encoding='utf-8'))
assert hashlib.sha256(DESIGN.read_bytes()).hexdigest()==SHA
assert (cfg['n'],cfg['T'],cfg['W'],cfg['L'],cfg['circuit_sha256'])==(N,T,W,W,HASH)
assert tuple(cfg['all_h'])==commit.HS and cfg['block_size']==pt.BLOCK
assert cfg['n_blocks']==4*cfg['blocks_per_seed']==200000
assert len(set(cfg['seeds_stim']+cfg['seeds_input']))==8
OUT=ROOT/'results'
CHECK=ROOT/'controls'/'sparse.json'

def run_group(indices):
    start=time.perf_counter()
    exp=Experiment()
    o=exp.o
    assert [p.count for p in exp.plans]==json.loads(CHECK.read_text())['windows']
    for ix in indices:
        s=cfg['seeds_stim'][ix]
        assert cfg['seeds_input'][ix]==s+1
        print('Starting group',ix+1,'seed',s,flush=True)
        tapes=o.tapes(s)
        n=cfg['blocks_per_seed']
        truth=np.zeros(n,dtype=np.uint8)
        ref=np.zeros_like(truth)
        rows=np.zeros((4,4,n),dtype=np.uint8)
        digest=hashlib.sha256()
        for j in range(0,n,pt.BLOCK):
            stop=min(j+pt.BLOCK,n)
            a,ap,b,bp,y=o.sample(tapes,stop-j)
            for vals in (a,ap,b,bp,y):
                digest.update(np.packbits(vals,bitorder='little').tobytes())
            truth[j:stop]=y
            r,flags=exp.evaluate(a,ap,b,bp)
            ref[j:stop]=r
            rows[:,:,j:stop]=np.asarray(flags,dtype=np.uint8)
            if stop%16384==0 or stop==n:
                print('Group',ix+1,stop,'paired blocks, elapsed (s)',round(time.perf_counter()-start,1),flush=True)
        del tapes
        assert np.array_equal(rows[:,0],rows[:,1])
        assert np.all((rows[:,0]==ref) | (rows[:,2]==1))
        meta=dict(protocol=SHA,stim=pt.stim.__version__,numpy=np.__version__,pymatching=pt.pymatching.__version__,
                  python=sys.version.split()[0],scipy=pt.scipy.__version__,circuit=HASH,seed=s,
                  input_seed=s+1,blocks=n,batch=pt.BLOCK,observations_and_truth=digest.hexdigest(),
                  bits=[p.count for p in exp.plans])
        np.savez_compressed(OUT/f'paired_{ix+1}.npz',meta=json.dumps(meta,sort_keys=True),truth=truth,
                            ref=ref,compact=rows[:,0],forwarded=rows[:,1],packet_changed=rows[:,2],
                            residual=rows[:,3])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2,choices=(1,2))
    k=parser.parse_args().workers
    assert CHECK.is_file()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=k) as pool:
        jobs=[pool.submit(run_group,list(range(i,4,k))) for i in range(k)]
        for job in jobs:
            job.result()
    print("All 200,000 paired blocks completed.",flush=True)
