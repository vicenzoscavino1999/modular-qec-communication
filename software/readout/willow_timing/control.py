"""Sensitivity check: separate timing of the four versions by 20 individual shots."""
from latency import (argparse, get_inputs, design, LATIN, SEED,
                     WARM, psutil, tr, Trial, np, json, sha, HERE)
import csv
GROUP=20
CHECK=[('Z',130),('X',250),('Z',13),('X',13),('Z',250),('X',130)]

def sample(b,T):
    f=tr.model(b,T)[1]
    tr.check_time(b,T,f)
    run=Trial(f,b,T)
    warm,ids,_=design(b,T)
    data,truth=get_inputs(b,T,f,np.r_[warm,ids])
    def vals(i):
        return tuple(x[i:i+1] for x in data)
    for j in range(WARM):
        run.paired(vals(j),LATIN[j%4].tolist(),truth[j])
    rng=np.random.default_rng([SEED,21,T,ord(b)])
    orders=LATIN[np.vstack([rng.permutation(4) for _ in range(len(ids)//(4*GROUP))]).ravel()]
    times=np.empty((len(ids),4,4),np.int64)
    for k,order in enumerate(orders.tolist()):
        # Same shot order in each group. Between two visits to the same shot
        # at least 19 other shots have been decoded individually.
        rows=range(k*GROUP,(k+1)*GROUP)
        inputs=[vals(i+WARM) for i in rows]
        out=[None]*4
        for c in order:
            out[c]=[run.cases[c](*args) for args in inputs]
        for j,i in enumerate(rows):
            for c in range(4):
                clocks,msg,(p,_,bad),_,_=out[c][j]
                assert int(p[0])==int(truth[i+WARM]) and not bad[0]
                assert np.array_equal(msg.data,out[0][j][1].data)
                times[i,c]=clocks
    print(b,T,'matched',len(ids),flush=True)
    return times,ids,orders

def analyze(path):
    with np.load(path,allow_pickle=False) as d:
        times,indices,orders=d['times'],d['ids'],d['orders']
        source=sha(HERE/'latency.py')
        assert source=='fbf297a5b9465d1f4c6c8af625dac1d02ba8da43f78a715e95dfcbb15e483680'
        recorded='9a3ecb16a7f82f393ce7dd12038625ee65ed856f13ab0b11fd2d202b19865918'
        assert str(d['sha'])==(recorded if path.name=='groups.npz' else source)
        assert [tuple(v) for v in json.loads(str(d['pairs']))]==CHECK
    assert np.all(times[:,:,:,:3]>0)
    rows=[]
    for i,(b,T) in enumerate(CHECK):
        assert np.array_equal(indices[i],design(b,T)[1])
        assert all((np.bincount(x,minlength=4)==25).all() for x in orders[i].T)
        post=times[i,:,:,1:3].sum(axis=2)
        for k,mode in [(0,'literal'),(2,'prepared')]:
            diff=post[:,k+1]-post[:,k]
            old_first=np.repeat(orders[i].argsort(axis=1)[:,k] < orders[i].argsort(axis=1)[:,k+1],GROUP)
            row=dict(basis=b,T=T,mode=mode,old_post_p50=np.median(post[:,k])/1000,
                     new_post_p50=np.median(post[:,k+1])/1000,delta_post=np.median(diff)/1000,
                     old_first=np.median(diff[old_first])/1000,new_first=np.median(diff[~old_first])/1000,
                     delta_sender=np.median(times[i,:,3,3]-times[i,:,2,3])/1000 if k==2 else '')
            rows.append(row)
            print(*row.values())
    with path.with_suffix('.csv').open('w',encoding='utf8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--measure',action='store_true')
    p.add_argument('--cpu',type=int,default=4)
    p.add_argument('--out',default='groups.npz')
    args=p.parse_args()
    assert HERE.joinpath(args.out).name==args.out and args.out.endswith('.npz')
    path=HERE/args.out
    if args.measure:
        if path.exists():raise FileExistsError('Choose a fresh name with --out')
        if args.cpu>=0:psutil.Process().cpu_affinity([args.cpu])
        tr.ex.frozen()
        times,ids,orders=map(np.stack,zip(*[sample(*k) for k in CHECK]))
        with path.open('xb') as fp:
            np.savez_compressed(fp,times=times,ids=ids,orders=orders,sha=sha(HERE/'latency.py'),pairs=json.dumps(CHECK))
    analyze(path)
