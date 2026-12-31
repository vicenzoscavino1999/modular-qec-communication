"""Serial paired timings in batches. Timing excludes compilation, stimulus and detector formation."""
import json,time,gc,argparse
from time import perf_counter_ns as ns
import numpy as np
import simulate_W as w
import paired_T as p
CASES=[(31,31),(31,3),(15,3),(5,3)]
def benchmark(n,t,wait):
    m,circ,glob,conv,ix,_,decs=w.prepare(n,t)
    if wait:
        while True:
            path=w.ROOT/'width_counts.json'
            if path.exists() and len(json.loads(path.read_text())['cells'])==len(p.CELLS):break
            time.sleep(2)
        time.sleep(4)
    sd=w.seed(n,t)
    stim=circ.compile_sampler(seed=sd+4)
    bits=np.random.default_rng(sd+5)
    shuffle=np.random.default_rng(sd+6)
    pairs=w.settings(n)+[(0,0)]
    stats={k:[] for k in pairs}
    for it in range(23):
        a,ap,b,bp,syn,truth,_,_=p.shots(m,stim,bits,conv,ix,128)
        for i in shuffle.permutation(len(pairs)):
            L,W=pairs[i]
            if L==0:
                start=ns()
                pred=glob.decode_batch(syn)[:,0]
                end=ns()
            else:
                start=ns()
                pred,wire=w.decode(decs,L,W,a,ap,b,bp)
                end=ns()
                assert wire.shape[1]==(w.counts(n,t,L,W)[0]+7)//8
            assert len(pred)==128
            if it>=3: stats[L,W].append((end-start)/128000.)
    return dict(n=n,T=t,batch=128,seed=sd+4,repeats=20,warmup=3,
                rows=[dict(L=L,W=W,us=z,median=float(np.median(z)),p95=float(np.percentile(z,95)))
                      for (L,W),z in stats.items()])

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--wait',action='store_true')
    args=ap.parse_args()
    results=[]
    for n,t in CASES:
        results.append(benchmark(n,t,args.wait and not results))
        (w.ROOT/'width_times.json').write_text(json.dumps(results,separators=(',',':'))+'\n')
        print('timed',n,t,flush=True)
        gc.collect()
