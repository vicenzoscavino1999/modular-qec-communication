"""Paired validation, two widths. Run with Python 3.12 -B. All outputs in this directory."""
import paired_T as p
import numpy as np
from fractions import Fraction
from concurrent.futures import ProcessPoolExecutor,as_completed
from time import perf_counter,perf_counter_ns
import argparse,json,sys
from pathlib import Path
if not __debug__:raise RuntimeError("Assertions required")
ROOT=Path(__file__).resolve().parent
g=Fraction(1001,1000)
h=g*Fraction(11,5)
def w0(n,L):
    return next(w for w in range(L,n+1) if h**w>=n*g**L)
def wplus(n,L):
    return min(n,L+next(s for s in range(n+1) if h**s>=n))
def settings(n):
    return [(L,W) for L in range(2,min(n,9)+1) for W in sorted(
        set(range(L,min(n,9)+1)) | {n,w0(n,L),wplus(n,L)})]
def num(n,t):return 400000 if (n,t)==(31,3) else 50000
def seed(n,t):return 298170000+n*10000+t*10
def counts(n,t,L,W):
    return (L-1)*(t+1)+1,(n//2*(W-1)+L-1)*(t+1)

def prepare(n,t):
    # Reuse original verified circuit. Extend the local graph widths only here.
    m,circ,glob,conv,ix,D,decs=p.setup(n,t)
    full=decs[n][0]
    for W in sorted(set(w for _,w in settings(n))-set(decs)):
        st=p.c.Strip(m,full.edges,W)
        local=[p.sim.compact_local(st.local[side],st.ports) for side in (1,-1)]
        decs[W]=(st,local,len(st.local[1].vertices),len(st.ports))
    for W,(st,_,z,k) in decs.items():
        p.c.check_free_representatives(st)
        assert z==n//2*(W-1)*(t+1)
        assert all(st.local[side].vertices==full.local[side].vertices[:z] for side in (1,-1))
        assert k==(W-1)*(t+1) and st.ports==full.ports[:k]
    return m,circ,glob,conv,ix,D,decs

def finish(decs,L,up,dn,ap,bp):
    s,ds,_,k=decs[L]
    return p.close(up,dn,ap[:,:k],bp[:,:k],ds[2],k)

def decode(decs,L,W,a,ap,b,bp):
    _,ds,z,_=decs[W]
    # Only the first z local detector values and first k seam shares are inputs.
    up,dn=p.solve(ds,a[:,:z],b[:,:z],z)
    return finish(decs,L,up,dn,ap,bp)

def check(m,glob,ix,decs,shot):
    a,ap,b,bp,syn,truth,raw,hidden=shot
    words=np.unpackbits(raw,axis=1,count=len(m.rec_owners),bitorder='little')
    assert np.array_equal(truth,np.bitwise_xor.reduce(words[:,m.obs],axis=1)^hidden)
    records=[]
    for j in range(len(raw)):
        u,v=p.local_records(m,sum(1<<int(i) for i in np.flatnonzero(words[j])))
        assert u^v=={m.xy[i] for i in np.flatnonzero(syn[j])}
        records.append((u,v))
    for L,W in settings(m.n):
        large,_,z,_=decs[W]
        small,_,_,k=decs[L]
        assert (k+1,k+z)==counts(m.n,m.T,L,W)
        ref=p.window(large,small)
        y,wire=decode(decs,L,W,a,ap,b,bp)
        ys,ws=decode(decs,L,W,a[:,:z],ap[:,:k],b[:,:z],bp[:,:k])
        assert np.array_equal(y,ys) and np.array_equal(wire,ws)
        for j,(u,v) in enumerate(records):
            msg=ref.send(u)
            assert msg==(k+1,wire[j].tobytes()) and y[j]==ref.receive(v,msg)
    return len(raw)*len(settings(m.n))

def cell(spec):
    n,t=spec
    start=perf_counter()
    m,circ,glob,conv,ix,D,decs=prepare(n,t)
    sd=seed(n,t)
    sampler=circ.compile_sampler(seed=sd)
    gen=np.random.default_rng(sd+1)
    pilot=p.shots(m,circ.compile_sampler(seed=sd+2),np.random.default_rng(sd+3),conv,ix,6)
    checks=check(m,glob,ix,decs,pilot)
    N=num(n,t)
    pairs=settings(n)
    hist={u:np.zeros(16,dtype=np.int64) for u in pairs}
    for i in range(0,N,p.BLOCK):
        a,ap,b,bp,syn,truth,_,_=p.shots(m,sampler,gen,conv,ix,min(N-i,p.BLOCK))
        gl=glob.decode_batch(syn)[:,0]^truth
        sols={W:p.solve(ds,a[:,:z],b[:,:z],z) for W,(_,ds,z,_) in decs.items()}
        err={}
        for L,W in pairs:
            k=decs[L][3]
            assert counts(n,t,L,W)==(k+1,k+decs[W][2])
            q,buf=finish(decs,L,*sols[W],ap,bp)
            assert buf.shape==(len(q),(k+8)//8)
            err[L,W]=q^truth
        for L,W in pairs:
            code=8*err[L,L]+4*err[L,W]+2*err[L,n]+gl
            hist[L,W]+=np.bincount(code,minlength=16)
    assert all(sum(v)==N for v in hist.values())
    return dict(n=n,T=t,N=N,seed=sd,raw_A=D,checks=checks,seconds=round(perf_counter()-start,3),
                rows=[dict(L=L,W=W,hist=hist[L,W].tolist()) for L,W in pairs])

def run(workers):
    start=perf_counter()
    meta=dict(versions=[sys.version.split()[0],p.stim.__version__,np.__version__,p.pymatching.__version__,p.scipy.__version__],
              local=.001,link=.01,link_channel='depolarizing',coverage=1,block=p.BLOCK,
              hist_index='8*Frontier_error + 4*W_error + 2*fullPrefix_error + Global_error',
              design='all L<=9 and W=L..min(n,9), W0, Wplus, n. Main paired rule Wplus at L=3.',
              seed_offsets='0 sample, 1 input, 2/3 scalar check, 4/5 time, 6 timing order',
              fwer=.01,cp=.005,paired=.005,targets=[.01,.001])
    data=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[pool.submit(cell,x) for x in sorted(p.CELLS,key=lambda a:-num(*a)*a[0]**2*a[1])]
        for job in as_completed(jobs):
            x=job.result()
            data.append(x)
            data.sort(key=lambda r:(r['n'],r['T']))
            out=dict(meta=meta,cells=data,elapsed=round(perf_counter()-start,2))
            tmp=ROOT/'width_tmp.json'
            tmp.write_text(json.dumps(out,separators=(',',':'))+'\n',encoding='utf8')
            tmp.replace(ROOT/'width_counts.json')
            print(len(data),x['n'],x['T'],x['seconds'],flush=True)
    print('PASS',sum(r['N'] for r in data),'blocks',sum(r['checks'] for r in data),'checks',flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=5)
    run(ap.parse_args().workers)
