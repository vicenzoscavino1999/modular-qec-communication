"""Paired circuit test, independent data from the manuscript. Python 3.12, run with -B.
Run paired_T.py then paired_T.py --timing and analyse_T.py. No device access.
"""
import os,sys,math,hashlib,json,argparse
from pathlib import Path
from time import perf_counter, perf_counter_ns
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode=True
if not __debug__: raise RuntimeError('Do not use -O')
from check_all_T import c,window,local_records
HERE=Path(__file__).resolve().parent
base=HERE.parent/'circuit'
assert hashlib.sha256((base/'sim_certified_point.py').read_bytes()).hexdigest()=='bf341dd78cdecee65f1e59925c9180f15135b779871def0ad0a4ca96e08aa077'
sys.path.insert(0,str(base))
import sim_certified_point as sim
import stim,numpy as np,pymatching,scipy
assert c.Memory is sim.Memory
NVALS=(5,7,9,11,15,21,31)
CELLS=[(n,t) for n in NVALS for t in sorted({1,3,math.ceil(math.log(n)),n})]
assert len(CELLS)==25
RATES=(.001,.01)
N=50_000
BLOCK=1024
SEED=923457000
FAMILY=.01
TARGETS=(.01,.001)
def widths(n): return sorted(set(range(2,min(9,n)+1))|{n})

def edges_from_dem(m,circ):
    # Avoid one arbitrary-precision bit string per edge at n=31.
    pr={}
    graph=circ.detector_error_model(decompose_errors=False,approximate_disjoint_errors=False)
    for ins in graph.flattened():
        if ins.type!='error':continue
        pts=[];flip=False
        for x in ins.targets_copy():
            if x.is_logical_observable_id():
                assert x.val==0
                flip=not flip
            else:
                assert x.is_relative_detector_id()
                pts.append(m.xy[x.val])
        if len(pts)==1:
            x,y,t=pts[0]
            assert x==(1 if flip else m.n-1)
            pts.append((0 if flip else m.n,y,t))
        else:
            assert len(pts)==2 and not flip
        e=tuple(sorted(pts))
        p,=ins.args_copy()
        pr[e]=p+(1-2*p)*pr.get(e,0.)
    if m.n<=9:
        _,old,_,_=c.inspect(m)
        assert set(pr)==old.keys()
    return pr

def layout(m,st):
    # A measurement-to-detector converter: a bare measurement vector and the
    # physical incidences with reference subtraction disabled. No extra noise.
    obj=stim.Circuit()
    nr=len(m.rec_owners)
    obj.append('M',range(nr))
    keys={v:i for i,v in enumerate(m.xy)}
    groups=[(1,st.local[1].vertices),(1,st.ports),(0,st.local[-1].vertices),(0,st.ports)]
    for owner,vs in groups:
        for v in vs:
            recs=m.checks[keys[v]]
            used=[r for r in recs if m.rec_owners[r]==owner]
            assert used and (v[1]==st.k or len(recs)==len(used))
            obj.append('DETECTOR',[stim.target_rec(r-nr) for r in used])
    obj.append('OBSERVABLE_INCLUDE',[stim.target_rec(r-nr) for r in m.obs],0)
    ix=[np.array([keys[v] for v in vs]) for _,vs in groups]
    assert sorted(np.concatenate(ix[:3]))==list(range(len(m.xy)))
    return obj.compile_m2d_converter(skip_reference_sample=True),ix

def setup(n,T):
    m=c.Memory(n,T)
    circ=sim.target_circuit(m,'depolarizing')
    pr=edges_from_dem(m,circ)
    order=sorted(pr)
    labels=[[0] if e[0][0]==0 else [] for e in order]
    w=np.array([math.log1p(-pr[e])-math.log(pr[e]) for e in order])
    glob=sim.matrices(order,m.xy,labels,w)
    full=c.Strip(m,order,n)
    c.check_free_representatives(full)
    conv,ix=layout(m,full)
    raw_a=sum(m.rec_owners[r] for (t,typ,x,y),rs in m.meas.items() if typ=='Z' for r in rs)
    raw_a+=sum(m.rec_owners[r] for r in m.final.values())
    decs={}
    for L in widths(n):
        st=full if L==n else c.Strip(m,order,L)
        for side in (1,-1):
            assert st.local[side].vertices==full.local[side].vertices[:len(st.local[side].vertices)]
        assert st.ports==full.ports[:len(st.ports)]
        local=[sim.compact_local(st.local[side],st.ports if side else []) for side in (1,-1,0)]
        assert len(st.ports)==(L-1)*(T+1)
        decs[L]=(st,local,len(st.local[1].vertices),len(st.ports))
    return m,circ,glob,conv,ix,raw_a,decs

def shots(m,sampler,gen,conv,ix,num):
    raw=sampler.sample(num,bit_packed=True)
    hidden=gen.integers(0,2,num,dtype=np.uint8)
    for q in m.row:
        r=m.final[q]
        raw[:,r//8]^=hidden<<(r%8)
    det,obs=conv.convert(measurements=raw,separate_observables=True)
    a,ap,b,bp=np.split(det.view(np.uint8),np.cumsum([len(x) for x in ix[:3]]),axis=1)
    actual=obs[:,0].astype(np.uint8)^hidden
    syn=np.empty((num,len(m.xy)),dtype=np.uint8)
    syn[:,ix[0]]=a
    syn[:,ix[1]]=ap^bp
    syn[:,ix[2]]=b
    return a,ap,b,bp,syn,actual,raw,hidden

def solve(local,a,b,lim):
    return (local[0].decode_batch(np.ascontiguousarray(a[:,:lim])),
            local[1].decode_batch(np.ascontiguousarray(b[:,:lim])))

def close(up,down,ap,bp,seam,k):
    packet=np.empty((len(up),k+1),dtype=np.uint8)
    packet[:,:k]=ap[:,:k]^up[:,:k]
    packet[:,k]=up[:,-1]
    # Round-trip exactly k+1 useful bits, padding excluded.
    wire=np.packbits(packet,axis=1,bitorder='little')
    received=np.unpackbits(wire,count=k+1,axis=1,bitorder='little')
    req=received[:,:k]^bp[:,:k]^down[:,:k]
    return received[:,k]^down[:,-1]^seam.decode_batch(req)[:,0],wire

def unit(m,glob,ix,decs,example):
    a,ap,b,bp,syn,truth,raw,hidden=example
    words=np.unpackbits(raw,axis=1,count=len(m.rec_owners),bitorder='little')
    assert np.array_equal(truth,np.bitwise_xor.reduce(words[:,m.obs],axis=1)^hidden)
    full,df,z,k=decs[m.n]
    fa,fb=solve(df,a,b,z)
    gp=glob.decode_batch(syn)[:,0]
    singles=[]
    for j in range(len(raw)):
        w=sum(1<<int(i) for i in np.flatnonzero(words[j]))
        u,v=local_records(m,w)
        singles.append((u,v))
        assert u^v=={m.xy[i] for i in np.flatnonzero(syn[j])}
        assert gp[j]==glob.decode(syn[j])[0]
        for group,side,idx in [(a,u,0),(ap,u,1),(b,v,2),(bp,v,3)]:
            assert np.array_equal(group[j],[m.xy[i] in side for i in ix[idx]])
    for L,(st,ds,z,k) in decs.items():
        up,dn=solve(ds,a,b,z)
        results=[]
        for ref,A,B in ((st,up,dn),(window(full,st),fa,fb)):
            y,wire=close(A,B,ap,bp,ds[2],k)
            for j in range(len(raw)):
                u,v=singles[j]
                msg=ref.send(u)
                assert msg==((L-1)*(m.T+1)+1,wire[j].tobytes())
                assert y[j]==ref.receive(v,msg)
            results.append(y)
        if L==m.n:assert np.array_equal(*results)
    return 2*len(raw)*len(decs)

def task(args):
    n,T,total=args
    t0=perf_counter()
    m,circ,glob,conv,ix,raw_a,decs=setup(n,T)
    seed=SEED+n*10000+T*10
    sample=lambda sd:circ.compile_sampler(seed=sd)
    pilot=shots(m,sample(seed+2),np.random.default_rng(seed+3),conv,ix,6)
    checks=unit(m,glob,ix,decs,pilot)
    pre=perf_counter()-t0
    sampler=sample(seed)
    gen=np.random.default_rng(seed+1)
    hist={L:np.zeros(8,dtype=np.int64) for L in decs}
    full,df,lim,_=decs[n]
    for start in range(0,total,BLOCK):
        a,ap,b,bp,syn,truth,_,_=shots(m,sampler,gen,conv,ix,min(total-start,BLOCK))
        g=glob.decode_batch(syn)[:,0]^truth
        fa,fb=solve(df,a,b,lim)
        for L,(st,ds,z,k) in decs.items():
            assert k+1==(L-1)*(T+1)+1
            up,down=solve(ds,a,b,z) if L<n else (fa,fb)
            old,_=close(up,down,ap,bp,ds[2],k)
            new,_=close(fa,fb,ap,bp,ds[2],k)
            if L==n: assert np.array_equal(old,new)
            code=4*(old^truth)+2*(new^truth)+g
            hist[L]+=np.bincount(code,minlength=8)
    assert all(sum(h)==total for h in hist.values())
    return dict(n=n,T=T,shots=total,seed=seed,global_raw_A=raw_a,checks=checks,
                setup_s=round(pre,3),total_s=round(perf_counter()-t0,3),
                counts={str(L):v.tolist() for L,v in hist.items()})

def batch(workers):
    t0=perf_counter()
    meta=dict(cells=CELLS,shots_per_cell=N,block=BLOCK,seed_base=SEED,
              channel="local depolarizing, measurement/reset flips, depolarizing Bell",
              rates=RATES,coverage=1,primary_L=3,targets=TARGETS,independent_fwer=FAMILY,
              seed_offsets="0 raw, 1 hidden, 2/3 test, 4/5 timing",
              widths="2 through min(9,n), plus n",counts_index="4*old_error+2*new_error+global_error",
              versions=[sys.version.split()[0],stim.__version__,np.__version__,pymatching.__version__,scipy.__version__])
    data=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        todo=[pool.submit(task,(n,t,N)) for n,t in sorted(CELLS,key=lambda j:-j[0]**2*j[1])]
        for f in as_completed(todo):
            item=f.result()
            data.append(item)
            print(len(data),item['n'],item['T'],item['total_s'],'s',flush=True)
            data.sort(key=lambda r:(r['n'],r['T']))
            payload=dict(meta=meta,results=data,wall_s=round(perf_counter()-t0,2))
            tmp=HERE/'paired_tmp.json'
            tmp.write_text(json.dumps(payload,indent=1)+'\n',encoding='utf8')
            tmp.replace(HERE/'paired_counts.json')
    print('PASS',sum(x['shots'] for x in data),'shots',sum(x['checks'] for x in data),'packet checks',flush=True)

def timing_cell(n,T,wait=False):
    m,circ,glob,conv,ix,raw_a,decs=setup(n,T)
    seed=SEED+n*10000+T*10
    sampler=circ.compile_sampler(seed=seed+4)
    gen=np.random.default_rng(seed+5)
    full,df,limit,_=decs[n]
    methods=[('Global',n)]
    for L in widths(n):
        methods.extend([('Frontier',L),('Prefix',L)])
    if wait:
        from time import sleep
        while len(json.loads((HERE/'paired_counts.json').read_text())['results'])!=len(CELLS):
            sleep(2)
        sleep(2)
    times={key:[] for key in methods}
    order=np.random.default_rng(seed+6)
    for repeat in range(17):
        a,ap,b,bp,syn,_,_,_=shots(m,sampler,gen,conv,ix,128)
        full_pred=[]
        for j in order.permutation(len(methods)):
            key,L=methods[j]
            st,ds,z,k=decs[L]
            local,lim=(ds,z) if key=='Frontier' else (df,limit)
            start=perf_counter_ns()
            if key=='Global':
                pred=glob.decode_batch(syn)[:,0]
                mid=start
            else:
                up,dn=solve(local,a,b,lim)
                mid=perf_counter_ns()
                pred,_=close(up,dn,ap,bp,ds[2],k)
            stop=perf_counter_ns()
            if L==n and key!='Global':full_pred.append(pred)
            if repeat>=2:times[key,L].append([(mid-start)/128000,(stop-start)/128000])
        assert np.array_equal(*full_pred)
    return dict(n=n,T=T,batch=128,repeats=15,seed=seed+4,
         times=[dict(method=key,L=L,half_us=float(np.median(arr,axis=0)[0]) if key!='Global' else None,
                     median_us=float(np.median(arr,axis=0)[1]),p95_us=float(np.percentile(arr,95,axis=0)[1]),
                     raw_us=arr) for (key,L),arr in times.items()])

def timing(wait=False):
    import gc
    rows=[]
    for n,T in sorted(CELLS,key=lambda a:-a[0]**2*a[1]):
        result=timing_cell(n,T,wait)
        rows.append(result)
        (HERE/'timings.json').write_text(json.dumps(rows,separators=(',',':'))+'\n',encoding='utf8')
        print(len(rows),n,T,'timed',flush=True)
        wait=False
        gc.collect()

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--timing',action='store_true')
    options=parser.parse_args()
    if options.timing:timing()
    else:batch(options.workers)
