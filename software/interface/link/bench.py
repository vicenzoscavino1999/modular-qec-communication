"""B+ measurements. A and B have separate inputs, one physical CPU each.
Payloads, complete packets and decisions are checked outside each timed stream."""
from pathlib import Path
import os,sys,json,hashlib,argparse,gc,time,multiprocessing as mp
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'base'))
import latency as old
from latency import np,psutil,sha
CONF=json.loads((D/'design.json').read_text())
WARM=288
N=12000
TYPES=('compact','fold','raw','single')
EARLY=np.array([186,187,285,0])
LATE=np.array([7,126,126,193])
DATA={'development':'010f0c8797ff9cc692b4af6ee1b7cb220895b314f6a8ffefbb3f5dc1ae5a640b',
      'heldout':'00e1d9f8ee32338dd8dc79cb93dfa15bcd64d22a623fa79ff6f2347c18b8438b'}
if not __debug__:raise RuntimeError('Assertions required')

def pack(x):
    return np.packbits(x,bitorder='little',axis=1)
def bits(x,n):
    return np.unpackbits(x,bitorder='little',count=n,axis=1)
def table(tail,verify=False):
    x=np.zeros((7261,120),np.uint8)
    x[1:121]=np.eye(120,dtype=np.uint8)
    q=121
    for j in range(1,120):
        for i in range(j):
            assert q==121+j*(j-1)//2+i
            x[q,i]=x[q,j]=1
            q+=1
    assert q==7261
    y=tail.decode_batch(x)
    if verify:
        ref=np.stack([tail._matching_graph.decode(np.flatnonzero(r).astype(np.uint64))[0] for r in x])
        assert np.array_equal(y,ref) and y.shape==(7261,7)
    return pack(y).ravel()

def ids():
    a=np.arange(12288).reshape(4,-1)
    return np.r_[a[:,:72].ravel(),a[:,72:].ravel()]

def expected(name):
    with np.load(D/(name+'.npz'),allow_pickle=False) as f:
        fields=['9_extended','9_raw','9_full','9_pkt','9_win','9_ref','truth']
        d={k:f[k][ids()] for k in fields}
        dest=f['dest']
        assert np.array_equal(np.unique(dest),dest)
        tail=old.graph(f,'9tail')
        lut=table(tail,True)
    pre=bits(d['9_extended'],285)
    res=bits(d['9_raw'],126)
    res[:,dest]^=pre[:,186:-1]
    x=np.ascontiguousarray(res[:,:120])
    n=x.sum(axis=1).astype(int)
    ans=tail.decode_batch(x)
    for j in np.flatnonzero(n<=2):
        ix=np.flatnonzero(x[j])
        pos=0 if not len(ix) else 1+ix[0] if len(ix)==1 else 121+ix[1]*(ix[1]-1)//2+ix[0]
        assert int(lut[pos])==int(np.packbits(ans[j],bitorder='little')[0])
    ans[:,:6]^=res[:,120:]
    ans[:,6]^=pre[:,-1]
    pkt=d['9_pkt']
    assert np.array_equal(ans[:,:6],pkt[:,31:192:32]) and np.array_equal(ans[:,6],pkt[:,-1])
    assert np.array_equal(pre[:,:186],pkt[:,:192].reshape(-1,6,32)[:,:,:31].reshape(-1,186))
    folded=pack(np.column_stack((pre[:,:186],pre[:,-1])))
    assert folded.shape[1]==24 and pack(res).shape[1]==16
    wires=[(pack(pre[:,:186]),pack(ans)),(folded,pack(res)),(d['9_extended'],d['9_raw']),(None,d['9_full'])]
    print('PASS 7261 table entries, folded residuals, frames and expected messages.',flush=True)
    print(name,'last-plane weights 0..',np.bincount(n[WARM:]),'hits',int((n[WARM:]<=2).sum()),
          'window errors',int((d['truth'][WARM:]!=d['9_win'][WARM:]).sum()),
          'single disagreements',int((d['9_win'][WARM:]!=d['9_ref'][WARM:]).sum()),flush=True)
    return wires,d,n

def commands(stage):
    # (route, Mbit/s, period in microseconds, progressive gates, table, replicate)
    minimal=[(k,1000,31,1,1,0) for k in range(4)]+[(k,10,0,0,1,0) for k in (0,1)]
    if stage=='dev':return minimal+[(0,1000,31,1,0,0),(1,1000,31,1,0,0)]
    primary=[(k,u,31,1,1,i) for u in (10,1000) for k in range(4) for i in range(3)]
    unloaded=[(k,u,0,1,1,i) for u in (10,1000) for k in range(4) for i in range(2)]
    checks=[(k,1000,31,0,1,i) for k in (0,1) for i in range(2)]
    checks+=[(k,1000,p,1,0,i) for k in (0,1) for p in (31,0) for i in range(2)]
    return primary+unloaded+checks

def order(case,seed):
    k,u,p,early,use,rep=case
    rng=np.random.default_rng([seed,u,p,rep])
    return rng.permutation(N).astype(np.int32)

def arrays(shared,n):
    slots,checks,stamps,timer=shared
    return (np.frombuffer(slots,np.uint8,count=n*192).reshape(n,192),
            np.frombuffer(checks,np.uint8,count=n*194).reshape(n,194),
            np.frombuffer(stamps,np.int64,count=2*n*12).reshape(2,n,12),timer)

def runner(side,cpus,part,cases,shared,sync,seed):
    import engine
    psutil.Process().cpu_affinity([cpus[side]])
    who='b' if side else 'a'
    with np.load(D/(part+'.npz'),allow_pickle=False) as f:
        az,af=(np.ascontiguousarray(f[who+field][ids()]) for field in ('z','f'))
        mask=f['mask'+who.upper()]
        dest=f['dest'].astype(np.int64)
        graphs={k:old.graph(f,'9'+k) for k in (('bot','seam','tail') if side else ('pre','top','tail'))}
        lut=table(graphs['tail'])
    fns={k:v._matching_graph.decode for k,v in graphs.items()}
    gc.collect()
    gc.disable()
    slots,check,trace,timer=arrays(shared,N)
    for c in cases:
        k,u,p,prog,lut_on,_=c
        funcs=(fns['bot' if side else 'top' if k==3 else 'pre'],fns['tail'],fns.get('seam'))
        for warm in (True,False):
            s=slice(None,WARM) if warm else slice(WARM,None)
            perm=np.arange(WARM,dtype=np.int32) if warm else order(c,seed)
            n=len(perm)
            args=(az[s],af[s],mask,dest,lut,slots[:n],trace[side,:n],check[:n],perm)
            sync.wait(timeout=90)
            if not side:
                slots[:n]=0
                timer.value=engine.clock()+20031000
            sync.wait(timeout=90)
            t0=timer.value
            assert t0>engine.clock()+30000
            engine.loop(n,side,k,u,prog,lut_on,p*1000,t0,funcs,args)
            sync.wait(timeout=90)
            sync.wait(timeout=90)

def verify(case,seed,arr,ref,observe=True):
    k,u,p,prog,lut_on,_=case
    slots,check,tr,_=arr
    wires,d,weight=ref
    ix=order(case,seed)+WARM
    for off,wire in zip((0,64),wires[k]):
        if wire is None:continue
        assert np.array_equal(slots[:,off:off+4].copy().view('<u4').ravel(),np.arange(1,N+1))
        assert np.array_equal(slots[:,off+4:off+4+wire.shape[1]],wire[ix]),(case,'wire',off)
    pkt=bits(d['9_full'][ix],193) if k==3 else d['9_pkt'][ix]
    assert np.array_equal(check[:,:193],pkt),(case,'full packet')
    assert np.array_equal(check[:,193],d['9_ref' if k==3 else '9_win'][ix]),(case,'decision')
    assert np.array_equal(tr[0,:,11],(weight[ix]<=2)&(k==0)&bool(lut_on))
    assert np.array_equal(tr[1,:,11],(weight[ix]<=2)&(k in (1,2))&bool(lut_on))
    verify_times(case,tr)
    if observe:
        a,b=tr
        e=(b[:,8]-a[:,0])/1e3
        used=(tr[:,:,8]-tr[:,:,1]-tr[:,:,9]-tr[:,:,10])/1e3
        print('%9s %4d P%d E%d L%d R%d'%(TYPES[k],u,p,prog,lut_on,case[-1]),
              'loads',np.round(used.mean(axis=1),2),'p50/99/end',np.round([np.median(e),np.percentile(e,99),e[-1]],2),flush=True)

def verify_times(case,tr):
    k,u,p,prog,lut_on,_=case
    a,b=tr
    assert np.array_equal(a[:,0],b[:,0])
    if p:assert np.all(np.diff(a[:,0])==p*1000)
    else:assert np.all(a[1:,0]==b[:-1,8]+36000)
    for x in (a,b):
        assert (x[:,2]>=x[:,0]).all() and (x[:,3]>=x[:,2]).all()
        assert (x[:,1]>=0).all() and (x[1:,1]>=x[:-1,8]).all()
        assert (x[:,8]>=x[:,3]).all() and np.all(x[:,8]>=x[:,1]+x[:,9]+x[:,10])
    assert np.array_equal(a[:,[5,7]],b[:,[5,7]])
    assert np.all(b[:,6]>=b[:,7]) and np.all(b[:,8]>=b[:,6])
    assert (a[:,6]>=a[:,3]).all()
    busy=np.r_[np.int64(0),a[:-1,7]]
    if k!=3:
        assert (a[:,4]>=a[:,3]).all() and np.all(b[:,4]>=b[:,5])
        busy=np.maximum(busy,a[:,4])+old.duration((int(EARLY[k])+7)//8,u)
        assert np.array_equal(busy,a[:,5])
    assert np.array_equal(a[:,7],np.maximum(busy,a[:,6])+old.duration((int(LATE[k])+7)//8,u))

def run(stage,out,cores):
    part='development' if stage=='dev' else 'heldout'
    seed=CONF['seed']+int(stage!='dev')
    assert sha(D/(part+'.npz'))==DATA[part]
    ref=expected(part)
    ctx=mp.get_context('spawn')
    shared=(ctx.RawArray('Q',N*24),ctx.RawArray('B',N*194),ctx.RawArray('q',2*N*12),ctx.RawValue('q',0))
    view=arrays(shared,N)
    trials=commands(stage)
    directions=[cores] if stage=='dev' else [cores,cores[::-1]]
    result=np.empty((len(directions),len(trials),2,N,12),np.int64)
    runs=[]
    for ci,cpu in enumerate(directions):
        ix=np.random.default_rng([seed,ci,223]).permutation(len(trials))
        runs.append(ix)
        cases=[trials[i] for i in ix]
        sync=ctx.Barrier(3)
        procs=[ctx.Process(target=runner,args=(side,cpu,part,cases,shared,sync,seed)) for side in [0,1]]
        for p in procs:p.start()
        try:
            for c,j in zip(cases,ix):
                for warm in (True,False):
                    for _ in range(3):sync.wait(timeout=35)
                    if not warm:
                        verify(c,seed,view,ref,stage=='dev' or (c[-1]==0 and c[3] and c[4]))
                        result[ci,j]=view[2]
                    sync.wait(timeout=35)
            for p in procs:
                p.join(10)
                assert p.exitcode==0
        finally:
            for p in procs:
                if p.is_alive():p.terminate()
        print('PASS',cpu,len(cases)*N,'complete block checks',flush=True)
    if out:
        meta=dict(stage=stage,seed=seed,source=part,cpus=directions,python=sys.version.split()[0],
                  numpy=np.__version__,pymatching=old.pymatching.__version__,psutil=psutil.__version__,
                  hash={file:sha(D/file) for file in ['bench.py','engine.cpp','base/latency.py','design.json',part+'.npz']})
        # Store the actual event times including queueing, represented relative to the first release.
        for x in result.reshape(-1,2,N,12):
            first=x[0,0,0]
            x[:,:,:9]=np.where(x[:,:,:9]!=0,x[:,:,:9]-first+100000000,0)
        with out.open('xb') as f:np.savez_compressed(f,trace=result,meta=json.dumps(meta),cases=trials,runs=runs)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out',help='Use the held-out set, saving traces to a new .npz file')
    cli.add_argument('--cpu',nargs=2,type=int,default=CONF['cpu'])
    a=cli.parse_args()
    assert a.cpu[0]!=a.cpu[1]
    if a.out:assert Path(a.out).name==a.out and a.out.endswith('.npz') and not (D/a.out).exists()
    run('final' if a.out else 'dev',D/a.out if a.out else None,a.cpu)
