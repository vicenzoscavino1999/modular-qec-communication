"""Control de coste de CPU. Una transmisión por bloque y dos cálculos por módulo."""
import os,sys,hashlib,json,gc,multiprocessing as mp
from pathlib import Path
D=Path(__file__).resolve().parent
import decoder as v
from decoder import m
import geometric_rule as ext
if os.environ.get('KERNEL','fast_rule')=='fast_rule':import fast_rule as ext
import numpy as np
import psutil
N,W=m.N,m.W

def layout(buf):
    return tuple(np.frombuffer(b,dtype=t).reshape(s) for b,t,s in zip(buf,[np.uint8,np.int64,np.uint8],
                     [(N,128),(4,N,16),(4,N,26)]))
def work(id,part,cpu,cases,buf,sync,start,seed):
    try:
        side=id%2
        psutil.Process().cpu_affinity([cpu])
        psutil.Process().nice(psutil.ABOVE_NORMAL_PRIORITY_CLASS)
        models,data=v.load(part,side)
        v.warm(models,side)
        z,f,mask,graph=m.split(data)
        slots,tr,ch=layout(buf)
        gc.collect()
        gc.disable()
        for case in cases:
            for warm in (True,False):
                sl=slice(None,W) if warm else slice(W,None)
                ix=np.arange(W,dtype=np.int32) if warm else m.perm(case,seed)
                n=len(ix)
                arr=(z[sl],f[sl],mask,graph,slots[:n],tr[id,:n],ch[id,:n],ix)
                sync.wait(timeout=60)
                if id==0:
                    slots.fill(0)
                    start.value=ext.clock()+30031000
                sync.wait(timeout=60)
                assert ext.clock()+2000000<start.value
                ext.race(n,side,id//2,case[1],1,31000,f.shape[1]-1,start.value,
                         *models,arr)
                sync.wait(timeout=60)
                sync.wait(timeout=60)
    except BaseException:
        sync.abort()
        raise

def audit(arr,case,seed,ref,expected):
    slots,t,ch=arr
    ix=m.perm(case,seed)
    def word(a):return slots[:,a:a+4].copy().view('<u4').ravel().astype(int)
    sent=word(32)-1
    got=word(64)-1
    win=got//2
    assert np.isin(sent,[0,1]).all() and np.isin(win,[0,1]).all()
    assert np.array_equal(got%2,expected[1,ix,25])
    assert np.array_equal(word(0),np.arange(1,N+1))
    # Sólo el segundo trabajador B puede omitir la copia. En ese caso
    # se marca toda la memoria local no emitida con 0xff, incluidos los 7
    # bits de relleno. Ningún paquete transmitido puede usar ese marcador.
    sentinel=t[:,:,14]==-1
    assert not sentinel[:3].any() and (ch[sentinel]==255).all()
    assert not (ch[:,:,24][~sentinel]&254).any()
    assert not (slots[:,28]&254).any()
    assert np.array_equal(slots[:,4:29],expected[0,ix,:25])
    due=slots[:,48:56].copy().view('<i8').ravel()
    ords=np.arange(N)
    a,b=t[2*sent,ords],t[2*win+1,ords]
    assert np.array_equal(due,np.maximum(a[:,4],np.r_[0,due[:-1]])+(232000+case[1]-1)//case[1])
    assert (np.diff(a[:,0])==31000).all()
    assert np.all(t[:,:,0]==a[None,:,0])
    for j,x in enumerate(t):
        side=j%2
        missing=x[:,14]<0
        if j!=3:assert not missing.any()
        else:
            local_skip=(x[:,14]==-1)
            seam_skip=(x[:,14]==-2)
            assert np.array_equal(local_skip,t[1,:,11]==0)
            assert np.array_equal(seam_skip,((t[1,:,14]&1)!=0)&~local_skip)
            assert (win[missing]==0).all() and (ch[j,missing,25]==255).all()
            assert np.array_equal(ch[j,seam_skip,:25],expected[side,ix[seam_skip],:25])
        valid=x[:,14]!=-1
        assert np.array_equal(ch[j,~missing],expected[side,ix[~missing]])
        assert (x[valid,10]==ref['ab'[side]+'cost'][ix[valid]]).all()
        assert (x[:,15]>=x[:,0]-9000).all() and (x[:,2]>=x[:,0]).all()
        assert (np.diff(x[:,1:5],axis=1)>=0).all() and (x[:,6]>=x[:,4]).all()
        assert (x[1:,1]>=x[:-1,6]).all()
        if side:
            assert np.array_equal(x[valid,5],due[valid])
            assert (x[valid,7]>=due[valid]).all() and (x[:,6]>=x[:,7]).all()
        else:assert np.array_equal(x[:,5],np.where(sent==j//2,due,0))
    summary=m.summary(case,np.stack([a,b]))
    for k in ['busy_mean','busy_raw','queue_peak_us','exact_original_calls']:del summary[k]
    summary.update(workers_us=[float(np.mean((x[:,6]-x[:,1]-x[:,8]-(x[:,7]-x[:,4] if j%2 else 0))/1000)) for j,x in enumerate(t)],
                   last_per_worker_us=[float((x[-1,6]-x[-1,0])/1000) for x in t],
                   wins=[int(sent.sum()),int(win.sum())])
    return summary,np.stack([sent,win]).astype(np.uint8)

def main(part):
    assert part in v.sets
    seed=301220261915
    cases=[(2,1000,31,1,r) for r in range(3)]
    with np.load(v.datafile(part)) as f:
        ref={k:m.split([f[k]])[0][W:] for k in ('acost','bcost')}
    with np.load(D/('decisions_'+part+'.npz')) as f:
        expected=f['checks']
        focus=f['focus']
    buf=[mp.RawArray('B',N*n) for n in (128,4*16*8,4*26)]
    arr=layout(buf)
    rows=[];keep={}
    for c,cpus in enumerate(((4,6,8,10),(6,4,10,8))):
        cmd=[cases[k] for k in np.random.default_rng(seed+c).permutation(len(cases))]
        sync=mp.Barrier(5)
        start=mp.RawValue('q',0)
        procs=[mp.Process(target=work,args=(i,part,cpus[i],cmd,buf,sync,start,seed)) for i in range(4)]
        for p in procs:p.start()
        try:
            for case in cmd:
                for warm in (True,False):
                    for _ in range(3):sync.wait(timeout=60)
                    if not warm:
                        r,win=audit(arr,case,seed,ref,expected)
                        key='r'+str(len(rows))
                        back=np.argsort(m.perm(case,seed))
                        t=arr[1]
                        send,win_b=win
                        ixs=back[focus]
                        a=t[2*send[ixs],ixs]
                        b=t[2*win_b[ixs]+1,ixs]
                        r['focus_us']={str(int(j)):float(tm) for j,tm in zip(focus,(b[:,6]-a[:,0])/1000)}
                        r['pass']=bool(r['within']>=11880 and r['p50_95_99_max'][2]<=31 and r['queue_last100_p50']<=31 and max(r['workers_us'])<31)
                        keep[key]=arr[1].copy();keep[key+'_winner']=win
                        r.update(trace=key,cpu=cpus)
                        rows.append(r)
                        print(cpus,case,r['within'],np.round(r['p50_95_99_max'],2),r['wins'],flush=True)
                    sync.wait(timeout=60)
        except BaseException:
            sync.abort()
            raise
        finally:
            for p in procs:p.join(60)
        assert not any(p.exitcode for p in procs)
    out=D/(ext.__name__+'_'+part)
    if out.with_suffix('.json').exists():out=D/('repeat_'+str(os.getpid())+'_'+part)
    out.with_suffix('.json').write_text(json.dumps(dict(set=part,n=N,rows=rows,seed=seed),indent=2)+'\n')
    np.savez_compressed(out.with_suffix('.npz'),**keep)
if __name__=='__main__':
    assert __debug__
    for part in sys.argv[1:]:main(part)
