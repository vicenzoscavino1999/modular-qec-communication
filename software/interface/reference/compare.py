"""Label-free comparison at n=T=31. Each row holds only five binary decisions.
The private input is applied in the source. The scorer gets detector shares only."""
from pathlib import Path
import hashlib,json,sys,os,time,argparse
from concurrent.futures import ProcessPoolExecutor
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
if not __debug__:raise RuntimeError('Keep assertions enabled')
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'window'))
from model import Memory,pt,T,N,HASH,np,kcount,zcount,read
from protocol import Local,Route
design=D/'design.json'
assert hashlib.sha256(design.read_bytes()).hexdigest()=='f61a3895e3de22638f4e0ce270909f3e3aef8f2d35b538bda6bb7a570e7f5821'
cfg=json.loads(design.read_text(encoding='utf8'))
assert HASH==cfg['circuit_sha256'] and N==T==cfg['reference_width']==31 and cfg['windows']==[[9,7],[7,7]]
def shares(m,seed):
    # Use the same sampler and hidden input translation as the window decoder.
    sm=m.c.compile_sampler(seed=seed)
    gen=np.random.default_rng(seed+1)
    for j in range(0,cfg['group_size'],cfg['batch']):
        count=min(cfg['group_size']-j,cfg['batch'])
        raw=sm.sample(count,bit_packed=True)
        hidden=gen.integers(0,2,count,dtype=np.uint8)
        for q in m.m.row:
            j0=m.m.final[q]
            raw[:,j0//8]^=hidden<<(j0%8)
        det=m.conv.convert(measurements=raw,append_observables=False)
        assert det.shape==(count,2*(zcount(31)+kcount(31)))
        yield np.split(det.view(np.uint8),np.cumsum([len(x) for x in m.ix[:3]]),axis=1)
def full_setup(m):
    full=pt.c.Strip(m.m,pt.edges_from_dem(m.m,m.c),31)
    pt.c.check_free_representatives(full)
    for w in (7,9):
        for s in [1,-1]:
            assert full.local[s].vertices[:zcount(w)]==m.strips[w].local[s].vertices
        assert full.ports[:kcount(w)]==m.strips[w].ports
    return [pt.sim.compact_local(full.local[s],full.ports if s else []) for s in [1,-1,0]]
def decide(m,f,paths,a,ap,b,bp):
    upper,lower=pt.solve(f,a,b,zcount(31))
    wide,_=pt.close(upper,lower,ap,bp,f[2],kcount(31))
    outputs=[wide]
    for loc,r in paths:
        z=loc.z;K=r.K
        ac,bc=a[:,:z],b[:,:z]
        aps,bps=ap[:,:K],bp[:,:K]
        tag,mask=loc.earlier(ac[:,loc.past])
        pre,ext,state=r.encode_past(aps[:,r.past],tag,mask)
        post,raw=r.encode_final(state,ac[:,r.a_idx],aps[:,r.p_idx])
        rec=r.compact(pre,post)
        assert rec.shape==(len(a),193) and np.array_equal(rec,r.forwarded(ext,raw))
        top,bottom=pt.solve(loc.dec,ac,bc,z)
        ref,packed=pt.close(top,bottom,aps,bps,r.seam,K)
        win=r.receiver(rec,bottom,bps)
        # Check the change of class at the seam separately from the frame bit.
        single=read(packed,K+1)
        d0=single[:,:K]^bps^bottom[:,:K]
        d1=rec[:,:K]^bps^bottom[:,:K]
        g0=r.seam.decode_batch(d0)[:,0]
        g1=r.seam.decode_batch(d1)[:,0]
        assert np.array_equal(win^ref,rec[:,K]^single[:,K]^g0^g1)
        outputs.extend((win,ref))
    return np.column_stack(outputs)
def work(seeds):
    t=time.perf_counter()
    m=Memory()
    f=full_setup(m)
    paths=[]
    for w,l in cfg['windows']:
        loc=Local(m,w)
        paths.append((loc,Route(m,loc,l)))
    result=[]
    for seed in seeds:
        y=np.vstack([decide(m,f,paths,*data) for data in shares(m,seed)])
        assert y.shape==(cfg['group_size'],5) and (y<=1).all()
        result.append(y)
        print('Group finished',seed,len(y),'seconds',int(time.perf_counter()-t),flush=True)
    return result
def main(workers):
    seeds=cfg['seeds']
    if workers==1:groups=work(seeds)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(work,seeds[i::workers]) for i in range(workers)]
            groups=[g for pack in zip(*(job.result() for job in jobs),strict=True) for g in pack]
    y=np.stack(groups)
    assert y.shape==(4,25000,5)
    content=np.packbits(y.reshape(-1),bitorder='little').tobytes()
    target=D/'decisions.bin'
    if target.exists():assert content==target.read_bytes()
    else:
        with target.open('xb') as fh:fh.write(content)
    print('PASS 100000 x 5 decisions',hashlib.sha256(content).hexdigest(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,choices=(1,2,4),default=2)
    main(p.parse_args().workers)
