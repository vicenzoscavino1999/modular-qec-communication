"""Two disjoint-strip comparisons with no target values in the scorer.
Raw data on the bridge are used only for a telescoping identity check."""
from pathlib import Path
import argparse,sys,hashlib,os,json,time
from concurrent.futures import ProcessPoolExecutor
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
if not __debug__:raise RuntimeError('Use assertions')
sys.dont_write_bytecode=True
from supports import parity,D
from model import pt,Memory,np,T,N,HASH,kcount,zcount
from protocol import Local,Route
rawcfg=(D/'design.json').read_bytes()
assert hashlib.sha256(rawcfg).hexdigest()=='b55112b903ee488a14d319755f0551bd67142ede7be00b69f5575066cbb0b37a'
cfg=json.loads(rawcfg)
assert cfg['circuit_sha256']==HASH and (N,T)==(31,31)
assert cfg['left']==[[9,7],[7,7]] and cfg['h']==1 and cfg['reference']==[10,31]
a0=10
width=N-a0
z=zcount(width)
K=kcount(width)
assert (z,K)==(9600,640)

def auxiliary(mem):
    def shift(v):return (v[0]-a0,v[1],v[2])
    support=pt.edges_from_dem(mem.m,mem.c)
    clipped={(shift(u),shift(v)) for u,v in support if u[0]>=a0}
    band=pt.c.Strip(mem.m,clipped,width)
    pt.c.check_free_representatives(band)
    assert len(band.ports)==K and len(band.local[1].vertices)==len(band.local[-1].vertices)==z
    for side,ix,count in ((1,0,z),(0,1,K),(-1,2,z),(0,3,K)):
        assert [shift(mem.m.xy[i]) for i in mem.ix[ix][-count:]]==band.local[side].vertices
    dec=[pt.sim.compact_local(band.local[s],band.ports if s else []) for s in (1,-1,0)]
    return band,dec

def measurements(mem,seed,total):
    # No label leaves the source. Change of private bit flips one horizontal outcome per column.
    m=mem.m
    sampler=mem.c.compile_sampler(seed=seed)
    gen=np.random.default_rng(seed+1)
    shift=sorted(set(parity(m,0))^set(parity(m,a0)))
    indices=[np.array([r for r in shift if m.rec_owners[r]==owner]) for owner in (1,0)]
    assert list(map(len,indices))==[32,30]
    for j in range(0,total,cfg['batch']):
        n=min(cfg['batch'],total-j)
        raw=sampler.sample(n,bit_packed=True)
        hidden=gen.integers(0,2,n,dtype=np.uint8)
        for q in m.row:
            r=m.final[q]
            raw[:,r//8]^=hidden<<(r%8)
        det=mem.conv.convert(measurements=raw,append_observables=False)
        assert det.shape==(n,2*(zcount(31)+kcount(31)))
        a,ap,b,bp=np.split(det.view(np.uint8),np.cumsum([len(x) for x in mem.ix[:3]]),axis=1)
        def contribution(ids):
            x=(raw[:,ids//8]>>(ids%8).astype(np.uint8))&1
            return np.bitwise_xor.reduce(x,axis=1)
        local,other=map(contribution,indices)
        # One extra bit in calibration from the upper module, already combined across both cuts.
        bit=np.packbits(local[:,None],axis=1,bitorder='little')
        align=(bit[:,0]&1)^other
        # Verification only. The scorer receives the parity, not detectors from the gap.
        telescope=np.zeros(n,np.uint8)
        for vals,lim in [(a,zcount(11)),(ap,kcount(11)),(b,zcount(11)),(bp,kcount(11))]:
            telescope ^= np.bitwise_xor.reduce(vals[:,:lim],axis=1)
        assert np.array_equal(align,telescope)
        yield (a,ap,b,bp),align

def left(loc,r,a,ap,b,bp):
    # Use the one-plane window with the same deterministic tie-breaking.
    a,b=a[:,:loc.z],b[:,:loc.z]
    ap,bp=ap[:,:r.K],bp[:,:r.K]
    tag,mask=loc.earlier(a[:,loc.past])
    pre,ext,state=r.encode_past(ap[:,r.past],tag,mask)
    post,final=r.encode_final(state,a[:,r.a_idx],ap[:,r.p_idx])
    pkt=r.compact(pre,post)
    assert pkt.shape==(len(a),193) and np.array_equal(pkt,r.forwarded(ext,final))
    down=loc.dec[1].decode_batch(np.ascontiguousarray(b))
    ans=r.receiver(pkt,down,bp)
    demands=pkt[:,:r.K]^bp^down[:,:r.K]
    return ans,demands

def right(dec,a,ap,b,bp):
    up,down=pt.solve(dec,a[:,-z:],b[:,-z:],z)
    result,wire=pt.close(up,down,ap[:,-K:],bp[:,-K:],dec[2],K)
    assert wire.shape==(len(a),81) and not (wire[:,-1]&254).any()
    return result,up[:,:K]^down[:,:K]^ap[:,-K:]^bp[:,-K:]

def compare_decisions(mem,band,dec,paths,inputs,align,results):
    # Multibit mask shifts are applied to both shares. Detectors outside each band are removed.
    a,ap,b,bp=inputs
    rng=np.random.default_rng(41233116)
    take=min(len(a),64)
    mask=rng.integers(0,2,(take,ap.shape[1]),dtype=np.uint8)
    apo=ap[:take]^mask;bpo=bp[:take]^mask
    right_args=(a[:take,-z:],apo[:,-K:],b[:take,-z:],bpo[:,-K:])
    r1,dem=right(dec,*right_args)
    assert np.array_equal(results[0][0][:take],r1) and np.array_equal(results[0][1][:take],dem)
    for res,(loc,r) in zip(results[1:],paths,strict=True):
        l1,req=left(loc,r,a[:take,:loc.z],apo[:,:r.K],b[:take,:loc.z],bpo[:,:r.K])
        assert np.array_equal(res[0][:take],l1) and np.array_equal(res[1][:take],req)
    # Independent reconstruction of the two physical boundaries, with selected original edges.
    for j in range(min(4,take)):
        X,Y,Z,P=right_args
        sets=[]
        for internal,raw,side in [(X,Y,1),(Z,P,-1)]:
            sets.append({v for vertices,vals in ((band.local[side].vertices,internal[j]),(band.ports,raw[j]))
                         for v,u in zip(vertices,vals,strict=True) if u})
        packet=band.send(sets[0])
        assert packet[0]==641
        data=np.unpackbits(np.frombuffer(packet[1],np.uint8),bitorder="little",count=641)
        up=dec[0].decode(np.ascontiguousarray(X[j]))
        assert np.array_equal(data[:K],up[:K]^Y[j]) and data[-1]==up[-1]
        # A seam may have several minimum chains. Compare the actual compact seam output.
        down=dec[1].decode(np.ascontiguousarray(Z[j]))
        assert r1[j]==(data[-1]^down[-1]^dec[2].decode(dem[j])[0])
        assert np.array_equal(dem[j],data[:K]^P[j]^down[:K])

def group(seeds):
    start=time.perf_counter()
    mem=Memory()
    band,dec=auxiliary(mem)
    paths=[]
    for w,l in cfg['left']:
        loc=Local(mem,w)
        r=Route(mem,loc,l)
        assert (r.P,r.l,r.K)==(186,7,192)
        paths.append((loc,r))
    ret=[]
    for seed in seeds:
        logs=[]
        for i,(inputs,align) in enumerate(measurements(mem,seed,cfg['group_size'])):
            r=right(dec,*inputs)
            l=[left(loc,rt,*inputs) for loc,rt in paths]
            if not i:compare_decisions(mem,band,dec,paths,inputs,align,[r]+l)
            logs.append(np.column_stack([res[0]^r[0]^align for res in l]))
        block=np.vstack(logs)
        assert block.shape==(cfg['group_size'],2) and int(block.max())<=1
        ret.append(block)
        print('Finished group',seed,'seconds',int(time.perf_counter()-start),flush=True)
    return ret

def main(workers):
    supp=json.loads((D/'supports.json').read_text())
    assert all(supp[str(w)]['counts'][-1]==0 for w in (7,9))
    assert json.loads((D/'orientation.json').read_text())['upper_millionths']<500000
    seeds=cfg['seeds']
    if workers==1:items=group(seeds)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(group,seeds[i::workers]) for i in range(workers)]
            items=[x for sub in zip(*(j.result() for j in jobs),strict=True) for x in sub]
    y=np.vstack(items)
    assert y.shape==(cfg['denominator'],2)
    data=np.packbits(y.ravel(),bitorder='little').tobytes()
    dest=D/'pairs.bin'
    if dest.exists():assert data==dest.read_bytes()
    else:
        with dest.open('xb') as f:f.write(data)
    print('PASS',len(y),hashlib.sha256(data).hexdigest())
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,choices=(1,2,4),default=2)
    main(p.parse_args().workers)
