"""Window decisions before and after final readout. No network or device access."""
import os,sys,json,hashlib,time,argparse,gc
from pathlib import Path
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
if not __debug__: raise RuntimeError('Run without -O.')
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
SRC=HERE.parent
DATA=HERE/'data'
for name,h in json.loads((HERE/'input'/'source.json').read_text()).items():
    if name.endswith('.py'):assert hashlib.sha256((SRC/name).read_bytes()).hexdigest()==h
sys.path.insert(0,str(SRC/'memory'))
import paired_T as pt
import numpy as np
from math import ceil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed

# Odd distances, T=n.
SIZES=tuple(range(3,32,2))
SEED=616021000
BATCH=256
def seed(n):return SEED+100*n

def marked(match,ports,cut):
    """Original ordered matching matrix, with extra output labels for cut edges."""
    pi={v:i for i,v in enumerate(ports)}
    ci={e:i+len(ports)+1 for i,e in enumerate(cut)}
    out=[]
    for e in match.edges:
        fields=[pi[v] for v in e if v in pi]
        if e[0][0]==0:fields.append(len(ports))
        if e in ci:fields.append(ci[e])
        out.append(fields)
    dec=pt.sim.matrices(match.edges,match.vertices,out,1)
    for (u,v,r),(a,b,z) in zip(match.decoder.edges(),dec.edges(),strict=True):
        j,=r['fault_ids']
        assert (u,v,r['weight'])==(a,b,z['weight']) and z['fault_ids']==set(out[j])
    assert dec.num_fault_ids<=len(ports)+1+len(cut)
    return dec

class CutChannels:
    """Keep each measurement within the output width class of the original solver."""
    def __init__(self,match,ports,cut):
        self.k=len(ports)+1
        step=64-self.k if self.k<64 else len(cut)
        self.parts=[(marked(match,ports,cut[i:i+step]),len(cut[i:i+step])) for i in range(0,len(cut),step)]
        self.plain=pt.sim.compact_local(match,ports) if len(self.parts)>1 else None
        if self.k<64:assert all(d.num_fault_ids<=64 for d,_ in self.parts)
    def decode_batch(self,x):
        result=[]
        plain=self.plain.decode_batch(x) if self.plain is not None else None
        for d,count in self.parts:
            t=d.decode_batch(x)
            if plain is None:plain=t[:,:self.k]
            else:assert np.array_equal(plain,t[:,:self.k])
            assert self.k<=t.shape[1]<=self.k+count
            mask=t[:,self.k:]
            if mask.shape[1]<count:mask=np.pad(mask,((0,0),(0,count-mask.shape[1])))
            result.append(mask)
        return np.column_stack([plain]+result) if len(result)>1 else (t if t.shape[1]==self.k+count else np.column_stack([plain]+result))

class Memory:
    def __init__(self,n):
        self.n=n
        self.m=m=pt.c.Memory(n,n)
        self.c=pt.sim.target_circuit(m,'depolarizing')
        self.c_hash=hashlib.sha256(str(self.c).encode()).hexdigest()
        edges=pt.edges_from_dem(m,self.c)
        self.full=st=pt.c.Strip(m,edges,n)
        pt.c.check_free_representatives(st)
        self.conv,self.ix=pt.layout(m,st)
        a=st.local[1];k=st.k
        assert set(a.edges)=={e for e in edges if min(v[1] for v in e)>=k and max(v[1] for v in e)>k}
        before={v for v in a.vertices if v[2]<n}
        self.before=pt.c.Match(a.edges,before)
        assert self.before.vertices==[v for v in a.vertices if v[2]<n]
        self.old=np.array([v[2]<n for v in a.vertices])
        assert st.ports==[(x,k,t) for x in range(1,n) for t in range(n+1)]
        assert self.old.sum()==k*(n-1)*n
        self.oldp=np.array([t<n for x,y,t in st.ports])
        self.K=len(st.ports)
        self.M=int(self.oldp.sum())
        assert self.K+1==n*n and self.M==n*(n-1)
        # Earlier detector rows depend only on ancilla readings, even at the seam.
        for i,v in enumerate(m.xy):
            if v[2]<n:assert max(m.checks[i])<min(m.final.values())
        # At these sizes the unique coarse cube is on the wall. R0=V.
        def V(v):
            x,y,t=v
            return n-t>min(x,n-x,y-k)
        self.inside=[v for v in a.vertices if V(v)]
        self.cut=cut=[e for e in a.edges if V(e[0])!=V(e[1])]
        self.inside_ix=np.array([v in before and V(v) for v in self.before.vertices])
        self.remain=np.array([n-next(v[2] for v in e if V(v)) for e in cut])
        self.cut_age=np.array([n-max(t for x,y,t in e) for e in cut])
        assert max(self.remain)<=n and min(self.remain)>=1
        self.final=CutChannels(a,st.ports,cut)
        self.early=CutChannels(self.before,st.ports,cut)
        self.ref_before=pt.sim.compact_local(self.before,st.ports)
        self.ref,self.bottom,self.seam=[pt.sim.compact_local(st.local[s],st.ports if s else []) for s in (1,-1,0)]
        self.literal_pre=6+self.M+len(self.inside)+len(cut)
        self.literal_post=1+n+len(cut)+5
        assert n<10**10
    def history(self,past,oldshares):
        # Only the old plane columns are present. No final data or truth here.
        x=self.early.decode_batch(np.ascontiguousarray(past))
        k=self.K
        check=self.ref_before.decode_batch(np.ascontiguousarray(past))
        assert np.array_equal(x[:,:k+1],check)
        early=oldshares^x[:,:k][:,self.oldp]
        return early,x[:,k+1:]
    def tapes(self,s):
        return self.c.compile_sampler(seed=s),np.random.default_rng(s+1)
    def shots(self,tapes,b):
        return pt.shots(self.m,*tapes,self.conv,self.ix,b)
    def decodes(self,inputs):
        a,ap,b,bp=inputs
        prev,xc=self.history(a[:,self.old],ap[:,self.oldp])
        fresh=self.final.decode_batch(np.ascontiguousarray(a))
        kc=self.K+1
        # Independent decoder with the exact published output labels on every shot.
        up,dn=pt.solve([self.ref,self.bottom],a,b,a.shape[1])
        assert np.array_equal(fresh[:,:kc],up)
        xc2=fresh[:,kc:]
        assert xc.shape==xc2.shape==(len(a),len(self.cut))
        ref,wire=pt.close(up,dn,ap,bp,self.seam,self.K)
        post=ap^up[:,:self.K]
        return prev,post,up[:,-1],xc^xc2,dn,ref,wire
    def decision(self,dn,bp,ports,left):
        return left^dn[:,-1]^self.seam.decode_batch(ports^bp^dn[:,:self.K])[:,0]
    def pilot(self):
        # Deliberately distinct from the production seeds.
        n=self.n
        tapes=self.tapes(seed(n)+52)
        shots=self.shots(tapes,8)
        prev,post,fr,dc,down,y,wire=self.decodes(shots[:4])
        for i in range(8):
            a,ap,b,bp=[ar[i] for ar in shots[:4]]
            A=self.full.local[1]
            s={A.vertices[j] for j in np.flatnonzero(a)}
            v={self.full.local[-1].vertices[j] for j in np.flatnonzero(b)}
            u={self.full.ports[j] for j in np.flatnonzero(ap)}
            z={self.full.ports[j] for j in np.flatnonzero(bp)}
            c=self.before.solve(s&set(self.before.vertices))
            f=A.solve(s)
            assert np.array_equal(dc[i],[e in c^f for e in self.cut])
            contact=pt.c.boundary(c)^u
            assert np.array_equal(prev[i],[p in contact for p in self.full.ports if p[2]<n])
            msg=self.full.send(s|u)
            assert msg==(n*n,wire[i].tobytes()) and y[i]==self.full.receive(v|z,msg)
        # The earlier packet cannot depend on any final-plane bits.
        a,ap,b,bp=[v.copy() for v in shots[:4]]
        a[:,~self.old]^=1;ap[:,~self.oldp]^=1
        assert np.array_equal(prev,self.history(a[:,self.old],ap[:,self.oldp])[0])
        assert np.array_equal(y,self.decision(down,bp,post,fr))
        return 8

def speed(n,count):
    t=time.perf_counter();o=Memory(n)
    first=time.perf_counter()-t
    print('setup',n,'seconds',round(first,3),'cut',len(o.cut),'early/late literal',o.literal_pre,o.literal_post,flush=True)
    o.pilot()
    tapes=o.tapes(seed(n)+64)
    t=time.perf_counter()
    for j in range(0,count,BATCH):o.decodes(o.shots(tapes,min(BATCH,count-j))[:4])
    print('pilot microseconds per shot',round(1e6*(time.perf_counter()-t)/count,1),flush=True)

# Column order x=0..n-2 (physical x+1), ordered by increasing age per column.
# A unit separator followed by a Rice-2 column gap and the unary positive
# age increment codes one change; 0 ends the list. Exact bit accounting.
def record(indices,n):
    x0=0
    last=0
    bits=bytearray()
    expected=1
    for p in indices:
        x,t=divmod(int(p),n);age=n-t
        gap=x-x0
        step=age-(last if not gap else 0)
        assert gap>=0 and 1<=step<=n
        bits.append(1)
        bits.extend(b'\x01'*(gap//4))
        bits.extend([0,(gap>>1)&1,gap&1])
        bits.extend(b'\x01'*(step-1))
        bits.append(0)
        expected+=4+gap//4+step
        x0=x;last=age
    bits.append(0)
    assert len(bits)==expected
    return bytes(bits)

def parse(payload,n):
    scan=iter(payload)
    x=age=0
    positions=[]
    while next(scan):
        z=0
        while next(scan):z+=4
        z+=2*next(scan)+next(scan)
        x+=z
        age=age+1 if z==0 else 1
        while next(scan):age+=1
        assert 0<=x<n-1 and 1<=age<=n
        positions.append(x*n+n-age)
    assert next(scan,None) is None
    return positions

def sender(early,post,fr,n):
    # Early packet is the entire provisional list of corrected, masked contacts.
    # The decoder does not receive the raw past detector array.
    sz=len(fr)
    last=post.reshape(sz,n-1,n+1)
    delta=last[:,:,:-1].reshape(sz,-1)^early
    words=np.empty((sz,n),dtype='u1')
    words[:,:-1]=last[:,:,-1];words[:,-1]=fr
    late=[b'\0']*sz
    rows,xx=np.nonzero(delta.reshape(sz,n-1,n)[:,:,::-1].reshape(sz,-1))
    if len(rows):
        split=np.r_[0,np.flatnonzero(rows[1:]!=rows[:-1])+1,len(rows)]
        for a,b in zip(split[:-1],split[1:]):
            ids=xx[a:b]
            late[rows[a]]=record((ids//n)*n+n-1-ids%n,n)
    return np.packbits(words,axis=1),late,delta

def receiver(early_wire,final_wire,late,n):
    # Only sender-to-receiver wires are used to recover A's message.
    early=np.unpackbits(early_wire,axis=1,count=n*(n-1))
    last=np.unpackbits(final_wire,axis=1,count=n)
    restored=np.empty((len(early),n-1,n+1),dtype='u1')
    old=early.copy()
    for i,payload in enumerate(late):
        if payload!=b'\0':
            ids=parse(payload,n)
            old[i,ids]^=1
    restored[:,:,:-1]=old.reshape(len(old),n-1,n)
    restored[:,:,-1]=last[:,:-1]
    return restored.reshape(len(old),-1),last[:,-1]

def check_code():
    # All patterns at n=3 and deterministic edge and dense cases through n=31.
    for n in SIZES:
        for v in ([0,1,(1<<(n*(n-1)))-1,1<<(n*(n-1)-1)] if n>3 else range(64)):
            ids=[x*n+t for x in range(n-1) for t in reversed(range(n)) if v>>(x*n+t)&1]
            assert parse(record(ids,n),n)==ids
    return True

def run_cell(spec):
    n,N,smoke=spec
    assert check_code()
    start=time.perf_counter()
    print('Setup',n,N,flush=True)
    o=Memory(n)
    checks=o.pilot()
    seed0=seed(n)+(60 if smoke else 0)
    tapes=o.tapes(seed0)
    prep=time.perf_counter()-start
    print('Ready',n,round(prep,1),flush=True)
    # Per-shot integer rows allow reanalysis without a fresh circuit simulation.
    # First row in each vector is shot 0. Age 1 corresponds to t=T-1.
    acc={name:[] for name in ['changes','age_max','cut','cutage_max','late','truth','original','decoded','capped','skip','delta_age1']}
    by_age=np.zeros(n,np.int64);cutby_age=np.zeros(n,np.int64)
    for j in range(0,N,BATCH):
        size=min(BATCH,N-j)
        a,ap,b,bp,_,truth,_,_=o.shots(tapes,size)
        prev,post,fr,dc,down,ref,wire=o.decodes((a,ap,b,bp))
        early=np.packbits(prev,axis=1)
        final,late,delta=sender(prev,post,fr,n)
        restored,left=receiver(early,final,late,n)
        assert np.array_equal(post,restored) and np.array_equal(fr,left)
        assert np.array_equal(wire,np.packbits(np.column_stack([restored,left]),axis=1,bitorder='little'))
        decoded=o.decision(down,bp,restored,left)
        assert np.array_equal(ref,decoded)
        lengths=n+np.fromiter(map(len,late),dtype=np.int64,count=size)
        counts=delta.sum(axis=1,dtype=np.int64)
        assert np.array_equal(lengths==n+1,counts==0)
        y=delta.reshape(size,n-1,n).sum(axis=1,dtype=np.int64)[:,::-1]
        by_age+=y.sum(axis=0)
        age_max=np.maximum.reduce(np.where(y>0,np.arange(1,n+1),0),axis=1)
        assert np.array_equal(age_max==0,counts==0)
        # Naked skip and 2n cap are causal controls. Supply the same final fields
        # but send an empty list on overflow. There is no hidden status bit.
        pick=counts>0
        skip=ref.copy()
        if pick.any():
            no,lf=receiver(early[pick],final[pick],[b'\0']*pick.sum(),n)
            skip[pick]=o.decision(down[pick],bp[pick],no,lf)
        overflow=lengths>2*n
        capped=np.where(overflow,skip,decoded)
        assert np.all(np.where(overflow,n+1,lengths)<=2*n)
        if j==0 or overflow.any():
            cap_data=[b'\0' if of else payload for of,payload in zip(overflow,late)]
            cap,lf=receiver(early,final,cap_data,n)
            assert np.array_equal(o.decision(down,bp,cap,lf),capped)
        cut=dc.sum(axis=1,dtype=np.int64)
        cutage_max=np.zeros(size,dtype=np.int64)
        block,edge=np.nonzero(dc)
        if len(block):
            ages=o.remain[edge]
            np.maximum.at(cutage_max,block,ages)
            cutby_age+=np.bincount(ages,minlength=n+1)[1:]
        for name,arr in zip(acc,[counts,age_max,cut,cutage_max,lengths,truth,ref,decoded,capped,skip,y[:,0]],strict=True):
            assert arr.max()<65535
            acc[name].append(arr.astype(np.uint16))
        if (j//BATCH+1)%100==0:print('Progress',n,j+size,'/',N,round(time.perf_counter()-start,1),flush=True)
    arrays={k:np.concatenate(v) for k,v in acc.items()}
    elapsed=time.perf_counter()-start
    meta=dict(n=n,N=N,T=n,seed=seed0,hidden_seed=seed0+1,batch=BATCH,checks=checks,
              stim=pt.stim.__version__,pymatching=pt.pymatching.__version__,numpy=np.__version__,
              py=sys.version.split()[0],circuit_hash=o.c_hash,prep_s=prep,elapsed_s=elapsed,
              prior_bits=o.M,full_bits=n*n,late_cap=2*n,cut_size=len(o.cut),inside=len(o.inside),
              literal_early=o.literal_pre,literal_late=o.literal_post)
    assert by_age.sum()==arrays['changes'].sum() and cutby_age.sum()==arrays['cut'].sum()
    assert np.all(arrays['original']==arrays['decoded'])
    print('Done',n,N,'changes',int(by_age.sum()),'cut',int(cutby_age.sum()),'overflow',int(np.sum(arrays['late']>2*n)),'elapsed',round(elapsed,1),flush=True)
    if not smoke:
        path=DATA/f'{n:02d}.npz'
        if path.is_file():
            with np.load(path) as previous:
                for name,val in dict(by_age=by_age,cutby_age=cutby_age,**arrays).items():
                    assert np.array_equal(previous[name],val), (n,name)
                first=json.loads(str(previous['meta']))
                assert all(first[k]==v for k,v in meta.items() if not k.endswith('_s'))
            print('Identical per shot',n,N,flush=True)
            return meta
        tmp=DATA/f'{n:02d}.tmp.npz'
        np.savez_compressed(tmp,meta=json.dumps(meta),by_age=by_age,cutby_age=cutby_age,**arrays)
        os.replace(tmp,DATA/f'{n:02d}.npz')
    return meta

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--sizes',nargs='+',type=int,default=SIZES)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    jobs=[(n,512 if args.smoke else 100_000,args.smoke) for n in sorted(args.sizes,reverse=True)]
    assert len(set(args.sizes))==len(args.sizes) and set(args.sizes)<=set(SIZES)
    if args.workers==1:
        for job in jobs:run_cell(job)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            pending=[pool.submit(run_cell,t) for t in jobs]
            for job in as_completed(pending):job.result()
