"""One selection on simulated Willow DEMs, then a locked virtual cut on measured data."""
from willow import HERE, INPUT, sha, PRIOR, model, read, view, reference, path_for, np, stim, pm, fr
from fetch import TEST
from datetime import datetime,timezone
from concurrent.futures import ProcessPoolExecutor,as_completed
from scipy.stats import beta
import hashlib,json,sys,time,argparse
HS=(1,2,3,4)
MC=100_000
BATCH=500
DESIGN='d170b5167f538fe20b90710624745c407d7c30d93f371420c8d0c63e0252a222'
assert sha(HERE/'DESIGN.md')==DESIGN
def codehash():
    return {k:sha(HERE/k) for k in ('willow.py','frontier_2p1d.py','protocol.py','DESIGN.md','fetch.py','reference_hashes.json')}
def stamp():
    return datetime.now(timezone.utc).isoformat()
def pack(x,k):
    assert x.shape[1]==k
    wire=np.packbits(x,axis=1,bitorder='little')
    received=np.unpackbits(wire,axis=1,count=k,bitorder='little')
    assert np.array_equal(x,received)
    return received

def check_time(b,T,f):
    # Check actual referenced record indices, not just detector coordinates.
    circuit=stim.Circuit.from_file(path_for(b,T)/'circuit_ideal.stim').flattened()
    assert circuit.num_measurements==48*T+49
    nr=nd=0
    for ins in circuit:
        if ins.name=='M':nr+=len(ins.targets_copy())
        if ins.name=='DETECTOR':
            rr=[nr+t.value for t in ins.targets_copy() if t.is_measurement_record_target]
            assert rr and min(rr)>=0 and max(rr)<nr
            assert (max(rr)>=48*T)==(f.xyz[nd,2]==T)
            nd+=1
    assert nd==f.N and nr==circuit.num_measurements

class Window:
    """Freeze incident edges, including cross-plane ports, then solve the open suffix."""
    def __init__(self,f,T,h):
        self.f=f
        self.h=h
        s=self.s=T+1-h
        t=f.xyz[:,2].astype(int)
        self.ta=ta=t[f.alice_ids]
        tp=t[f.port_ids]
        self.pre=np.flatnonzero(tp<s)
        self.post=np.flatnonzero(tp>=s)
        self.seam_pre=np.flatnonzero(t[f.seam_ids]<s)
        self.seam_post=np.flatnonzero(t[f.seam_ids]>=s)
        self.old=np.flatnonzero(ta<T)
        self.new=np.flatnonzero(ta>=s)
        self.res=np.flatnonzero(ta==s)
        ia={j:i for i,j in enumerate(self.old)}
        ja={j:i for i,j in enumerate(self.new)}
        ra={j:i for i,j in enumerate(self.res)}
        self.rslot=np.array([ja[j] for j in self.res])
        ports={v:i for i,v in enumerate(f.port_ids)}
        pslot={f.port_ids[j]:i for i,j in enumerate(self.post)}
        assert np.array_equal(self.pre[:len(self.seam_pre)],self.seam_pre)
        assert np.array_equal(self.post[:len(self.seam_post)],self.seam_post)
        early=[];late=[]
        self.early_ids=[];self.late_ids=[];self.kept=[]
        for j,(a,b,flag,p) in enumerate(f._owned):
            assert 0<p<.5 and 1<=len(a)<=2 and len(a)+len(b)<=2
            times=[ta[i] for i in a]+[t[i] for i in b]
            assert max(times)-min(times)<=1
            fixed=min(times)<s
            aa=tuple(ia[i] for i in a if i in ia)
            if aa:
                # For provisional edges wholly in the open part, no output persists.
                tag=0
                if fixed:
                    tag=(flag<<(f.nbits-1)) | sum(1<<ports[i] for i in b)
                    tag|=sum(1<<(f.nbits+ra[i]) for i in a if ta[i]>=s)
                early.append((aa,tag,p))
                self.early_ids.append(j)
                self.kept.append(fixed)
            if not fixed:
                tag=(flag<<len(self.post)) | sum(1<<pslot[i] for i in b)
                late.append((tuple(ja[i] for i in a),tag,p))
                self.late_ids.append(j)
        self.before=fr.Free(len(self.old),f.nbits+len(ra),early)
        self.after=fr.Free(len(self.new),len(self.post)+1,late)
        self.early=early;self.late=late
        self.bits=dict(h=h,early=len(self.pre),late=len(self.post)+1,total=f.nbits,
                       raw_final=int((ta==T).sum()+(t[f.seam_ids]==T).sum()))
        assert self.bits['early']+self.bits['late']==f.nbits
        # Each connected component must contain a free endpoint for arbitrary inputs.
        for size,edges in [(len(self.old),early),(len(self.new),late)]:
            seen=set(); adj=[[] for _ in range(size)]
            for nodes,tag,p in edges:
                if len(nodes)==1:seen.add(nodes[0])
                else:
                    u,v=nodes
                    adj[u].append(v);adj[v].append(u)
            todo=list(seen)
            while todo:
                u=todo.pop()
                for v in adj[u]:
                    if v not in seen:seen.add(v);todo.append(v)
            assert len(seen)==size
    def freeze(self,past,mask):
        f=self.f
        x,_=self.before.run(past)
        prefix=x[:,self.pre].copy()
        prefix[:,:mask.shape[1]]^=mask
        return pack(prefix,len(self.pre)),x[:,self.post],x[:,f.nbits-1],x[:,f.nbits:]
    def finish(self,state,recent,half):
        prefix,contacts,frame,res=state
        adjusted=recent.copy()
        adjusted[:,self.rslot]^=res
        last,_=self.after.run(adjusted)
        last[:,:-1]^=contacts
        last[:,-1]^=frame
        last[:,:half.shape[1]]^=half
        last=pack(last,len(self.post)+1)
        # B puts the two messages back into frozen Frontier order.
        words=np.empty((len(prefix),self.f.nbits),dtype=np.uint8)
        words[:,self.pre]=prefix
        words[:,self.post]=last[:,:-1]
        words[:,-1]=last[:,-1]
        return fr.Wire(np.packbits(words,axis=1,bitorder='little'),self.f.nbits)
    def send(self,a,mask):
        fixed=self.freeze(a[:,self.old],mask[:,self.seam_pre])
        return self.finish(fixed,a[:,self.new],mask[:,self.seam_post])
    def check(self,a,mask):
        # Independent projection from explicit edges. Audit the syndrome, ports,
        # signed frame and full wire on short numerical and dense test rows.
        def explicit(n,edges,v):
            solver=fr.Free(n,len(edges),[(uv,1<<j,p) for j,(uv,_,p) in enumerate(edges)])
            return solver.run(v)[0]
        before=explicit(len(self.old),self.early,a[:,self.old])
        # Preserve PyMatching's <=64 output class for the small suffix decoder.
        z=a[:,self.new].copy()
        fixed=[]
        for i,row in enumerate(before):
            chain=[self.early_ids[j] for j in np.flatnonzero(row) if self.kept[j]]
            fixed.append(chain)
            for j in chain:
                for q in self.f._owned[j][0]:
                    if self.ta[q]>=self.s:
                        z[i,np.searchsorted(self.new,q)]^=1
        suffix=[]
        for start in range(0,len(self.late),64):
            spec=[(uv,1<<(j-start) if start<=j<start+64 else 0,p) for j,(uv,_,p) in enumerate(self.late)]
            suffix.append(fr.Free(len(self.new),min(64,len(spec)-start),spec).run(z)[0])
        suffix=np.column_stack(suffix)
        got=np.unpackbits(self.send(a,mask).data,axis=1,count=self.f.nbits,bitorder='little')
        ports={v:i for i,v in enumerate(self.f.port_ids)}
        for i,row in enumerate(suffix):
            chain=fixed[i]+[self.late_ids[j] for j in np.flatnonzero(row)]
            assert len(chain)==len(set(chain))
            syn=np.zeros(a.shape[1],np.uint8)
            packet=np.zeros(self.f.nbits,np.uint8)
            packet[:mask.shape[1]]=mask[i]
            for j in chain:
                u,v,sig,_=self.f._owned[j]
                for q in u:syn[q]^=1
                for q in v:packet[ports[q]]^=1
                packet[-1]^=sig
            assert np.array_equal(a[i],syn) and np.array_equal(got[i],packet)

def evaluate(f,windows,s,rng,check):
    a,h,b,j=view(f,s,rng)
    wire=f.send(a,h)
    ref,_,bad=f.receive(wire,b,j,gap=False)
    result=[]
    if check:
        assert np.array_equal(ref,f.receive(f.send(a,h^1),b,j^1,gap=False)[0])
    for win in windows:
        packet=win.send(a,h)
        changed=np.any(wire.data!=packet.data,axis=1)
        decision=ref.copy()
        repaired=bad.copy()
        if np.any(changed):
            reduced=fr.Wire(packet.data[changed],packet.nbits)
            decision[changed],_,repaired[changed]=f.receive(reduced,b[changed],j[changed],gap=False)
        if check:
            test=win.send(a,h^1)
            assert np.array_equal(decision,f.receive(test,b,j^1,gap=False)[0])
            assert np.array_equal(decision,f.receive(packet,b,j,gap=False)[0])
        result.append((decision,changed,repaired))
    return ref,bad,np.asarray(result,dtype=np.uint8)

def sim(b):
    dm,f=model(b,10)
    check_time(b,10,f)
    runs=[Window(f,10,h) for h in HS]
    seed=616401701+int(b=='Z')
    sampler=dm.compile_sampler(seed=seed)
    rng=np.random.default_rng(seed+10)
    tests=np.random.default_rng(seed+20)
    result=np.empty((len(HS),3,MC),np.uint8)
    ref=np.empty(MC,np.uint8);rep=np.empty_like(ref);truth=np.empty_like(ref)
    for j in range(0,MC,BATCH):
        s,o,_=sampler.sample(BATCH)
        s=s.astype(np.uint8)
        if not j:
            a,h,_,_=view(f,s[:64],tests)
            dense=tests.integers(0,2,a.shape,dtype=np.uint8)
            for x in runs:x.check(np.vstack((a,dense)),np.vstack((h,h^1)))
        ix=slice(j,j+BATCH)
        ref[ix],rep[ix],result[:,:,ix]=evaluate(f,runs,s,rng,j==0)
        truth[ix]=o[:,0]
    changes=(result[:,0]!=ref).sum(axis=1)
    a=.01/(2*8)
    upper=[float(beta.isf(a,int(k)+1,MC-int(k))) if k<MC else 1. for k in changes]
    return dict(basis=b,T=10,N=MC,seed=seed,mask_seed=seed+10,dem=sha(path_for(b,10)/PRIOR),
                bits=[x.bits for x in runs],errors_ref=int((ref!=truth).sum()),errors=(result[:,0]!=truth).sum(axis=1).tolist(),
                changed=changes.tolist(),upper=upper,repair_ref=int(rep.sum()),repair=result[:,2].sum(axis=1).tolist())

def select():
    anchor=reference()
    with ProcessPoolExecutor(max_workers=2) as pool:
        outcomes=list(pool.map(sim,'XZ'))
    worst=[max(x['upper'][h-1] for x in outcomes) for h in HS]
    passed=[h for h in HS if worst[h-1]<=.001]
    h=min(passed) if passed else int(np.argmin(worst))+1
    decision=dict(utc=stamp(),design=DESIGN,code=codehash(),reference=anchor,results=outcomes,eligible=passed,
                  h=h,selection_success=bool(passed),tolerance=.001,test_rounds=TEST,test_bases=['X','Z'],
                  rule='smallest h with both upper limits <= 0.001, else minimum worst upper limit for diagnosis',
                  interval='two-sided Clopper-Pearson, Bonferroni 99% family across 8 simulated proportions',
                  measured_test='200000 paired bootstrap replicates, adjacent 1000-shot blocks, Bonferroni 99% nominal across 26 conditions')
    p=HERE/'selection.json'
    record=json.loads(json.dumps(decision))
    if p.exists():
        saved=json.loads(p.read_text())
        assert all(saved[k]==record[k] for k in record if k!='utc')
    else:
        assert not (HERE/'reserved_hashes.json').exists()
        assert not any(path_for(b,t).exists() for b in 'XZ' for t in TEST)
        with p.open('x',encoding='utf8') as fd:fd.write(json.dumps(record,indent=2)+'\n')
    print(json.dumps(outcomes),h,passed,flush=True)
if __name__=='__main__':
    select()
