"""Fixed-distance Clifford simulation. All files are local to the experiment."""
import sys, json, time, hashlib, argparse, gc, os
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ProcessPoolExecutor, as_completed
if not __debug__:
    raise RuntimeError("Run without -O.")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(BASE/"commitment"))
import commit as previous
core,pt,np = previous.core,previous.pt,previous.np
HS,times,indices,digest = previous.HS,previous.times,previous.indices,previous.digest
NS = (7,15)
TS = (10,16,25,40,64,100,160,250)
PILOT = (1,3,5,7,9)
BATCH, M, N = 256, 20_000, 100_000
FAMILY, ALPHA, TOL = 544,.01,.001
DESIGN = 'ef9dd2571b679871add940ea450d4ae69fc51647ab80173cd62d426f5157283c'
assert digest(HERE/'DESIGN.md') == DESIGN
assert digest(BASE/'commitment'/'commit.py')=='fd5a21cc6a44212f4c9faa3996a561e14403adc07c685044668fbc0e0140ecca'
def seed(n,T,u,pilot=False):
    return 616300000 + 100000*n + 10000*u + 2*T + 10000000*pilot

class Memory(core.Memory):
    def __init__(self,n,T):
        self.n,self.T = n,T
        self.m = m = pt.c.Memory(n,T)
        self.c = c = pt.sim.target_circuit(m,'depolarizing')
        self.ref_text = str(c)
        edges = pt.edges_from_dem(m,c)
        self.full = st = pt.c.Strip(m,edges,n)
        pt.c.check_free_representatives(st)
        self.conv,self.ix = pt.layout(m,st)
        a,k = st.local[1],st.k
        assert set(a.edges)=={e for e in edges if min(v[1] for v in e)>=k and max(v[1] for v in e)>k}
        self.before = pt.c.Match(a.edges,{v for v in a.vertices if v[2]<T})
        self.old = np.array([v[2]<T for v in a.vertices])
        self.oldp = np.array([v[2]<T for v in st.ports])
        assert st.ports==[(x,k,t) for x in range(1,n) for t in range(T+1)]
        assert self.old.sum()==k*(n-1)*T
        self.K = len(st.ports)
        assert self.K+1==(n-1)*(T+1)+1
        first_final = min(m.final.values())
        assert all(max(m.checks[i])<first_final for i,v in enumerate(m.xy) if v[2]<T)
        self.ref_before = pt.sim.compact_local(self.before,st.ports)
        self.ref,self.bottom,self.seam = [pt.sim.compact_local(st.local[s],st.ports if s else []) for s in (1,-1,0)]
        # Only the detector layout and the data-readout indices are needed for sampling.
        del m.rec_masks,m.ops,m.idles
    def select(self,u):
        assert u in PILOT
        # Keep both Bell rates, gates, order, observables and final measurements fixed.
        text = self.ref_text.replace('(0.001)',f'({u/1000:g})')
        self.c=pt.stim.Circuit(text)
        assert str(self.c)==text and text.count('(0.01)')==self.ref_text.count('(0.01)')>0
        assert text.count(f'({u/1000:g})')==self.ref_text.count('(0.001)')>0
        self.c_hash=hashlib.sha256(text.encode()).hexdigest()

# Same state and wire code as the commitment experiment. Separate T (time labels) from n (rough boundaries).
class Plan(previous.Plan):
    """Public split, graph, indices and bit counts. No shot-specific data."""
    def __init__(self, o, h, labels):
        n, k, K = o.n, o.full.k, o.K
        self.n, self.h, self.K = n, h, K
        s = self.s = o.T+1-h
        A = o.full.local[1]
        self.D = (n-1)*(k+1)
        self.L = (n-1)*h
        self.P = (n-1)*s
        self.a_idx = indices(A.vertices, s)
        self.p_idx = indices(o.full.ports, s)
        self.past = np.flatnonzero([v[2]<s for v in o.full.ports])
        self.early_idx = np.flatnonzero([v[2]<s for v in o.full.ports if v[2]<o.T])
        self.ports = [o.full.ports[i] for i in self.p_idx]
        interior = {A.vertices[i] for i in self.a_idx}
        self.tail = pt.c.Match([e for e in A.edges if times(e)[0]>=s], interior)
        assert self.tail.vertices == [A.vertices[i] for i in self.a_idx]
        assert self.P+self.L == K and len(self.ports) == self.L
        assert len(self.a_idx)+self.L == self.D*h
        self.decoder = pt.sim.compact_local(self.tail, self.ports)
        assert self.decoder.num_fault_ids == self.L+1
        # Detector order on the wire is time-major. The receiver knows this permutation.
        vertices = self.tail.vertices + self.ports
        self.order = np.argsort([v[2] for v in vertices], kind="stable")
        self.undo = np.argsort(self.order)
        assert [vertices[j][2] for j in self.order] == [t for t in range(s,o.T+1) for _ in range(self.D)]
        loc = {v:i for i,v in enumerate(vertices)}
        # Only possible endpoints of retained boundary representatives are transmitted.
        # The support is determined by the graph, never by the sample.
        by_vertex = {}
        self.subtract = []
        for j,e in enumerate(labels):
            lo, hi = times(e)
            if lo >= s and e[0][0] == 0:
                self.subtract.append(j)
            if lo < s <= hi:
                v, = [v for v in e if v[2]==s]
                if v in loc:
                    by_vertex.setdefault(loc[v], []).append(j)
                else:
                    assert v[0] in (0, n)
        self.dest = np.array(sorted(by_vertex), dtype=int)
        self.groups = []
        for r in range(max(map(len, by_vertex.values()), default=0)):
            ds = [i for i,v in enumerate(self.dest) if len(by_vertex[v])>r]
            self.groups.append((ds,[by_vertex[self.dest[i]][r] for i in ds]))
        self.R = len(self.dest)
        assert self.R <= self.D and (s or self.R==0)
        self.state = self.R + int(s>0)
        self.count = dict(h=h, s=s, carry=self.R, carry_ports=int((self.dest>=len(interior)).sum()),
                          early=self.P, late=self.L+1, total=K+1, raw_early=self.P+self.state,
                          raw_late=h*self.D, raw_total=self.P+self.state+h*self.D,
                          raw_asap_early=self.P+self.state+(h-1)*self.D, raw_asap_late=self.D)
        assert self.count['raw_total'] == self.count['raw_asap_early'] + self.D

class Setup(previous.Setup):
    def __init__(self,o):
        self.o = o
        A = o.full.local[1]
        assert all(hi-lo<=1 for lo,hi in map(times,A.edges))
        floor = o.T+1-max(HS)
        retained = set()
        for _,_,edge in o.before.decoder.edges():
            j, = edge["fault_ids"]
            retained.add(o.before.edges[j])
        # For the frozen frame, remove the part of the provisional left parity
        # entirely in the suffix. Read individual edge labels only where needed.
        labels = sorted(e for e in retained if
                        (times(e)[1] >= floor and times(e)[0]<times(e)[1]) or
                        (e[0][0]==0 and times(e)[0]>=floor))
        self.read = core.CutChannels(o.before, o.full.ports, labels)
        self.plans = [Plan(o,h,labels) for h in HS]


    def compare(self,a,ap,b,bp,only_one=False,check=False):
        o=self.o
        plans=self.plans[:1] if only_one else self.plans
        # Read all completed ancilla rounds, never the final plane.
        past = a.reshape(len(a),-1,o.T+1)[:,:,:o.T].copy().reshape(len(a),-1)
        shares = ap[:,o.oldp]
        tags=self.read.decode_batch(past)
        prior,mask=tags[:,:o.K+1],tags[:,o.K+1:]
        if check:
            assert np.array_equal(past,a[:,o.old])
            assert np.array_equal(prior,o.ref_before.decode_batch(past))
        frozen=[p.freeze(shares,prior,mask) for p in plans]
        up,dn=pt.solve([o.ref,o.bottom],a,b,a.shape[1])
        ref,wire=pt.close(up,dn,ap,bp,o.seam,o.K)
        full=np.unpackbits(wire,axis=1,count=o.K+1,bitorder="little")
        rows=[]
        for p,state in zip(plans,frozen,strict=True):
            comp,raw=p.pair(state,a[:,p.a_idx],ap[:,p.p_idx])
            changed=np.any(comp!=full,axis=1)
            # B is deterministic. Only different packets need another seam solve.
            decision=ref.copy()
            if np.any(changed):
                r=comp[changed]
                decision[changed]=o.decision(dn[changed],bp[changed],r[:,:-1],r[:,-1])
            if check:
                assert np.array_equal(decision,o.decision(dn,bp,raw[:,:-1],raw[:,-1]))
            rows.append((decision,changed,np.any(state[2],axis=1)))
        return ref,np.asarray(rows,dtype=np.uint8)

def run_cell(model,u,pilot):
    o=model.o
    n,T=o.n,o.T
    count=M if pilot else N
    rand=seed(n,T,u,pilot)
    start=time.perf_counter()
    o.select(u)
    tapes=o.tapes(rand)
    w=1 if pilot else len(HS)
    reference=np.empty(count,dtype=np.uint8)
    truth=np.empty_like(reference)
    outcomes=np.empty((w,3,count),dtype=np.uint8)
    for j in range(0,count,BATCH):
        j2=min(count,j+BATCH)
        a,ap,b,bp,_,truth[j:j2],_,_=o.shots(tapes,j2-j)
        reference[j:j2],outcomes[:,:,j:j2]=model.compare(a,ap,b,bp,pilot,j==0 or j2==count)
        if not pilot and T>=64 and n==15 and (j//BATCH+1)%100==0:
            print(n,T,u,j2,round(time.perf_counter()-start,1),flush=True)
    meta=dict(n=n,T=T,u=u,N=count,seed=rand,hidden_seed=rand+1,batch=BATCH,pilot=pilot,
              stim=pt.stim.__version__,numpy=np.__version__,pymatching=pt.pymatching.__version__,
              python=sys.version.split()[0],circuit=o.c_hash,design=DESIGN,
              counts=[p.count for p in model.plans[:w]], seconds=round(time.perf_counter()-start,3))
    results=dict(n=n,T=T,u=u,N=count,seed=rand,ref=int((reference!=truth).sum()),
                 errors=(outcomes[:,0]!=truth).sum(axis=1).tolist(),
                 changed=(outcomes[:,0]!=reference).sum(axis=1).tolist(),
                 seconds=meta['seconds'],circuit=o.c_hash)
    if not pilot:
        np.savez_compressed(HERE/'data'/f'{n:02d}_{T:03d}_{u}.npz',meta=json.dumps(meta),
                 truth=truth,reference=reference,decisions=outcomes[:,0],packet_changed=outcomes[:,1],
                 carry_nonzero=outcomes[:,2])
    print(n,T,u,'reference',results['ref'],'disagreements',results['changed'],meta['seconds'],flush=True)
    return results

def series(n,T,levels,pilot):
    start=time.perf_counter()
    model=Setup(Memory(n,T))
    print('ready',n,T,round(time.perf_counter()-start,1),flush=True)
    return [run_cell(model,u,pilot) for u in levels]

def pick(pilot):
    tally={u:min(x["changed"][0] for x in pilot if x["u"]==u) for u in PILOT[1:]}
    return next((u for u in PILOT[1:] if tally[u]>=20),max(tally,key=tally.get))

def choose():
    with ProcessPoolExecutor(max_workers=2) as ex:
        jobs=[ex.submit(series,n,25,PILOT,True) for n in NS]
        runs=[x for job in jobs for x in job.result()]
    chosen=pick(runs)
    selection=dict(design=DESIGN,local_per_mille=chosen,utc=datetime.now(timezone.utc).isoformat(),runs=runs)
    path=HERE/'pilot.json'
    if path.exists():
        old=json.loads(path.read_text())
        for pair in zip(runs,old['runs'],strict=True):
            assert all(pair[0][k]==pair[1][k] for k in runs[0] if k!='seconds')
        assert chosen==old['local_per_mille']
    else:
        path.write_text(json.dumps(selection,indent=2)+'\n',encoding='utf8')
    print('selected u',chosen,flush=True)

def verify_chain(n,T,u):
    """An independent check on explicit edge sets, including dense synthetic inputs."""
    o = Memory(n,T)
    o.select(u)
    model = Setup(o)
    seed = core.seed(n)+552
    a,ap,b,bp,*_ = o.shots(o.tapes(seed),256)
    model.compare(a,ap,b,bp,check=True)
    rng = np.random.default_rng(seed+2)
    a = np.vstack((a[:32], rng.integers(0,2,(64,a.shape[1]),dtype=np.uint8)))
    ap = np.vstack((ap[:32], rng.integers(0,2,(64,ap.shape[1]),dtype=np.uint8)))
    _,frozen = model.early(a[:,o.old],ap[:,o.oldp])
    A = o.full.local[1]
    def chains(graph,ports,z):
        tags = core.CutChannels(graph,ports,graph.edges).decode_batch(np.ascontiguousarray(z))
        return [{graph.edges[j] for j in np.flatnonzero(row)} for row in tags[:,len(ports)+1:]]
    before = chains(o.before,o.full.ports,a[:,o.old])
    nonzero = 0
    for p,fr in zip(model.plans, frozen, strict=True):
        x = a[:,p.a_idx]
        packed,_ = p.pair(fr,x,ap[:,p.p_idx])
        old = [{e for e in chain if min(v[2] for v in e)<p.s} for chain in before]
        for j,chain in enumerate(old):
            ends = pt.c.boundary(chain)
            assert pt.c.left(chain)==fr[1][j]
            for i,v in enumerate(p.tail.vertices):
                if v in ends:
                    assert v[2]==p.s
                    x[j,i] ^= 1
                    nonzero += 1
        tails = chains(p.tail,p.ports,x)
        for j,(fixed,late) in enumerate(zip(old,tails,strict=True)):
            assert fixed.isdisjoint(late)
            combined = fixed|late
            ends = pt.c.boundary(combined)
            assert all((v in ends)==a[j,i] for i,v in enumerate(A.vertices))
            assert all(((v in ends)^ap[j,i])==packed[j,i] for i,v in enumerate(o.full.ports))
            assert pt.c.left(combined)==packed[j,-1]
    assert nonzero
    return dict(n=n,T=T,u=u,seed=seed,physical=256,chains=len(a)*len(HS),residual_endpoints=nonzero)


def selected():
    pilot=json.loads((HERE/'pilot.json').read_text(encoding='utf8'))
    assert pilot['design']==DESIGN
    assert [(x['n'],x['T'],x['u'],x['N'],x['seed']) for x in pilot['runs']]==[
        (n,25,u,M,seed(n,25,u,True)) for n in NS for u in PILOT]
    assert pilot['local_per_mille']==pick(pilot['runs'])
    return pilot['local_per_mille']

def check():
    for n in NS:
        print(verify_chain(n,10,selected()),flush=True)
        o=Memory(n,n)
        model=Setup(o)
        o.select(1)
        with np.load(BASE/'commitment'/'data'/f'{n:02d}.npz') as f:
            assert o.c_hash==json.loads(str(f['meta']))['circuit_hash']
            tapes=o.tapes(core.seed(n))
            for j in range(0,4096,BATCH):
                a,ap,b,bp,_,y,_,_=o.shots(tapes,BATCH)
                z=slice(j,j+BATCH)
                oracle,outputs=model.compare(a,ap,b,bp,check=True)
                assert np.array_equal(oracle,f['reference'][z]) and np.array_equal(y,f['truth'][z])
                for i,key in enumerate(('compact','packet_changed','carry_nonzero')):
                    assert np.array_equal(outputs[:,i],f[key][:,z])
        print(n,'matched the commitment experiment on 4096 blocks',flush=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--sizes',type=int,choices=NS,nargs='+',default=NS)
    parser.add_argument('--rounds',type=int,choices=TS,nargs='+',default=TS)
    args=parser.parse_args()
    if args.pilot:
        choose()
        return
    if args.check:
        check()
        return
    u=selected()
    (HERE/'data').mkdir(exist_ok=True)
    work=[]
    for n in sorted(set(args.sizes),reverse=True):
        for T in sorted(set(args.rounds),reverse=True):
            # Independent streams per noise level. Reuse geometry on smaller jobs.
            if n==15 and T==250:
                work.extend([(n,T,[u]),(n,T,[1])])
            else:
                work.append((n,T,[1,u]))
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        jobs=[ex.submit(series,n,T,rates,False) for n,T,rates in work]
        for job in as_completed(jobs):
            job.result()
    print('Completed',sum(len(rates) for n,T,rates in work),'conditions.',flush=True)

if __name__=='__main__':
    main()
