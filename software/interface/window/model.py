"""One-plane window on the calibrated circuit with the same readout rule as the width control."""
from pathlib import Path
import hashlib, sys, json
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'baseline'))
from circuit import get_circuit, pt, core, commit, np, N, T, HASH
from window import send, read
if not __debug__: raise RuntimeError('Run without -O')
DESIGN=ROOT/'design.json'
DIGEST=hashlib.sha256(DESIGN.read_bytes()).hexdigest()
assert DIGEST=='b41e1f89412dabb955607a04541573672c52f8d737d8a14fa96f4938290ffcfb'
cfg=json.loads(DESIGN.read_text(encoding='utf8'))
assert (cfg['circuit_sha256'],cfg['n'],cfg['T'],cfg['h'],cfg['coverage'])==(HASH,N,T,1,1)
pairs=list(map(tuple,cfg['pairs_W_L']))
assert pairs==[(w,l) for l in (6,7,8) for w in range(l,10)]
widths=sorted(set(w for w,l in pairs))
def zcount(w): return (w-1)*(N//2)*(T+1)
def kcount(l): return (l-1)*(T+1)

class Memory:
    def __init__(self):
        self.m,self.c=get_circuit()
        self.dir=ROOT/'results'
        pr=pt.edges_from_dem(self.m,self.c)
        whole=pt.c.Strip(self.m,pr,N)
        pt.c.check_free_representatives(whole)
        self.conv,self.ix=pt.layout(self.m,whole)
        self.strips={}
        self.decs={}
        first=min(self.m.final.values())
        assert all(max(self.m.checks[i])<first for i,v in enumerate(self.m.xy) if v[2]<T)
        for w in widths:
            s=pt.c.Strip(self.m,pr,w)
            pt.c.check_free_representatives(s)
            assert s.ports==whole.ports[:kcount(w)]
            assert all(s.local[d].vertices==whole.local[d].vertices[:zcount(w)] for d in (1,-1))
            self.strips[w]=s
            self.decs[w]=[pt.sim.compact_local(s.local[d],s.ports if d else []) for d in (1,-1,0)]

    def sample(self,seed,n,batch=1024,raw=False):
        sm=self.c.compile_sampler(seed=seed)
        gen=np.random.default_rng(seed+1)
        for j in range(0,n,batch):
            a,ap,b,bp,_,truth,word,hidden=pt.shots(self.m,sm,gen,self.conv,self.ix,min(batch,n-j))
            z=zcount(max(widths))
            k=kcount(max(l for _,l in pairs))
            obs=tuple(np.ascontiguousarray(arr[:,:size]) for arr,size in ((a,z),(ap,k),(b,z),(bp,k)))
            yield obs+(truth,word,hidden) if raw else obs+(truth,)

    def full_decisions(self,a,ap,b,bp):
        local={w:pt.solve(self.decs[w],a,b,zcount(w)) for w in widths}
        return [pt.close(*local[w],ap,bp,self.decs[l][2],kcount(l))[0] for w,l in pairs]

if __name__=='__main__':
    import csv
    base=ROOT.parents[1]/'memory'
    with (base/'width_results.csv').open(encoding='utf8',newline='') as f:
        expected={(int(r['W']),int(r['L'])):int(r['errors']) for r in csv.DictReader(f) if r['n']==r['T']=='31'}
    mem=Memory()
    counts=np.zeros(len(pairs),dtype=int)
    digest=hashlib.sha256()
    for j,(a,ap,b,bp,y) in enumerate(mem.sample(298480310,50000)):
        decisions=np.array(mem.full_decisions(a,ap,b,bp))
        digest.update(np.vstack((y,decisions)).tobytes())
        counts+=(decisions!=y).sum(axis=1)
        if j%16==0:print('Reference replay',j+1,flush=True)
    assert counts.tolist()==[expected[p] for p in pairs],counts
    record=dict(seed=298480310,blocks=50000,pairs=pairs,single_errors=counts.tolist(),sha256=digest.hexdigest())
    (ROOT/'control_reference.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf8')
    print('PASS all 9 archived single-packet counts',record,flush=True)
