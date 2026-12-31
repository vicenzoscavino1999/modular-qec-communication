"""Extra integer-tie control on the one-cube region. No new estimates of logical risk."""
from exact import *
from scipy.sparse import csc_matrix
from functools import lru_cache
from types import SimpleNamespace
import networkx as nx

class SparseLex:
    # An optimal support oracle avoids 80,000-bit weights on a dense metric graph.
    def __init__(self,edges,real):
        self.E=sorted(edges)
        self.real=set(real)
        self.index={u:i for i,u in enumerate(sorted(real))}
        pairs=set()
        rows=[];cols=[];self.keep=[]
        for e in self.E:
            ends=tuple(self.index[v] for v in e if v in self.real)
            if ends and ends not in pairs:
                pairs.add(ends)
                rows.extend(ends);cols.extend([len(self.keep)]*len(ends))
                self.keep.append(e)
        self.H=csc_matrix((np.ones(len(cols),dtype='u1'),(rows,cols)),shape=(len(real),len(self.keep)))
        self.pm=pt.pymatching.Matching.from_check_matrix(self.H,weights=1,merge_strategy='keep-original')
    @lru_cache(maxsize=4)
    def solve(self,syndrome):
        assert syndrome<=self.real
        if not syndrome:return frozenset()
        y=np.zeros(len(self.real),dtype='u1')
        for v in syndrome:y[self.index[v]]=1
        F=self.pm.decode(y)
        K=int(F.sum());B=1<<(K+1).bit_length()
        assert K+1<B<=4096
        U=F.astype(bool)
        # Penalize the known union by one integral unit. Cardinality has priority.
        # An outside optimum exists iff this objective returns a fresh edge.
        while True:
            costs=np.where(U,B,B-1).astype('float64')
            alt=pt.pymatching.Matching.from_check_matrix(self.H,weights=costs,merge_strategy='keep-original').decode(y)
            assert int(alt.sum())==K
            if not np.any(alt[~U]):break
            U|=alt.astype(bool)
        chosen={self.keep[i] for i in np.flatnonzero(F)}
        union=[self.keep[i] for i in np.flatnonzero(U)]
        assert pt.c.boundary(chosen)&self.real==syndrome
        if len(union)==K:return frozenset(chosen)
        # Components need not share a tariff at free terminals. Keeping physical
        # terminals grouped is also sound. Only refit components with extra edges.
        g=nx.Graph();g.add_edges_from(union)
        answer=set()
        for cc in nx.connected_components(g):
            es=sorted(tuple(sorted(e)) for e in g.subgraph(cc).edges())
            if all(e in chosen for e in es):
                answer.update(es);continue
            L=len(es)
            weights={e:(1<<L)-(1<<(L-1-i)) for i,e in enumerate(es)}
            match=mg.Join(es,cc&self.real,weights)
            ans=match.solve(frozenset(syndrome & cc))
            answer.update(ans)
            mg.Join.solve.cache_clear();mg.Join.source.cache_clear()
        assert len(answer)==K and pt.c.boundary(answer)&self.real==syndrome
        return frozenset(answer)

class OneCube(tm.Pair):
    def __init__(self,o):
        self.n=n=o.n
        self.s=10**15;self.r=10**10;self.width=n.bit_length()
        self.wall=self.all=frozenset({(0,0,0)})
        self.E=E=o.full.local[1].edges
        full=SparseLex(E,set(o.full.local[1].vertices))
        prior=SparseLex(E,set(o.before.vertices))
        self.oldports=sorted([v for v in o.full.ports if v[-1]<n],key=lambda v:(v[-1],v[0]))
        self.endports=sorted([v for v in o.full.ports if v[-1]==n])
        self.G=SimpleNamespace(full=full,prior=prior,live=full.real,before=prior.real,ports=o.full.ports)
        def V(v):
            x,y,t=v
            return n-t>min(x,n-x,y-n//2)
        inside=[(v,w) for v,w in E if V(v) and V(w)]
        assert set(o.cut)=={(u,v) for u,v in E if V(u)!=V(v)}
        self.region_data=(sorted(o.inside),o.cut,{(0,0,0):o.cut},SparseLex(inside,o.inside))
    def region(self,m):
        assert m==self.all
        return self.region_data

def check(n,count,write=True):
    assert 0<count<=BATCH
    start=time.perf_counter()
    print('Start control',n,count,flush=True)
    o=Memory(n)
    pair=OneCube(o);full=pair.G.full;early=pair.G.prior
    direct=tm.Pair(n,10**15,10**10) if n<=11 else None
    tape=o.tapes(seed(n))
    a,ap,b,bp,_,truth,_,_=inputs=o.shots(tape,BATCH)
    prev,post,fr,dc,dn,y,w=o.decodes(inputs[:4])
    basefile=np.load(DATA/f'{n:02d}.npz')
    assert np.array_equal(basefile['truth'][:BATCH],truth) and np.array_equal(basefile['original'][:BATCH],y)
    h=np.zeros(n,dtype='i8')
    stats=Counter()
    print('Prepared',n,round(time.perf_counter()-start,1),flush=True)
    for i in range(count):
        synd=frozenset(o.full.local[1].vertices[t] for t in np.flatnonzero(a[i]))
        shares=frozenset(o.full.ports[t] for t in np.flatnonzero(ap[i]))
        past=frozenset(synd & early.real)
        oldshare=shares&set(pair.oldports)
        f=pair.before(past,oldshare,pair.all,o.literal_pre)
        g,changes,jumps=pair.after(synd,shares,pair.all,o.literal_post)
        rec=pair.receive(f,g)
        assert len(f)==o.literal_pre and len(g)==o.literal_post and not jumps
        current=full.solve(synd);prior=early.solve(past)
        oldcontact=(pt.c.boundary(prior)^shares)&set(pair.oldports)
        newcontact=(pt.c.boundary(current)^shares)&set(pair.G.ports)
        R=pair.region_data[-1]
        assert rec[0]==newcontact and rec[1]==pt.c.left(current)
        assert rec[2]==current.intersection(R.E) and rec[3]==current.intersection(o.cut)
        if direct:
            f0=direct.before(past,oldshare,direct.all,o.literal_pre)
            g0,cc,_=direct.after(synd,shares,direct.all,o.literal_post)
            assert f0==f and g0==g and rec==direct.receive(f0,g0)
            assert current==direct.G.full.solve(synd) and prior==direct.G.prior.solve(past)
        delta=(newcontact & set(pair.oldports))^oldcontact
        for v in delta:h[n-v[-1]-1]+=1
        assert all(any(v[-1]==n for v in cc) for cc in nx.connected_components(nx.Graph(list(current^prior))))
        stats.update(dict(cases=1,cut_flips=changes,contact_flips=len(delta),bits=n*n,
                          exact_contact_frame_mismatch=0))
        if i==0 or (i+1)%16==0:print('Control',n,i+1,round(time.perf_counter()-start,2),flush=True)
    result=dict(n=n,shots=count,seed=seed(n),matched_across_all_edges=bool(direct),age=h.tolist(),counts=dict(stats),time_s=time.perf_counter()-start)
    if write:(DATA/f'cube_{n:02d}.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Finished',n,stats,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--sizes',type=int,nargs='+',default=[7,11,15,21,31])
    parser.add_argument('--shots',type=int,default=64)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.workers==1:
        for n in args.sizes:check(n,args.shots)
    else:
        with ProcessPoolExecutor(max_workers=args.workers,max_tasks_per_child=1) as pool:
            tasks=[pool.submit(check,n,args.shots) for n in sorted(args.sizes,reverse=True)]
            for task in as_completed(tasks):task.result()
