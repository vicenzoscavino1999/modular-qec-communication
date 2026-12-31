"""Exact small-distance control of the two stages with the published integer tie rule."""
from experiment import *
sys.path.insert(0,str(SRC/'bounds'))
import two_messages as tm
import matching as mg

def control(n,N,write=True):
    tick=time.perf_counter()
    print('Exact',n,N,flush=True)
    o=Memory(n)
    pair=tm.Pair(n,10**15,10**10)
    G=pair.G
    assert set(o.cut)==set(pair.region(pair.all)[1]) and set(G.full.E)==set(o.full.local[1].edges)
    assert pair.wall==pair.all==frozenset({(0,0,0)})
    s=seed(n)
    tapes=o.tapes(s)
    stats=Counter()
    ages=np.zeros(n,dtype='i8')
    seam=set(G.ports)
    old=set(pair.oldports)
    assert N%BATCH==0
    matched={k:[] for k in ('changes','cut','original','truth','late')}
    for j in range(0,N,BATCH):
        shots=o.shots(tapes,BATCH)
        a,ap,b,bp,_,truth,_,_=shots
        prev,post,fr,dc,down,ref,wire=o.decodes(shots[:4])
        d=(post[:,o.oldp]^prev).astype('u1')
        late,updates,_=sender(prev,post,fr,n)
        for name,val in zip(matched,(d.sum(axis=1),dc.sum(axis=1),ref,truth,[n+len(c) for c in updates]),strict=True):
            matched[name].append(val)
        exact=np.empty_like(post);xf=np.empty_like(fr);prior=np.empty_like(prev)
        for i in range(BATCH):
            synd=frozenset(o.full.local[1].vertices[t] for t in np.flatnonzero(a[i]))
            shares=frozenset(o.full.ports[t] for t in np.flatnonzero(ap[i]))
            past=frozenset(synd & G.before)
            # Region is deterministic. No terminal data enters the first call.
            msg0=pair.before(past,shares & old,pair.all,o.literal_pre)
            msg1,nb,jumps=pair.after(synd,shares,pair.all,o.literal_post)
            assert len(msg0)==o.literal_pre and len(msg1)==o.literal_post and not jumps
            rec=pair.receive(msg0,msg1)
            c=G.full.solve(synd)
            cm=G.prior.solve(past)
            true=(pt.c.boundary(c)^shares)&seam
            pr=(pt.c.boundary(cm)^shares)&old
            assert rec[0]==true and rec[1]==pt.c.left(c)
            assert rec[3]==c.intersection(o.cut)
            assert rec[2]==c.intersection(pair.region(pair.all)[3].E)
            assert nb==len((cm^c).intersection(o.cut))
            changed=(true&old)^pr
            for v in changed:ages[n-v[2]-1]+=1
            stats.update(dict(cases=1,cut_flips=nb,cut_nonzero=int(nb>0),
                        contact_flips=len(changed),contact_nonzero=int(bool(changed)),
                        mismatch_literal=0,exposed_bits=n*n))
            # Every changed component must reach readout under the exact tie rule.
            P=set(cm^c)
            if P:
                import networkx as nx
                assert all(any(v[2]==n for v in comp) for comp in nx.connected_components(nx.Graph(list(P))))
            exact[i]=[v in rec[0] for v in o.full.ports];xf[i]=rec[1]
            prior[i]=[v in pr for v in o.full.ports if v[2]<n]
        final,payload,delta=sender(prior,exact,xf,n)
        rp,rl=receiver(np.packbits(prior,axis=1),final,payload,n)
        assert np.array_equal(rp,exact) and np.array_equal(rl,xf)
        truth_lex=o.decision(down,bp,exact,xf)
        assert np.array_equal(truth_lex,o.decision(down,bp,rp,rl))
        stats.update(dict(literal_vs_pymatching_packet=int(np.count_nonzero(np.any(post!=exact,axis=1)|(xf!=fr))),
            literal_vs_pymatching_frame=int(np.count_nonzero(truth_lex!=ref)),
            updates_differ=int(np.count_nonzero(np.any(delta!=d,axis=1))),
            pymatching_changes=int(d.sum()),pymatching_cut=int(dc.sum()),
            errors_exact_A=int(np.count_nonzero(truth_lex!=truth)),errors_unit_A=int(np.count_nonzero(ref!=truth)),
            sum_late_projection=int(n*BATCH+sum(map(len,payload))),
            capped_overflow=sum(len(code)>n for code in payload)))
        if (j+BATCH)%1024==0:print('exact progress',n,j+BATCH,round(time.perf_counter()-tick,1),flush=True)
    res=dict(n=n,shots=N,seed=s,age=ages.tolist(),counts=dict(stats),
             first=o.literal_pre,last=o.literal_post,elapsed_s=time.perf_counter()-tick)
    assert stats['contact_flips']==sum(ages) and stats['cases']==N
    if write:
        (DATA/f'exact_{n:02d}.json').write_text(json.dumps(res,indent=2)+'\n',encoding='utf-8')
        np.savez_compressed(DATA/f'exact_pair_{n:02d}.npz',**{k:np.concatenate(v) for k,v in matched.items()})
    print('exact complete',res,flush=True)
    mg.Join.source.cache_clear()
    mg.Join.solve.cache_clear()
    tm.Pair.region.cache_clear()

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--sizes',type=int,nargs='+',default=[3,5,7,9,11])
    ap.add_argument('--shots',type=int,default=2048)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    for n in args.sizes:control(n,args.shots,not args.smoke)
