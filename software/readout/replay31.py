"""Diagnose the block where contacts changed without any change on the tilted cut."""
from one_cube import *
def run():
    n=31;f=np.load(DATA/'31.npz')
    rare=np.flatnonzero((f['changes']>0)&(f['cut']==0))
    assert rare.size==1
    idx=int(rare[0]);print('replay',idx,flush=True)
    o=Memory(n)
    tapes=o.tapes(seed(n))
    for _ in range(idx//BATCH):
        tapes[0].sample(BATCH,bit_packed=True)
        tapes[1].integers(0,2,BATCH,dtype=np.uint8)
    inputs=o.shots(tapes,BATCH);i=idx%BATCH
    a,ap,b,bp,_,truth,_,_=inputs
    prev,post,fr,dc,dn,y,w=o.decodes(inputs[:4])
    assert np.array_equal(f['original'][idx-i:idx-i+BATCH],y)
    pair=OneCube(o);mask=pair.all
    synd=frozenset(o.full.local[1].vertices[t] for t in np.flatnonzero(a[i]))
    shares=frozenset(o.full.ports[t] for t in np.flatnonzero(ap[i]))
    prior=synd & pair.G.before
    first=pair.before(prior,shares & set(pair.oldports),mask,o.literal_pre)
    second,changes,_=pair.after(synd,shares,mask,o.literal_post)
    rec=pair.receive(first,second)
    stats={'n':n,'shot_zero_based':idx}
    for mode,C0,C1 in [('unit',o.before.solve(prior),o.full.local[1].solve(synd)),
                       ('lex',pair.G.prior.solve(prior),pair.G.full.solve(synd))]:
        P=set(C0^C1)
        cut=P.intersection(o.cut)
        update=set(pt.c.boundary(P))&set(pair.oldports)
        detached=[sorted(x) for x in nx.connected_components(nx.Graph(list(P))) if max(v[2] for v in x)<n]
        stats[mode]=dict(costs=[len(C0),len(C1)],cut=len(cut),updated=sorted(update),detached=detached)
        if mode=='lex':
            assert not detached and len(cut)==changes
            assert rec[0]==(pt.c.boundary(C1)^shares)&set(o.full.ports) and rec[1]==pt.c.left(C1)
            assert len(cut)>0 or not update
        else:
            assert len(cut)==f['cut'][idx] and len(update)==f['changes'][idx]
            assert set(update)=={v for v,t in zip([v for v in o.full.ports if v[2]<n],prev[i]^post[i,o.oldp]) if t}
    assert stats['unit']['costs']==stats['lex']['costs']
    print(stats,flush=True)
    (DATA/'replay31.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':run()
