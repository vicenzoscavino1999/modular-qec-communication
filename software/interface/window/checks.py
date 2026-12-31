"""Controls on the old A records and separately constructed edge sets."""
from model import ROOT, Memory, np, T, pairs, pt, core, kcount, commit
from protocol import Experiment
from window import send
import json

def run():
    m=Memory()
    exp=Experiment(m)
    with np.load(ROOT/'baseline'/'results'/'paired_1.npz',allow_pickle=False) as d:
        seed=json.loads(str(d['meta']))['seed']
        assert seed==291220265101
        a,ap,b,bp,y,word,hidden=next(m.sample(seed,1024,raw=True))
        tab=exp.evaluate(a,ap,b,bp)
        assert np.array_equal(y,d['truth'][:len(y)])
        idx=pairs.index((7,7))
        for col,k in enumerate(['ref','compact','forwarded','packet_changed','residual']):
            expected=d[k] if k=='ref' else d[k][0]
            assert np.array_equal(tab[idx,col],expected[:len(y)]),k
    print('Original A matched',len(y),flush=True)
    bits=np.unpackbits(word,axis=1,count=len(m.m.rec_owners),bitorder='little')
    assert np.array_equal(np.bitwise_xor.reduce(bits[:,m.m.obs],axis=1)^hidden,y)
    first=exp.prefix(a,ap)
    rng=np.random.default_rng(291220267999)
    final=list(m.m.final.values())
    bits[:,final]^=rng.integers(0,2,(len(y),len(final)),dtype=np.uint8)
    det,_=m.conv.convert(measurements=np.packbits(bits,axis=1,bitorder='little'),separate_observables=True)
    aa,ss,*_=np.split(det.view(np.uint8),np.cumsum([len(g) for g in m.ix[:3]]),axis=1)
    second=exp.prefix(aa,ss)
    for r,left,right in zip(exp.routes,first,second,strict=True):
        assert np.all(np.any(a[:,r.a_idx]!=aa[:,r.a_idx],axis=1))
        for x,z in zip((*left[:2],*left[2]),(*right[:2],*right[2]),strict=True):
            assert np.array_equal(x,z)
    print('Final-plane perturbation: prefixes match',flush=True)
    # Test 24 simulated and 16 synthetic cases. Extra labels are grouped so that
    # extracting chosen edges does not change tie handling in small-output MWPM.
    def mix(x):
        return np.vstack((x[:24],(rng.random((16,x.shape[1]))<.035).astype(np.uint8)))
    a,ap,b,bp=map(mix,(a,ap,b,bp))
    tests=exp.evaluate(a,ap,b,bp,details=True)
    for r,(flags,rec,refbuf) in zip(exp.routes,tests,strict=True):
        loc=exp.local[r.w]
        narrow=m.strips[r.l]
        st=pt.window(loc.st,narrow)
        odd=lambda vs,vals:{v for v,on in zip(vs,vals) if on}
        dense=core.CutChannels(loc.tail,r.ports,loc.tail.edges)
        for j in range(len(a)):
            ua=odd(st.local[1].vertices,a[j])|odd(narrow.ports,ap[j])
            ub=odd(st.local[-1].vertices,b[j])|odd(narrow.ports,bp[j])
            assert st.send(ua)==(r.K+1,refbuf[j].tobytes())
            assert st.receive(ub,st.send(ua))==flags[0][j]
            past=loc.before.solve({v for v in ua if v[2]<T})
            target=(ua^pt.c.boundary(past)).intersection(loc.tail.vertices)
            row=np.array([[v in target for v in loc.tail.vertices]],dtype=np.uint8)
            tags=dense.decode_batch(row)[0]
            tail={loc.tail.edges[i] for i in np.flatnonzero(tags[r.l:])}
            assert len(tail)==len(loc.tail.solve(target))
            assert not past.intersection(tail)
            chosen=past|tail
            diff=pt.c.boundary(chosen)^ua
            assert not diff.intersection(st.local[1].vertices)
            assert np.array_equal([v in diff for v in narrow.ports]+[pt.c.left(chosen)],rec[j])
            msg=(r.K+1,send(rec[j:j+1],r.K+1)[0].tobytes())
            assert st.receive(ub,msg)==flags[1][j]==flags[2][j]
        # Both half-records are already restricted by W,L here.
        a0,b0=a[:,:loc.z],b[:,:loc.z]
        pri,mask=loc.earlier(a0[:,loc.past])
        e1,e2,state=r.encode_past(ap[:,r.past],pri,mask)
        f1,f2=r.encode_final(state,a0[:,r.a_idx],ap[:,r.p_idx])
        assert np.array_equal(r.compact(e1,f1),rec) and np.array_equal(r.forwarded(e2,f2),rec)
        dn=loc.dec[1].decode_batch(np.ascontiguousarray(b0))
        assert np.array_equal(r.receiver(rec,dn,bp[:,:r.K]),flags[1])
        print('PASS W,L',r.w,r.l,r.count,flush=True)
    meta=dict(A_matches=1024,perturbed=1024,physical=24,synthetic=16,route_block_checks=40*len(pairs),
              prefix_route_perturbations=1024*len(pairs),budgets=[r.count for r in exp.routes])
    (ROOT/'checks.json').write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':run()
