"""Physical prefix test, scalar matching and independent edge-set reconstruction."""
from circuit import core,ROOT, np, pt, commit, T, N, W, K, Z, HASH
from window import Experiment, send
import json, sys

def checks(exp, sparse=False):
    o=exp.o
    a,ap,b,bp,truth,raw,hidden=o.sample(o.tapes(298480310),1024,True)
    rawwords=np.unpackbits(raw,axis=1,bitorder='little',count=len(o.m.rec_owners))
    assert np.array_equal(np.bitwise_xor.reduce(rawwords[:,o.m.obs],axis=1)^hidden,truth)
    originals=exp.early_packets(a[:,o.old],ap[:,o.oldp])
    rng=np.random.default_rng(291220264991)
    # Change only the destructive data readout, on both sides, for each block.
    final=list(o.m.final.values())
    rawwords[:,final]^=rng.integers(0,2,(len(a),len(final)),dtype=np.uint8)
    x,xp,_,_=o.unpack(np.packbits(rawwords,axis=1,bitorder='little'))
    assert np.array_equal(a[:,o.old],x[:,o.old]) and np.array_equal(ap[:,o.oldp],xp[:,o.oldp])
    assert np.all(np.any(a[:,~o.old]!=x[:,~o.old],axis=1))
    changed=exp.early_packets(x[:,o.old],xp[:,o.oldp])
    for left,right in zip(originals,changed,strict=True):
        for u,v in zip((*left[:2],*left[2]),(*right[:2],*right[2]),strict=True):
            assert np.array_equal(u,v)
    # Include dense artificial patterns, separately from all inferential samples.
    rng=np.random.default_rng(291220264992)
    def mix(x):
        base=rng.integers(0,2,(32,x.shape[1]),dtype=np.uint8)
        if sparse:
            base &= (rng.random(base.shape)<0.1)
        return np.vstack((x[:32],base))
    a,ap,b,bp=map(mix,(a,ap,b,bp))
    ref,detailed=exp.evaluate(a,ap,b,bp,examples=True)
    st=o.full
    def observed(v,z):
        return {v[i] for i in np.flatnonzero(z)}
    def packet(bits):
        return K+1,send(bits.reshape(1,-1),K+1)[0].tobytes()
    seen=[0]*4
    masks=[core.CutChannels(p.tail,p.ports,p.tail.edges) for p in exp.plans]
    tie_counts=[0]*4
    alternative_packets=[0]*4
    alternative_physical=[0]*4
    # Extra labels can change the matching library's choice among equal-weight
    # paths. Recover explicit edges in groups preserving the output-width class.
    # The unrestricted edge logger still gives an independent optimum weight.
    for j in range(len(a)):
        owned=observed(st.local[1].vertices,a[j])|observed(st.ports,ap[j])
        other=observed(st.local[-1].vertices,b[j])|observed(st.ports,bp[j])
        assert ref[j]==st.receive(other,st.send(owned))
        chain=o.before.solve({v for v in owned if v[2]<T})
        for i,(p,((y,yr,_,_),messages)) in enumerate(zip(exp.plans,detailed,strict=True)):
            fixed={e for e in chain if commit.times(e)[0]<p.s}
            boundary=pt.c.boundary(fixed)
            internal=boundary.intersection(p.tail.vertices)
            assert all(v[2]==p.s for v in internal)
            seen[i]+=len(internal)
            spots=(owned^boundary).intersection(p.tail.vertices)
            trial=p.tail.solve(spots)
            values=np.array([[v in spots for v in p.tail.vertices]],dtype=np.uint8)
            tagged=masks[i].decode_batch(values)[0]
            tail={p.tail.edges[u] for u in np.flatnonzero(tagged[p.L+1:])}
            assert len(tail)==len(trial), (i,j,'weights',len(tail),len(trial))
            assert not (pt.c.boundary(tail)^spots).intersection(p.tail.vertices)
            if trial!=tail:
                tie_counts[i]+=1
                if tie_counts[i]==1:print('Different equal-weight paths',j,p.h,len(tail),len(tail^trial),flush=True)
            assert not tail.intersection(fixed)
            total=fixed|tail
            ends=pt.c.boundary(total)
            assert not (ends^owned).intersection(st.local[1].vertices)
            reported=[v in (ends^owned) for v in st.ports]+[pt.c.left(total)]
            if not np.array_equal(messages[j],reported):
                print('Disagreement',j,p.h,'columns',np.flatnonzero(messages[j]!=reported),'tail weights',len(trial),len(tail),flush=True)
            assert np.array_equal(messages[j],reported)
            other_ends=pt.c.boundary(fixed|trial)^owned
            alt=[v in other_ends for v in st.ports]+[pt.c.left(fixed|trial)]
            if not np.array_equal(alt,reported):
                alternative_packets[i]+=1
                if j<32:
                    alternative_physical[i]+=1
            assert st.receive(other,packet(messages[j]))==y[j]==yr[j]
    assert all(seen)
    result=dict(circuit=HASH,readout_perturbations=len(raw),schedules_tested=2*len(raw)*4,
                prefix_differences=0,physical=32,synthetic=32,window_chain_tests=len(a)*4,
                alternative_path_ties=tie_counts,alternative_packets=alternative_packets,
                altered_physical_packets=alternative_physical,residual_endpoints=seen,windows=[p.count for p in exp.plans])
    print('PASS prefix, scalar and edge tests:',{k:v for k,v in result.items() if k!='windows'},flush=True)
    return result

if __name__=='__main__':
    sparse='--sparse' in sys.argv
    out=checks(Experiment(),sparse)
    (ROOT/'controls').mkdir(exist_ok=True)
    (ROOT/'controls'/('sparse.json' if sparse else 'tests.json')).write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
