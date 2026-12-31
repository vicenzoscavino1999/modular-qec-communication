"""Enumerate fault supports for the calibration decoder."""
from pathlib import Path
import sys,json,hashlib,os
if not __debug__:raise RuntimeError("Run without -O")
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'window'))
from model import pt,N,T,HASH
from collections import Counter

def parity(m,x):
    return tuple(m.final[m.data['h',x,y]] for y in range(N))

def check_chain(m):
    # The temporal sum telescopes exactly. Then the horizontal sum of stars leaves the two cuts.
    delta=set()
    for v,checks in zip(m.xy,m.checks,strict=True):
        if 1<=v[0]<=10:delta.symmetric_difference_update(checks)
    assert delta==set(parity(m,0))^set(parity(m,10))
    assert m.obs==list(parity(m,0))
    assert all({m.final[q] for q in m.row}.intersection(parity(m,x))=={m.final[m.row[x]]} for x in (0,10))
    # Determinism of the noiseless stabilizer products for both logical sectors.
    for bit in [False,True]:
        circ=m.circuit(noise=False,input_one=bit)
        circ.append("OBSERVABLE_INCLUDE",[pt.stim.target_rec(r-len(m.rec_owners)) for r in parity(m,10)],1)
        dem=circ.detector_error_model(allow_gauge_detectors=False)
        assert dem.num_errors==0 and dem.num_observables==2 and dem.num_detectors==len(m.xy)
        reference=circ.reference_sample()
        assert all(sum(int(reference[j]) for j in w)%2==0 for w in m.checks)
        for x in (0,10):assert sum(int(reference[j]) for j in parity(m,x))%2==int(bit)

def overlap(m,bands):
    # Superset: allow every interior star (even unreported ports).
    # Use OR in place of XOR all the way back through the Clifford schedule.
    masks=[0]*len(m.rec_owners)
    for (x,y,t),checks in zip(m.xy,m.checks,strict=True):
        for i,(a,b) in enumerate(bands):
            if a<x<b:
                for r in checks:masks[r]|=1<<i
    for i,(a,b) in enumerate(bands):
        for j in parity(m,a):masks[j]|=1<<i
    X=[0]*len(m.owners);Z=X.copy()
    counts=Counter()
    bytype=Counter()
    for op in reversed(m.ops):
        u=op.qs[0]
        if op.gate=='M':X[u],Z[u]=masks[op.rec],0
        # Union over all generators at a single physical location, not per Pauli term.
        used=0
        for j in op.qs:used|=X[j]|Z[j]
        counts[used]+=1
        bytype[(op.noise,used)]+=1
        if op.gate=='R':X[u]=Z[u]=0
        elif op.gate=='H':X[u],Z[u]=Z[u],X[u]
        elif op.gate=='CX':
            t=op.qs[1]
            X[u]|=X[t]
            Z[t]|=Z[u]
        else:assert op.gate in ('M','I')
    assert not any(X) and not any(Z)
    assert sum(counts.values())==len(m.ops)
    return [counts[j] for j in range(4)],{tp:[bytype[tp,j] for j in range(4)] for tp in sorted({k for k,_ in bytype})}

def run():
    m=pt.c.Memory(N,T)
    assert hashlib.sha256(str(pt.sim.target_circuit(m,'depolarizing')).encode()).hexdigest()==HASH
    assert N==T==31
    assert len(m.ops)==468877
    check_chain(m)
    results=dict(total=len(m.ops),circuit=HASH,order=['neither','left','right','both'])
    for w in (9,7):
        counts,types=overlap(m,[(0,w),(10,31)])
        assert counts[1]>0 and counts[2]>0 and counts[3]==0
        assert all(row[-1]==0 for row in types.values())
        results[str(w)]=dict(counts=counts,by_type=types)
    # Negative control. Deliberately share one horizontal-data column.
    shared,_=overlap(m,[(0,9),(8,31)])
    assert shared[3]>0
    results['overlap_control']=shared[3]
    return results
if __name__=='__main__':
    obj=run()
    print('PASS supports, ordered as',obj['order'],'of',obj['total'])
    print([(w,obj[str(w)]['counts']) for w in (9,7)],'overlap control',obj['overlap_control'])
    f=D/'supports.json'
    if f.exists():assert json.loads(f.read_text())==obj
    else:f.write_bytes((json.dumps(obj,indent=2)+'\n').encode('utf8'))
