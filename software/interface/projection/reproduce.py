"""Run the integer certificate and finite checks. Add --full to enumerate templates again."""
import argparse
import hashlib
import json
from collections import Counter
import projection_data
from projection_data import D,b,c,blocks,ends,short,mid
from projection_bounds import run
from projection_rule import check,local,send,decide
if not __debug__:raise RuntimeError('Run without -O')

def circuit():
    import stim
    m=c.Memory(31,31)
    cm=stim.Circuit()
    counts=Counter()
    # Reuse the gate schedule. The tags in Memory.circuit identify the location type.
    tags={.003:'data',.001:'one',.002:'two',.004:'link',.0015:'reset',.0025:'meas',.0035:'final'}
    for ins in m.circuit():
        if ins.name not in ('X_ERROR','DEPOLARIZE1','DEPOLARIZE2'):
            cm.append(ins)
            continue
        group=tags[ins.gate_args_copy()[0]]
        qubits=ins.targets_copy()
        counts[group]+=len(qubits)//(2 if ins.name=='DEPOLARIZE2' else 1)
        cm.append(ins.name,qubits,.01 if group=='link' else .001)
    assert counts==Counter(op.noise for op in m.ops)
    assert sum(counts.values())==468877
    assert hashlib.sha256(str(cm).encode()).hexdigest()=='19495cb20629bda0d2310288d15f36fceacf72edebef5fbc949a15cc178ebe08'
    edges=set()
    for ins in cm.detector_error_model(decompose_errors=False,approximate_disjoint_errors=False).flattened():
        if ins.type!='error':continue
        ds=[]
        label=0
        for t in ins.targets_copy():
            if t.is_logical_observable_id():
                assert t.val==0
                label^=1
            else:
                assert t.is_relative_detector_id()
                ds.append(m.xy[t.val])
        if len(ds)==1:
            x,y,t=ds[0]
            assert x==(1 if label else 30)
            ds.append((0 if label else 31,y,t))
        else:assert len(ds)==2 and not label
        edges.add(tuple(sorted(ds)))
    st=c.Strip(m,edges,31)
    c.check_free_representatives(st)
    assert st.ports==[(x,15,t) for x in range(1,31) for t in range(32)]
    seed=sum(1<<(j*j) for j in range(22))
    # These are exact single-edge inputs, with a fixed common mask and no fault sampling.
    cases=[((x,y,t),(x+1,y,t)) for x,y,t in
           [(0,12,3),(0,15,0),(0,18,18),(8,15,0),(9,15,4),(22,15,30),
            (30,15,31),(30,25,20),(16,6,12),(22,22,10)]]
    cases.append(((9,15,6),(9,15,7)))
    masks=[set(),set(st.ports[::3])]
    for e in cases:
        assert e in edges
        for mask in masks:
            u={v for v in e if 0<v[0]<31 and v[1]>=15}^mask
            l={v for v in e if 0<v[0]<31 and v[1]<15}^mask
            a,fa=local(st,1,u)
            w,fb=local(st,-1,l)
            msg=send(a,fa,seed)
            assert decide(w,fb,seed,msg)==int(e[0][0]==0)
    return len(m.ops),len(edges),len(cases)*len(masks)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    option=p.parse_args()
    if option.full:
        import check_ends
        check_ends.contacts()
        assert b.build()==(blocks,ends,short,mid)
        print('PASS path tables rebuilt from templates',flush=True)
    report=run()
    stored=json.loads((D/'result.json').read_bytes())
    for k,v in report.items():
        if k not in ('slack','relaxed_slack'):assert stored[k]==v
        else:assert v>=0
    print('PASS parity, packet and finite subcases',check(),flush=True)
    print('PASS circuit locations, edges, end-to-end checks',circuit(),flush=True)
    print('PASS certificate. No Monte Carlo.',flush=True)

if __name__=='__main__':main()
