"""Independent finite tests of the frozen information boundary and graph scores."""

import json

from itertools import product

import numpy as np

import stim

from src.core.frontier_2p1d import Frontier, Sector, Wire, SCALE

from src.stage4_circuit_2p1d.verificar_g3_19d import setup

from src.stage4_circuit_2p1d.puente_2p1d_exacto import reference_test

def sectors():
    examples=[(3,[((0,),0,.12),((0,1),0,.2),((1,2),0,.23),((2,),1,.19)]),
              (3,[((0,1),0,.24),((1,2),1,.27),((0,2),0,.21),((0,),1,.17)]),
              (2,[((0,1),0,.75),((0,),0,.1),((),1,.12),((1,),1,.01)]),
              (2,[((0,1),1,.21)])]
    checked=0
    for n,edges in examples:
        model=Sector(n,edges);law={}
        for x in product((0,1),repeat=len(model.edges)):
            v=model.free.base.copy();f=int(model.free.tags[0]);cost=0
            for active,(nodes,tag,w) in zip(x,model.edges):
                if active:
                    for i in nodes:v[i]^=1
                    f^=tag;cost+=w
            kk=tuple(map(int,v));row=law.setdefault(kk,[np.inf,np.inf]);row[f]=min(row[f],cost)
        s=np.array(list(law),np.uint8);pred,gap=model.solve(s)
        for v,b,g in zip(s,pred,gap):
            cost=law[tuple(v)];assert cost[int(b)]==min(cost)
            expected=abs(cost[0]-cost[1])/SCALE
            assert g==expected or abs(g-expected)<1e-10
            checked+=1
    return checked

def fault_rows(dem):
    entries=set()
    for ins in dem.flattened():
        if ins.type!='error':continue
        uv=set();f=0
        for t in ins.targets_copy():
            if t.is_relative_detector_id():uv.symmetric_difference_update([t.val])
            elif t.is_logical_observable_id() and t.val==0:f^=1
        entries.add((tuple(sorted(uv)),f))
    ev=sorted(entries);s=np.zeros((len(ev),dem.num_detectors),np.uint8);labels=[]
    for i,(uv,l) in enumerate(ev):s[i,list(uv)]=1;labels.append(l)
    return ev,s,np.array(labels,np.uint8)

def validate():
    out=dict(g315=reference_test(),sector_oracle_views=sectors(),circuit={},seed=31904211)
    rng=np.random.default_rng(31904211)
    for basis in ('x','z'):
        for d in (3,5):
            c,dm,g,fs,_,_=setup(d,d,3,1,basis);ev,s,y=fault_rows(dm)
            f=fs['bell'];auto=Frontier(dm);assert auto.axis==f.axis
            assert np.array_equal(g.solve(s)[0],y)
            rec={}
            for key,model in fs.items():
                A=s[:,model.alice_ids];B=s[:,model.bob_ids];raw=s[:,model.seam_ids]
                mask=rng.integers(0,2,raw.shape,dtype=np.uint8);delta=rng.integers(0,2,raw.shape,dtype=np.uint8)
                pkt=model.send(A,mask);z,gap,bad=model.receive(pkt,B,raw^mask)
                pkt2=model.send(A,mask^delta);z2,g2,b2=model.receive(pkt2,B,raw^mask^delta)
                assert np.array_equal(z,z2) and np.array_equal(gap,g2) and np.array_equal(bad,b2)
                # Serialize to a new byte buffer; Bob has only this wire and two arrays.
                physical=Wire(np.frombuffer(pkt.data.tobytes(),np.uint8).reshape(pkt.data.shape),pkt.nbits)
                assert np.array_equal(model.receive(physical,B.copy(),(raw^mask).copy(),gap=False)[0],z)
                if d==3 and key=='bell':
                    # A fresh Bob-only process could build this public layout even if
                    # Alice never sends a private local weight, graph, or raw syndrome.
                    separate=Frontier(dm,cut_axis=model.axis,cut_coord=model.cut)
                    separate.sender=None
                    test_z,test_g,_=separate.receive(physical,B.copy(),(raw^mask).copy())
                    assert np.array_equal(test_z,z) and np.array_equal(test_g,gap)
                assert pkt.nbits==len(model.port_ids)+1
                s0=np.zeros((1,dm.num_detectors),np.uint8);a0=s0[:,model.seam_ids]
                assert model.receive(model.send(s0[:,model.alice_ids],a0),s0[:,model.bob_ids],a0)[0][0]==0
                misses=int((z!=y).sum());example=None
                # Canonical local record across arbitrary Bell masks; Alice's frame and
                # unmasked extra ports are retained separately, exactly as on the wire.
                canonical=np.unpackbits(pkt.data,axis=1,count=pkt.nbits,bitorder='little')
                canonical[:,:raw.shape[1]]^=raw^mask
                seen={}
                for j,k in enumerate(np.column_stack((canonical,B))):
                    token=k.tobytes()
                    if token in seen and y[j]!=y[seen[token]]:
                        example=[ev[seen[token]],ev[j]];break
                    seen[token]=j
                if key=='bell' and d==5:assert misses==0
                if key=='bell' and d==3 and basis=='z':assert example is not None
                where={}
                for j,(uv,_) in enumerate(ev):
                    support=set(uv)
                    if not uv:kind='undetected'
                    elif support.issubset(model._A):kind='Alice_only'
                    elif support.issubset(model.bob_ids):kind='Bob_only'
                    elif support.intersection(model.seam_ids) or (support.intersection(model._A) and support.intersection(model.bob_ids)):kind='interface'
                    else:kind='outside_or_truncated'
                    counts=where.setdefault(kind,[0,0]);counts[0]+=1;counts[1]+=int(z[j]!=y[j])
                rec[key]=dict(isolated_patterns=len(y),errors=misses,mask_changes=len(y),bits=pkt.nbits,by_detector_support_counts_errors=where,
                              extra_port_count=len(model.port_ids)-len(model.seam_ids),witness_collision=example,
                              infeasible_bob=int(bad.sum()))
            out['circuit'][f'{basis}{d}']=rec
    # All minimum local corrections (including ties) for the two records of the z3 witness.
    f=setup(3,3,3,1)[3]['bell'];pair=out['circuit']['z3']['bell']['witness_collision']
    assert pair==[((0,1),0),((1,),1)] and not np.any(f.sender.base) and not np.any(f.sender.tags)
    state={0:(0,{0})}
    for uv,tag,weight in f.sender.edges:
        change=sum(1<<i for i in uv)
        nxt={s:(c,set(tags)) for s,(c,tags) in state.items()}
        for s,(cost,tags) in state.items():
            dest=s^change;new=cost+weight;old=nxt.get(dest)
            if old is None or new<old[0]:nxt[dest]=(new,{t^tag for t in tags})
            elif new==old[0]:old[1].update(t^tag for t in tags)
        state=nxt
    witness=[]
    for uv,logical in pair:
        s=sum(1<<i for i,j in enumerate(f.alice_ids) if j in uv)
        cost,tags=state[s];assert tags=={0}
        witness.append(dict(detectors=uv,L0=logical,local_syndrome=s,local_cost_millinats=cost,all_minimum_tags=sorted(tags)))
    out['z3_unique_transmitted_signatures']=witness
    # Undetectable pure logical fault, incompatible with any universal single-fault claim.
    dm=stim.DetectorErrorModel('error(0.1) L0')
    f=Frontier(dm,cut_axis='y',cut_coord=0)
    empty=np.empty((1,0),np.uint8)
    y,g,_=f.receive(f.send(empty,empty),empty,empty)
    assert y[0]==0 and abs(g[0]-round(np.log(9)*SCALE)/SCALE)<1e-9
    out['pure_logical_identical_to_clean']=True
    return out
