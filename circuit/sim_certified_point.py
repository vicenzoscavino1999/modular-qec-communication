"""Paired raw-record Monte Carlo for the one-percent Bell circuit."""
import json
import math
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from statistics import NormalDist
from time import perf_counter

import numpy as np
import pymatching
import stim
from scipy.sparse import csc_matrix
from verify_circuit_area import Memory, Strip, inspect, endpoints

HERE = Path(__file__).resolve().parent
SIZES = (3, 5, 7, 9, 11)
SCENARIOS = ('depolarizing', 'XI')
METHODS = ('Certified Strip', 'Global unit', 'Global DEM')
BASE_SEED = 74193000
SHARD = 50000
BATCH = 2048


def seed_for(n, scenario, shard):
    # Validation uses index 0, production indices start at 1. Even/odd separate tapes.
    return BASE_SEED + 10000*n + 1000*SCENARIOS.index(scenario) + 2*shard


def target_circuit(m, scenario):
    # Replay the actual Stim instructions. Original calibration tags identify noise channels.
    tags = {.003:'data', .001:'one', .002:'two', .004:'link', .0015:'reset', .0025:'meas', .0035:'final'}
    seen = Counter()
    c = stim.Circuit()
    for ins in m.circuit():
        if ins.name not in ('X_ERROR','DEPOLARIZE1','DEPOLARIZE2'):
            c.append(ins)
            continue
        op = tags[ins.gate_args_copy()[0]]
        targets = ins.targets_copy()
        seen[op] += len(targets)//(2 if ins.name=='DEPOLARIZE2' else 1)
        if op=='link' and scenario=='XI':
            c.append('X_ERROR',targets[::2],.01)  # X on Bell-CNOT control, I on target
        else:
            c.append(ins.name,targets,.01 if op=='link' else .001)
    assert seen == Counter(o.noise for o in m.ops)
    assert seen['final']==len(m.data) and all(o.noise=='final' and o.gate=='M' for o in m.ops[-len(m.data):])
    assert m.obs==[m.final[q] for q in m.logical]
    for i,(x,y,t) in enumerate(m.xy):
        if t==m.T:
            want=[m.final[m.data[e]] for e in m.stars[x,y] if e in m.data]+m.meas[t-1,'Z',x,y]
            assert tuple(want)==m.checks[i]
    return c


def matrices(edges, vertices, outsets, weights):
    index={v:i for i,v in enumerate(vertices)}
    hi=[]; hj=[]; fi=[]; fj=[]
    for j,(edge,out) in enumerate(zip(edges,outsets)):
        for v in edge:
            if v in index:
                hi.append(index[v]); hj.append(j)
        for i in out: fi.append(i); fj.append(j)
    def sparse(i,j,r):
        return csc_matrix((np.ones(len(i),dtype=np.uint8),(i,j)),shape=(r,len(edges)))
    nout=max((i for i in fi),default=0)+1
    return pymatching.Matching.from_check_matrix(sparse(hi,hj,len(vertices)),weights=weights,
            faults_matrix=sparse(fi,fj,nout),merge_strategy='keep-original')


def compact_local(match,ports):
    idx={p:i for i,p in enumerate(ports)}
    labels=[]
    for edge in match.edges:
        out=[idx[v] for v in edge if v in idx]
        if edge[0][0]==0: out.append(len(ports))
        labels.append(out)
    decoder=matrices(match.edges,match.vertices,labels,1)
    # Check the exact representative and projection of every retained matching edge.
    for (u,v,old),(uu,vv,new) in zip(match.decoder.edges(),decoder.edges(),strict=True):
        j,=old['fault_ids']
        assert (u,v,old['weight'])==(uu,vv,new['weight']) and new['fault_ids']==set(labels[j])
    return decoder


@lru_cache(maxsize=2)
def geometry(n):
    m=Memory(n,n)
    _,edges,_,_=inspect(m)
    st=Strip(m,edges,n)
    keys={v:i for i,v in enumerate(m.xy)}
    groups=[(1,st.local[1].vertices),(1,st.ports),(0,st.local[-1].vertices),(0,st.ports)]
    owner_indices=[[],[]]
    conv=stim.Circuit()
    for ins in m.circuit(noise=False):
        if ins.name not in ('DETECTOR','OBSERVABLE_INCLUDE'): conv.append(ins)
    for owner,verts in groups:
        for v in verts:
            rs=[r for r in m.checks[keys[v]] if m.rec_owners[r]==owner]
            assert rs
            if v[1]!=st.k: assert len(rs)==len(m.checks[keys[v]])
            conv.append('DETECTOR',[stim.target_rec(r-len(m.rec_owners)) for r in rs])
        owner_indices[owner].extend(keys[v] for v in verts)
    conv.append('OBSERVABLE_INCLUDE',[stim.target_rec(r-len(m.rec_owners)) for r in m.obs],0)
    local=[compact_local(st.local[side],st.ports if side else []) for side in (1,-1,0)]
    raw_a=sum(m.rec_owners[r] for (t,typ,x,y),rs in m.meas.items() if typ=='Z' for r in rs)
    raw_a+=sum(m.rec_owners[r] for r in m.final.values())
    return m,edges,st,conv.compile_m2d_converter(skip_reference_sample=True),local,groups,owner_indices,raw_a


@lru_cache(maxsize=2)
def experiment(n,scenario):
    m,edges,*_=geometry(n)
    c=target_circuit(m,scenario)
    dem=c.detector_error_model(decompose_errors=False,approximate_disjoint_errors=False)
    probabilities={}
    for ins in dem.flattened():
        if ins.type!='error': continue
        word=0
        for v in ins.targets_copy():
            if v.is_logical_observable_id(): assert v.val==0; word^=m.flag
            else: assert v.is_relative_detector_id(); word^=1<<v.val
        e=endpoints(m,word)
        assert edges[e]==word
        q,=ins.args_copy()
        probabilities[e]=q+(1-2*q)*probabilities.get(e,0.)
    assert probabilities.keys()==edges.keys()
    order=sorted(edges)
    labels=[[0] if e[0][0]==0 else [] for e in order]
    weights=np.array([math.log1p(-probabilities[e])-math.log(probabilities[e]) for e in order])
    glob=[matrices(order,m.xy,labels,w) for w in (1,weights)]
    return c,glob,len(probabilities)


def run_task(arg):
    n,scenario,shard,shots=arg
    m,edges,st,conv,local,groups,indices,raw_a=geometry(n)
    c,glob,nedges=experiment(n,scenario)
    sd=seed_for(n,scenario,shard)
    sampler=c.compile_sampler(seed=sd)
    rng=np.random.Generator(np.random.PCG64(sd+1))
    lengths=np.cumsum([len(g[1]) for g in groups])[:-1]
    nbits=(n-1)*(n+1)+1
    assert nbits==len(st.ports)+1
    errors=np.zeros(3,dtype=np.int64)
    for start in range(0,shots,BATCH):
        num=min(BATCH,shots-start)
        raw=sampler.sample(num,bit_packed=True)
        hidden=rng.integers(0,2,num,dtype=np.uint8)
        # Logical-X input translation commutes with every check; only the final middle row toggles.
        for q in m.row:
            r=m.final[q]
            raw[:,r//8]^=hidden<<(r%8)
        detections,obs=conv.convert(measurements=raw,separate_observables=True)
        a,ap,b,bp=np.split(detections.view(np.uint8),lengths,axis=1)
        truth=obs[:,0]^hidden
        up=local[0].decode_batch(a)
        down=local[1].decode_batch(b)
        packet=up.copy()
        packet[:,:-1]^=ap
        assert packet.shape==(num,nbits)
        seam=packet[:,:-1]^bp^down[:,:-1]
        selected=packet[:,-1]^down[:,-1]^local[2].decode_batch(seam)[:,0]
        full=np.empty((num,len(m.xy)),dtype=np.uint8)
        full[:,indices[1][:len(groups[0][1])]]=a
        full[:,indices[0][:len(groups[2][1])]]=b
        full[:,indices[1][len(groups[0][1]):]]=ap^bp
        if shard==0:
            words=np.unpackbits(raw,axis=1,count=len(m.rec_owners),bitorder='little')
            # Independent raw check incidences and frame for all 500 pilot records.
            assert np.array_equal(truth,np.bitwise_xor.reduce(words[:,m.obs],axis=1)^hidden)
            odd=[np.zeros_like(full),np.zeros_like(full)]
            for i,rs in enumerate(m.checks):
                for r in rs: odd[m.rec_owners[r]][:,i]^=words[:,r]
            assert np.array_equal(full,odd[0]^odd[1])
            for j in range(num):
                aodd,bodd=({m.xy[i] for i in np.flatnonzero(odd[s][j])} for s in (1,0))
                count,data=st.send(aodd)
                assert count==nbits and np.packbits(packet[j],bitorder='little').tobytes()==data
                assert st.receive(bodd,(count,data))==selected[j]
        for j,pred in enumerate((selected,glob[0].decode_batch(full)[:,0],glob[1].decode_batch(full)[:,0])):
            errors[j]+=np.count_nonzero(pred^truth)
    result=dict(n=n,scenario=scenario,shard=shard,seed_stim=sd,seed_hidden=sd+1,
                shots=shots,errors=errors.tolist(),edges=nedges,raw=raw_a,packet=nbits)
    if shard==0:
        n_final=sum(m.rec_owners[r] for r in m.final.values())
        result.update(exact_packet_matches=shots,exact_decision_matches=shots,
                      same_undecomposed_physical_z_graph=True,destructive_readout_flip_rate=.001,
                      raw_alice_final=n_final,raw_alice_z_ancilla=raw_a-n_final)
    return result


def wilson(e,n):
    z=NormalDist().inv_cdf(.975); p=e/n
    mid=(p+z*z/(2*n))/(1+z*z/n)
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [0. if e==0 else max(0.,mid-half),min(1.,mid+half)]


def main():
    start=perf_counter()
    tasks=[(n,s) for n in SIZES for s in SCENARIOS]
    with ProcessPoolExecutor(max_workers=10) as pool:
        checks=list(pool.map(run_task,[(*t,0,500) for t in tasks]))
        assert len(checks)==10 and all(r['shots']==500 for r in checks)
        print('Pilot: 500/500 frames and full packets per scenario and size.',flush=True)
        jobs=[(n,s,i+1,SHARD) for n,s in reversed(tasks) for i in range((200000 if n<=7 else 500000)//SHARD)]
        all_shots=list(pool.map(run_task,jobs))
    rows=[]; prev={}
    for val in checks:
        n,s=val['n'],val['scenario']
        group=[r for r in all_shots if (r['n'],r['scenario'])==(n,s)]
        shots=sum(r['shots'] for r in group)
        assert shots==(200000 if n<=7 else 500000)
        for j,method in enumerate(METHODS):
            e=sum(r['errors'][j] for r in group); risk=e/shots
            previous=prev.get((s,method))
            traffic=val['packet'] if j==0 else val['raw']
            rows.append(dict(n=n,T=n,scenario=s,decoder=method,shots=shots,errors=e,risk=risk,
                    wilson95=wilson(e,shots),packet_bits=traffic,raw_alice_bits=val['raw'],
                    compression=val['raw']/traffic,previous_over_current=previous/risk if previous is not None and risk else None,
                    suppression_status=('first size' if previous is None else 'zero denominator' if risk==0 else 'defined'),
                    coverage=1))
            prev[s,method]=risk
    result=dict(local_rates={key:.001 for key in ('data','one','two','reset','meas','final')},
                link_rate=.01,scenarios=list(SCENARIOS),stim=stim.__version__,pymatching=pymatching.__version__,
                numpy=np.__version__,python=sys.version.split()[0],batch=BATCH,
                global_traffic='reference sends all raw Z-sector A data; no compression assumed',
                validation=checks,production_shards=all_shots,results=rows,elapsed_seconds=perf_counter()-start)
    (HERE/'results_certified_point.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    lines=['Z-frame readout at 0.10% local noise and 1.00% Bell noise; 100% coverage.',
           'Raw Z records shared across the three decoders. Global traffic assumes raw transmission.',
           'Single control-X is one fixed Pauli channel. Pilot packet and decision agreement: 500/500 in each of 10 cells.',
           'Link          n   decoder           errors/shots           risk        Wilson 95% [lo,hi]      bits/raw   raw/bits   Rprev/R']
    for r in rows:
        lo,hi=r['wilson95']; ratio=r['previous_over_current']
        suffix=f'{ratio:.4g}' if ratio is not None else r['suppression_status']
        lines.append(f"{r['scenario']:12} {r['n']:2}   {r['decoder']:15} {r['errors']:6}/{r['shots']:<7} {r['risk']:12.6g}  [{lo:.7g}, {hi:.7g}]  {r['packet_bits']}/{r['raw_alice_bits']}   {r['compression']:.3f}    {suffix}")
    lines.append(f"Production shots: {sum(r['shots'] for r in all_shots):,}. Elapsed incl. pilot: {result['elapsed_seconds']:.1f} s.")
    out='\n'.join(lines)+'\n'
    (HERE/'summary_certified_point.txt').write_text(out,encoding='utf-8')
    print(out)


if __name__=='__main__':
    main()
