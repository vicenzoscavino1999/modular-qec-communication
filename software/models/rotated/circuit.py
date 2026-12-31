"""rotated memory. Frozen synthetic circuit benchmark; --rapido for exact/smoke tests."""

from __future__ import annotations

import argparse,hashlib,json,math,os,sys,time

from concurrent.futures import ProcessPoolExecutor,as_completed

from pathlib import Path

import numpy as np

import stim

from readout.willow.frontier_2p1d import Frontier,Sector,components,Wire

from models.common import work
HERE = work()

WORK=HERE/'.rotated'

SEED=31904211

SIZES=(3,5,7,9,11)

NOISE=(1,2,3,5,7,9)

N=50000

SHARD=10000

CHUNK=250

def circuit(d,T,p,mult,basis='z'):
    base=stim.Circuit.generated('surface_code:rotated_memory_'+basis,distance=d,rounds=T,
         after_clifford_depolarization=p,after_reset_flip_probability=p,before_measure_flip_probability=p,
         before_round_data_depolarization=p)
    xyz=base.get_final_qubit_coordinates();axis=0 if basis=='z' else 1;cut=d-1
    out=stim.Circuit();cross=0;total=0
    for ins in base.flattened():
        if ins.name!='DEPOLARIZE2':out.append(ins);continue
        tt=ins.targets_copy();lo=[];hi=[]
        for i in range(0,len(tt),2):
            a,b=tt[i].value,tt[i+1].value;total+=1
            if (xyz[a][axis]<cut)!=(xyz[b][axis]<cut):hi.extend([a,b]);cross+=1
            else:lo.extend([a,b])
        if mult==1:out.append(ins)
        else:
            if lo:out.append('DEPOLARIZE2',lo,p)
            if hi:out.append('DEPOLARIZE2',hi,mult*p)
    assert cross>0
    return out,cross,total

def setup(d,T,p,m,basis='z'):
    c,cross,total=circuit(d,T,p/1000,m,basis);dem=c.detector_error_model(decompose_errors=True)
    axis='x' if basis=='z' else 'y'
    fs={k:Frontier(dem,cut_axis=axis,cut_coord=d-1,rho=rho) for k,rho in [('bell',1),('half',.5)]}
    if m==1:fs['owner']=Frontier(dem,cut_axis=axis,cut_coord=d,mode='single_owner')
    glob=Sector(dem.num_detectors,components(dem))
    return c,dem,glob,fs,cross,total

def decode(s,y,glob,fs,rng):
    n=len(s);r={};global_pred,gg=glob.solve(s)
    r['global']=(global_pred,gg)
    half_full=rng.integers(0,2,(n,len(fs['bell'].seam_ids)),dtype=np.uint8)
    for k,f in fs.items():
        hs=half_full if k=='bell' else (half_full[:,np.searchsorted(fs['bell'].seam_ids,f.seam_ids)] if k=='half' else np.empty((n,0),np.uint8))
        hb=hs^s[:,f.seam_ids];a=s[:,f.alice_ids];b=s[:,f.bob_ids]
        pkt=f.send(a,hs);pred,g,bad=f.receive(pkt,b,hb)
        assert pkt.nbits==len(f.port_ids)+1
        r[k]=(pred,g,bad)
        if k=='bell':
            zero=f.local_b.run(np.ascontiguousarray(b))[0][:,0]
            # Compute the same one-bit wire as local_vote without solving Alice twice.
            unpack=np.unpackbits(pkt.data,axis=1,bitorder='little',count=pkt.nbits)
            vote=unpack[:,-1]^(unpack[:,0] if pkt.nbits>1 else 0)
            vote^=zero^(hb[:,0] if hb.shape[1] else 0)
            r['one']=(vote,np.zeros(n));r['zero']=(zero,np.zeros(n))
    return r

def specs():
    return [(d,T,p,m) for d in reversed(SIZES) for T in (d,10) for p in NOISE for m in (1,2,5)]

def tag(d,T,p,m):return f'd{d}_T{T}_p{p}_m{m}'

def names(m):return ['global','bell','half','one','zero']+(['owner'] if m==1 else [])

def batch_job(config):
    d,T,p,m=config;label=tag(*config);path=WORK/(label+'.npz')
    if path.exists():return label
    c,dem,glob,fs,cross,total=setup(*config);ks=names(m);all_e=[];all_g=[];repairs={k:0 for k in fs}
    for j in range(N//SHARD):
        seed=np.random.SeedSequence([SEED,1,d,T,p,m,j]).generate_state(1,dtype=np.uint64)[0]
        sampler=c.compile_detector_sampler(seed=int(seed))
        rng=np.random.default_rng(np.random.SeedSequence([SEED,2,d,T,p,m,j]))
        for _ in range(SHARD//CHUNK):
            s,y=sampler.sample(CHUNK,separate_observables=True)
            r=decode(s.astype(np.uint8),y[:,0],glob,fs,rng)
            all_e.append(np.column_stack([r[k][0]^y[:,0] for k in ks]).astype(np.uint8))
            all_g.append(np.column_stack([r[k][1] for k in ks]).astype(np.float32))
            for k in fs:repairs[k]+=int(r[k][2].sum())
    meta=dict(cross=cross,total=total,detectors=dem.num_detectors,circuit_hash=hashlib.sha256(str(c).encode()).hexdigest(),
        dem_hash=hashlib.sha256(str(dem).encode()).hexdigest(),repair_counts=repairs,
        layouts={k:dict(bits=f.nbits,physical_seam=len(f.seam_ids),extra_ports=len(f.port_ids)-len(f.seam_ids),
             alice=len(f.alice_ids),bob=len(f.bob_ids),L=f.L,axis=f.axis,cut=f.cut,band_side=f.band_side)
             for k,f in fs.items()})
    with path.with_suffix('.writing').open('wb') as dest:
        np.savez_compressed(dest,errors=np.vstack(all_e),gaps=np.vstack(all_g),meta=json.dumps(meta))
    path.with_suffix('.writing').replace(path);return label

def sweep(workers):
    WORK.mkdir(exist_ok=True)
    jobs=[c for c in specs() if not (WORK/(tag(*c)+'.npz')).is_file()]
    if not jobs:return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(batch_job,c) for c in jobs]
        for j,f in enumerate(as_completed(futures),1):
            key=f.result()
            if j%10==0 or j==len(jobs):print(j,'/',len(jobs),key,flush=True)

def control_job(config):
    d,T,p,m=config;label=tag(*config);file=WORK/(label+'_local.npz')
    if file.is_file():return label
    c,_,_=circuit(d,T,p/1000,m)
    f=Frontier(c.detector_error_model(decompose_errors=True),cut_axis='x',cut_coord=d-1)
    with np.load(WORK/(label+'.npz')) as old:errors=old['errors']
    out=[];base=0
    for j in range(N//SHARD):
        seed=np.random.SeedSequence([SEED,1,d,T,p,m,j]).generate_state(1,dtype=np.uint64)[0]
        sampler=c.compile_detector_sampler(seed=int(seed))
        for _ in range(SHARD//CHUNK):
            s,y=sampler.sample(CHUNK,separate_observables=True)
            pred,g=f.bob_scores(s[:,f.bob_ids])
            assert np.array_equal(pred^y[:,0],errors[base:base+CHUNK,4])
            out.append(g.astype(np.float32));base+=CHUNK
    with file.with_suffix('.writing').open('wb') as dest:np.savez_compressed(dest,gap=np.concatenate(out))
    file.with_suffix('.writing').replace(file);return label

def controls(workers):
    jobs=[x for x in specs() if not (WORK/(tag(*x)+'_local.npz')).exists()]
    if not jobs:return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,k in enumerate(pool.map(control_job,jobs),1):
            if i%50==0 or i==len(jobs):print('local scores',i,'/',len(jobs),flush=True)

def prefix_hash(config):
    d,T,p,m=config
    c,_,g,fs,_,_=setup(*config)
    seed=np.random.SeedSequence([SEED,1,*config,0]).generate_state(1,dtype=np.uint64)[0]
    rng=np.random.default_rng([SEED,2,*config,0])
    s,y=c.compile_detector_sampler(seed=int(seed)).sample(CHUNK,separate_observables=True)
    res=decode(s.astype(np.uint8),y[:,0],g,fs,rng)
    keys=names(m);error=np.column_stack([res[k][0]^y[:,0] for k in keys]).astype(np.uint8)
    gaps=np.column_stack([res[k][1] for k in keys]).astype(np.float32)
    b,gap=fs['bell'].bob_scores(s[:,fs['bell'].bob_ids])
    assert np.array_equal(b,res['zero'][0])
    for k in ('one','zero'):gaps[:,keys.index(k)]=gap
    return hashlib.sha256(error.tobytes()+gaps.tobytes()).hexdigest()
