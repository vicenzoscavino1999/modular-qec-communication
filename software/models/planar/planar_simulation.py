"""Simulate a planar memory with shared errors and independent Bell masks."""

import os

from pathlib import Path

from models.common import work
HERE = work()

os.environ['MPLCONFIGDIR']=str(HERE/'.mplcache')

os.environ['OPENBLAS_NUM_THREADS']='1'

os.environ['OMP_NUM_THREADS']='1'

os.environ['PYTHONDONTWRITEBYTECODE']='1'

import argparse

import json

import sys

import time

from concurrent.futures import ProcessPoolExecutor,as_completed

from functools import lru_cache

import numpy as np

from models.core.planar_2d import Frontera,Global,draw,rng,widths,validate_reference,SEED

SIZES=[5,9,13,17,21,25,33,49]

CROSS=[9,17,25,33]

GRID=[200,300,400,500,600,700,750,800,850,900,950,1000,1025,1050,1075,1100,1125,1150,1200]

CHUNK=200

SHARD=10000

def specs():
    out=[]
    for n in SIZES:
        for p in (GRID if n in CROSS else (300,500)):
            area=p in (300,500)
            if area:
                N=100000
                if p==300 and n in (13,17,21,25) or p==500 and n in (21,25):
                    N=500000
                if n>=33: N=250000 if p==300 else 150000
            else:
                N=30000 if 700<=p<=1150 else 16000
            out.append((n,p,N,area))
    return out

def labels(n,area):
    return ['global']+list(widths(n,area))+(['one','zero'] if area else [])

@lru_cache(maxsize=2)
def engines(n,area):
    return Global(n),{L:Frontera(L,n) for L in set(widths(n,area).values())}

@lru_cache(maxsize=2)
def best_column(n,code):
    _,models=engines(n,True)
    random=rng(1,n,code)
    errors=np.zeros(n,dtype=np.int64)
    for _ in range(16):
        s,a,y=draw(n,code/10000,256,random)
        _,_,votes,_=models[n].decode(s,a,False)
        errors+=(votes!=y[:,None]).sum(axis=0)
    return int(errors.argmin()),errors.tolist()

def trial(job):
    n,p,N,area,i,size,cache=job
    cache=Path(cache)
    dest=cache/f'{n}_{p}_{i}.npz'
    if dest.exists(): return dest.name
    g,models=engines(n,area)
    random=rng(2,n,p,i)
    main=widths(n,area)
    col=best_column(n,p)[0] if area else None
    names=labels(n,area)
    errors=np.empty((size,len(names)),np.uint8)
    gaps=np.zeros((size,len(names)),np.uint8)
    for start in range(0,size,CHUNK):
        size_here=min(CHUNK,size-start)
        s,a,y=draw(n,p/10000,size_here,random)
        idx=slice(start,start+size_here)
        pg,gg=g.decode(s)
        errors[idx,0]=pg^y; gaps[idx,0]=gg
        by_L={L:m.decode(s,a) for L,m in models.items()}
        for k,L in enumerate(main.values(),1):
            pred,gap,_,_=by_L[L]
            errors[idx,k]=pred^y
            gaps[idx,k]=gap
        if area:
            _,_,votes,local_b=by_L[n]
            errors[idx,-2]=votes[:,col]^y
            errors[idx,-1]=local_b^y
    temp=dest.with_suffix('.writing')
    with temp.open('wb') as f:
        np.savez_compressed(f,errors=errors,gaps=gaps)
    temp.replace(dest)
    return dest.name

def launch(cache,workers):
    cache.mkdir(exist_ok=True)
    jobs=[]
    for n,p,N,area in specs():
        for i,lo in enumerate(range(0,N,SHARD)):
            if not (cache/f'{n}_{p}_{i}.npz').exists():
                jobs.append((n,p,N,area,i,min(SHARD,N-lo),str(cache)))
    # Start expensive large patches early; fixed logical shards preserve seeds.
    jobs.sort(key=lambda j:(-j[0],j[1],j[4]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        active=[pool.submit(trial,j) for j in jobs]
        for j,f in enumerate(as_completed(active),1):
            name=f.result()
            if j%20==0 or j==len(active): print(f'{j}/{len(active)} {name}',flush=True)
