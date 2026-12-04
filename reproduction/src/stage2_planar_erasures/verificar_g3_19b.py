"""Run the sealed oracle before a large sweep. --rapido is a small end-to-end test."""

from __future__ import annotations

import argparse

import hashlib

import json

import math

import os

import sys

from concurrent.futures import ProcessPoolExecutor,as_completed

from functools import lru_cache

from pathlib import Path

import zipfile

import types

import numpy as np

from src.core.erasures_3L2 import HERE,WORK,SEED,Protocol,draw,rng,lengths,global_bits,library

SIZES=(9,15,25,41,65)

GRID=(200,250,300,350,400,420,440,450,460,470,480,490,495,500,505,510,520,530,540,550,560,580,600)

METHODS=('global','rho25','rho50','rho100','zero')

SHARD=5000

BATCH=100

def shots(t):
    if t in (300,400):return 100000
    return 50000 if 480<=t<=520 else 20000

def sealed():
    from src.stage1_exact_theory import borrados
    from src.common import manifest
    return borrados, manifest()['finite/16']['archive_sha256']

def basis_solve(columns,target):
    basis={}
    for idx,col in columns:
        group=1<<idx
        while col:
            pivot=col.bit_length()-1
            if pivot not in basis:
                basis[pivot]=(col,group);break
            b,g=basis[pivot];col^=b;group^=g
    group=0
    while target:
        pivot=target.bit_length()-1
        if pivot not in basis:return None
        b,g=basis[pivot];target^=b;group^=g
    return group

def fold(cols,word):
    v=0
    while word:
        bit=word&-word;word^=bit;v^=cols[bit.bit_length()-1]
    return v

def oracle_case(ref,n,L,flags,views,mask):
    edges,contacts=ref.geometry(L,n)
    cols=[(1<<u)^(1<<v) for u,v,_ in edges]
    ids=[]; ix=0; measured=upper_checks=0
    for y in range(n):
        for x in range(L):
            if flags[y,x]:ids.append(ix)
            ix+=1
        if y<n-1:
            for x in range(L-1):
                if flags[y,n+x]:ids.append(ix)
                ix+=1
        for x in range(L-1):
            bit=int(views[y,x])^(int(mask[x]) if y==n//2 else 0)
            if bit:measured|=1<<(2+y*(L-1)+x)
            if y<n//2:upper_checks|=1<<(2+y*(L-1)+x)
    fa=sum(1<<i for i in ids if edges[i][2])
    ff=sum(1<<i for i in ids)
    groups=ref.partition(edges,contacts,fa)
    incoming,outgoing=ref.encode(groups,L+1)
    assert ref.decode((incoming,outgoing),L+1)==groups
    all_upper=fold(cols,fa)
    flips=basis_solve([(i,cols[i]&upper_checks) for i in ids if edges[i][2]],(measured^all_upper)&upper_checks)
    base=fold(cols,fa^flips)
    if fa.bit_count()<=14:
        literal=next(fold(cols,sub) for sub in ref.submasks(fa) if (fold(cols,sub)^measured)&upper_checks==0)
        assert base==literal
    packet=[]
    for j in range(L+1):packet.extend([(incoming>>j)&1,(outgoing>>j)&1])
    packet.append(base&1)
    packet.extend(int(mask[j])^((base>>v)&1) for j,v in enumerate(contacts[1:-1]))
    possible=[b for b in (0,1) if basis_solve([(i,cols[i]&~2) for i in ids],measured|b) is not None]
    assert possible
    result=2 if len(possible)==2 else possible[0]
    assert (result==2)==(len(ref.partition(edges,[0,1],ff))==1)
    brute=False
    if len(ids)<=13:
        counts=[0,0]
        # Enumerate exact posterior multiplicities without sampling.
        boundaries=[0]
        for i in ids:boundaries.extend([c^cols[i] for c in boundaries])
        for c in boundaries:
            if (c&~3)==measured:counts[c&1]+=1
        literal=2 if counts[0]==counts[1] else int(counts[1]>0)
        assert literal==result and (0 in counts or counts[0]==counts[1]);brute=True
    # Independent B-only posterior for the local logical part, before the unknown upper bit.
    lower_mask=sum(1<<(2+y*(L-1)+x) for y in range(n//2+1,n) for x in range(L-1))
    bposs=[b for b in (0,1) if basis_solve([(i,cols[i]&(lower_mask|1)) for i in ids if not edges[i][2]],
                                             (measured&lower_mask)|b) is not None]
    bcode=2 if len(bposs)==2 else bposs[0]
    return packet,result,brute,bcode,fa.bit_count()<=14

def validate():
    ref,digest=sealed()
    total=brute=lex=masked=0
    examples={}
    for n in (3,5,7):
        for L in sorted(set([2,n//2 if n>3 else 2,n-1,n])):
            protocol=Protocol(n,L)
            for t in (200,400,500,600):
                random=rng(1,n,L,t)
                F,V,A,Y=draw(n,t,14,random); mid=n//2
                fast=protocol.batch(F,V,A)
                for i,(f,v,a,y) in enumerate(zip(F,V,A,Y)):
                    expect,post,bf,local,lb=oracle_case(ref,n,L,f,v,a)
                    msg=protocol.send(f[:mid],v[:mid],a)
                    assert msg.bits()==expect and len(msg)==3*L+2
                    answer=protocol.receive(f[mid:],v[mid+1:],v[mid],msg)
                    assert answer==post==fast[i,0] and len(msg)==fast[i,2]
                    assert answer==2 or answer==y
                    if L==n:
                        assert fast[i,1]==local==protocol.local(f[mid:],v[mid+1:])
                        gm=protocol.global_wire(f[:mid],v[:mid],a)
                        assert len(gm)==global_bits(n)
                        assert protocol.receive_global(f[mid:],v[mid+1:],v[mid],gm)==post
                    for delta in (np.ones(n-1,np.uint8),random.integers(0,2,n-1,dtype=np.uint8)):
                        other=protocol.send(f[:mid],v[:mid],a^delta)
                        bits=other.bits()
                        assert bits[:2*(L+1)+1]==expect[:2*(L+1)+1]
                        assert np.array_equal(bits[2*(L+1)+1:],np.array(expect[2*(L+1)+1:])^delta[:L-1])
                        assert protocol.receive(f[mid:],v[mid+1:],v[mid]^delta,other)==answer
                        masked+=1
                    total+=1;brute+=bf;lex+=lb
                examples[f'{n},{L},{t}']=len(Y)
    return dict(reference_sha256=digest,posterior_and_wire=total,enumerated_posteriors=brute,
                enumerated_first_submasks=lex,mask_checks=masked,conditions=examples)

@lru_cache(None)
def engines(n):
    return [Protocol(n,L) for L in lengths(n)]

def run_batch(n,t,count,random):
    F,V,A,y=draw(n,t,count,random)
    models=engines(n)
    joint=models[-1].batch(F,V,A,joint=True)[:,0]
    outs=[m.batch(F,V,A) for m in models]
    assert np.array_equal(joint,outs[-1][:,0])
    codes=np.column_stack([joint,*[v[:,0] for v in outs],outs[-1][:,1]])
    assert np.all((codes[:,:4]==2)|(codes[:,:4]==y[:,None]))
    # A wider strip crossing implies each narrower strip crossing.
    assert not np.any((codes[:,2]==2)&(codes[:,1]!=2)) and not np.any((joint==2)&(codes[:,2]!=2))
    # One public coin for ambiguous MAP labels, independent of data and rankings.
    coin=random.integers(0,2,count,dtype=np.uint8)
    wrong=np.where(codes==2,coin[:,None],codes)!=y[:,None]
    out=np.column_stack((np.packbits(codes==2,axis=1,bitorder='little'),
                         np.packbits(wrong,axis=1,bitorder='little')))
    lens=[x[:,2] for x in outs]
    return out,np.array([[v.sum(),v.min(),v.max()] for v in lens],dtype=np.int64)

def shard(job):
    n,t,i=job
    count=min(SHARD,shots(t)-i*SHARD)
    dest=WORK/f'n{n}_t{t}_{i}.npz'
    if dest.exists():return
    random=rng(2,n,t,i)
    blocks=[];stats=[]
    for start in range(0,count,BATCH):
        flat,w=run_batch(n,t,min(BATCH,count-start),random);blocks.append(flat);stats.append(w)
    data=np.array(stats)
    with dest.with_suffix('.writing').open('wb') as fh:
        np.savez_compressed(fh,rows=np.vstack(blocks),length_sum=data[:,:,0].sum(axis=0),
            length_min=data[:,:,1].min(axis=0),length_max=data[:,:,2].max(axis=0))
    dest.with_suffix('.writing').replace(dest)

def launch(workers):
    jobs=[(n,t,i) for n in reversed(SIZES) for t in GRID for i in range(math.ceil(shots(t)/SHARD))
          if not (WORK/f'n{n}_t{t}_{i}.npz').exists()]
    if not jobs:return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        todo=[pool.submit(shard,j) for j in jobs]
        for count,fut in enumerate(as_completed(todo),1):
            fut.result()
            if count%50==0 or count==len(jobs):print(f'{count}/{len(jobs)} shards',flush=True)
