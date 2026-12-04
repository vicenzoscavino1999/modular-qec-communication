"""G3-19c. Run with --rapido for quick exact checks or without flags for the full study."""

from __future__ import annotations

import argparse

import hashlib

import json

import math

import os

import platform

import sys

import types

import zipfile

from collections import defaultdict

from decimal import Decimal,localcontext

from fractions import Fraction as F

from functools import lru_cache

import numpy as np

from src.stage3_comb_exact.peine_dp_exacto import (HERE,WORK,WIDTHS,PS,constants,envelope,typ,bin_mass,by_v,mirrored,
        basic,rf,evaluate,suffix,prior,compressed,spec,encode,decode,hetero,pack,split_spec,split_cells,literal_flag)

SEED=31903025



def fraction_select(cells,alpha):
    total=sum(sum(pair) for pair in cells)
    remaining=alpha*total;err=F(0)
    for prob,mass in sorted((F(min(a,b),a+b),a+b) for a,b in cells if a+b):
        used=min(remaining,mass);err+=prob*used;remaining-=used
        if not remaining:break
    return err/(total*alpha)

def enumerate_types(w):
    # All (U,V) words; aggregate integer MULTIPLICITIES only, before computing any probability.
    vs=np.arange(1<<w,dtype=np.uint16)
    weights=np.array([i.bit_count() for i in range(1<<w)],dtype=np.int32)
    J=2*w+1
    counts=np.zeros((w+1,w+1,J),dtype=np.int64)
    for u in range(1<<w):
        vweight=weights
        physical=vweight+weights[vs^u]
        counts[u.bit_count()]+=np.bincount(vweight*J+physical,minlength=(w+1)*J).reshape(w+1,J)
    assert counts.sum()==4**w
    return counts

def direct(w,cnts,p):
    hist={m:defaultdict(lambda:[F(0),F(0)]) for m in ('zero','flag','joint')}
    weights=[((1-p)**(2*w+1-s)*p**s,(1-p)**s*p**(2*w+1-s)) for s in range(2*w+1)]
    for h,v,s in zip(*np.nonzero(cnts)):
        h,v,s=map(int,(h,v,s));mult=int(cnts[h,v,s])
        a,b=weights[s];a*=mult;b*=mult
        for m,key in [('zero',v),('flag',(typ(w,p,h),v)),('joint',s)]:
            cell=hist[m][key];cell[0]+=a;cell[1]+=b
    for mode,d in hist.items():
        assert sum(sum(x) for x in d.values())==1
        exact,_=evaluate(basic(w,p,mode))
        for alpha in (90,100):assert fraction_select(list(d.values()),F(alpha,100))==exact[str(alpha)]

def wire_checks(p):
    cases=0
    for w in (4,6,8):
        words=range(1<<w); wt=np.array([x.bit_count() for x in words]);V=np.arange(1<<w)
        # Actual wire and individual V words; Python integers to avoid overflow.
        s=wt[None,:]+wt[np.bitwise_xor(V[:,None],V[None,:])]
        for b in range(w+1):
            hist=defaultdict(lambda:[0,0])
            for u in words:
                wire,length=encode(u,w,p,b)
                assert wire<1<<length and length<=b
                for v in words:
                    i=int(s[u,v]);a=p.numerator;c=p.denominator-a
                    row=hist[wire,v];row[0]+=a**i*c**(2*w+1-i);row[1]+=c**i*a**(2*w+1-i)
            assert evaluate(list(hist.values()))[0]==evaluate(compressed(w,p,b)[0])[0]
            k=spec(w,p,b)['k'] if b else -1
            for (wire,v),(a,c) in hist.items():
                m0,m1=decode(w,p,k,wire,v)
                assert a*m1==c*m0
            cases+=1
    return cases

def wilson(k,n):
    z=1.959963984540054;v=k/n;t=z*z/n
    c=(v+t/2)/(1+t);r=z*math.sqrt(v*(1-v)/n+t/(4*n))/(1+t)
    return [max(0,c-r) if k else 0.,min(1,c+r) if k<n else 1.]

def monte(N=200000):
    p=F(1,4);out=[]
    for w in (6,10,16):
        random=np.random.default_rng(np.random.SeedSequence([SEED,w]))
        z=random.integers(0,4,N,dtype=np.uint8)==0
        A=random.integers(0,4,(N,w),dtype=np.uint8)==0
        B=random.integers(0,4,(N,w),dtype=np.uint8)==0
        u=(A^B).sum(axis=1);v=(B^z[:,None]).sum(axis=1)
        s=v+(A^z[:,None]).sum(axis=1);tie=random.random(N)
        for mode in ('zero','flag','joint'):
            if mode=='zero':cells=basic(w,p,mode);index=v
            elif mode=='joint':cells=basic(w,p,mode);index=s
            else:
                # Keep zero-probability cells in the lookup so labels align.
                cells=[(3*a,b) for a,b in suffix(w,p)]
                index=v+(w+1)*np.array([typ(w,p,k) for k in range(w+1)])[u]
            index=index.astype(int)
            rr,(cut,take)=evaluate([(a,b) for a,b in cells if a+b])
            pred=np.array([int(b>a) for a,b in cells])[index]
            for key in ('90','100'):
                chance=[0 if not a+b else (1 if key=='100' or F(min(a,b),a+b)<cut else
                            float(take) if F(min(a,b),a+b)==cut else 0) for a,b in cells]
                keep=tie<np.array(chance)[index]
                n=int(keep.sum());k=int(((pred!=z)&keep).sum())
                ic=wilson(k,n);r=float(rr[key])
                out.append(dict(w=w,mode=mode,alpha=key,N=N,accepted=n,errors=k,realized=k/n,
                           wilson95=ic,exact=str(rr[key]),inside=ic[0]<=r<=ic[1],
                           coverage_wilson95=wilson(n,N),seed=[SEED,w]))
    return out

def sweep():
    out={}
    grid=tuple(range(0,116,  2))+(115,)
    for p in PS:
        H=Decimal(constants(p)['H']);rows={}
        for w in WIDTHS:
            rates=sorted(set(grid)|{25,50,75,100})
            grid_b={g:int(H*Decimal(g)*w/100) for g in rates}
            maxb=max(grid_b.values())
            modes={m:rf(basic(w,p,m),w) for m in ('zero','flag','joint')}
            splits=[]
            for k in range(-1,w+1):
                info=split_spec(w,p,k)
                if info['bits']<=maxb:
                    risks,_=evaluate(split_cells(w,p,k))
                    splits.append((info,risks))
            budgets={}
            for b in sorted(set(grid_b.values())):
                available=[v for v in splits if v[0]['bits']<=b]
                info={};results={}
                for a in ('90','100'):
                    sp,rr=min(available,key=lambda v:(v[1][a],v[0]['bits'],v[0]['k']))
                    info[a]=sp;results[a]=pack(rr[a],w)
                    assert F(modes['zero'][a]['rational'])>=rr[a]>=F(modes['joint'][a]['rational'])
                budgets[b]=dict(budget=b,policies=info,results=results)
            rows[w]=dict(modes=modes,literal_two_window=literal_flag(w,p),budgets=budgets,normalized_grid=grid_b,
                         admissible_splits_computed=len(splits))
        print('Finished exact dense scan p=',p,flush=True)
        bounds={g:envelope(p,float(H)*g/100) for g in sorted(set(grid)|{25,50,75,100})}
        out[str(p)]=dict(constants=constants(p),rows=rows,bounds=bounds)
    return out

def heterogeneous_oracle():
    checks=0
    for w in (4,6):
     for case in (False,True):
      h=hetero(w,case);p=F(h['p_high']);vlow=F(h['p_low'])
      a=p.numerator;c=p.denominator-a;l=vlow.numerator;g=vlow.denominator-l
      hist={m:defaultdict(lambda:[0,0]) for m in ('zero','one','joint')}
      for z in (0,1):
       C=(c,a)[z]
       for X in range(1<<(2*w)):
        A=X>>w;B=X% (1<<w);u=A^B;v=B^(((1<<w)-1)*z)
        wt=X.bit_count()-(A&1)
        mass=C*(l if A&1 else g)*a**wt*c**(2*w-1-wt)
        for m,key in [('zero',v),('one',(u&1,v)),('joint',(u,v))]:
         hist[m][key][z]+=mass
      for m,histogram in hist.items():
       for alpha in (90,100):
        assert fraction_select(list(histogram.values()),F(alpha,100))==F(h[m][str(alpha)]['rational'])
        checks+=1
    return checks
