"""Phenomenological bridge. Integer enumerators; no Monte Carlo."""

from fractions import Fraction as F

from pathlib import Path

import json,zipfile,types,sys

from math import comb

import numpy as np

import stim

from readout.willow.frontier_2p1d import Frontier

from models.common import work
HERE = work()

def edges(L,n,T):
    m=n//2;w=L-1;out=[]
    def vertex(x,y,t):return 1<<(t*n*w+y*w+x) if 0<=x<w else 0
    for t in range(T):
        for y in range(n):
            for x in range(L):out.append((vertex(x-1,y,t)^vertex(x,y,t),int(x==0),'A' if y<m else 'B' if y>m else 'S'))
        for y in range(n-1):
            for x in range(w):out.append((vertex(x,y,t)^vertex(x,y+1,t),0,'A' if y<m else 'B'))
    for t in range(T-1):
        for y in range(n):
            for x in range(w):out.append((vertex(x,y,t)^vertex(x,y,t+1),0,'A' if y<m else 'B' if y>m else 'S'))
    return out

def dem2(L,n):
    e=edges(L,n,1);dm=stim.DetectorErrorModel()
    for col,flag,_ in e:
        d=[stim.target_relative_detector_id(j) for j in range(n*(L-1)) if col>>j&1]
        if flag:d.append(stim.target_logical_observable_id(0))
        dm.append('error',.01,d)
    for i in range(n*(L-1)):dm.append('detector',[i%(L-1),i//(L-1),0],[stim.target_relative_detector_id(i)])
    return dm

def reference_test():
    from models.finite import boundary_protocol
    from models.common import manifest
    f=Frontier.planar_g315(dem2(3,3),3,3);r=boundary_protocol.Frontera(3,3)
    count=0;generic_diff=0
    g=Frontier(dem2(3,3),cut_axis='y',cut_coord=1)
    def arr(words):return ((np.asarray(words)[:,None]>>np.arange(2))&1).astype(np.uint8)
    sets=[(i&3,(i>>2)&3,(i>>4)&3,(i>>6)&3) for i in range(256)]
    a,s,b,h=map(arr,zip(*sets));msg=f.send(a,h);y,gap,_=f.receive(msg,b,h^s)
    general=g.receive(g.send(a,h),b,h^s)[0]
    for i,(u,sm,v,mask) in enumerate(sets):
        packet=r.emitir(u,mask);ref=r.decidir(v,mask^sm,packet)
        assert msg.data[i,0]==packet and y[i]==ref
        generic_diff+=int(ref!=general[i]);count+=1
    return dict(histories=count,different_one_pass=generic_diff,archive_sha256=manifest()["finite/15"]["archive_sha256"])

def small():
    L=n=3;T=2;e=edges(L,n,T);N=len(e);m=12;lo=sum(1<<j for j in range(m) if j%6<2);ss=sum(1<<j for j in range(m) if 2<=j%6<4)
    def best(allowed,mask):
        h={0:(0,0,0,0)}
        for i,(col,frame,side) in enumerate(e):
            if side not in allowed:continue
            nxt=dict(h)
            for s,(cost,pat,z,f) in h.items():
                dest=s^(col&mask);proposal=(cost+1,pat|(1<<i),z^col,f^frame)
                if dest not in nxt or proposal<nxt[dest]:nxt[dest]=proposal
            h=nxt
        return h
    allmask=(1<<m)-1;A=best('A',lo);B=best('BS',allmask^lo)
    # Full joint masses of syndrome and label over all 2^32 histories.
    den=1<<80;law={0:1}
    for c,z,_ in e:
        h={}
        for k,v in law.items():
            h[k]=h.get(k,0)+(den-1)*v;k2=k^(c|(z<<m));h[k2]=h.get(k2,0)+v
        law=h
    err=0;mask_tests=0
    masks=[sum(((k>>j)&1)<<v for j,v in enumerate([2,3,8,9])) for k in range(16)]
    for s in range(1<<m):
        _,_,xa,fa=A[s&lo];_,_,xb,fb=B[(s^xa)&(allmask^lo)]
        assert xa^xb==s
        err+=law[s|((1^fa^fb)<<m)]
        for h in masks:
            message=(xa&ss)^h;bh=(s&ss)^h
            assert B[(s&~(lo|ss))^(message^bh)][3]^fa==fb^fa
            mask_tests+=1
    R=F(err,den**N);assert sum(law.values())==den**N
    eta=F(10,1<<40);H=F(144,1<<10)
    upper=6*n*T*eta**L+2*T*H**L;assert R<=upper
    return dict(edges=N,syndromes=1<<m,histories=1<<N,mask_checks=mask_tests,r='2^-80',risk=str(R),bound=str(upper))

def verify():
    eta=F(10,1<<36);h=F(72,1<<9);H=2*h
    assert eta<1 and h==F(9,64) and H==F(9,32) and 3/(1-eta)<6 and 1/(1-h)<2
    s=F(4,5);eig=[s**j*(1 if j%2 else s) for j in range(4)]
    from itertools import product
    for t in (1,2,3):
        from math import prod
        assert max(prod(x) for x in product(eig,repeat=t))==s**t
    return dict(r0='1/'+str(1<<72),eta=str(eta),h=str(h),H=str(H),C=6,Cprime=2,small=small(),historical=reference_test())
