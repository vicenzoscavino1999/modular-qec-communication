"""Exact convex hull over all one-way encoders and randomized selective decoders."""

from fractions import Fraction as Q

from itertools import product

import json

from pathlib import Path

P=Path(__file__).resolve().parent

def vertices(table,f):
    cells={}
    for (a,b),mass in table.items():
        item=cells.setdefault((f[a],b),[Q(),Q()])
        for k in range(2):item[k]+=mass[k]
    # Prefixes by conditional error suffice. Ties permit interpolation.
    cells=sorted(cells.items(),key=lambda item:(min(item[1])/sum(item[1]),item[0]))
    a=e=Q();policy=[]
    out=[(a,e,(tuple(f),tuple(policy)))]
    for key,m in cells:
        a+=sum(m);e+=min(m);policy.append((*key,int(m[1]>m[0])))
        out.append((a,e,(tuple(f),tuple(policy))))
    return out

def optimum(table,encoders,alpha):
    pts={}
    for f in encoders:
        for a,e,rule in vertices(table,f):
            if a not in pts or pts[a][0]>e:pts[a]=(e,rule)
    hull=[]
    for a,(e,rule) in sorted(pts.items()):
        while len(hull)>=2:
            x,y,_=hull[-2];u,v,_=hull[-1]
            if (v-y)*(a-u)<(e-v)*(u-x):break
            hull.pop()
        hull.append((a,e,rule))
    for (a,e,rule),(b,h,other) in zip(hull,hull[1:]):
        if a<=alpha<=b:
            t=(h-e)/(b-a);k=e-t*a
            assert all(y>=t*x+k for x,(y,_) in pts.items()) and k<=0
            return dict(risk=str(t+k/alpha),slope=str(t),intercept=str(k),
                 mix_second=str((alpha-a)/(b-a)),left=[str(a),str(e),rule],right=[str(b),str(h),other])
    raise ValueError()
