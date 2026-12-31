"""Exact edge and syndrome enumerations for the one-way planar decoder."""

from pathlib import Path

from fractions import Fraction as F

from itertools import product,combinations

from math import exp,log,sqrt

import json,sys

ROOT=Path(__file__).resolve().parent

def graph(L,m):
    mid=m//2;edges=[]
    for j in range(m):
        for i in range(L):
            ends=[(i-1,j),(i,j)]
            edges.append((ends,('A' if j<mid else 'B' if j>mid else 'S'),int(i==0),i))
    for j in range(m-1):
        for i in range(L-1):
            edges.append(([(i,j),(i,j+1)],'A' if j<mid else 'B',0,None))
    sig=[];proj=[]
    for ends,_,lam,hor in edges:
        sig.append(sum(1<<(j*(L-1)+i) for i,j in ends if 0<=i<L-1))
        proj.append(1<<hor if hor is not None else 0)
    return edges,sig,proj

def fold(pat,cols):
    s=0
    while pat:
        b=pat&-pat;s^=cols[b.bit_length()-1];pat-=b
    return s

