"""Graph, integer tie breaking and upward square roots for the two messages."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from math import prod, isqrt
from itertools import product
from pathlib import Path
from hashlib import sha256
import json
import sys

if not __debug__:
    raise RuntimeError("Enable Python assertions.")
sys.dont_write_bytecode = True
import numpy as np

src = Path(__file__).resolve().parents[1] / 'modular_qec' / 'verify_circuit_area.py'
assert sha256(src.read_bytes()).hexdigest() == '110803dbb1d9a3dafcd8cbfa093b3c2f224e681f4094040b81585f1f0f6cf6c5'
sys.path.insert(0, str(src.parent))
import verify_circuit_area as base

# Use physical time in the table and time to readout in the spatial boxes.
steps = {s[:3] for s in base.PATH_STEPS}
pos = {(1,0,0),(0,1,0),(0,0,1),(1,-1,0),(1,0,1),(0,1,-1)}
assert steps == pos | {tuple(-j for j in d) for d in pos}
units = {s: (8 if sum(abs(i) for i in s)==2 else 46 if s[2] else 34) for s in steps}


def root_up(x, scale=10**14):
    assert x >= 0
    if x == 0:
        return F(0)
    v = scale*scale*x.numerator
    w = 1+isqrt((v-1)//x.denominator)
    assert w*w*x.denominator >= v
    return F(w,scale)


from functools import lru_cache
import networkx as nx
import hashlib

directions = [d for d in product((-1,0,1),repeat=3) if any(d)]


def box(v, n, side):
    x,y,t = v
    return x//side, (y-n//2)//side, (n-t)//side


def distance(u,v):
    return max(abs(x-y) for x,y in zip(u,v))


class Join:
    """Minimum T-join by shortest paths and integer-weight matching."""
    def __init__(self, E, real, weights):
        self.real = set(real)
        self.E = sorted(E)
        self.weights = weights
        graph = nx.Graph()
        for e in self.E:
            u,v = [p if p in real else (-1,-1,-1) for p in e]
            if u == v:
                continue
            if not graph.has_edge(u,v) or weights[e] < graph[u][v]['weight']:
                graph.add_edge(u,v,weight=weights[e],original=e)
        self.graph = graph

    @lru_cache(None)
    def source(self,u):
        return nx.single_source_dijkstra(self.graph,u,weight='weight')

    @lru_cache(None)
    def solve(self,syndrome):
        assert syndrome <= self.real
        terminals = sorted(syndrome)
        if len(terminals)%2:
            terminals.append((-1,-1,-1))
        metric = nx.Graph()
        for j,u in enumerate(terminals[:-1]):
            lengths,_ = self.source(u)
            for v in terminals[j+1:]:
                metric.add_edge(u,v,weight=lengths[v])
        pairs = nx.min_weight_matching(metric)
        result = set()
        for u,v in pairs:
            _,paths = self.source(u)
            path = paths[v]
            for x,y in zip(path,path[1:]):
                result.symmetric_difference_update([self.graph[x][y]['original']])
        assert base.boundary(result)&self.real == set(syndrome)
        return frozenset(result)

    def exhaustive(self):
        # Cross-check the n=3 solution using dynamic programming on all edges.
        best = {frozenset(): (0,frozenset())}
        for e in self.E:
            nxt = best.copy()
            B = frozenset(e)&self.real
            for s,(w,C) in best.items():
                if s^B not in nxt or w+self.weights[e] < nxt[s^B][0]:
                    nxt[s^B] = w+self.weights[e], C | {e}
            best = nxt
        for s,(w,C) in best.items():
            assert self.solve(s) == C
        return len(best)


class Half:
    def __init__(self,n):
        self.n = n
        model = base.Memory(n,n)
        _,physical,_,_ = base.inspect(model)
        k = n//2
        E = sorted(e for e in physical if min(v[1] for v in e)>=k and max(v[1] for v in e)>k)
        weights = {e:(1 << len(E))-(1 << (len(E)-1-j)) for j,e in enumerate(E)}
        self.live = {v for e in E for v in e if 0<v[0]<n and v[1]>k}
        self.before = {v for v in self.live if v[2]<n}
        self.ports = [(x,k,t) for t in range(n+1) for x in range(1,n)]
        self.full = Join(E,self.live,weights)
        self.prior = Join(E,self.before,weights)
