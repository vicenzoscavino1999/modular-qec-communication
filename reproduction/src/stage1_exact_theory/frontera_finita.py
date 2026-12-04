"""Matrices enteras de la vista Bell y dual global para un bit."""

from fractions import Fraction as F

from itertools import combinations

from src.stage1_exact_theory.borrados import geometry

def table():
    edges, contacts = geometry(3, 3)
    scale = 4 * 10**len(edges)
    mass = [[[0,0] for _ in range(16)] for _ in range(16)]
    states = [0] * (1 << len(edges))
    for x in range(1 << len(edges)):
        if x:
            bit = x & -x
            u,v,_ = edges[bit.bit_length()-1]
            states[x] = states[x^bit] ^ (1<<u) ^ (1<<v)
        z = states[x]
        upper, seam, lower = (z>>2)&3, (z>>4)&3, (z>>6)&3
        w = 9**(len(edges)-x.bit_count())
        for a in range(4):
            mass[4*upper+a][4*lower+(seam^a)][z&1] += w
    assert sum(sum(c) for row in mass for c in row) == scale
    return mass, scale

def merged(mass, ids):
    cells = {}
    for a, m in enumerate(ids):
        for b, c in enumerate(mass[a]):
            row = cells.setdefault((m,b), [0,0])
            row[0] += c[0]
            row[1] += c[1]
    return [v for v in cells.values() if sum(v)]

def selective(cells, scale, alpha):
    pending = alpha * scale
    errors = F(0)
    for row in sorted(cells,key=lambda r: F(min(r),sum(r))):
        take = min(pending,sum(row))
        errors += take * F(min(row),sum(row))
        pending -= take
        if not pending:
            break
    assert not pending
    return errors/(scale*alpha)

def dual_one(mass, scale, alpha, slope):
    # Fix the last input to message 0; complements only relabel the messages.
    u, v = slope.numerator, slope.denominator
    totals = [[sum(row[j][i] for row in mass) for i in (0,1)] for j in range(16)]
    group = [[0,0] for _ in range(16)]
    best = None
    endpoints = {}
    prev = 0
    for k in range(1<<15):
        mask = k^(k>>1)
        if k:
            diff = mask^prev
            row = mass[diff.bit_length()-1]
            sign = 1 if mask & diff else -1
            for j in range(16):
                group[j][0] += sign*row[j][0]
                group[j][1] += sign*row[j][1]
        value = 0
        for (x,y),(tx,ty) in zip(group,totals):
            value += min(0,v*min(x,y)-u*(x+y))
            value += min(0,v*min(tx-x,ty-y)-u*(tx+ty-x-y))
        if best is None or value <= best:
            if best != value:
                endpoints.clear()
            best = value
            def point(include_ties):
                cover = error = 0
                for (x,y),(tx,ty) in zip(group,totals):
                    for i,j in ((x,y),(tx-x,ty-y)):
                        d = v*min(i,j)-u*(i+j)
                        if d < 0 or (include_ties and d == 0):
                            cover += i+j
                            error += min(i,j)
                return cover, error, mask, include_ties
            for side in (0,1):
                candidate = point(bool(side))
                if side not in endpoints or (candidate[0]-endpoints[side][0])*(2*side-1)>0:
                    endpoints[side] = candidate
        prev = mask
    return slope + F(best, scale*v)/alpha, endpoints[0], endpoints[1]

