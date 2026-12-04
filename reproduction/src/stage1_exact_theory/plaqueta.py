"""Comparacion exacta de conectividad con todos los exteriores planares de una cara."""

from fractions import Fraction as F

from itertools import combinations, product

from math import comb

def partitions(prefix=()):
    if len(prefix)==4:
        if prefix[0]==prefix[2] and prefix[1]==prefix[3] and prefix[0]!=prefix[1]:
            return
        yield prefix
        return
    for block in range(1+max(prefix,default=-1)+1):
        yield from partitions(prefix+(block,))

def connects(blocks, a, b, mask):
    names = list(blocks)
    for i in range(4):
        if mask & (1<<i):
            x,y=names[i],names[(i+1)%4]
            names=[x if label==y else label for label in names]
    return names[blocks.index(a)]==names[blocks.index(b)]

def laws():
    rows=set()
    scenarios = 0
    for blocks in partitions():
        for a,b in combinations(set(blocks),2):
            values=[connects(blocks,a,b,m) for m in range(16)]
            counts=tuple(sum(v for m,v in enumerate(values) if m.bit_count()==j)
                         for j in range(5))
            bad_pairs=comb(4,2)-counts[2]
            assert bad_pairs>0 and counts[0]==0 and counts[-1]==1
            rows.add((counts,bad_pairs))
            scenarios+=1
    return sorted(rows),scenarios

def probability(counts,t):
    return sum(n*t**j*(1-t)**(4-j) for j,n in enumerate(counts))

def compare(p,v):
    u=(1-2*p)**2
    delta=u**4*(1-u)/(1+u)
    rows,total=laws()
    out=[]
    for counts,bad in rows:
        margin=probability(counts,v)-probability(counts,u)+delta*bad/6
        out.append(dict(coef=counts,pares_sin_cruce=bad,margen=str(margin)))
    return min(F(z['margen']) for z in out),out,total

def verify():
    p,v = F(363,2500),F(499999,1000000)
    margin,rows,scenarios=compare(p,v)
    assert margin > F(17,1000000)
    u=(1-2*p)**2
    delta=u**4*(1-u)/(1+u)
    assert delta==u*u*((2*u-u*u)-2*u/(1+u))
    # Direct physical experiment in each allowed external wiring: four noisy
    # parities with a uniform independent spin for every external component.
    # Check posterior squared bias of each possible terminal product.
    tests = 0
    for blocks in partitions():
        for a,b in combinations(set(blocks),2):
            mass = [[0,0] for _ in range(16)]
            ng=max(blocks)+1
            for spin in range(1<<ng):
                truth=((spin>>a)^(spin>>b))&1
                diffs=sum((((spin>>blocks[i])^(spin>>blocks[(i+1)%4]))&1)<<i
                          for i in range(4))
                for noise in range(16):
                    z=noise.bit_count()
                    mass[diffs^noise][truth] += p.numerator**z*(p.denominator-p.numerator)**(4-z)
            tot=(1<<ng)*p.denominator**4
            bias2=sum(F((x-y)**2,(x+y)*tot) for x,y in mass)
            table=[connects(blocks,a,b,i) for i in range(16)]
            counts=tuple(sum(z for m,z in enumerate(table) if m.bit_count()==j) for j in range(5))
            upper=probability(counts,u)-delta*(6-counts[2])/6
            assert bias2 <= upper <= probability(counts,v)
            tests+=1
    return dict(p=str(p),u=str(u),v=str(v),delta=str(delta),casos_exteriores=scenarios,
                integraciones_fisicas=tests,margen_minimo=str(margin),polinomios=rows)
