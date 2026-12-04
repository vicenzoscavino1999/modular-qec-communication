"""Comparacion racional de dos leyes de conectividad en bloques de caras negras."""

from collections import defaultdict, Counter

from itertools import combinations, product

from fractions import Fraction as F

from math import lcm

from functools import lru_cache

def join(parts, a, b):
    x,y = parts[a],parts[b]
    if x != y:
        for j,v in enumerate(parts):
            if v == y:
                parts[j] = x

def canonical(word):
    names={}
    return tuple(names.setdefault(x,len(names)) for x in word)

def exteriors(count):
    def grow(seq):
        if len(seq)==count:
            yield seq
            return
        for x in range(max(seq,default=-1)+2):
            if x in seq:
                i=len(seq)-1-seq[::-1].index(x)
                if set(seq[:i]) & set(seq[i+1:]):
                    continue
            yield from grow(seq+(x,))
    return grow(())

def cell_law(t,improved):
    # The mask 15 stands for all four contacts joined.
    delta=t**4*(1-t)/(1+t) if improved else F(0)
    mass=defaultdict(F)
    for s in range(16):
        j=s.bit_count()
        mask=s if j<3 else 15
        mass[mask]+=t**j*(1-t)**(4-j)
        if j==2:
            mass[mask]+=delta/6
    mass[15]-=delta
    assert min(mass.values())>=0 and sum(mass.values())==1
    return mass

def boundary(width,height):
    # Coordinates in the tilted grid of black face centres.
    cells=[]
    for y in range(height):
        for x in range(width):
            cells.append(((2*x+1,2*y),(2*x+2,2*y+1),(2*x+1,2*y+2),(2*x,2*y+1)))
    outer=([cells[x][0] for x in range(width)]
          +[cells[y*width+width-1][1] for y in range(height)]
          +[cells[(height-1)*width+x][2] for x in reversed(range(width))]
          +[cells[y*width][3] for y in reversed(range(height))])
    names={v:i for i,v in enumerate(sorted({v for c in cells for v in c}))}
    return [[names[v] for v in c] for c in cells], [names[v] for v in outer], len(names)

@lru_cache(maxsize=None)
def histograms(width,height):
    cells,outer,size=boundary(width,height)
    # Symmetry between masks of equal size in each local law.
    h=defaultdict(Counter)
    masks=tuple(cell_law(F(1,2),False))
    for state in product(masks,repeat=len(cells)):
        labels=list(range(size))
        for cell,mask in zip(cells,state):
            for i in range(4):
                if mask>>i&1:
                    join(labels,cell[i],cell[(i+1)%4])
        profile=canonical(labels[i] for i in outer)
        powers=tuple(sum(m.bit_count()==j for m in state) for j in (0,1,2,4))
        h[profile][powers]+=1
    return h

def probabilities(h,t,improved):
    law=cell_law(t,improved)
    weights=[law[i] for i in (0,1,3,15)]
    denom=lcm(*(x.denominator for x in weights))
    ints=[int(x*denom) for x in weights]
    prodcache={}
    for terms in h.values():
        for power in terms:
            if power not in prodcache:
                z=1
                for val,k in zip(ints,power):
                    z *= val**k
                prodcache[power]=z
    result={profile:sum(k*prodcache[power] for power,k in terms.items())
            for profile,terms in h.items()}
    total=sum(result.values())
    example_hist=next(iter(h.values()))
    exp=sum(next(iter(example_hist)))
    assert total==denom**exp
    return result,total

@lru_cache(maxsize=None)
def constraints(width,height):
    h=histograms(width,height)
    face_profiles=list(h)
    n=2*(width+height)
    rows={}
    extra=0
    for env in exteriors(n):
        pairs=list(combinations(range(max(env)+1),2))
        first=[env.index(g) for g in range(max(env)+1)]
        flags=[0]*len(pairs)
        for idx,profile in enumerate(face_profiles):
            merged=list(env)
            for i,g in enumerate(profile):
                if profile.index(g)!=i:
                    join(merged,i,profile.index(g))
            for k,(a,b) in enumerate(pairs):
                if merged[first[a]]==merged[first[b]]:
                    flags[k]|=1<<idx
        for fl in flags:
            rows.setdefault(fl,tuple(i for i in range(len(h)) if (fl>>i)&1))
        extra+=len(pairs)
    return tuple(rows.values()),extra

def certificate(width,height,p,v):
    h=histograms(width,height)
    ds,a=probabilities(h,v,False)
    fs,b=probabilities(h,(1-2*p)**2,True)
    assert sum(ds.values())==a and sum(fs.values())==b
    diff=[ds[q]*b-fs[q]*a for q in h]
    assert sum(diff)==0
    cons,n=constraints(width,height)
    vals=[sum(diff[i] for i in row) for row in cons]
    lo=F(min(vals),a*b)
    return lo,dict(bloque=[width,height],p=str(p),v=str(v),
                   exteriores_marcados=n,patrones_internos=len(h),
                   eventos_distintos=len(cons),margen_minimo=str(lo))
