"""Exact risks with ideal local operations and both Bell links at 1%."""
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from hashlib import sha256
from functools import reduce
from operator import xor
from collections import defaultdict
import json, sys
sys.dont_write_bytecode=True
if not __debug__: raise RuntimeError("Enable Python assertions.")
ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'modular_qec'/'verify_circuit_area.py'
SOURCE_HASH='110803dbb1d9a3dafcd8cbfa093b3c2f224e681f4094040b81585f1f0f6cf6c5'
assert sha256(SOURCE.read_bytes()).hexdigest()==SOURCE_HASH
sys.path.insert(0,str(SOURCE.parent))
import verify_circuit_area as mem
import stim
q=Q(2,375)
rho=1-2*q
A=Q(9,10)
tau=Q(1,100)
def bit(x): return x.bit_count()&1
def mask(seq): return reduce(xor,(1<<i for i in seq),0)
def reduce_word(x,base):
    while x:
        piv=x.bit_length()-1
        if piv not in base: break
        x ^= base[piv]
    return x
def insert(x,base):
    v=reduce_word(x,base)
    if v: base[v.bit_length()-1]=v
    return bool(v)
def support(x,W):
    return (x&((1<<W)-1))|(x>>W)
def binary_check(n,T):
    """Ideal records, Bell labels and Clifford propagation."""
    f=mem.Memory(n,T)
    c=f.circuit(noise=False)
    C={}
    for flow in c.flow_generators():
        if flow.input_copy().weight==flow.output_copy().weight==0:
            insert(mask(flow.measurements_copy()),C)
    assert len(C)==c.count_determined_measurements()
    logical=mask(f.obs)
    flip=mask(f.final[x] for x in f.row)
    assert reduce_word(logical,C)==0 and bit(logical&flip)
    # An unknown input removes one constraint.
    R={}
    for d in C.values(): insert(d^(logical if bit(d&flip) else 0),R)
    assert len(R)==len(C)-1 and reduce_word(logical,R)
    a_side=mask(i for i,b in enumerate(f.rec_owners) if b)
    b_side=((1<<len(f.rec_owners))-1)^a_side
    xlinks=[];zlinks=[]
    for j,o in enumerate(f.ops):
        if o.noise=='link':
            key=next(k for k,v in f.qid.items() if v==o.qs[0])
            (xlinks if key[0]=='X' else zlinks).append(j)
    assert len(xlinks)==n*T and len(zlinks)==(n-1)*T
    links=xlinks+zlinks;W=len(links)
    # Track X and Z on one half of each Bell pair.
    resp=f.responses([1<<i for i in range(len(f.rec_owners))])
    columns=[resp[j][1][k] for k in (0,1) for j in links]
    aa={};sigs={}
    def response(v): return mask(i for i,x in enumerate(columns) if bit(v&x))
    # The two halves give the same deterministic parities.
    for j in links:
        for g in (0,1):
            assert all(bit((resp[j][0][g]^resp[j][1][g])&v)==0 for v in C.values())
    for v in R.values():
        u=v&a_side
        w=response(v)
        while u:
            i=u.bit_length()-1
            if i not in aa:
                aa[i]=u;sigs[i]=w;break
            u^=aa[i]; w^=sigs[i]
        if not u: assert w==0, "Un observable exclusivo de B depende de los fallos"
    # A deterministic character has even bit support in each round.
    basis={}
    for w in sigs.values():
        assert all(bit((w>>(n*t))&((1<<n)-1))==0 for t in range(T))
        insert(w,basis)
    target=response(logical)
    assert target==mask(range(0,n*T,n))
    # A final prefix compares column i to the pivot.

    free=R.copy()
    for i in range(min(f.final.values())): insert(1<<i,free)
    pref=0
    for x in range(1,n):
        pref^=mask(f.final[f.data[d]] for d in f.stars[x,n//2] if d in f.data)
        assert reduce_word(pref,R)==0
        assert response(pref)==target^mask(range(x,n*T,n))
        assert insert(pref&a_side,free)

    grid=[];gbase={}
    for (x,y,t),check in zip(f.xy,f.checks):
        if y!=n//2: continue
        v=mask(check)
        assert reduce_word(v,R)==0
        expected=0
        if t<T:
            expected^=3<<(t*n+x-1)
            expected^=1<<(n*T+t*(n-1)+x-1)
        if t:
            expected^=1<<(n*T+(t-1)*(n-1)+x-1)
        assert response(v)==expected
        assert insert(expected,gbase)
        grid.append(expected)
    assert len(grid)==(n-1)*(T+1)
    for w in basis.values(): assert reduce_word(w&((1<<W)-1),gbase)==0
    # Check vertex sets, subsets of rounds and small prefixes.
    tested=0
    if len(grid)<=12:
        for v in range(1<<len(grid)):
            w=reduce(xor,(x for j,x in enumerate(grid) if (v>>j)&1),0)
            counts=[]
            for t in range(T):
                a=(w>>(t*n))&((1<<n)-1)
                g=(v>>(t*(n-1)))&((1<<(n-1))-1)
                assert a==g^(g<<1)
                for k in range(1,n): assert bit(a&((1<<k)-1))==((g>>(k-1))&1)
                counts.append(g.bit_count())
            for j in range(1,1<<T):
                target_j=mask(t*n for t in range(T) if j>>t&1)
                d=(w^target_j).bit_count()
                assert d>=T or max(counts)<=d
                tested+=1
    # Exhaust characters for small quotients, including phase labels.
    enumerated=0
    if len(basis)<=17:
        words=[0]
        for w in basis.values(): words.extend([x^w for x in words])
        r=rho**T;F=2*r/(1+r*r)
        for w in words:
            h=support(w^target,W).bit_count()
            l=support(w,W).bit_count()
            assert h>=T and abs(h-T)<=l<=h+T
            a,b=rho**h,rho**l
            for sign in (-1,1):
                assert abs(r+sign*a)<=F*(1+sign*b)
            assert (abs(r+a)+abs(r-a))/2==r
        enumerated=len(words)
    return dict(n=n,T=T,measurements=c.num_measurements,ideal_constraints=len(R),
                Bell_pairs=W,sender_character_rank=len(basis),all_characters_checked=enumerated,
                spatial_temporal_tests=tested)
def exact_T(t):
    r=rho**t;p=(1-r)/2
    c=(1+r*r)/2;M=(3*r-r**3)/2
    u=(1+r*M)/8; sx=(r+M)/8
    Ra=(1-min(r/A,r/c))/2
    # Enumerate eight receiver masks and sixteen noise patterns, including the pivot.
    stats=defaultdict(lambda:[Q(0),Q(0)])
    def add(key,keep,guess):
        if keep:
            stats[key][0]+=mass; stats[key][1]+=mass*(guess!=H)
    for w in product((0,1),repeat=4):
        H=w[0];z=sum(w)
        mass=p**z*(1-p)**(4-z)/8
        for B in product((0,1),repeat=3):
            U=tuple(b^e^H for b,e in zip(B,w[1:]))
            maj=int(sum(U)>=2)
            allsame=len(set(B))==1
            signal=(maj^B[0]) if allsame else 0
            add('parity',U[0]==B[0],0)
            add('full',True,signal)
            add('rare',allsame and signal==0,0)
            V=[0,U[0]^B[0],U[1]^B[1]]
            add('strong2',len(set(V))==1,int(sum(V)>=2))
            add('weak2',len(set(V))!=1,int(sum(V)>=2))
    def cs(key):
        a,e=stats[key]
        return (a,a-2*e)
    assert cs('parity')==(c,r)
    assert cs('full')==(1,r+(M-r)/4)
    assert cs('rare')==(u,sx)
    assert c!=A
    right='rare' if A<c else 'full'
    w=(A-c)/(cs(right)[0]-c)
    assert 0<w<1 and (1-w)*c+w*cs(right)[0]==A
    Rg=((1-w)*stats['parity'][1]+w*stats[right][1])/A
    assert Rg<Ra
    ac,ae=stats['strong2'];bc,be=stats['weak2']
    R2=(ae+max(0,A-ac)*be/bc)/max(A,ac)
    assert ac==1-3*p*(1-p) and be/bc==p
    assert ae+be==3*p**2-2*p**3
    if t==2:
        assert ac+bc==1 and ae+be<tau<p
        assert stats['full'][0]==1 and stats['full'][1]<tau
    if t==12:
        assert p>tau and Rg<tau<Ra and R2<tau
        # A nine-bit public coin also meets the target.
        w9=Q(61,512);c9=c+w9*(1-c);r9=((1-w9)*stats['parity'][1]+w9*stats['full'][1])/c9
        assert c9>A and r9<tau
    row=dict(T=t,prior=p,r=r,agreement=c,affine1=Ra,mode=right,probability=w,nonlinear1=Rg,affine2=R2,
             full_affine=p,full_nonlinear=stats['full'][1],full_affine2=ae+be)
    if t==12:row.update(coverage9=c9,risk9=r9)
    return row

def generate():

    B=defaultdict(lambda:Q(0))
    for i,j in product(range(4),repeat=2):
        B[i^j]+=Q(1,1500) if (i or j) else Q(99,100)
    assert all(sum(m*(-1)**bit(label&k) for label,m in B.items())==rho for k in range(1,4))
    tests=[binary_check(n,t) for n,t in [(3,1),(3,2),(3,3),(5,1),(5,2),(7,1),(5,12),(7,12),(9,12),(11,12),(13,12)]]
    for t,expected in [(2,[10610,10610,8041,335]),(12,[60376,11529,9885,4953])]:
        row=exact_T(t)
        # At full coverage use the full majority, without the 90% mixture.
        keys=['prior','full_affine','full_nonlinear','full_affine2'] if t==2 else ['prior','affine1','nonlinear1','affine2']
        cells=[round(10**6*row[k]) for k in keys]
        assert cells==expected,(t,cells)
        print("Bell risks",t, *(f"{c/10000:.4f}" for c in cells))
    print("PASS ideal local operations,",len(tests),"circuit tests")
if __name__=='__main__':
    generate()
