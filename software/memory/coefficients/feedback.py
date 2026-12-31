"""Adaptive cells, prefix projection and the feedback decoder."""
from fractions import Fraction as Q
from itertools import product
from collections import Counter
from functools import lru_cache
from math import comb
import bell_bounds as v


def coefficients(laws):
    # Use the rational witnesses printed under the table, in units of 10^-5.
    params = {
        'depolarizing': (95, 94, 118),
        'worst_case_example': (166, 164, 210),
        'X_only': (64, 64, 79),
    }
    floors={}
    for name, choices in params.items():
        p = laws[name][0]
        A, B, F = (Q(x, 10**5) for x in choices)
        assert all(0 < x < p < Q(1,2) for x in [A,B,F])
        nums = [(p-A)/((1-2*p)*(1-A)), 2*(p-B)/(1-2*p), 4*(p-F)/(1-2*p)]
        args = [(1-A)/A, (1-B)/B, 1/(4*F*(1-F))]
        bounds = []
        for num, arg in zip(nums,args):
            lo, hi = v.log_interval(arg)
            val = num/hi
            assert num/lo-val < Q(1,10**18)
            bounds.append(val)
        C = (2*p*(1-p)/(1-2*p))**2/v.ln2_lo
        floors[name]=[int(10**8*x) for x in [C,*bounds]]
        if name == 'X_only':
            assert p == Q(2,375) and 2*C < bounds[0] and 4*C < bounds[1] and 8*C < bounds[2]
    return floors


def bitpar(u):
    return u.bit_count() & 1


def flags():
    # Two rows of two columns each. A reports a parity, then B selects
    # the next one using V and the first reply. Condition on each leaf.
    p, r = Q(1,5), Q(1,12)
    theta = 2*(p-r)/(1-2*r)
    q = (p-r)/((1-2*r)*(1-p))
    assert theta/2+(1-theta)*r == p and min(theta/(2*p),theta/(2*(1-p))) == q
    done = 0
    for B in range(16):
        for first in range(1,16):
            sums = Counter()
            for h in range(4):
                pivot = (3 if h&1 else 0) ^ (12 if h&2 else 0)
                prior = (1 if h&1 else 3) * (2 if h&2 else 3)  # denominator 20
                for N in range(16):
                    U = B ^ pivot ^ N
                    a = bitpar(U&first)
                    second = ((B*3+7*a+first)%15)+1
                    leaf = (a, bitpar(U&second))
                    for f in range(16):
                        ones = (N & ~f).bit_count()
                        # Cancel the common factor for fixed f. r=1/12.
                        sums[f,leaf,bitpar(h)] += prior * 11**(4-f.bit_count()-ones)
            for f, leaf in sorted({(f,L) for f,L,z in sums}):
                a = leaf[0]
                second = ((B*3+7*a+first)%15)+1
                cols = [(first>>i&1)+2*(second>>i&1) for i in range(4)]
                span = {0}
                failures = 0
                for i,x in enumerate(cols):
                    if x not in span:
                        if f>>i&1:
                            span |= {y^x for y in span}
                        else:
                            failures += 1
                surviving = [sum(x not in span for x in cols[i:i+2]) for i in (0,2)]
                assert sum(surviving) <= failures
                # Orbit bound before Jensen, minority >= (1/4)*11^{-d}
                bias = Q(1)
                for d in surviving:
                    bias *= 1 - Q(1,2*11**d)
                m,n = (sums[f,leaf,i] for i in range(2))
                assert 2*min(m,n) >= (m+n)*(1-bias)
                done += 1
    for d in range(257):
        assert comb(d,d//2)*(d+1) >= 2**d
    print('adaptive fibres with flags:', done)


def fine():
    # Two interior cuts. The last time block includes destructive readout.
    w, n, times = 2, 10, 7
    cuts = (0,3,6)
    groups = (range(3),range(3,times))
    def step(edge):
        # Projected (x,t,dx,dt) steps, omitting free vertical steps.
        x,t,dx,dt = edge
        path = []
        if dx:
            path.append(('x',x,t))
        if dt and 0<x+dx<n:
            path.append(('t',x+dx,min(t,t+dt)))
        def vtx(a,b):
            return {(a,b)} if 0<a<n else set()
        det = vtx(x,t)^vtx(x+dx,t+dt)
        coarse = set()
        for i,G in enumerate(groups):
            for j,c in enumerate(cuts):
                if sum(('x',c,s) in path for s in G)%2:
                    for u in (j-1,j):
                        if 0<=u<len(cuts)-1:
                            coarse ^= {(u,i)}
                if j==len(cuts)-1:
                    continue
                tile = range(c+1,cuts[j+1]+1)
                if i==0 and sum(('t',a,G.stop-1) in path for a in tile)%2:
                    coarse ^= {(j,0),(j,1)}
        expected = {(j,i) for j,c in enumerate(cuts[:-1]) for i,G in enumerate(groups)
                    if sum((a,b) in det for a in range(c+1,cuts[j+1]+1) for b in G)%2}
        assert coarse==expected
        assert (x==0 and dx==1)==any(k=='x' and a==0 for k,a,b in path)
    E = [(x,t,dx,dt) for x in range(n) for t in range(times)
         for dx,dt in [(1,0),(0,1),(1,1),(1,-1)] if 0<=t+dt<times and (x>0 or dx)]
    for e in E:
        step(e)
    for Z in range(1<<n):
        det = Z^(Z>>1)
        for c in cuts:
            for x in range(c+1,c+w+1):
                assert bitpar((det>>c)&((1<<(x-c))-1)) == ((Z>>c)^(Z>>x))&1
    print('projected edges:',len(E),'horizontal words:',1<<n)

def coarse():
    # Two rows of three horizontal edges with four internal vertices.
    # Each row has distinct terminals.
    D = 3
    H, V, left = 63, 192, 9
    endpoints = [(4,0),(0,1),(1,5),(6,2),(2,3),(3,7),(0,2),(1,3)]
    def syndrome(s):
        z = 0
        for i,(u,w) in enumerate(endpoints):
            if s>>i&1:
                z ^= (1<<u)^(1<<w)
        return z & 15
    syn = [syndrome(s) for s in range(256)]
    def weight(s,strong):
        return s.bit_count()+(D-1)*(s&strong).bit_count()
    def simple(s):
        vertices=set()
        for i,(u,w) in enumerate(endpoints):
            if s>>i&1:
                vertices.update([u,w])
        if not vertices:
            return False
        degrees=Counter()
        for i,(u,w) in enumerate(endpoints):
            if s>>i&1:
                degrees.update([u,w])
        if max(degrees.values())>2:
            return False
        seen={min(vertices)}
        while True:
            old=len(seen)
            for i,(u,w) in enumerate(endpoints):
                if s>>i&1 and {u,w}&seen:
                    seen.update([u,w])
            if len(seen)==old:
                break
        return seen==vertices
    trails = [s for s in range(1,256) if not syn[s] and simple(s)]
    @lru_cache(None)
    def mw(strong,z):
        return min((s for s in range(256) if syn[s]==z),key=lambda s: weight(s,strong))
    hist=Counter()
    fails=0
    for weak, raw, vertical in product(range(64),range(64),[0,64,128,192]):
        strong = V
        possible = weak|raw|vertical
        actual = weak|vertical
        req = 0
        while True:
            C = mw(strong,syn[actual])
            residual = C^actual
            assert not syn[residual]
            ask = C & ~strong
            if not ask:
                break
            assert not (ask&req)
            # Density witnesses for correct estimates queried again.
            cover = possible
            for s in trails:
                if s&residual==s and (1+D)*(s&possible).bit_count()>=s.bit_count():
                    cover |= s
            assert not ask&~cover
            req |= ask
            actual = (actual&~ask)|(raw&ask)
            strong |= ask
        hist[req.bit_count()] += 1
        if bitpar(residual&left):
            fails+=1
            found=False
            for s in trails:
                if s&residual!=s or not bitpar(s&left):
                    continue
                found=True
                u = (s&~strong).bit_count()
                h = (s&strong&actual).bit_count()
                a = (s&strong&C).bit_count()
                assert u+h+a==s.bit_count()>=3 and D*a<=u+D*h
                assert (D+1)*(u+2*h)>=D*s.bit_count()
            assert found
    assert sum(hist.values())==16384 and fails>0
    print('MW with confirmation:',sum(hist.values()),'odd residuals:',fails,'queries:',sorted(hist.items()))



def integration(c):
    n,T = 9,3
    k=n//2
    m=c.Memory(n,T)
    R=m.responses(m.rec_masks)
    labels=0
    signatures={0}
    for op,res in zip(m.ops,R):
        for tau in c.paulis(op):
            labels+=1
            signatures.add(c.effect(res,tau))
    edges={c.endpoints(m,z) for z in signatures if z}
    strip=c.Strip(m,edges,n)
    def check(z,known=None):
        odd={m.xy[u] for u in c.bits(z & (m.flag-1))}
        corr=strip.local[1].solve(odd)^strip.local[-1].solve(odd)
        demand=(odd^c.boundary(corr))&set(strip.ports)
        fine=c.projected((known if known is not None else ({c.endpoints(m,z)} if z else set()))^corr,k)
        hori=set()
        vert=set()
        for (x,y,t),(u,b,f) in fine:
            assert y==b==k and u-x in (0,1) and abs(t-f)<=1
            if u>x:
                hori^={(x,t)}
            if f!=t and 0<u<n:
                vert^={(u,min(t,f))}
        par=lambda a:sum(a)%2
        assert (bool(z&m.flag)^c.left(corr))==par(x==0 for x,t in hori)
        # Include the last cell to the right of the final cut.
        for j in range(3):
            a=3*j
            for t in range(T+1):
                for x in [a+1,a+2]:
                    observed=par((u,k,t) in demand for u in range(a+1,x+1))
                    exchange=par((u,s) in vert for u in range(a+1,x+1) for s in (t-1,t))
                    assert observed==(((a,t) in hori)^((x,t) in hori)^exchange)
            if j<2:
                for h in (0,2):
                    boundary=par((x,k,t) in demand for x in range(a+1,a+4) for t in (h,h+1))
                    cutbits=par((x,t) in hori for x in (a,a+3) for t in (h,h+1))
                    up=par((x,1) in vert for x in range(a+1,a+4))
                    assert boundary==cutbits^up
    for z in signatures:
        check(z)
    for t in range(T):
        for mask in range(1<<n):
            xors=[c.effect(R[m.idles[t,m.row[x]]],'X') for x in c.bits(mask)]
            actual={c.endpoints(m,a) for a in xors}
            assert actual=={((x,k,t),(x+1,k,t)) for x in c.bits(mask)}
            check(c.xor(xors),actual)
    assert (labels,len(signatures))==(29255,1346)
    print('n=9 T=3 locations x Pauli:',labels,'distinct signatures incl zero:',
          len(signatures),'central words:',T*(1<<n))
