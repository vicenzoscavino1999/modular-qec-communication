"""Finite checks for general layouts, small-code decoding and matched interfaces."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O")


def lattice(n):
    # Row-major indexing includes open-boundary data.
    def h(x, y):
        return x+n*y if 0 <= y < n else None

    def v(x, y):
        return n*n+x-1+(n-1)*y if 0 < x < n and 0 <= y < n-1 else None

    z = [(h(x-1,y), v(x,y), h(x,y), v(x,y-1))
         for y in range(n) for x in range(1,n)]
    f = [(h(x,y+1), v(x+1,y), h(x,y), v(x,y))
         for y in range(n-1) for x in range(n)]
    return z, f


def mask(seq):
    return sum(1 << i for i in seq if i is not None)


def span(rows):
    out = {0}
    for row in rows:
        out |= {v ^ row for v in out}
    return out


def parity(w):
    return w.bit_count() & 1


def bits(w):
    while w:
        t = w & -w
        yield t.bit_length()-1
        w -= t


def distances_three():
    # Pack disjoint logical X supports by subset recursion and compare with all Z cuts.
    zs, fs = [list(map(mask, group)) for group in lattice(3)]
    x0, z0 = 7, mask([0,3,6])
    X = span(fs)
    X1, Z1 = {x ^ x0 for x in X}, {z ^ z0 for z in span(zs)}
    assert len(X1) == len(Z1) == 64 and all(parity(x & z) for x in X1 for z in Z1)
    rows = [7, 7 << 3, 7 << 6]
    dist, winding, both = [], 0, 0
    for b in range(8192):
        a = 8191 ^ b
        r = max((1+dist[b ^ x] for x in X1 if not x & a), default=0)
        dist.append(r)
        assert r == min((z & b).bit_count() for z in Z1)
        # After measuring A, translate each CSS fibre by the logical X supported in B.
        c0, c1 = {x & a for x in X}, {x & a for x in X1}
        assert (c0 == c1) == (r > 0) and (r or c0.isdisjoint(c1))
        winding += int(r > 0 and not any((x & a) == 0 for x in rows))
        both += int(r > 0 and any(not (x & b) for x in X1))
        pure = lambda g: not (g & b) or not (g & a)
        sz = sum(not pure(g) for g in zs)
        sx = sum(not pure(g) for g in fs)
        assert sx <= 4*sz
        # Eliminated columns identify the possible terminal signs.
        cols = [mask(j for j,f in enumerate(fs) if (f >> i) & 1) for i in bits(a)]
        products = [w for w in range(64)
                    if all(not parity(w & col) for col in cols)]
        undetected = {t for t in range(64)
                      if all(not parity(t & w) for w in products)}
        assert undetected == span(cols)
        # Contract virtual A edges and count perimeters directly. Omit isolated faces.
        comp = [{i} for i in range(6)]
        for c in cols:
            if c.bit_count() == 2:
                i,j = bits(c)
                merged = comp[i] | comp[j]
                for l in merged:
                    comp[l] = merged
        price = 0
        for i,g in enumerate(comp):
            if i != min(g):
                continue
            touches = {j//3 for j in g if 1 << j in cols}
            assert (len(touches) < 2) or not r
            if len(g) <= 1 or touches:
                continue
            links = sum(j+1 in g and j%3 < 2 for j in g) + sum(j+3 in g for j in g)
            per = 4*len(g)-2*links
            assert per**2 >= 16*len(g)
            price += per
        assert price <= 4*(sx+3)
    print("Distance 3:", sorted(Counter(dist).items()), "no full row:", winding,
          "paths in both:", both)
    return dist


def decoder_three(dist):
    # Enumerate syndromes and logical values for n=3 and T=1 by class weights.
    from functools import lru_cache
    for phase, group in enumerate(lattice(3)):
        checks = list(map(mask,group))
        col = [mask(k for k,m in enumerate(checks) if m >> i & 1) for i in range(13)]
        logical = 7 if phase else mask([0,3,6])
        moves = {65 << k for k in range(6)}
        for i,c in enumerate(col):
            for shifts in product((0,6),repeat=c.bit_count()):
                moves.add(mask(v+s for v,s in zip(bits(c),shifts)) |
                          (((logical >> i) & 1) << 12))
        x = np.arange(8192,dtype=np.int32)
        length = np.full(8192, 999,dtype=np.int32)
        length[0] = 0
        for h in moves:
            length = np.minimum(length,1+length[x ^ h])
        assert length.max() < 999
        # Break ties on the full labelled representative.
        cost = length*8192+x
        s = x[:4096]
        par = np.array([parity(q) for q in range(4096)],dtype=np.int32)

        @lru_cache(None)
        def solve_local(private):
            best = np.full(4096,1 << 26,dtype=np.int32)
            np.minimum.at(best, x & private, cost)
            return best[s & private] % 8192

        @lru_cache(None)
        def solve_second(zero):
            # Eliminate virtual columns only from terminal demand.
            t = np.arange(64,dtype=np.int32)
            for z in zero:
                t = np.minimum(t,t[np.arange(64) ^ z])
            quotient = (s & 63) | (t[s >> 6] << 6)
            v = np.full(4096,1 << 26,dtype=np.int32)
            np.minimum.at(v,np.tile(quotient,2),cost)
            return v[quotient] % 8192, t

        def choose_path(a):
            if not phase:
                return 0
            for w in range(64):
                if all(((logical >> i) & 1) == parity(w & col[i]) for i in bits(a)):
                    return w
            raise AssertionError("B has no logical X representative")

        profiles = 0
        closest = Counter()
        for b,r in enumerate(dist):
            if phase and not r:
                continue
            a = b ^ 8191
            m = 1 if phase else 65
            private = [m*mask(i for i,c in enumerate(checks) if not (c & u))
                       for u in (b,a)]
            for h in moves:
                assert not (h & private[0] and h & private[1])
            ca,cb = map(solve_local,private)
            residual = (s ^ ca ^ cb) & 4095
            assert not np.any(residual & (private[0] | private[1]))
            zero = tuple(sorted({col[i] for i in bits(a)})) if phase else ()
            sec,t = solve_second(zero)
            # The second correction sees neither virtual representatives nor errors.
            for z in zero:
                assert np.array_equal(sec,sec[s ^ (z << 6)])
            cc = sec[residual]
            delta = residual ^ (cc & 4095)
            assert not np.any(delta & 63) and not np.any(t[delta >> 6])
            w = choose_path(a)
            # Deforming X by faces adds their time-summed signs. Virtual jumps have zero label.
            def lab(code):
                return (code >> 12) ^ par[(code ^ (code >> 6)) & w]
            for i in bits(a) if phase else ():
                assert not lab((col[i] << 6) | (((logical >> i) & 1) << 12))
            answer = lab(ca) ^ lab(cb) ^ lab(cc)
            assert not answer[0]
            pred = answer ^ lab(s)
            assert np.array_equal(lab(s | (pred << 12)),answer)
            least_wrong = length[s | ((pred ^ 1) << 12)]
            short = np.minimum(length[:4096],length[4096:])
            assert np.all(length[ca]+length[cb] <= short)
            assert np.all(length[cc] <= short+length[ca]+length[cb])
            target = r if phase else 3
            assert np.all(least_wrong + length[ca]+length[cb]+length[cc] >= target)
            assert np.all(4*least_wrong >= target)
            if phase:
                costs = [int(length[(v << 6) | ((1 ^ parity(w & v)) << 12)])
                         for v in range(64) if not t[v]]
                assert min(costs) == r
            else:
                assert length[4096] == 3
            closest[target,int(least_wrong.min())] += 1
            profiles += 1
        print("Phase" if phase else "Frame", profiles, "layouts, labelled classes:",
              profiles*8192, "distance and first failure in steps:",sorted(closest.items()))


def signatures(n, T, owner, with_ends=False):
    """Propagate detector and logical masks backwards through both Bell readouts.
    Bit and phase labels represent separate marginal measurements.
    Set with_ends to include initialization and destructive Z readout.
    """
    Z,X = lattice(n)
    count = n*n+(n-1)**2
    N = n*(n-1)
    l = (T+1)*N
    shift = l+1
    check = 1 << (l+shift)
    a,b = [0]*count,[0]*count
    weights = Counter()
    for is_x,group in enumerate((Z,X)):
        for i,c in enumerate(group):
            for d in c:
                if d is not None:
                    (b if is_x else a)[d] |= 1 << (T*N+i+is_x*shift)
    for i in range(n):
        a[i*n] |= 1 << l
        b[i] |= check
        b[n*(n-1)+i] |= check << 1

    def one(q):
        weights[a[q]] += 5
        weights[b[q]] += 5
        weights[a[q]^b[q]] += 5

    def had(q):
        one(q)
        a[q],b[q] = b[q],a[q]

    def cx(c,t,link=False):
        f = 10 if link else 1
        # All nonidentity alternatives have equal mass. Discard the trivial signature later.
        for u in (0, a[c], b[c], a[c]^b[c]):
            for v in (0, a[t], b[t], a[t]^b[t]):
                weights[u^v] += f
        a[c] ^= a[t]
        b[t] ^= b[c]

    if with_ends:
        for v in a:
            weights[v] += 15
    for t in reversed(range(T)):
        for is_x,group in enumerate((Z,X)):
            by_site = []
            for i,c in enumerate(group):
                sides = {owner[j] for j in c if j is not None}
                anc = {}
                for who in sorted(sides):
                    q = len(a)
                    anc[who] = q
                    sign = ((1 << N)+1) << (i+N*t+is_x*shift)
                    weights[sign] += 15
                    a.append(sign)
                    b.append(0)
                    if is_x:
                        had(q)
                by_site.append(anc)
            for slot in reversed(range(4)):
                for c,anc in zip(group,by_site):
                    d = c[slot]
                    if d is None:
                        continue
                    q = anc[owner[d]]
                    if is_x:
                        cx(q,d)
                    else:
                        cx(d,q)
            for anc in by_site:
                if len(anc) == 2:
                    cx(anc[1],anc[0],True)
                    had(anc[1])
                elif is_x:
                    had(next(iter(anc.values())))
                for q in anc.values():
                    weights[a[q]] += 15
            del a[count:],b[count:]
        for d in range(count):
            one(d)
    if with_ends:
        for v in a:
            weights[v] += 15
    # Sum alternative masses for each signature without assuming independence.
    weights.pop(0,None)
    return weights


def projected(w, n, T, phase):
    l = n*(n-1)*(T+1)
    out = Counter()
    for sig,mass in w.items():
        h = sig >> (l+1) if phase else sig & ((1 << (l+1))-1)
        if h:
            out[h] += mass
    return out


def before_plane(n,T,phase):
    N = n*(n-1)
    l = N*(T+1)
    checks = lattice(n)[int(phase)]
    steps = set()
    for i in range(T*N):
        steps.add(((1 << N)+1) << i)
    for d in range(n*n+(n-1)**2):
        near = [i for i,g in enumerate(checks) if d in g]
        mark = (int(d<n)+2*int(n*(n-1)<=d<n*n) if phase else int(d<n*n and d%n==0))
        for ts in product(range(T+1),repeat=len(near)):
            if max(ts)-min(ts) <= 1:
                steps.add((mark << l) | mask(i+N*t for i,t in zip(near,ts)))
    one = steps | {0}
    return one, one | {j ^ k for j in steps for k in steps}


def test_single_faults():
    # Check every distance-three circuit, including both outside phase labels.
    groups = [set(),set()]
    n,T = 3,3
    for keep in product((0,1),repeat=13):
        w = signatures(n,T,keep,True)
        for phase in (0,1):
            groups[phase].update(projected(w,n,T,phase))
    for h,g in enumerate(groups):
        one,two = before_plane(n,T,h)
        assert g <= two
        counts = Counter((sig & ((1 << (n*(n-1)*(T+1)))-1)).bit_count() for sig in g)
        assert max(counts)==4
        print("Sector", "phase" if h else "frame", "signatures:",len(g),
              "require two steps:",len(g-one),"four detectors:",counts[4])


def profile(n,m,narrow):
    k = n//2
    delta = [((k+2)*(i+1))//3-((k+2)*i)//3 for i in range(3)]
    neg,pos = ([k-1,2,1],[k,1,1]) if narrow else (delta,delta)
    steps = [z for pair in zip(neg,pos) for z in (-pair[0],pair[1])]
    h = np.array([k]*(n-7*m)+[k+v for v in steps+[0] for _ in range(m)])
    assert h.size == n
    hor = np.arange(n)[:,None] < h[None,:]
    vert = hor[:-1,1:]
    return hor,vert


def layout_counts(n,m):
    results = []
    for thin in (False,True):
        h,v = profile(n,m,thin)
        # Count ownership and split checks from the B mask.
        z = h[:,:-1].astype(int)+h[:,1:]
        z[:-1] += v
        z[1:] += v
        f = h[:-1].astype(int)+h[1:]
        f[:,1:] += v
        f[:,:-1] += v
        dz = np.full_like(z,4)
        dz[[0,-1]] -= 1
        df = np.full_like(f,4)
        df[:,[0,-1]] -= 1
        counts = [int(h.sum()+v.sum())]
        for q,t in [(z,dz),(f,df)]:
            counts.extend([int((q==0).sum()),int((q==t).sum()),
                           int(((q>0) & (q<t)).sum())])
        assert counts[3] == 3*n+1 and counts[6] == 3*n+2
        assert counts[0] == (n//2)*(2*n-1)
        results.append(counts)
        if thin:
            for side in (h, ~h):
                slim = np.flatnonzero(side.sum(axis=0) == 1)
                assert len(slim) == m and min(slim)>0 and max(slim)<n-1
                assert np.all(side[[0,-1]][:,slim].sum(axis=0)==1)
        else:
            r = int(min(h.sum(axis=1).tolist().count(n),h.sum(axis=1).tolist().count(0)))
            assert r == min(h.sum(axis=0).min(),n-h.sum(axis=0).max())
            assert r == n//2-(n//2+4)//3
    assert results[0] == results[1]
    return r,results[0]


def ribbons(n,m,T):
    # Project the full record without assuming a two-detector signature.
    N = n*(n-1)
    W = n-7*m-6
    r,_ = layout_counts(n,m)
    assert W >= 2 and r>=7
    l = N*(T+1)
    strip = (1 << l) | mask(i for i in range(l) if i%(n-1) < W-1)

    def left(w):
        hist = Counter()
        for sig,freq in w.items():
            if sig & strip:
                hist[sig & strip] += freq
        return hist

    straight = profile(n,0,False)
    reference = left(signatures(n,T,np.concatenate([u.ravel() for u in straight]),True))
    for thin in (False,True):
        keep = np.concatenate([u.ravel() for u in profile(n,m,thin)])
        w = signatures(n,T,keep,True)
        assert left(w) == reference
    # Keep distinct exit edges at each artificial boundary.
    maxima = Counter()
    keep = np.concatenate([u.ravel() for u in profile(n,m,False)])
    p = projected(signatures(n,T,keep,False),n,T,True)
    for sig,mass in p.items():
        loc = [(i%n,(i%N)//n,i//N) for i in bits(sig & ((1<<l)-1))]
        tag = sig >> l
        if not tag and not any(min(y,n-2-y) < r-6 for x,y,t in loc):
            continue
        if tag:
            assert tag in (1,2) and len(loc) == 1
            key = 'lower' if tag == 1 else 'upper'
            assert loc[0][1] == (0 if tag == 1 else n-2)
        else:
            assert len(loc)==2
            a,b = sorted(loc)
            v = tuple(q-p for p,q in zip(a,b))
            assert v in [(0,0,1),(1,0,0),(0,1,0),(1,1,0),(0,1,-1),(1,0,-1)]
            key = 'diagonal' if sum(map(abs,v))>1 else ('time' if v[2] else 'space')
        maxima[key] = max(mass,maxima[key])
    return dict(maxima)


def tilt_test():
    # Check the twelve directions, including oblique steps and the terminal row.
    for q,p,b in [(43,42,108),(35,34,97),(66,66,133),(8,8,47)]:
        assert (q+p)**2 * 10**6 < b*b*q*15000
    masses = {(1,0,0):97, (0,1,0):97, (0,0,1):133,
              (1,1,0):47, (1,0,-1):47, (0,1,-1):47}
    def opposite(v):
        return tuple(-c for c in v)
    masses.update({opposite(v):p for v,p in masses.items()})
    for sign in (1,-1):
        t = {v:F(p,1000)*F(9,4)**(v[1]*sign) for v,p in masses.items()}
        f = {v:(1-t[opposite(v)])/(1-t[v]*t[opposite(v)]) for v in t}
        assert min(f.values())>0
        assert min(f[j] for j in f if j[1]==sign)==f[(0,sign,0)]
        margins = {f[i]-sum(t[j]*f[j] for j in t if j!=opposite(i)) for i in t}
        assert margins == {1-F(3330120973648778,3359581064450919)}
        print("Tilt slack, direction", sign, margins.pop())


def conditional_floor(m,alpha):
    # Common denominator 15000 per location. Work with pairs directly.
    even,odd,den = 1,0,1
    for _ in range(3*m):
        even,odd = 14985*even+odd, even+14985*odd
        den *= 15000
    # Any tie gives a fair parity. The informed observer selects untied cases first.
    good = F(even+odd,den)
    retained = min(alpha,good)
    return (retained*F(odd,even+odd)+(alpha-retained)/2)/alpha


def thresholds():
    tilt_test()
    # Combine the strip envelopes with slack.
    s,v,H,U = F(31,25),F(21,10),F(42694,1000),1553
    h = s*v
    J = 1+6*s/v+6*h*F(68+80,15000)
    assert 2*H < 86 and U*(J+2*H)**2+2*H/v**2/(1-1/h) < 13000000
    assert F(861,10**18)<F(1,3072*28**8)<F(862,10**18)
    assert F(9,4) > F(124,100)**3
    # Check the rounded table with integers.
    rows = [(191,7,25921,F(492,10**6),F(11081,10**6),F(1399,10**6)),
            (521,51,81955,F(1178,10**8),F(75326,10**6),F(10106,10**6))]
    for n,m,b,cap,f100,fall in rows:
        r,layout = layout_counts(n,m)
        width = n-7*m-6
        assert b == (width-1)*(1+n)+1
        a,h = F(124,100),F(124,100)*F(210,100)
        frame = (n+1)*(13000000/a**width+86*n/h**width)
        phase = n*(n+1)*F(108,1000)/F(9,4)**(r-6)
        assert frame+phase < cap
        # Both rows have a flat lower branch at alpha=1/2.
        assert 2*14986**(3*m) >= 15000**(3*m)
        full,ninety,anycov = [conditional_floor(m,q) for q in (F(1),F(9,10),F(1,2))]
        assert full>f100 and anycov>fall
        assert F(1,2)>full>=ninety>=anycov
        print("n",n,"W",width,"r",r,"bits",b,"B data, A/B/mixed checks Z and X",layout)
        print("% frame, phase, sum, full/90%/universal floors",
              [f"{float(100*t):.12g}" for t in (frame,phase,frame+phase,full,ninety,anycov)])


def main():
    thresholds()
    decoder_three(distances_three())
    test_single_faults()
    for n,m,T in [(25,1,3),(31,2,3)]:
        caps = ribbons(n,m,T)
        assert caps == {'lower':42,'upper':34,'space':34,'time':66,'diagonal':8}
        print("Phase ribbons",n,m,T,caps)
    print("OK")


if __name__ == "__main__":
    main()
