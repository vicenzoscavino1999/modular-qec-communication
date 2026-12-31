"""Two messages and the cycle estimate including the initial plane."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from math import prod
import json
import sys

if not __debug__:
    raise RuntimeError("Enable Python assertions.")
sys.dont_write_bytecode = True
import numpy as np
import matching as model_graph

base = model_graph.base
Z, MOD, R, DEPTH = 17, 12, 9, 8
SCALE = 1_900_000_000
TILT = F(1001, 1000)
N = 2 * R + 1


def tables():
    # For each path key, find the lowest possible starting height from the initial plane.

    by_height = {h: [] for h in range(5)}
    for length in range(1, 5):
        first = {}
        for path, _ in base.simple_words(length):
            edges = [tuple(sorted(e)) for e in zip(path, path[1:])]
            level = -min(p[2] for p in path)
            for mask in range(1 << length):
                marks = tuple(sorted(e for j,e in enumerate(edges) if mask >> j & 1))
                key = path[-1], marks
                if first.get(key, 5) <= level:
                    continue
                odd = base.boundary(e for j,e in enumerate(edges) if not (mask >> j & 1))
                if not base.cheaper_pairing(tuple(odd), length-len(marks), False):
                    first[key] = level
        counts = [Counter() for _ in range(5)]
        for (d, marks), level in first.items():
            factors = []
            for u,v in marks:
                q = model_graph.units[tuple(a-b for a,b in zip(v,u))]
                factors.append((q, -u[2] if q==34 else -10))
            for h in range(level, 5):
                counts[h][d, len(marks)] += prod(45 if h==t else q for q,t in factors)
        for h,c in enumerate(counts):
            B = Counter()
            for (d,f), mass in c.items():
                exponent = 2*f-length
                B[d,exponent%MOD] += F(Z)**exponent * mass / 15000**f
            by_height[h].append(B)
    return by_height


def shifts(tab, which):
    """Convolution terms indexed by the initial height of the block."""
    res = []
    for h in range(5):
        table = sum(tab[h],Counter()) if which=='A' else tab[h][-1]
        for (d,r),v in table.items():
            w = int(v*SCALE)
            if not w:
                continue
            dst = tuple(slice(max(i,0),min(N,N+i)) for i in d)
            src = tuple(slice(max(-i,0),min(N,N-i)) for i in d)
            for j in ([r,r-MOD] if r else [0]):
                res.append((h, src+(slice(max(-j,0),min(MOD,MOD-j)),),
                             dst+(slice(max(j,0),min(MOD,MOD+j)),), w))
    return res


def step(arr, start, moves):
    # Use row h at relative time h-start, and the bulk table from 4-start onwards.
    out = np.zeros_like(arr)
    for h,src,dst,w in moves:
        a,b = src[2].start,src[2].stop
        i = max(a,R+h-start)
        j = b if h==4 else min(b,R+h-start+1)
        if i>=j:
            continue
        dt = dst[2].start-a
        out[dst[:2]+(slice(i+dt,j+dt),dst[3])] += w*arr[src[:2]+(slice(i,j),src[3])]
    return out//SCALE


def roots(arr, direct):
    coeff = [Z**(MOD-1-i) for i in range(MOD)]
    val = F()
    for idx in zip(*np.nonzero(arr.sum(axis=3))):
        p = tuple(int(i)-R for i in idx)
        if p==(0,0,0):
            continue
        row = [(r,int(z)) for r,z in enumerate(arr[idx]) if z]
        num = sum(a*b*coeff[(i+j)%MOD] for i,a in row for j,b in row)
        term = F(num,SCALE**2*Z**(MOD-1))
        if (p,1) in direct:
            u,v = direct[p,MOD-1], direct[p,1]
            term -= u*u*F(Z)**(2-MOD)+2*u*v+v*v*F(Z)**(-2)
        val += model_graph.root_up(max(F(0),term/2))
    return val


def cert():
    tab = tables()
    m = [[sum(t.values()) for t in tab[h]] for h in range(5)]
    assert all(0 < v <= w for mm in m for v,w in zip(mm,m[4]))
    a,b = sum(m[4]),m[4][-1]
    total = a/(1-b)
    tilt = sum(v*TILT**i for i,v in enumerate(m[4],1))/(1-b*TILT**4)-total
    assert b*TILT**4 < 1 and max(a,b)*SCALE**2 < 2**63
    # Iterate the upper bounds down from a uniform majorant.
    probs = []
    for h in range(5):
        p = Counter()
        for (d,r),v in tab[h][-1].items():
            p[d[2]] += v
        probs.append(p)
    U = defaultdict(lambda:total)
    for _ in range(10):
        V = defaultdict(lambda:total)
        for h in range(R+4):
            j = min(4,h)
            V[h] = sum(m[j])+sum(p*U[h+dt] for dt,p in probs[j].items())
        U=V
    A,B = shifts(tab,'A'),shifts(tab,'B')
    def up(x):
        return (x.numerator*10**9+x.denominator-1)//x.denominator
    rows = []
    for start in range(R+5):
        arr = np.zeros((N,N,N,MOD), np.int64)
        arr[R,R,R,0]=SCALE
        lower = np.zeros_like(arr)
        for j in range(DEPTH+1):
            assert int(arr.sum()) <= b**j*SCALE
            lower += step(arr,start,A)
            if j<DEPTH:
                arr = step(arr,start,B)
        ret = F(int(lower.sum()), SCALE)
        omitted = U[start]-ret
        assert omitted>=0
        kept = roots(lower,tab[min(4,start)][0])
        extra = model_graph.root_up(total*omitted)
        rows.append([start,up(kept),up(extra),up(kept+extra+tilt)])
    return dict(scale=10**9, max_mass=up(total), tilt=up(tilt), rows=rows,
                bound=max(row[-1] for row in rows))


# Bit-level tests fix the regions. They do not sample their probability law.

import networkx as nx
from functools import lru_cache
from hashlib import sha256

D = model_graph.directions
zero = (0,0,0)


def bits(x,w):
    assert 0 <= x < 1 << w
    return [(x>>j)&1 for j in range(w)]


def read(it,w):
    return sum(next(it)<<j for j in range(w))


def jump_route(cells,width):
    # Cap the cost by the length of an absolute address.
    weight = 1+3*width
    nodes = sorted(set(cells)|{zero})
    G = nx.Graph()
    G.add_nodes_from(nodes)
    for i,x in enumerate(nodes):
        for y in nodes[:i]:
            G.add_edge(x,y,weight=min(weight,model_graph.distance(x,y)))
    tree = nx.minimum_spanning_tree(G)
    out = []
    jumps = 0
    def visit(v,u):
        nonlocal jumps
        if model_graph.distance(v,u)>=weight:
            out.append((27,u))
            jumps += 1
        else:
            while v!=u:
                d = tuple((x>y)-(x<y) for x,y in zip(u,v))
                v = tuple(x+y for x,y in zip(v,d))
                out.append((D.index(d),v))
    stack = [(zero,None)]
    while stack:
        u,v = stack.pop()
        if u is None:
            visit(*v)
            continue
        if v is not None:
            visit(v,u)
            stack.append((None,(u,v)))
        stack.extend((t,u) for t in sorted(tree[u]) if t!=v)
    assert sum(1+(3*width if d==27 else 0) for d,_ in out)==2*tree.size(weight='weight')
    return out,jumps


class RegionJoin:
    """Separate physical components before identifying free terminals."""
    def __init__(self, edges, real, weights):
        self.E = sorted(edges)
        self.real = set(real)
        graph = nx.Graph()
        graph.add_nodes_from(self.real)  # Include isolated constraints.
        graph.add_edges_from((u,v,{"edge":(u,v)}) for u,v in self.E)
        self.parts = []
        for nodes in nx.connected_components(graph):
            constrained = self.real & nodes
            if constrained:
                original = [e for _,_,e in graph.subgraph(nodes).edges.data("edge")]
                # Keep the weights and orientations of the full graph.
                self.parts.append((model_graph.Join(original,constrained,weights), bool(nodes-self.real)))

    def solve(self, syndrome):
        assert syndrome <= self.real
        result = set()
        for part, has_free in self.parts:
            demand = frozenset(syndrome & part.real)
            if not has_free and len(demand)%2:
                raise ValueError("Odd demand with no free terminal")
            if demand:
                result.update(part.solve(demand))
        assert base.boundary(result)&self.real == syndrome
        return frozenset(result)


def region_steps(kept):
    """Traverse the retained region with 26 candidate neighbours per cube."""
    seen = {zero}
    stack = [(zero,iter(D))]
    while stack:
        u, directions = stack[-1]
        for d in directions:
            v = tuple(a+b for a,b in zip(u,d))
            if v in kept and v not in seen:
                seen.add(v)
                stack.append((v,iter(D)))
                yield d
                break
        else:
            stack.pop()
            if stack:
                yield tuple(a-b for a,b in zip(stack[-1][0],u))
    assert seen == kept


class Pair:
    def __init__(self,n,s,r):
        self.n,self.s,self.r = n,s,r
        self.width=n.bit_length()
        G=model_graph.Half(n)
        self.G=G
        self.V = sorted(product(range(n+1),range(n//2,n),range(n+1)))
        self.coarse = {v:model_graph.box(v,n,s) for v in self.V}
        self.oldports=[v for v in G.ports if v[2]<n]
        self.endports=[v for v in G.ports if v[2]==n]
        self.wall={self.coarse[v] for v in self.V if self.b(v)==0}
        self.all=frozenset(self.coarse.values())
        self.E=G.full.E

    def b(self,v):
        return min(v[0],self.n-v[0],v[1]-self.n//2)

    @lru_cache(None)
    def region(self,kept):
        assert self.wall<=kept<=self.all
        R={v for v in self.V if self.coarse[v] in kept and self.n-v[2]>self.b(v)}
        assert set(self.oldports)<=R
        real=self.G.live & R
        assert real<=self.G.before
        inside = [e for e in self.E if set(e)<=R]
        cut = [e for e in self.E if len(R.intersection(e))==1]
        groups=defaultdict(list)
        for e in cut:
            outer=next(v for v in e if v not in R)
            groups[model_graph.box(outer,self.n,self.r)].append(e)
        assert all(len(m)<=12*self.r**3 for m in groups.values())
        return sorted(real),cut,groups,RegionJoin(inside,real,self.G.full.weights)

    def before(self,past,shares,kept,budget):
        assert past<=self.G.before and shares<=set(self.oldports)
        msg=[0]
        for d in region_steps(kept):
            msg.extend(bits(D.index(d),5))
        assert len(msg)==1+10*(len(kept)-1)
        msg.extend(bits(26,5))
        real,cut,_,_=self.region(kept)
        prior=self.G.prior.solve(past)
        msg += [int(v in shares) for v in self.oldports]
        msg += [int(v in past) for v in real]
        msg += [int(e in prior) for e in cut]
        return msg if len(msg)<=budget else [1]

    def after(self,syndrome,shares,kept,budget):
        C=self.G.full.solve(syndrome)
        P=C^self.G.prior.solve(syndrome & self.G.before)
        _,cut,groups,_=self.region(kept)
        covered={q for q,es in groups.items() if P.intersection(es)}
        path,jumps=jump_route(covered,self.width)
        msg=[0,base.left(C)]
        contacts=base.boundary(C)^shares
        msg+=[int(v in contacts) for v in self.endports]
        seen=set()
        here=zero
        for d,nxt in path+[(26,None)]:
            if here not in seen:
                msg.extend(int(e in P) for e in groups.get(here,()))
                seen.add(here)
            msg.extend(bits(d,5))
            if d==27:
                for val in nxt:
                    msg.extend(bits(val,self.width))
            here=nxt
        assert covered<=seen
        return (msg if len(msg)<=budget else [1]),len(P.intersection(cut)),jumps

    def receive(self,first,last):
        # The receiver has no access to the sender record or auxiliary sample.
        f,g=iter(first),iter(last)
        if next(f) or next(g):
            return None
        q=zero
        kept={zero}
        while True:
            d=read(f,5)
            if d==26:
                break
            q=tuple(x+y for x,y in zip(q,D[d]))
            kept.add(q)
        real,cut,groups,decoder=self.region(frozenset(kept))
        shares={v for v in self.oldports if next(f)}
        oldsyn={v for v in real if next(f)}
        X={e for e in cut if next(f)}
        assert list(f)==[]
        left=next(g)
        top={v for v in self.endports if next(g)}
        q,seen=zero,set()
        while True:
            if q not in seen:
                X.symmetric_difference_update(e for e in groups.get(q,()) if next(g))
                seen.add(q)
            d=read(g,5)
            if d==26:
                break
            if d==27:
                q=tuple(read(g,self.width) for _ in range(3))
            else:
                q=tuple(x+y for x,y in zip(q,D[d]))
        assert list(g)==[] and q==zero
        inside=decoder.solve(frozenset((oldsyn^base.boundary(X))&decoder.real))
        oldcontact=(base.boundary(inside|X)^shares)&set(self.oldports)
        return oldcontact|top,left,inside,X

    def test(self):
        n,G=self.n,self.G
        before=sorted(G.before)
        final=sorted(G.live-G.before)
        def candidates(vertices,prefix):
            if n==3 or n==5 and prefix==1:
                for m in range(1<<len(vertices)):
                    yield frozenset(v for j,v in enumerate(vertices) if m>>j&1)
            else:
                yield frozenset()
                for j in range(5 if n==5 else 3):
                    yield frozenset(v for v in vertices if sha256(repr((v,j,prefix)).encode()).digest()[0] < 16+9*j)
        pairs=changes=diffs=total=traces=0
        masks=set()
        stress=[frozenset(self.wall),self.all]
        # An irregular region chosen before readout.
        strip={q for q in self.all if q[1]<=1+(q[0]+q[2])%2}
        stress.append(frozenset(self.wall | strip))
        for past in candidates(before,0):
            oldshare={v for i,v in enumerate(self.oldports) if (i+len(past))%3==0}
            coded={mask:self.before(past,oldshare,mask,10**8) for mask in set(stress)}
            for last in candidates(final,1):
                syndrome=past|last
                shares=oldshare|{v for i,v in enumerate(self.endports) if (len(last)+i)%2}
                C=G.full.solve(syndrome)
                true=(base.boundary(C)^shares)&set(G.ports)
                traces+=1
                for mask,msg0 in coded.items():
                    masks.add(mask)
                    msg1,count,_=self.after(syndrome,shares,mask,10**8)
                    rec=self.receive(msg0,msg1)
                    _,cut,_,solver=self.region(mask)
                    assert rec[0]==true and rec[1]==base.left(C)
                    assert rec[2]==C.intersection(solver.E) and rec[3]==C.intersection(cut)
                    assert self.receive([1],msg1) is None and self.receive(msg0,[1]) is None
                    if not pairs:
                        assert self.before(past,oldshare,mask,len(msg0)-1)==[1]
                        assert self.after(syndrome,shares,mask,len(msg1)-1)[0]==[1]
                    pairs+=1
                    total+=len(G.ports)+1
                    changes+=int(bool(count))
                    diffs+=count
        return dict(n=n,coarse=self.s,fine=self.r,syndromes=traces,regions=len(masks),
                    comparisons=pairs,changed=changes,cut_flips=diffs,frame_packet_bits=total)


def exhaustive_regions():
    """Check the reconstruction identity for every admissible region at n=T=3."""
    p = Pair(3, 1, 1)
    G = p.G
    edges = G.full.E
    vertices = {v for e in edges for v in e}
    ports = set(p.oldports)
    optional = {v for v in vertices if 3-v[2] > p.b(v)} - ports
    assert len(ports) == 6 and len(optional) == 10 and len(G.live) == 8
    # Independent dynamic programming checks both reference joins, including ties.
    assert G.prior.exhaustive() == 64 and G.full.exhaustive() == 256

    def subsets(vertices):
        order = sorted(vertices)
        for take in product((False, True), repeat=len(order)):
            yield frozenset(v for v, use in zip(order, take) if use)

    prior = {s: G.prior.solve(s) for s in subsets(G.before)}
    cases = []
    for syndrome in subsets(G.live):
        past = syndrome & G.before
        full = G.full.solve(syndrome)
        cases.append((past, full, prior[past] ^ full, base.boundary(full) & ports))

    regions = checks = changed = 0
    for extra in subsets(optional):
        region = ports | extra
        real = G.live & region
        inside = {e for e in edges if set(e) <= region}
        cut = {e for e in edges if len(region.intersection(e)) == 1}
        decoder = RegionJoin(inside, real, G.full.weights)
        # Each early mask is shared by all four completions of this history.
        early = {s: (s & real, c & cut) for s, c in prior.items()}
        for past, full, delta, contacts in cases:
            demand, old_cut = early[past]
            update = delta & cut
            final_cut = old_cut ^ update
            recovered = decoder.solve(frozenset(demand ^ (base.boundary(final_cut) & real)))
            assert final_cut == full & cut and recovered == full & inside
            # Arbitrary seam shares cancel in this comparison of incidences.
            assert base.boundary(recovered | final_cut) & ports == contacts
            checks += 1
            changed += bool(update)
        regions += 1
    assert (len(cases), regions, checks, changed) == (256, 1024, 262144, 61056)
    return len(cases), regions, checks, changed


def test_global_ties():
    """A minimum-cardinality subproblem can change a contact at n=T=5."""
    # One cube at both scales, so the early region is V. All seam shares,
    # the receiver's syndrome and the final interior syndrome are zero.
    p = Pair(5, 10**15, 10**10)
    syndrome = frozenset({(1,3,2), (1,4,3), (2,3,1), (2,4,2)})
    m = base.Memory(5, 5)
    _, edges, _, _ = base.inspect(m)
    strip = base.Strip(m, edges, 5)

    def decide(contacts, frame):
        bits = [int(v in contacts) for v in strip.ports] + [frame]
        packet = len(bits), np.packbits(bits, bitorder="little").tobytes()
        return int(strip.receive(set(), packet))

    # The actual two messages must reproduce the globally ordered full solution.
    first = p.before(syndrome, set(), p.all, 10**7)
    last, _, _ = p.after(syndrome, set(), p.all, 10**7)
    contacts, frame, interior, outer = p.receive(first, last)
    reference = p.G.full.solve(syndrome)
    ref_ports = base.boundary(reference) & set(strip.ports)
    assert contacts == ref_ports and frame == base.left(reference)
    assert decide(contacts, frame) == decide(ref_ports, base.left(reference)) == 0

    # Negative control with the unit-weight solver in PyMatching 2.4.0.
    # Keep its full solution on the cut and re-solve only the interior.
    # The transmitted frame and final contacts stay fixed.
    unit = strip.local[1]
    full = unit.solve(syndrome)
    real, cut, _, solver = p.region(p.all)
    cut = set(cut)
    assert outer == reference & cut and interior == reference & set(solver.E)
    assert base.Match(unit.edges, p.G.before).solve(syndrome) == full
    fixed = full & cut
    remaining = (syndrome ^ base.boundary(fixed)) & set(real)
    local = base.Match(solver.E, set(real)).solve(remaining)
    assert len(full) == len(reference) == 4
    assert len(local) == len(full & set(solver.E)) == 2
    assert (base.boundary(local) & set(real)) == remaining
    original = base.boundary(full) & set(strip.ports)
    rebuilt = ((base.boundary(local | fixed) & set(p.oldports))
               | (original & set(p.endports)))
    assert original ^ rebuilt == {(2,2,1)}
    direct = int(strip.receive(set(), strip.send(syndrome)))
    assert direct == decide(original, base.left(full)) == 0
    assert decide(rebuilt, base.left(full)) == 1
    return "global 0/0 | unit-weight control 0/1"


def test_disconnected(n):
    """Reconstruct the closed island from the two packets."""
    p=Pair(n,1,1)
    if n==5:
        wall,open_edge,island=1,((0,3,1),(1,3,1)),((2,4,0),(3,4,0))
    elif n==13:
        wall,open_edge,island=4,((3,10,1),(4,10,1)),((5,11,0),(6,11,0))
    else:
        raise ValueError(n)
    expected=frozenset((open_edge,island))
    defects=frozenset(base.boundary(expected)&p.G.before)
    mask=frozenset(p.coarse[v] for v in p.V if p.b(v)<wall or v in defects)
    solver=p.region(mask)[-1]
    assert any(not free and part.real==set(island) for part,free in solver.parts)
    assert p.G.full.solve(defects)==p.G.prior.solve(defects)==expected
    first=p.before(defects,set(),mask,10**7)
    last,flips,_=p.after(defects,set(),mask,10**7)
    contacts,left,inside,crossing=p.receive(first,last)
    assert inside==expected and not crossing and not flips
    assert contacts==base.boundary(expected)&set(p.G.ports) and left==base.left(expected)
    # An outside defect cannot absorb an odd demand in the closed island.
    try:
        solver.solve(frozenset((open_edge[1],island[0])))
    except ValueError:
        pass
    else:
        raise AssertionError("Odd demand accepted in a closed component")
    return dict(n=n,first_bits=len(first),last_bits=len(last),matched=True,odd_rejected=True)


def test_jumps():
    # Test a jump encoded as an absolute address.
    width=9
    cells={(0,3,1),(130,212,185),(129,211,184),(34,150,72)}
    path,jumps=jump_route(cells,width)
    raw=[]
    for d,v in path+[(26,None)]:
        raw.extend(bits(d,5))
        if d==27:
            for x in v:
                raw.extend(bits(x,width))
    vals=iter(raw)
    u=zero
    seen=set()
    while True:
        d=read(vals,5)
        if d==26:
            break
        u=tuple(read(vals,width) for _ in range(3)) if d==27 else tuple(a+b for a,b in zip(u,D[d]))
        seen.add(u)
    assert jumps and cells<=seen and u==zero and not list(vals)
    return jumps


if __name__=="__main__":
    print("Absolute jumps",test_jumps(),flush=True)
    rows=[Pair(*args).test() for args in [(3,1,1),(5,1,1),(7,1,1),(9,2,1)]]
    totals=[sum(row[k] for row in rows) for k in ("comparisons","frame_packet_bits","changed")]
    assert totals==[5216,126048,1378],totals
    print("Packets: comparisons, bits, cases with changes",*totals,flush=True)
    print("Closed islands",*[test_disconnected(n) for n in (5,13)],flush=True)
    print("Exhaustive: syndromes, regions, comparisons, changed cuts", *exhaustive_regions(), flush=True)
    print("Tie test:", test_global_ties(), flush=True)
    result=cert()
    rows=result["rows"]
    assert [r[0] for r in rows]==list(range(14))
    # Round each total upwards, then take the maximum within each displayed group.
    cuts=[0,1,2,3,4,13,14]
    maxima=[max(row[-1] for row in rows[a:b]) for a,b in zip(cuts,cuts[1:])]
    shown=[(x+999)//1000 for x in maxima]
    assert shown==[585349,783750,852944,876697,895650,895752]
    assert result["bound"]==895751254<900000000
    print("Cycle bounds",*(f"{x/10**6:.6f}" for x in shown))
    print("Maximum",f"{result['bound']/10**9:.9f}")
    print("PASS two messages and initial plane")
