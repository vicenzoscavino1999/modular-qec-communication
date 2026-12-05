"""Exact Z-sector audit of the split-ancilla unrotated memory. Python 3.12 / Stim 1.16."""
import itertools
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from math import comb, isqrt, prod

import numpy as np
import stim


def bits(word):
    while word:
        low = word & -word
        yield low.bit_length() - 1
        word ^= low


def xor(items):
    ans = 0
    for v in items:
        ans ^= v
    return ans


@dataclass(frozen=True)
class Op:
    gate: str
    qs: tuple
    noise: str
    rec: int = -1


class Memory:
    def __init__(self, n, T):
        assert n >= 3 and n % 2 and T >= 1
        self.n, self.T = n, T
        k = n // 2
        self.qid, self.owners, self.xy = {}, [], []
        def wire(key, owner):
            if key not in self.qid:
                self.qid[key] = len(self.owners)
                self.owners.append(owner)
            q = self.qid[key]
            assert self.owners[q] == owner
            return q
        self.data = {}
        for y in range(n):
            for i in range(n):
                self.data['h',i,y] = wire(('h',i,y), int(y >= k))
            if y < n-1:
                for i in range(1,n):
                    self.data['v',i,y] = wire(('v',i,y), int(y >= k))
        self.logical = [self.data['h',0,y] for y in range(n)]
        self.row = [self.data['h',i,k] for i in range(n)]
        self.stars, self.faces = {}, {}
        for y in range(n):
            for x in range(1,n):
                self.stars[x,y] = [('h',x-1,y),('v',x,y),('h',x,y),('v',x,y-1)]
        for y in range(n-1):
            for x in range(n):
                self.faces[x,y] = [('h',x,y+1),('v',x+1,y),('h',x,y),('v',x,y)]
        self.ops, self.rec_owners, self.meas, self.idles = [], [], {}, {}
        def op(g, qs, noise):
            assert len({self.owners[q] for q in qs}) == 1 or noise == 'link'
            rec = -1
            if g == 'M':
                rec = len(self.rec_owners)
                self.rec_owners.append(self.owners[qs[0]])
            self.ops.append(Op(g,tuple(qs),noise,rec))
            return rec
        for q in self.data.values():
            op('R',[q],'reset')
        for t in range(T):
            for q in self.data.values():
                self.idles[t,q] = len(self.ops)
                op('I',[q],'data')
            for typ,layout in [('X',self.faces),('Z',self.stars)]:
                grid = {}
                for key,edges in layout.items():
                    owners = sorted({self.owners[self.data[e]] for e in edges if e in self.data})
                    anc = {a:wire((typ,*key,a),a) for a in owners}
                    grid[key] = anc
                    for q in anc.values():
                        op('R',[q],'reset')
                    if len(anc)==2:
                        op('H',[anc[0]],'one')
                        op('CX',[anc[0],anc[1]],'link')
                    elif typ=='X':
                        op('H',list(anc.values()),'one')
                for direction in range(4):
                    busy=set()
                    for key,edges in layout.items():
                        edge=edges[direction]
                        if edge not in self.data:
                            continue
                        q=self.data[edge]
                        a=grid[key][self.owners[q]]
                        assert not {a,q} & busy
                        busy.update((a,q))
                        op('CX', [a,q] if typ=='X' else [q,a], 'two')
                for key,anc in grid.items():
                    recs=[]
                    for q in anc.values():
                        if typ=='X':
                            op('H',[q],'one')
                        recs.append(op('M',[q],'meas'))
                    self.meas[t,typ,*key]=recs
        self.final={q:op('M',[q],'final') for q in self.data.values()}
        self.checks=[]
        for t in range(T+1):
            for (x,y),star in self.stars.items():
                cur=self.meas[t,'Z',x,y] if t<T else [self.final[self.data[e]] for e in star if e in self.data]
                old=self.meas[t-1,'Z',x,y] if t else []
                self.xy.append((x,y,t))
                self.checks.append(tuple(cur+old))
        self.obs=[self.final[q] for q in self.logical]
        self.flag=1<<len(self.checks)
        self.rec_masks=[0]*len(self.rec_owners)
        for k,rs in enumerate(self.checks+[self.obs]):
            for r in rs:
                self.rec_masks[r]^=1<<k

    def circuit(self, noise=True, faults=None, input_one=False, classical_final=False):
        c=stim.Circuit()
        # Rates are inspection values. The analytical certificate uses smaller fixed rates.
        rates={'data':.003,'one':.001,'two':.002,'link':.004,'reset':.0015,'meas':.0025,'final':.0035}
        for j,o in enumerate(self.ops):
            if input_one and j==len(self.data):
                c.append('X',self.row)
            if o.gate!='M':
                c.append(o.gate,o.qs)
            if noise and not (classical_final and o.noise=='final'):
                channel = ('X_ERROR' if o.gate in ('M','R') else
                           'DEPOLARIZE2' if o.gate=='CX' else 'DEPOLARIZE1')
                c.append(channel,o.qs,rates[o.noise])
            if faults and j in faults:
                for q,v in zip(o.qs,faults[j]):
                    if v!='I':
                        c.append(v,[q])
            if o.gate=='M':
                c.append('M',o.qs,rates['final'] if noise and classical_final and o.noise=='final' else 0)
        N=len(self.rec_owners)
        for loc,rs in zip(self.xy,self.checks):
            c.append('DETECTOR',[stim.target_rec(r-N) for r in rs],loc)
        c.append('OBSERVABLE_INCLUDE',[stim.target_rec(r-N) for r in self.obs],0)
        return c

    def responses(self, rec_masks):
        """Backward Clifford propagation. Return the response to each X and Z generator."""
        X=[0]*len(self.owners); Z=X.copy(); out=[None]*len(self.ops)
        for i in reversed(range(len(self.ops))):
            o=self.ops[i];q=o.qs[0]
            if o.gate=='M':
                X[q],Z[q]=rec_masks[o.rec],0
            out[i]=tuple((X[k],Z[k]) for k in o.qs)
            if o.gate=='R':
                X[q]=Z[q]=0
            elif o.gate=='H':
                X[q],Z[q]=Z[q],X[q]
            elif o.gate=='CX':
                t=o.qs[1]
                X[q]^=X[t]; Z[t]^=Z[q]
        return out


def paulis(o):
    return ('X',) if o.gate in ('M','R') else (
        ''.join(s) for s in itertools.product('IXYZ',repeat=len(o.qs)) if any(c!='I' for c in s))


def effect(response,pauli):
    return xor((a if p in 'XY' else 0) ^ (b if p in 'ZY' else 0) for (a,b),p in zip(response,pauli))


def endpoints(m,word):
    ds=list(bits(word & (m.flag-1)))
    if len(ds)==2:
        assert not word & m.flag
        return tuple(sorted(m.xy[d] for d in ds))
    assert len(ds)==1, (m.n,m.T,ds,bool(word&m.flag))
    x,y,t=m.xy[ds[0]]
    side=0 if word&m.flag else m.n
    assert abs(x-side)==1
    return tuple(sorted(((x,y,t),(side,y,t))))


def projection(v,mid):
    return v[0],mid,v[2]


# Lexicographically oriented detector displacements (x, y, t).
OFFSETS=((0,0,1),(0,1,0),(1,0,0),(0,1,-1),(1,-1,0),(1,0,1))
# The last three directions are diagonal. Include both orientations in path counts.
PATH_STEPS=tuple((sign*x,sign*y,sign*t,int(i>=3))
                 for i,(x,y,t) in enumerate(OFFSETS) for sign in (1,-1))


def check_crossing_geometry(m,edges,mass):
    k=m.n//2
    for (v,u),word in edges.items():
        diagonal=sum(a!=b for a,b in zip(v,u))==2
        if diagonal:
            assert mass[word][False]<=8 and mass[word][True]==0
        elif v[1]!=k or u[1]!=k:
            if 0<v[0]<=u[0]<m.n:
                assert mass[word][False]<=46
    for (a,b),word in edges.items():
        if a[0]==0 or b[0]==m.n:
            continue
        dx,dy,dt=(v-u for u,v in zip(a,b))
        if sum(u!=0 for u in (dx,dy,dt))!=1:
            continue
        seam=a[1]==b[1]==k
        if dt:
            cap=61 if seam else 46
        elif a[2]==m.T:
            cap=19
            assert not mass[word][True]
        elif a[2]==0:
            cap=60 if seam else 45
        else:
            cap=49 if seam else 34
        assert mass[word][False]<=cap
    for x in range(1,m.n):
        for y in range(m.n):
            for t in range(m.T+1):
                for dx,dy,dt in OFFSETS:
                    u=(x+dx,y+dy,t+dt)
                    if 0<u[0]<m.n and 0<=u[1]<m.n and 0<=u[2]<=m.T:
                        assert (((x,y,t),u) in edges)==(not (dx and dy and t==m.T))
    # Shortest paths between interior seam endpoints fit in their bounding box.
    # A half path ending on a rough side can close horizontally at its port time.
    for t in range(m.T+1):
        for x in range(m.n):
            assert ((x,k,t),(x+1,k,t)) in edges
        if t<m.T:
            for x in range(1,m.n):
                assert ((x,k,t),(x,k,t+1)) in edges
                if x+1<m.n:
                    assert ((x,k,t),(x+1,k,t+1)) in edges


def inspect(m):
    dem=m.circuit().detector_error_model(decompose_errors=False,approximate_disjoint_errors=False)
    observed=set()
    for inst in dem.flattened():
        if inst.type=='error':
            ts=inst.targets_copy()
            assert all(t.is_relative_detector_id() or t.is_logical_observable_id() for t in ts)
            observed.add(xor(1<<t.val if t.is_relative_detector_id() else m.flag for t in ts))
    counts=defaultdict(Counter); choices=Counter();example={}
    # Probability mass at the common upper rate, in exact fifteenths.
    # Keep separate columns for ordinary faults and the Bell factory.
    mass=defaultdict(Counter)
    responses=m.responses(m.rec_masks)
    for j,(o,r) in enumerate(zip(m.ops,responses)):
        sigs=Counter(effect(r,p) for p in paulis(o))
        unit=15//sum(sigs.values())
        for w,mult in sigs.items():
            if w:
                counts[w][o.noise]+=1
                choices[w]+=mult
                mass[w][o.noise=='link']+=mult*unit
                example.setdefault(w,j)
    assert set(counts)==observed
    size=max((w&(m.flag-1)).bit_count() for w in counts)
    if size>2:
        w=next(w for w in counts if (w&(m.flag-1)).bit_count()==size)
        raise AssertionError(('physical hyperedge',m.n,m.T,m.ops[example[w]],list(bits(w))))
    edges={endpoints(m,w):w for w in counts}
    assert len(edges)==len(counts)
    degree=Counter();mids=set()
    for v,u in edges:
        degree.update([v,u])
        a,b=projection(v,m.n//2),projection(u,m.n//2)
        if a!=b:
            assert tuple(sorted((a,b))) in edges, (m.n,m.T,v,u,'projection')
        assert not (v[1]<m.n//2<u[1] or u[1]<m.n//2<v[1])
        mids.update(pt for pt in (v,u) if pt[1]==m.n//2 and 0<pt[0]<m.n)
    disp=tuple(max(abs(a[k]-b[k]) for a,b in edges) for k in range(3))
    assert len(mids)==(m.n-1)*(m.T+1)
    stats=(size,max(degree.values()),disp,max(sum(c.values()) for c in counts.values()),
           max(sum(c.values())-c['link'] for c in counts.values()),max(c['link'] for c in counts.values()),max(choices.values()))
    maxima=[]
    for plane in (False, True):
        selected=[mass[w] for e,w in edges.items() if all(v[1]==m.n//2 for v in e)==plane]
        maxima.append(tuple(max(c[link] for c in selected) for link in (False,True)))
    check_crossing_geometry(m,edges,mass)
    return stats,edges,responses,tuple(maxima)



def boundary(edges):
    pts=set()
    for a,b in edges:
        pts.symmetric_difference_update((a,b))
    return pts


def left(edges):
    return sum(a[0]==0 for a,b in edges)%2


def projected(edges,k):
    result=set()
    for a,b in edges:
        a,b=projection(a,k),projection(b,k)
        if a!=b:
            result.symmetric_difference_update([tuple(sorted((a,b)))])
    return result


class Match:
    def __init__(self,edges,vertices):
        import pymatching
        from scipy.sparse import csc_matrix
        self.vertices=sorted(vertices)
        self.edges=sorted(e for e in edges if vertices.intersection(e))
        index={v:i for i,v in enumerate(self.vertices)}
        rows=[];cols=[]
        for j,e in enumerate(self.edges):
            for v in e:
                if v in index:
                    rows.append(index[v]);cols.append(j)
        H=csc_matrix((np.ones(len(rows),dtype=np.uint8),(rows,cols)),
                     shape=(len(index),len(self.edges)))
        self.decoder=pymatching.Matching.from_check_matrix(H,weights=1,merge_strategy='keep-original')

    def solve(self,odd):
        syndrome=np.array([v in odd for v in self.vertices],dtype=np.uint8)
        correction={self.edges[j] for j in np.flatnonzero(self.decoder.decode(syndrome))}
        ends=boundary(correction)
        assert all((v in ends)==(v in odd) for v in self.vertices)
        return correction


class Strip:
    def __init__(self,m,edges,L):
        self.L=L
        self.k=m.n//2
        self.times=m.T+1
        self.edges={e for e in edges if e[1][0]<=L and any(0<v[0]<L for v in e)}
        vertices={v for e in self.edges for v in e if 0<v[0]<L}
        self.ports=sorted(v for v in vertices if v[1]==self.k)
        assert len(self.ports)==(L-1)*self.times
        def side(v):
            return (v[1]>self.k)-(v[1]<self.k)
        self.local={}
        for s in (1,-1,0):
            selected={e for e in self.edges if (side(e[0]) or side(e[1]))==s}
            self.local[s]=Match(selected,{v for v in vertices if side(v)==s})

    def send(self,owned):
        A=self.local[1].solve(owned)
        adef=boundary(A)
        symbols=[int((p in owned)^(p in adef)) for p in self.ports]+[left(A)]
        # Clock exactly len(symbols) bits. Any padding is only local byte storage.
        return len(symbols), np.packbits(symbols,bitorder='little').tobytes()

    def receive(self,owned,packet):
        nbits,storage=packet
        assert nbits==len(self.ports)+1 and len(storage)==(nbits+7)//8
        packet=np.unpackbits(np.frombuffer(storage,dtype=np.uint8),bitorder='little',count=nbits)
        B=self.local[-1].solve(owned)
        bdef=boundary(B)
        demand={p for p,bit in zip(self.ports,packet) if bit^(p in owned)^(p in bdef)}
        S=self.local[0].solve(demand)
        return packet[-1]^left(B)^left(S)


def record_word(m,faults=None,input_one=False,seed=41):
    data=m.circuit(False,faults,input_one).compile_sampler(seed=seed).sample(1)[0]
    return sum(1<<int(i) for i in np.flatnonzero(data))


def decode_tests(m,edges,responses):
    strips=[Strip(m,edges,L) for L in sorted({2,m.n//2+1,m.n})]
    for strip in strips:
        check_free_representatives(strip)
    rng=random.Random(7919*m.n+m.T)
    scenarios=[{}, {m.idles[0,m.row[0]]:'X'}]
    for kind,p in [('link','XI'),('link','YX'),('two','XY'),('two','YX'),('final','X')]:
        js=[j for j,o in enumerate(m.ops) if o.noise==kind and effect(responses[j],p)]
        if js:scenarios.append({js[len(js)//2]:p})
    # Select a fault producing a spatial diagonal: this is an actual hook.
    hook=next((j,p) for j,(o,r) in enumerate(zip(m.ops,responses)) if o.noise=='two'
              for p in paulis(o) if (w:=effect(r,p)) and len(ds:=list(bits(w&(m.flag-1))))==2
              and all(m.xy[ds[0]][i]!=m.xy[ds[1]][i] for i in (0,1)))
    scenarios.append(dict([hook]))
    for _ in range(6):
        js=rng.sample(range(len(m.ops)),min(len(m.ops),25))
        scenarios.append({j:rng.choice(list(paulis(m.ops[j]))) for j in js})
    for ix,faults in enumerate(scenarios):
        word=record_word(m,faults,seed=200+ix)
        delta=xor(effect(responses[j],p) for j,p in faults.items())
        assert xor(m.rec_masks[r] for r in bits(word))==delta
        odd_edges=set()
        for j,p in faults.items():
            v=effect(responses[j],p)
            if v:odd_edges.symmetric_difference_update([endpoints(m,v)])
        a=set();b=set()
        for owner,out in [(1,a),(0,b)]:
            partial=xor(m.rec_masks[r] for r in bits(word) if m.rec_owners[r]==owner)
            out.update(m.xy[d] for d in bits(partial&(m.flag-1)))
        for st in strips:
            E=odd_edges & st.edges
            assert {v for v in boundary(E) if 0<v[0]<st.L}=={v for v in a^b if 0<v[0]<st.L}
            pi=projected(E,st.k)
            assert boundary(pi)=={v for v,c in Counter(projection(u,st.k) for u in boundary(E)).items() if c%2}
            assert left(pi)==left(E)==bool(delta&m.flag)
            packet=st.send(a)
            result=st.receive(b,packet)
            # Independent end-to-end check using the projected local residual.
            A=st.local[1].solve(a);B=st.local[-1].solve(b)
            S=st.local[0].solve({v for v in st.ports if v in (a^b^boundary(A)^boundary(B))})
            assembled=A^B^S
            assert result==left(assembled)
            assert all(v[0] in (0,st.L) for v in boundary(E^assembled))
            if not faults:assert result==0
        # Known prepared bit: one transmitted binary parity predicts every raw readout label.
        assert ((sum(word>>m.final[q]&1 for q in m.logical if m.owners[q]) ^
                 sum(word>>m.final[q]&1 for q in m.logical if not m.owners[q])) & 1)==bool(delta&m.flag)


def basis(vectors):
    pivots={}
    for word in vectors:
        while word:
            k=word.bit_length()-1
            if k not in pivots:
                pivots[k]=word
                break
            word^=pivots[k]
    return pivots


def in_span(word,pivots):
    while word:
        k=word.bit_length()-1
        if k not in pivots:return False
        word^=pivots[k]
    return True


def kernel(cols):
    pivots={};free=[]
    for j,v in enumerate(cols):
        word=1<<j
        while v:
            k=v.bit_length()-1
            if k not in pivots:
                pivots[k]=(v,word)
                break
            a,b=pivots[k];v^=a;word^=b
        if not v:free.append(word)
    return free


def row_test():
    m=Memory(3,2);n,T=m.n,m.T;k=n//2;N=len(m.rec_owners)
    all_rec=m.responses([1<<r for r in range(N)])
    # Exact noiseless law. Compare the candidate affine space with Stim's
    # deterministic measurement flows and its independent randomness count.
    generators=[]
    for x,y in m.faces:
        generators.append(xor(1<<m.meas[t,'X',x,y][0] for t in range(T)))
        generators.append(xor(1<<m.final[m.data[e]] for e in m.faces[x,y] if e in m.data))
    for rs in m.meas.values():
        if len(rs)==2:generators.append(xor(1<<r for r in rs))
    ideal=m.circuit(False)
    known=basis(generators)
    assert len(known)==N-ideal.count_determined_measurements()
    constraints=[]
    for f in ideal.flow_generators():
        if f.input_copy().weight==f.output_copy().weight==0:
            constraints.append(xor(1<<r for r in f.measurements_copy()))
    assert len(basis(constraints))==N-len(known)
    assert all((h&g).bit_count()%2==0 for h in constraints for g in generators)
    origin=record_word(m)
    assert in_span(origin,known)
    logical_shift=sum(1<<m.final[q] for q in m.row)
    assert not in_span(logical_shift,known)
    assert in_span(record_word(m,input_one=True)^logical_shift,known)
    unknown=basis([*generators,logical_shift])

    # Construct the terminal raw-data kernel using private fiber coins and public masks.
    checkindex={pos:i for i,pos in enumerate(m.stars)}
    columns={q:xor(1<<checkindex[xy] for xy,star in m.stars.items() if e in star)
             for e,q in m.data.items()}
    terminal_gens=[]
    def lift(owner,x):
        if owner:
            qs=[m.data['h',i,k] for i in range(x)]
        else:
            qs=[m.data['v',x,k-1]]+[m.data['h',i,k-1] for i in range(x)]
        assert xor(columns[q] for q in qs)==1<<checkindex[x,k]
        return xor(1<<m.final[q] for q in qs)
    for owner in (0,1):
        qs=[q for q in m.data.values() if m.owners[q]==owner]
        for mask in kernel([columns[q] for q in qs]):
            terminal_gens.append(xor(1<<m.final[qs[i]] for i in bits(mask)))
    for x in range(1,n):terminal_gens.append(lift(0,x)^lift(1,x))
    terminal=basis(terminal_gens)
    assert len(terminal)==len(m.data)-len(m.stars)
    assert all(in_span(g,unknown) for g in terminal_gens)

    nuisance={}
    for category,p in [('two','YX'),('link','XX'),('meas','X'),('final','X')]:
        j=next(j for j,o in enumerate(m.ops) if o.noise==category and effect(all_rec[j],p))
        nuisance[j]=p
    gamma=xor(effect(all_rec[j],p) for j,p in nuisance.items())
    for w in range(1<<(n*T)):
        faults=dict(nuisance);cum=0;canonical=0;row_delta=0;expected_label=0
        for t in range(T):
            row=(w>>(n*t))&((1<<n)-1);cum^=row;expected_label^=row&1
            for i in bits(row):
                j=m.idles[t,m.row[i]];faults[j]='X';row_delta^=all_rec[j][0][0]
            for x in range(1,n):
                if (cum>>(x-1)^cum>>x)&1:
                    # canonical local Z shares A=0 and B=true cumulative syndrome
                    rs=m.meas[t,'Z',x,k]
                    canonical^=1<<next(r for r in rs if m.rec_owners[r]==0)
                    if t==T-1:canonical^=lift(0,x)
        assert in_span(row_delta^canonical,unknown)
        word=record_word(m,faults,seed=510+w)
        assert in_span(word^row_delta^gamma,known)
        clean=word^gamma
        a_prev=b_prev=0
        for t in range(T):
            words=[]
            for owner in (1,0):
                words.append(sum(((clean>>next(r for r in m.meas[t,'Z',x,k] if m.rec_owners[r]==owner))&1)<<(x-1) for x in range(1,n)))
            at,bt=words
            da=at^a_prev;db=bt^b_prev;a_prev,b_prev=at,bt
            row=(w>>(t*n))&((1<<n)-1)
            for i in range(1,n):
                mask=(1<<i)-1
                assert ((da&mask).bit_count()^(db&mask).bit_count())&1==((row>>i)^row)&1
        assert sum((row_delta>>r)&1 for r in m.obs)%2==expected_label
    return len(known),len(unknown),1<<(n*T)


def seam_extensions():
    """Seven-step extensions after one directed edge of the triangular lattice."""
    directions=((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1))
    def count(pos,seen,remaining):
        if remaining==0:
            return 1
        total=0
        for dx,dt in directions:
            v=pos[0]+dx,pos[1]+dt
            if v not in seen:
                total+=count(v,seen|{v},remaining-1)
        return total
    for predecessor in directions:
        assert count((0,0),{predecessor,(0,0)},7)==37355
    assert 37355<Fraction(9,2)**7


def sqrt_lower(value):
    scale=10**10
    numerator=isqrt(value.numerator*scale**2//value.denominator)
    lo=Fraction(numerator,scale)
    assert lo**2<=value<(lo+Fraction(1,scale))**2
    return lo


def certificate(rb,rl,bell_coefficient,u,ceiling):
    qh=Fraction(53,15)*rb
    qs=Fraction(68,15)*rb+bell_coefficient*rl
    z=484*u*u*qh
    assert 0<z<1 and 24**2*qh<1
    B=Fraction(4,11)*(z+22*u*qh)/((1-z)*sqrt_lower(1-z))
    assert 0<B<3
    exp_upper=1+B+B**2/(2*(1-B/3))
    h=Fraction(9,2)*(1+u*qs)*exp_upper/sqrt_lower(Fraction(u))
    # ceiling is outward-rounded, independent of float formatting below.
    assert h<ceiling<1
    print(f'bulk={rb}, link={rl}, Bell coefficient={bell_coefficient}, u={u}, '
          f'h < {ceiling} (rational upper bound {float(h):.9f})')


def check_crossing_exchange(m,edges):
    """All fault subsets on a crossing with a time diagonal and on one with a rough-side tail."""
    k=m.n//2
    st=Strip(m,edges,m.n)
    routes=[
        [(0,k,1),(1,k,1),(2,k,1),(2,k+1,0),(3,k,0),
         (4,k,0),(5,k,0),(6,k,0),(7,k,0)],
        [(0,k+1,1),(1,k+1,1),(2,k,1),(3,k,1),(4,k,1),
         (5,k,1),(6,k,1),(7,k,1)]
    ]
    witnesses=0
    repair_checks=0
    port_checks=0
    used_correction=False
    for route in routes:
        ordered=[tuple(sorted((v,u))) for v,u in zip(route,route[1:])]
        path=set(ordered)
        assert len(ordered)==len(path) and path<=st.edges
        ports=[i for i,v in enumerate(route) if v[1]==k and 0<v[0]<st.L]
        cuts=[0,*ports,len(route)-1]
        plane={e for e in path if e[0][1]==e[1][1]==k}
        segments=[]
        length=0
        for i,j in zip(cuts,cuts[1:]):
            part=set(ordered[i:j])
            if part<=plane:
                continue
            assert not part&plane
            dx=route[j][0]-route[i][0]
            dt=route[j][2]-route[i][2]
            length+=abs(dx) if i==0 or j==len(ordered) else max(abs(dx),abs(dt),abs(dx-dt))
            segments.append(part)
        count=0
        for mask in range(1<<len(ordered)):
            E={e for j,e in enumerate(ordered) if mask>>j&1}
            odd=boundary(E)
            A=st.local[1].solve(odd)
            B=st.local[-1].solve(odd)
            S=st.local[0].solve(odd^boundary(A)^boundary(B))
            residual=E^A^B^S
            if left(residual) and path<=residual:
                assert all(2*len(E&part)>=len(part) for part in segments)
                assert len(plane&S)-len(plane&E)<=length
                runs=[]
                for clean,group in itertools.groupby(range(len(ordered)),key=lambda i:
                        ordered[i] in plane&S and 0<route[i][0]<st.L and 0<route[i+1][0]<st.L):
                    indices=list(group)
                    if clean:
                        runs.append((route[indices[0]],route[indices[-1]+1],len(indices)))
                def seam_dist(a,b):
                    return seam_distance(a[0]-b[0],a[2]-b[2])
                for (a,b,j),(c,d,l) in itertools.combinations(runs,2):
                    assert j+l<=min(seam_dist(a,c)+seam_dist(b,d),seam_dist(a,d)+seam_dist(b,c))
                    repair_checks+=1
                # A jump is a seam fault or an excursion between consecutive interior ports.
                interior = [route[i] for i in ports]
                jumps = [j for j,(i,end) in enumerate(zip(ports,ports[1:]))
                         if end != i+1 or ordered[i] not in S]
                def displacement(start,end):
                    return (interior[end][0]-interior[start][0],interior[end][2]-interior[start][2])
                for k, (previous,current) in enumerate(zip(jumps,jumps[1:])):
                    old = displacement(previous,previous+1)
                    run = displacement(previous+1,current)
                    if seam_distance(*old) == 1 and seam_distance(*run) <= 1:
                        following = jumps[k+2] if k+2<len(jumps) else len(interior)-1
                        jump = displacement(current,current+1)
                        next_run = displacement(current+1,following)
                        assert avoids_previous_port(*old,*run,*jump,*next_run)
                        port_checks += 1
                used_correction|=bool((path-plane)&(A|B)) and bool(plane&S)
                count+=1
        assert count
        witnesses+=count
    assert used_correction and repair_checks and port_checks
    assert not avoids_previous_port(1,0,0,0,-1,0,0,0)
    assert not avoids_previous_port(1,0,0,0,0,1,-1,-1)
    print("Preceding-port checks on realized crossings:",port_checks)
    print('Two-run minimum checks on realized crossings:',repair_checks)
    print('Mixed crossings: 384 graph error subsets,',witnesses,'realized crossing witnesses.')


def short_excursions(cutoff):
    """Self-avoiding first returns to the seam, grouped by length, diagonals and seam distance."""
    counts=Counter()
    visited={(0,0,0)}

    def extend(x,y,t,length,diagonals):
        for dx,dy,dt,diagonal in PATH_STEPS:
            v=(x+dx,y+dy,t+dt)
            if v in visited or (length==0 and v[1]!=1):
                continue
            m=length+1
            d=diagonals+diagonal
            if v[1]==0:
                distance=max(abs(v[0]),abs(v[2]),abs(v[0]-v[2]))
                counts[m,d,distance]+=2  # inversion accounts for the other half
            elif v[1]<=cutoff-m:
                visited.add(v)
                extend(*v,m,d)
                visited.remove(v)

    extend(0,0,0,0,0)
    return counts


def long_excursion_bound(flat,up,down,cutoff):
    """Majorant for first-return walks longer than cutoff, summed over the two half-spaces."""
    pair=up*down
    disc=(1-flat)**2-4*pair
    assert flat<1 and disc>0
    all_returns=1-flat-sqrt_lower(disc)
    # H = 1 + flat*z*H + pair*z^2*H^2. First returns have series 2*pair*z^2*H.
    coeff=[1]
    for j in range(1,cutoff-1):
        coeff.append(flat*coeff[-1]+pair*sum(coeff[i]*coeff[j-2-i] for i in range(j-1)))
    tail=all_returns-2*pair*sum(coeff)
    assert tail>=0
    return tail


def crossing_certificate():
    """One physical crossing in the residual, arbitrary 1% Pauli link. All inequalities are rational."""
    F=Fraction
    rb,rl=F(1,4000),F(1,100)
    g,k,ell=F(201,200),F(27,8),48
    bulk_axis,outer_axis,diagonal=(F(a,15)*rb for a in (46,53,8))
    seam_axis=F(68,15)*rb+rl
    cutoff=8

    counts=short_excursions(cutoff)
    by_length=tuple(sum(N for (m,d,r),N in counts.items() if m==j)
                    for j in range(2,cutoff+1))
    assert by_length==(12,100,612,4384,34080,278752,2347468)
    short=0
    for (m,d,distance),N in counts.items():
        half=(m+1)//2
        required=sum(comb(d,i)*comb(m-d,half-i)*diagonal**i*bulk_axis**(half-i)
                     for i in range(max(0,half-(m-d)),min(d,half)+1))
        short+=N*g**m*k**distance*required

    def step_weights(axis):
        return (g*(1+(ell**2-1)*axis)/ell,g*(1+(ell**2-1)*diagonal)/ell)

    weights=step_weights(bulk_axis)
    long=0
    for a,b in ((1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)):
        layers={dy:0 for dy in (-1,0,1)}
        for dx,dy,dt,d in PATH_STEPS:
            layers[dy]+=weights[d]*k**(a*dx+b*dt)
        long+=long_excursion_bound(layers[0],layers[1],layers[-1],cutoff)

    z=g/k
    runs=1+6*z/(1-z)**2
    seam_fault=g*k*(4*seam_axis+2*diagonal)
    ratio=runs*(seam_fault+short+long)
    assert short<F(51694,10**6) and long<F(11177,10**6)
    assert ratio<F(99319,100000)
    outer=step_weights(outer_axis)
    tail_step=sum(outer[d]*k**dx for dx,dy,dt,d in PATH_STEPS)
    assert tail_step<F(744,1000)
    ends=1+6*g/k+seam_fault+2*tail_step/(1-tail_step)
    eta_squared=24**2*outer_axis
    assert eta_squared<F(3,4)**2 and g**2*eta_squared<1
    prefactor=8+ends**2*runs/(1-ratio)
    assert prefactor<52000
    print('First-return simple words of lengths 2 through 8:',by_length)
    print(f'Fixed link={rl}, bulk={rb}, g={g}: short={float(short):.9f}, '
          f'long<={float(long):.9f}, ratio<={float(ratio):.9f}, '
          f'end step={float(tail_step):.9f}, prefactor<52000')


def check_free_representatives(strip):
    for side in (-1,1):
        match=strip.local[side]
        real=set(match.vertices)
        first={}
        for edge_id,e in enumerate(match.edges):
            if len(real.intersection(e))==1:
                first.setdefault(next(iter(real.intersection(e))),edge_id)
        virtual=match.decoder.boundary
        seen=set()
        for a,b,data in match.decoder.edges():
            if a not in virtual and b not in virtual:
                continue
            u=match.vertices[b if a in virtual else a]
            assert data['fault_ids']=={first[u]}
            seen.add(u)
            e=match.edges[first[u]]
            port=next(iter(set(e)-{u}))
            if port[1]!=strip.k or port[0] in (0,strip.L):
                continue
            if side==1:
                assert (port[0],port[2])==(u[0],u[2])
            elif u[2]==strip.times-1:
                assert (port[0],port[2])==(u[0],u[2]-1)
            else:
                assert (port[0],port[2])==(u[0]-1,u[2])
        assert seen==set(first)


def guaranteed_distance(u,v):
    """Length of an available monotone path between internal vertices of one half."""
    x,y,t=(b-a for a,b in zip(u,v))
    paired=min(abs(t),abs(x)*(x*t>0)+abs(y)*(y*t<0))
    return abs(x)+abs(y)+abs(t)-paired


def cheaper_pairing(vertices,budget,free_seam):
    """Can explicit shortcuts remove a correction of the given length?"""
    if budget<=0:
        return False
    if not vertices:
        return True
    u=vertices[0]
    if free_seam and cheaper_pairing(vertices[1:],budget-abs(u[1]),True):
        return True
    for i,v in enumerate(vertices[1:],1):
        if cheaper_pairing(vertices[1:i]+vertices[i+1:],budget-guaranteed_distance(u,v),free_seam):
            return True
    return False


def simple_words(length,side=0):
    def extend(path,steps):
        if len(steps)==length:
            yield path,steps
            return
        x,y,t=path[-1]
        for step in PATH_STEPS:
            dx,dy,dt,_=step
            u=(x+dx,y+dy,t+dt)
            if u not in path and (not side or side*u[1]>0):
                yield from extend(path+(u,),steps+(step,))
    yield from extend(((0,0,0),),())


def labelled_blocks(length,side=0):
    """One encoding per endpoint and unordered fault set, with circuit masses in fifteenths."""
    best={}
    for path,steps in simple_words(length,side):
        edges=[tuple(sorted(pair)) for pair in zip(path,path[1:])]
        first_time=min(v[2] for v in path)
        units=[8 if diag else 46 if dt else 45 if u[2]==first_time else 34
               for u,(dx,dy,dt,diag) in zip(path,steps)]
        for mask in range(1<<length):
            if side and not (mask&1) and steps[0][3]!=int(side<0):
                continue
            marked=tuple(sorted(e for j,e in enumerate(edges) if mask>>j&1))
            key=path[-1],marked
            mass=prod(units[j] for j in range(length) if mask>>j&1)
            if best.get(key,0)>=mass:
                continue
            odd=boundary(e for j,e in enumerate(edges) if not (mask>>j&1))
            points=tuple(v for v in odd if not side or v[1])
            if not cheaper_pairing(points,length-len(marked),bool(side)):
                best[key]=mass
    counts=Counter()
    for ((x,y,t),marked),mass in best.items():
        counts[x,y,t,len(marked)]+=mass
    return counts


def short_physical(remaining,since,cutoff=6):
    """Simple first returns with the actual retained free-edge directions near the last plane."""
    counts=Counter()
    best={}
    def record(path,steps,side):
        m=len(steps)
        end=(path[-1][0],path[-1][2])
        minimum_time=min(v[2] for v in path)
        edges=[tuple(sorted(pair)) for pair in zip(path,path[1:])]
        units=[]
        forced=0
        for i,((_,y,t),(_,yo,to),(dx,dy,dt,diagonal)) in enumerate(zip(path,path[1:],steps)):
            if diagonal:
                units.append(8)
            elif dt:
                units.append(46)
            elif t==remaining:
                units.append(19)
            else:
                units.append(45 if t==minimum_time and t<=-since else 34)
            if y==0 or yo==0:
                inner_time=t if y else to
                retained=(not diagonal) if side>0 else (dt!=0 if inner_time==remaining else dx!=0)
                if not retained:
                    forced|=1<<i
        for clean in range(1<<m):
            c=clean.bit_count()
            if c>m//2 or clean&forced:
                continue
            f=m-c
            mass=prod(units[j] for j in range(m) if not (clean>>j&1))
            if f>3:
                counts[(*end,f)]+=mass
                continue
            marked=tuple(sorted(e for j,e in enumerate(edges) if not (clean>>j&1)))
            key=end,marked
            if best.get(key,0)>=mass:
                continue
            odd=boundary(e for j,e in enumerate(edges) if clean>>j&1)
            if not cheaper_pairing(tuple(v for v in odd if v[1]),c,True):
                best[key]=mass
    def extend(path,steps,side):
        x,y,t=path[-1]
        for step in PATH_STEPS:
            dx,dy,dt,diag=step
            u=(x+dx,y+dy,t+dt)
            height=side*u[1]
            if height<0 or (not steps and height!=1) or u in path or u[2]>remaining:
                continue
            if since<2 and u[2]<-since:
                continue
            if dx and dy and t==remaining:
                continue
            if height==0:
                record(path+(u,),steps+(step,),side)
            elif height<=cutoff-len(steps)-1:
                extend(path+(u,),steps+(step,),side)
    for side in (-1,1):
        extend(((0,0,0),),(),side)
    for (end,marked),mass in best.items():
        counts[(*end,len(marked))]+=mass
    return counts


def medium_returns(blocks,prefix,*,terminal_length=3):
    """Join two equal-length terminal words around one internal block."""
    counts=Counter()
    for P in prefix.values():
        paired=Counter()
        for (x,y,t,f),n in P.items():
            for (xx,yy,tt,ff),nn in P.items():
                paired[x-xx,yy-y,t-tt,f+ff]+=n*nn
        for j,B in blocks.items():
            groups=defaultdict(list)
            for (x,y,t,f),n in B.items():
                groups[y].append((x,t,f,n))
            for (x,y,t,f),n in paired.items():
                for dx,dt,ff,nn in groups[y]:
                    if 2*(f+ff)>=2*terminal_length+j and (x+dx or t+dt):
                        counts[x+dx,t+dt,f+ff]+=n*nn
    return counts


def midpoint_returns(terminals):
    """Meet two terminal words at one interior vertex for lengths seven to ten."""
    counts = Counter()
    for length in range(7, 11):
        left_length = length // 2
        for side in (1, -1):
            by_row = defaultdict(list)
            for (x, y, t, faults), mass in terminals[length-left_length][side].items():
                by_row[y].append((x, t, faults, mass))
            for (x, y, t, faults), mass in terminals[left_length][side].items():
                for end_x, end_t, end_faults, end_mass in by_row[y]:
                    marked = faults + end_faults
                    if 2*marked >= length and (x != end_x or t != end_t):
                        counts[x-end_x, t-end_t, marked] += mass * end_mass
    return counts


def ceil_int(value):
    return -((-value.numerator)//value.denominator)


def bound_decimal(value, *, upper):
    """Print a nonnegative rational endpoint outwards at nine decimal places."""
    assert value >= 0
    scale = 10**9
    scaled = value * scale
    endpoint = ceil_int(scaled) if upper else scaled.numerator // scaled.denominator
    whole, fraction = divmod(endpoint, scale)
    return f'{whole}.{fraction:09d}'


def block_layers(table,length,side,tilt,v,w,g,unit,mod):
    """Rational polynomial coefficients by depth change and residue of fault excess."""
    a,b=tilt
    out=Counter()
    # Many placements have the same exponent and physical weight.
    cached={}
    for (x,y,t,f),n in table.items():
        key=(a*x+b*t,f)
        if key not in cached:
            cached[key]=g**length*v**key[0]*w**(2*f-length)*unit**f
        out[side*y,(2*f-length)%mod]+=n*cached[key]
    return out


def long_returns(blocks,prefix,rb,v,w,g,mod=12,*,terminal_length=3):
    """Finite upper iteration for the infinite half-excursion series, rounded outwards."""
    from scipy.sparse import csr_matrix
    B=max(blocks)
    # All matrix entries and right hand sides are rounded upwards once.
    scale=10**9
    heights=38
    assert terminal_length+B <= heights
    iterations=150
    total=Fraction(0)
    max_block=Fraction(0)
    def rounded(row):
        return {k:ceil_int(z*scale) for k,z in row.items()}
    for tilt in ((1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)):
        for side in (1,-1):
            def layers(tab,j,nu):
                return block_layers(tab,j,side,nu,v,w,g,rb/15,mod)
            kernels={j:layers(tab,j,tilt) for j,tab in blocks.items()}
            max_block=max(max_block,sum(kernels[B].values()))
            kernel=rounded(kernels[B])
            S=sum(kernel.values())
            assert S<scale, ('internal block fails to contract',tilt,side,S/scale)
            start=layers(prefix[side],terminal_length,tilt)
            finish=layers(prefix[side],terminal_length,(-tilt[0],-tilt[1]))
            Q=[0]*(heights*mod)
            for h in range(1,terminal_length+1):
                for i in range(mod):
                    Q[(h-1)*mod+i]=ceil_int(scale*sum(z/w**((i+r)%mod) for (y,r),z in finish.items() if y==h))
            bound=ceil_int(Fraction(max(Q)*scale,scale-S))+2
            # Overflow stands for all heights above the explicit domain.
            rows=[];cols=[];weights=[]
            overflow=[0]*len(Q)
            for h in range(1,heights+1):
                for i in range(mod):
                    row=(h-1)*mod+i
                    for (dy,r),z in kernel.items():
                        dest=h+dy
                        if dest>heights:
                            overflow[row]+=z
                        elif dest>0:
                            rows.append(row);cols.append((dest-1)*mod+(i+r)%mod);weights.append(z)
            mat=csr_matrix((np.array(weights,dtype=np.int64),(rows,cols)),shape=(len(Q),len(Q)))
            assert S*bound+scale-1<2**63 and max(Q)+bound<2**63
            offset=np.array(overflow,dtype=np.int64)*bound+scale-1
            term=np.array(Q,dtype=np.int64)
            def advance(u):
                return (mat@u+offset)//scale
            u=np.full(len(Q),bound,dtype=np.int64)
            for _ in range(iterations):
                u=term+advance(u)
            assert int(u.max())<=bound
            # At least one full B-block after the initial 1..B block.
            interior=advance(u)
            for j,row in kernels.items():
                for (h,i),z in start.items():
                    for (dy,r),weight in row.items():
                        dest=h+dy
                        if dest>0:
                            total+=z*weight*int(interior[(dest-1)*mod+(i+r)%mod])/scale
    return total,max_block


def seam_distance(x,t):
    return max(abs(x),abs(t),abs(x-t))


def avoids_previous_port(old_x, old_t, run_x, run_t, jump_x, jump_t, next_x, next_t):
    """Both newly reached ports must differ from the start of the preceding jump."""
    first_x = old_x + run_x + jump_x
    first_t = old_t + run_t + jump_t
    return ((first_x != 0) | (first_t != 0)) & (((first_x + next_x) != 0) | ((first_t + next_t) != 0))


def seam_certificate(tables, tail, v, g, radius=9, *, remember_port=False):
    """Bound the seam series for all time classes with one positive integer vector."""
    scale = 10**8
    z = g/v
    unknown = (0, 0)
    points = [(x,t) for x in range(-radius,radius+1) for t in range(-radius,radius+1)
              if seam_distance(x,t) <= radius]
    unit = [p for p in points if seam_distance(*p) == 1]
    states = [(a,unknown) for a in points]
    if remember_port:
        states.extend((a,k) for a in points if seam_distance(*a) <= 1 for k in unit)
    index = {state:i for i,state in enumerate(states)}
    size = len(states) + 1  # the last state aggregates all runs beyond the radius
    incoming = np.array([(*a,*k) for a,k in states], dtype=np.int32).T
    ax, at, kx, kt = incoming[:, :, None]
    bx, bt = np.array(points, dtype=np.int32).T
    known = (kx != 0) | (kt != 0)
    def norm(x,t):
        return np.maximum(np.maximum(abs(x),abs(t)),abs(x-t))
    ar, br = norm(ax,at), norm(bx,bt)
    matrices = [np.zeros((size,size), dtype=np.int64) for _ in tables]
    untracked = np.arange(len(points))
    for M in matrices:
        M[:,untracked] = ceil_int(scale*tail)
        M[:,-1] = ceil_int(scale*tail)
    jumps = set().union(*(tab.keys() for tab in tables.values()))
    # Even the sum before geometry filters fits in every fixed-width coefficient.
    total_cap = ceil_int(scale*tail) + sum(ceil_int(scale*max(t.get(h,0) for t in tables.values())) for h in jumps)
    assert total_cap < 2**63
    for dx, dt in jumps:
        length = seam_distance(dx,dt)
        left, right = norm(ax+dx,at+dt), norm(bx+dx,bt+dt)
        far = norm(ax+bx+dx,at+bt+dt)
        allowed = (left>0) & (right>0) & (far>0) & (ar+br<=far+length) & (ar+br<=left+right)
        columns = untracked
        if remember_port:
            allowed &= ~known | avoids_previous_port(kx,kt,ax,at,dx,dt,bx,bt)
            if length == 1:
                columns = np.array([index[b,(dx,dt)] if seam_distance(*b)<=1 else index[b,unknown] for b in points])
        for M, ((remaining,since),tab) in zip(matrices,tables.items()):
            if (remaining<6 and dt>remaining) or (since<2 and dt< -since):
                continue
            mass = ceil_int(scale*tab.get((dx,dt),0))
            if not mass:
                continue
            feasible = np.ones(len(points), dtype=bool)
            if remaining<6:
                feasible &= dt+bt<=remaining
            if since<2:
                feasible &= dt+bt>=-since
            M[:-1,columns] += mass*(allowed & feasible)
            M[-1,columns] += mass*feasible
            M[:,-1] += mass
    for M, (remaining,since) in zip(matrices,tables):
        if remaining<6:
            M[np.flatnonzero((-at>remaining) | (known & (-at-kt>remaining))),:] = 0
        if since<2:
            M[np.flatnonzero((at>since) | (known & (at+kt>since))),:] = 0
    far_weight = 6*z**(radius+1)*(radius+1-radius*z)/(1-z)**2
    run_weights = [z**seam_distance(*a) for a,_ in states] + [far_weight]
    # Floating point proposes a vector. Each final inequality is checked over integers.
    weights = np.array(run_weights, dtype=float)
    p = np.ones(size)
    for _ in range(55 if remember_port else 45):
        val = np.maximum.reduce([M@(p*weights)/scale for M in matrices])
        p = val/val.max()
    pv = [max(1,round(100000*a)) for a in p]
    rounded = np.array([ceil_int(1000*q*a) for q,a in zip(run_weights,pv)], dtype=object)
    ratios = [Fraction(int(total),scale*1000*a) for M in matrices for total,a in zip(M.astype(object)@rounded,pv)]
    contraction = max(ratios)
    assert contraction < 1, ('seam comparison fails',float(contraction))
    # The very first run has unknown history, so its mass is counted once.
    first_run = 1 + 6*z/(1-z)**2
    return contraction, Fraction(max(pv),min(pv))*first_run/(1-contraction)


def end_series(blocks,rb,v,w,g):
    qd=Fraction(8,15)*rb
    qo=Fraction(53,15)*rb
    bound=0
    for tilt in ((0,0),(1,0),(-1,0)):
        S=[Fraction(1)]+[sum(block_layers(tab,j,1,tilt,v,w,g,rb/15,1).values())
                          for j,tab in blocks.items()]
        assert S[-1]<1
        step=sum(g*(w*(qd if d else qo)+1/w)*v**(tilt[0]*dx)
                 for dx,dy,dt,d in PATH_STEPS)
        bound=max(bound,1+step+step**2*sum(S[:-1])/(1-S[-1]))
    return bound


def seam_jump_tables(rb, rl, v, g, middle, short_counts):
    """Add finite half returns and single seam faults at each time class."""
    common = Counter()
    for (x,t,f), mass in middle.items():
        common[x,t] += mass*(rb/15)**f
    tables = {}
    for (remaining,since), counts in short_counts.items():
        tab = common.copy()
        for (x,t,f), mass in counts.items():
            tab[x,t] += mass*(rb/15)**f
        for x,t in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,-1)):
            if x and t:
                q = Fraction(8,15)*rb
            elif t:
                q = rl + Fraction(61,15)*rb
            else:
                q = Fraction(19,15)*rb if remaining==0 else rl + Fraction(49 if since else 60,15)*rb
            tab[x,t] += q
        tables[remaining,since] = {h:z*(g*v)**seam_distance(*h) for h,z in tab.items()}
    return tables


def crossing_prefactor(blocks, rb, rl, v, w, g, core):
    ends = end_series(blocks,rb,v,w,g)
    direct = 1 + 6*g/v + 6*g*v*(rl+Fraction(68,15)*rb)
    return ceil_int(2*ends + core*(direct+2*ends)**2)


def sharper_fixed_link():
    F=Fraction
    rb,rl=F(9,10000),F(1,100)
    v,w,g=F(47,20),F(18),F(1001,1000)
    blocks={j:labelled_blocks(j) for j in range(1,5)}
    prefix={s:labelled_blocks(3,s) for s in (1,-1)}
    short_counts = {(rem,since):short_physical(rem,since) for rem,since in itertools.product(range(7),range(3))
                    if rem or since}
    medium=medium_returns(blocks,prefix)
    tail,block_sum=long_returns(blocks,prefix,rb,v,w,g)
    tables=seam_jump_tables(rb,rl,v,g,medium,short_counts)
    contraction,core=seam_certificate(tables,tail,v,g)
    prefactor=crossing_prefactor(blocks,rb,rl,v,w,g,core)
    assert block_sum<F(820,1000) and tail<F(876,100000)
    assert contraction<F(996,1000) and prefactor<=6500000
    print(f'Bulk={rb}, Pauli Bell={rl}, g={g}, internal block <= {bound_decimal(block_sum, upper=True)}, '
          f'long excursion <= {bound_decimal(tail, upper=True)}, seam ratio <= {bound_decimal(contraction, upper=True)}, '
          f'finite prefactor <= {prefactor}.')
    # The mean of the opposite diagonal tilts contains only v^d + v^-d terms.
    # Pairing the powers of w by AM-GM gives a lower bound for every w.
    target=F(1,1000)
    coeff=[sum(mass*(target/15)**f*(v**(x-t)+v**(t-x))/2
               for (x,y,t,j),mass in blocks[4].items() if j==f) for f in range(5)]
    obstruction=coeff[2]+2*sqrt_lower(coeff[0]*coeff[4])+2*sqrt_lower(coeff[1]*coeff[3])
    assert obstruction>F(10058,10000)
    print(f'At local 1/1000, v >= {v}: opposite-tilt block average >= '
          f'{bound_decimal(obstruction, upper=False)} for every half tilt w.')
    one_per_thousand(blocks,prefix,short_counts)


def one_per_thousand(blocks, three_step, short_counts):
    """Five-step half ends and one preceding port at 0.10% local / 1% Bell."""
    rb, rl = Fraction(1,1000), Fraction(1,100)
    v, w, g = Fraction(11,5), Fraction(17), Fraction(1001,1000)
    terminals = {3:three_step}
    for length in (4,5):
        terminals[length] = {side:labelled_blocks(length,side) for side in (1,-1)}
    middle = midpoint_returns(terminals)
    middle.update(medium_returns(blocks,terminals[5],terminal_length=5))
    tail, block_sum = long_returns(blocks,terminals[5],rb,v,w,g,terminal_length=5)
    tables = seam_jump_tables(rb,rl,v,g,middle,short_counts)
    contraction, core = seam_certificate(tables,tail,v,g,remember_port=True)
    prefactor = crossing_prefactor(blocks,rb,rl,v,w,g,core)
    assert block_sum < Fraction(866,1000) and tail < Fraction(373,100000)
    assert contraction < Fraction(996,1000) and prefactor <= 11_000_000
    print(f'Local 1/1000, Bell 1/100, g={g}: four-step block <= {bound_decimal(block_sum,upper=True)}, '
          f'returns of length >=15 <= {bound_decimal(tail,upper=True)}, '
          f'seam ratio <= {bound_decimal(contraction,upper=True)}, prefactor <= {prefactor}.')


def main():
    print('Stim',stim.__version__,flush=True)
    all_masses=set()
    for n in range(3,18,2):
        for T in range(1,6):
            m=Memory(n,T)
            stats,edges,responses,masses=inspect(m)
            all_masses.add(masses)
            assert masses[0][0]<=53 and masses[0][1]==0
            assert masses[1][0]<=68 and masses[1][1]<=8
            degree = (8 if n==3 else 9) if T==1 else (10 if n==3 else 12)
            assert stats==(2,degree,(1,1,1),9,8,1,40 if T==1 else 43), (n,T,stats)
            observed={tuple(b-a for a,b in zip(v,u)) for v,u in edges}
            assert observed==set(OFFSETS)
            seam=Counter(v for e in edges if all(pt[1]==n//2 for pt in e) for v in e)
            assert max(seam.values())<=6
            if T>=2 and n>=5:assert max(seam.values())==6
            if (n,T)==(7,2):
                check_crossing_exchange(m,edges)
            if n in (3,5,7) and T in (2,3,4):
                stim_dem=m.circuit().detector_error_model(decompose_errors=False)
                assert stim_dem==m.circuit(classical_final=True).detector_error_model(decompose_errors=False)
                decode_tests(m,edges,responses)
                print(f'n={n} T={T}: {stats}, seam degree {max(seam.values())}; full packet {(n-1)*(T+1)+1}',flush=True)
    print('Known/unknown ideal record dimensions, exhaustive hidden row histories:',row_test())
    assert ((53,0),(68,8)) in all_masses
    print('Maximum masses in fifteenths (nonlink, depolarizing link): half (53,0), seam (68,8).')
    seam_extensions()
    print('Triangular-lattice extensions of length 7: 37355 for each incoming direction.')
    F=Fraction
    for rb,rl,coef,u,cap in (
        (F(2,10**7),F(1,10000),1,28,F(997,1000)),
        (F(1,10**7),F(1,200),1,36,F(996,1000)),
        (F(1,10**8),F(1,100),1,64,F(950,1000)),
        (F(1,10**8),F(3,160),F(8,15),64,F(950,1000)),
    ):
        certificate(rb,rl,coef,u,cap)
    crossing_certificate()
    sharper_fixed_link()
    print('PASS: 40 local-template circuits, exact physical supports, sewing, raw closure, row law and rational bounds.')


if __name__=='__main__':
    main()
