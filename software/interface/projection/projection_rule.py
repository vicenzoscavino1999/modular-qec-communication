"""Physical packet, parity contraction and exact small checks. No sampling.
The full search over candidate patterns is a proof of existence. It is
not used for the risk certificate and is not a latency implementation.
"""
from itertools import combinations
from fractions import Fraction as Q
from functools import lru_cache
import heapq

def project(contacts,frame):
    # Full local contact order is x=1..30, then t=0..31. Only x<=22 is needed.
    assert 0<=contacts<1<<960 and frame in (0,1)
    a=(contacts>>256)&((1<<448)-1)
    f=frame^((contacts&((1<<256)-1)).bit_count()&1)
    return a,f

def mix(word,seed,m=192,k=256):
    # Systematic [I | Toeplitz], with T_ij = seed[i+k-1-j].
    assert 0<=word<1<<(m+k) and 0<=seed<1<<(m+k-1)
    result=word&((1<<m)-1)
    mask=word>>m
    while mask:
        j=(mask&-mask).bit_length()-1
        result^=(seed>>(k-1-j))&((1<<m)-1)
        mask&=mask-1
    return result

def local(physical_strip,owner,owned):
    # Same free-end representatives as the full local decoder of Note 2.
    from projection_data import c
    assert physical_strip.L==31 and physical_strip.times==32 and owner in (-1,1)
    correction=physical_strip.local[owner].solve(owned)
    hit=c.boundary(correction)
    symbols=sum(int((v in owned)^(v in hit))<<i for i,v in enumerate(physical_strip.ports[:704]))
    return symbols,int(c.left(correction))

def send(contacts,frame,seed):
    w,f=project(contacts,frame)
    h=mix(w,seed)
    return tuple((h>>i)&1 for i in range(192))+(f,)

def receive(contacts,frame,seed,msg):
    assert len(msg)==193 and all(v in (0,1) for v in msg)
    w,f=project(contacts,frame)
    return mix(w,seed)^sum(v<<i for i,v in enumerate(msg[:-1])),f^msg[-1]

@lru_cache(None)
def catalogue():
    from projection_bounds import labels
    entries=[(q/(1-q),(1<<i)^((1<<j) if j>=0 else 0)) for i,j,q in labels()]
    return sorted(entries,reverse=True)

def recover(value,seed):
    # Exact best-first search. It can be exponentially expensive. The two children
    # append the next index or replace the last one, covering each subset once.
    if value==0:return 0
    weights=catalogue()
    q,word=weights[0]
    heap=[(-q,0,word)]
    while heap:
        score,last,bits=heapq.heappop(heap)
        if mix(bits,seed)==value:return bits
        if last+1<len(weights):
            q,word=weights[last+1]
            old,prev=weights[last]
            heapq.heappush(heap,(score*q,last+1,bits^word))
            heapq.heappush(heap,(score*q/old,last+1,bits^prev^word))
    raise AssertionError("Terminal columns span the active syndromes")

@lru_cache(None)
def seam():
    from projection_data import c
    nodes={(x,0,t) for x in range(1,15) for t in range(32)}
    edges=set()
    for x,_,t in nodes:
        for dx,dt in ((1,0),(0,1),(1,1),(-1,0),(0,-1),(-1,-1)):
            if 0<=t+dt<32:
                edges.add(tuple(sorted(((x,0,t),(x+dx,0,t+dt)))))
    obj=c.Match(edges,nodes)
    assert obj.vertices==sorted(nodes)
    return obj

def decide(contacts,frame,seed,msg):
    from projection_data import c
    val,f=receive(contacts,frame,seed,msg)
    active=recover(val,seed)
    obj=seam()
    correction=obj.solve({v for j,v in enumerate(obj.vertices) if active>>j&1})
    return f^int(c.left(correction))

def examples():
    # This specific seed tests the wiring only. The proof averages over all public seeds.
    seed=sum(1<<(j*j) for j in range(22))
    assert len({mix(1<<i,seed) for i in range(448)})==448
    mask=int('101011'*160,2)
    cases=[(0,0),(1,1),(2**959,0),(1<<256,1),(1<<(13*32+256),0),
           ((1<<256)^(1<<288),0),((1<<257)^(1<<258),0)]
    for word,parity in cases:
        assert decide(mask,1,seed,send(word^mask,1,seed))==parity
    return len(cases)

def small():
    # Three contacts, four terminals/links, only two projected bits.
    # Exhaust the 8 possible true syndromes for collision multiplicity.
    m,k=2,1
    for s in range(1<<(m+k)):
        count=sum(mix(s,r,m,k)==0 for r in range(1<<(m+k-1)))
        assert count==(4 if s==0 else int(bool(s>>m)))
    # Full example including pattern choice under compression.
    c=[1,3,6,4]
    rates=[Q(i,100) for i in (1,2,3,4)]
    rows=[]
    for z in range(16):
        d=0
        prob=Q(1)
        for i,p in enumerate(rates):
            if z>>i&1:
                d^=c[i]
                prob*=p
            else:prob*=1-p
        rows.append((prob,d,z))
    ambiguity=Q(0)
    for seed in range(4):
        # Ties resolved by smallest pattern. The sender sees only one of the shares.
        first={}
        for p,s,z in sorted(rows,key=lambda r:(-r[0],r[2])):
            first.setdefault(mix(s,seed,m,k),s)
        for p,s,z in rows:
            out=first[mix(s,seed,m,k)]
            for a in range(8):
                assert mix(a,seed,m,k)^mix(a^s,seed,m,k)==mix(s,seed,m,k)
            ambiguity+=p*(out!=s)/4
    assert 0<=ambiguity<=sum(p*min(Q(1),Q(sum(t>=p for t,_,_ in rows),4)) for p,_,_ in rows)
    # All 15 differences for a nontrivial two-by-two Toeplitz matrix.
    for s in range(1,16):
        cnt=sum(mix(s,r,2,2)==0 for r in range(8))
        assert cnt==2*int(bool(s>>2))
    return str(ambiguity)

def check():
    # The XOR identity is linear on paths. Test all pairs of possible terminal ends,
    # including simultaneous boundary hits and parallel contacts with equal column.
    ends=[(0,-1)]+[(x,t) for x in range(1,31) for t in range(32)]+[(31,-1)]
    terms=[]
    for x,t in ends:
        b=(1<<((x-1)*32+t)) if 0<x<31 else 0
        j=1<<((x-9)*32+t) if 9<=x<=22 else 0
        terms.append((b,int(x==0),j,int(x<=8)))
    n=0
    for (u,f,a,h),(v,g,b,j) in combinations(terms,2):
        assert project(u^v,f^g)==(a^b,h^j)
        n+=1
    assert n==462241
    # All 448 contact coordinates and all 447 seed coordinates. Include the frame.
    # Each seed unit produces a single Toeplitz diagonal.
    for t in range(447):
        seed=1<<t
        for j in range(256):
            i=t-255+j
            assert mix(1<<(192+j),seed)==(1<<i if 0<=i<192 else 0)
    for seed in (0,1,(1<<447)-1,int('1010011'*63,2)):
        mask=int('110100'*160,2)
        for j in range(961):
            a=1<<j if j<960 else 0
            msg=send(a^mask,int(j==960),seed)
            assert len(msg)==193
            w,f=project(a,int(j==960))
            assert receive(mask,0,seed,msg)==(mix(w,seed),f)
    return {'endpoint_pairs':n,'seed_columns':447*256,'packet_checks':4*961,'toy_probability':small(),'exact_examples':examples()}

if __name__=='__main__':print(check())
