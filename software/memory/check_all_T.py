"""Full local matchings, a short seam message. Run with Python 3.12, -B.
Only reads the adjacent Nature Physics circuit verifier. No Monte Carlo.
Use --quick to skip the exact regeneration of the mixed-path coefficient.
"""
import argparse
import hashlib
import itertools
import sys
from collections import Counter, defaultdict, deque
from fractions import Fraction as Q
from math import comb
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O so all checks are enabled.")
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parent.parent
source = root / "modular_qec" / "verify_circuit_area.py"
assert hashlib.sha256(source.read_bytes()).hexdigest() == (
    "110803dbb1d9a3dafcd8cbfa093b3c2f224e681f4094040b81585f1f0f6cf6c5")
sys.path.insert(0, str(source.parent))
import verify_circuit_area as c

def certificate():
    rb, rl, g, v, w = Q(1,1000), Q(1,100), Q(1001,1000), Q(11,5), Q(17)
    blocks = {j:c.labelled_blocks(j) for j in range(1,5)}
    ends = c.end_series(blocks, rb, v, w, g)
    # Count in both orientations, allowing a further factor two for the halves.
    pure = 2*3/v**3
    far = 2/v**2/(1-1/(g*v))
    assert pure+far < 2
    assert v>2 and (1+Q(1,3))/v < 1
    terminals = {j:{s:c.labelled_blocks(j,s) for s in (1,-1)} for j in (3,4,5)}
    short = {(r,s):c.short_physical(r,s) for r,s in itertools.product(range(7),range(3)) if r or s}
    medium = c.midpoint_returns(terminals)
    medium.update(c.medium_returns(blocks,terminals[5],terminal_length=5))
    tail, block = c.long_returns(blocks,terminals[5],rb,v,w,g,terminal_length=5)
    tables = c.seam_jump_tables(rb,rl,v,g,medium,short)
    contraction, core = c.seam_certificate(tables,tail,v,g,remember_port=True)
    assert block < Q(866,1000) and tail < Q(373,100000) and contraction < Q(996,1000)
    direct = 1+6*g/v+6*g*v*(rl+Q(68,15)*rb)
    mixed = core*(direct+2*ends)**2
    bound = c.ceil_int(mixed + 2*ends)
    assert bound == c.crossing_prefactor(blocks,rb,rl,v,w,g,core)
    assert bound <= 11_000_000
    print("No-port multiplier/H <=",pure+far,"< 2")
    for name,x in [('block',block),('tail',tail),('contraction',contraction),
                   ('H',ends),('J',direct),('U',core),('mixed',mixed)]:
        print(name,'<=',c.bound_decimal(x,upper=True))
    print('Combined prefactor rounded up:',bound,flush=True)

def window(full, narrow):
    """Use the paper's bit encoder and receiver, changing only the two local matchings."""
    import copy
    st = copy.copy(narrow)
    st.local = {0:narrow.local[0], 1:full.local[1], -1:full.local[-1]}
    return st

def check_cut(m, signatures, raw, edges, count):
    """Each physical row complement flips the label but preserves the old packet inputs."""
    receiver = sum(1<<r for r,a in enumerate(m.rec_owners) if not a)
    k = m.n//2
    for t in range(m.T):
        for y in range(k+1,m.n):
            bits = delta = 0
            for L in range(1,m.n+1):
                j = m.idles[t,m.data['h',L-1,y]]
                delta ^= c.effect(signatures[j],'X')
                bits ^= c.effect(raw[j],'X')
                assert not bits & receiver
                assert delta & m.flag
                defects = [m.xy[i] for i in c.bits(delta & (m.flag-1))]
                assert defects == ([(L,y,t)] if L<m.n else [])
                assert c.xor(m.rec_masks[i] for i in c.bits(bits))==delta
                count['row complements'] += 1

def raw_test(m,edges,responses,protocols,count):
    """Reference stabilizer record plus propagated changes. No logical error rates sampled."""
    k = m.n//2
    raw = m.responses([1<<i for i in range(len(m.rec_owners))])
    check_cut(m,responses,raw,edges,count)
    ref = sum(1<<int(i) for i,b in enumerate(m.circuit(False).reference_sample()) if b)
    # One physical witness for each distinct nonzero graph signature.
    records = {0:ref}
    for j,o in enumerate(m.ops):
        for p in c.paulis(o):
            d = c.effect(responses[j],p)
            if d not in records:
                records[d] = ref ^ c.effect(raw[j],p)
    assert len(records)==len(edges)+1
    for d,word in records.items():
        a,b = local_records(m,word)
        assert a^b=={m.xy[i] for i in c.bits(d & (m.flag-1))}
        for st in protocols:
            # Repartitioning an arbitrary mask on the shared detectors cannot affect decoding.
            packet=st.send(a)
            assert packet[0]==(st.L-1)*(m.T+1)+1
            decision=st.receive(b,packet)
            mask=set(st.ports)
            assert decision==st.receive(b^mask,st.send(a^mask))
            A,B,S=parts(st,a^b)
            assert decision==c.left(A^B^S)
            E={c.endpoints(m,d)} if d else set()
            assert c.left(E)==bool(d&m.flag)
            check_residual(m,st,E,A,B,S,count)
            count['raw packet checks']+=1

def local_records(m,word):
    out=[]
    for a in (1,0):
        p=c.xor(m.rec_masks[i] for i in c.bits(word) if m.rec_owners[i]==a)
        out.append({m.xy[i] for i in c.bits(p&(m.flag-1))})
    return out

def parts(st,odd):
    A=st.local[1].solve(odd)
    B=st.local[-1].solve(odd)
    S=st.local[0].solve(odd^c.boundary(A)^c.boundary(B))
    return A,B,S

def check_residual(m,st,E,A,B,S,count):
    k,L,n=st.k,st.L,m.n
    D=E^A^B^S
    def sink(v):
        return v[0]==n or (v[1]==k and v[0]>=L)
    assert all(v[0]==0 or sink(v) for v in c.boundary(D))
    if not c.left(D):
        return
    # Multi-source path, terminating at the first unreported seam or right side.
    adj=defaultdict(list)
    for a,b in sorted(D):
        adj[a].append(b)
        adj[b].append(a)
    pred={v:None for v in adj if v[0]==0}
    q=deque(pred)
    while q:
        u=q.popleft()
        if sink(u):
            break
        for v in adj[u]:
            if v not in pred:
                pred[v]=u
                q.append(v)
    else:
        raise AssertionError('No crossing')
    route=[]
    while u is not None:
        route.append(u)
        u=pred[u]
    verify_path(m,st,list(reversed(route)),E,A,B,S,count)

def verify_path(m,st,route,E,A,B,S,count):
    k,L,n=st.k,st.L,m.n
    assert route[0][0]==0 and route[-1][0]>=L and len(route)==len(set(route))
    assert all(0<x<n and (y!=k or x<L) for x,y,t in route[1:-1])
    steps=[tuple(sorted(pair)) for pair in zip(route,route[1:])]
    assert set(steps)<=E^A^B^S
    plane={e for e in steps if e[0][1]==e[1][1]==k}
    ports=[i for i,v in enumerate(route) if v in st.ports]
    if not ports:
        assert not plane and 2*len(E.intersection(steps))>=len(steps)
        count['pure to right' if route[-1][0]==n else 'pure to omitted']+=1
        return
    count['mixed or seam']+=1
    if route[-1][0]>L and route[-1][0]!=n:
        count['mixed beyond L']+=1
    cuts=[0,*ports,len(steps)]
    span=cost=0
    for i,j in zip(cuts,cuts[1:]):
        segment=set(steps[i:j])
        if segment&plane:
            assert j==i+1
            span+=1
            continue
        assert 2*len(E&segment)>=j-i
        x,_,t=route[i]
        X,_,T=route[j]
        # Repair at the truncated seam only. The last physical edge can be far away.
        r=X if i==0 else (L-x if j==len(steps) else c.seam_distance(X-x,T-t))
        assert 0<=r<=j-i
        cost+=r
        span+=j-i if i==0 or j==len(steps) else r
    assert span>=L and len(S&plane)-len(E&plane)<=cost
    assert (S&plane)^(E&plane)==plane

def graph_exhaustive(count):
    # n=3, T=1. One canonical graph chain for every (full syndrome, frame).
    m=c.Memory(3,1)
    _,edges,_,_=c.inspect(m)
    full=c.Strip(m,edges,3)
    generators=[]
    for x,y,t in m.xy:
        generators.append({((i,y,t),(i+1,y,t)) for i in range(x)})
    generators.append({((i,0,0),(i+1,0,0)) for i in range(3)})
    assert all(g<=edges.keys() for g in generators)
    for L in (2,3):
        st=window(full,c.Strip(m,edges,L))
        seen=set()
        for mask in range(1<<len(generators)):
            E=set()
            for j in c.bits(mask):
                E^=generators[j]
            odd=c.boundary(E)
            real=frozenset(v for v in odd if 0<v[0]<m.n)
            seen.add((real,c.left(E)))
            A,B,S=parts(st,real)
            check_residual(m,st,E,A,B,S,count)
            count['syndrome/frame/width checks']+=1
        assert len(seen)==2**(len(m.xy)+1)

def paths(count):
    m=c.Memory(7,2)
    _,edges,_,_=c.inspect(m)
    st=window(c.Strip(m,edges,7),c.Strip(m,edges,3))
    k,t=3,2
    routes=[
        [(x,k+1,t) for x in range(6)]+[(5,k,t)],
        [(0,k,t),(1,k,t)]+[(x,k+1,t) for x in range(1,6)]+[(5,k,t)],
        [(x,k-1,t) for x in range(8)],
        [(0,k,t),(1,k,t)]+[(x,k-1,t) for x in range(1,8)],
        [(x,k,t) for x in range(4)],
        [(0,k,t),(1,k,t),(1,k+1,t),(1,k+2,t),(2,k+2,t),
         (3,k+2,t),(4,k+2,t),(4,k+1,t),(3,k+1,t),(2,k+1,t),(2,k,t),(3,k,t)]
    ]
    for route in routes:
        ordered=[tuple(sorted(pair)) for pair in zip(route,route[1:])]
        assert set(ordered)<=edges.keys()
        hits=0
        for mask in range(1<<len(ordered)):
            E={ordered[j] for j in c.bits(mask)}
            A,B,S=parts(st,c.boundary(E))
            check_residual(m,st,E,A,B,S,count)
            count['route subset checks']+=1
            if set(ordered)<=E^A^B^S:
                verify_path(m,st,route,E,A,B,S,count)
                hits+=1
        assert hits>0

def contrast():
    m=c.Memory(9,2)
    _,edges,_,_=c.inspect(m)
    old=c.Strip(m,edges,3)
    new=window(c.Strip(m,edges,9),old)
    # A three-edge prefix of the top row is invisible to the width-three decoder.
    # The X faults appear after the last data idles. Both circuits use input zero.
    def reference(faults):
        return sum(1<<i for i,b in enumerate(m.circuit(False,faults).reference_sample()) if b)
    clean=reference({})
    noisy=reference({m.idles[1,m.data['h',x,8]]:'X' for x in range(3)})
    a0,b0=local_records(m,clean)
    a,b=local_records(m,noisy)
    assert a^a0=={(3,8,1)} and b==b0
    assert not any(not m.rec_owners[i] for i in c.bits(clean^noisy))
    assert c.xor(m.rec_masks[i] for i in c.bits(noisy)) & m.flag
    assert old.send(a0)==old.send(a)
    assert old.send(a)[0]==new.send(a)[0]==7
    assert old.receive(b,old.send(a))==0 and new.receive(b,new.send(a))==1
    print("n=9, T=2, L=3, same 7 bits: old 0, new 1, true 1")

def orbit_cost(n,p):
    return sum(Q(comb(n,j))*p**j*(1-p)**(n-j) for j in range(n//2+1,n+1)) + (
        Q(comb(n,n//2),2)*(p*(1-p))**(n//2) if n%2==0 else 0)

def posterior_test():
    for p in (Q(1,2998),Q(1,5),Q(2,5)):
        for n in range(1,11):
            # Each unordered pair is indexed by the vector whose first bit is 0.
            bias=err=mismatch=0
            for i in range(1<<(n-1)):
                j=i.bit_count()
                a=p**j*(1-p)**(n-j)
                b=p**(n-j)*(1-p)**j
                bias+=abs(a-b)
                err+=min(a,b)
                mismatch+=2*a*b/(a+b)
            assert orbit_cost(n,p)==err and 1-2*err==bias and mismatch<=2*err
            assert err>=p**n
    print("Exact complement-pair and posterior-resampling identities: 30 cases")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--quick',action='store_true')
    args=parser.parse_args()
    count=Counter()
    for n,T in itertools.product((3,5,7),(1,2,3)):
        m=c.Memory(n,T)
        _,edges,responses,_=c.inspect(m)
        full=c.Strip(m,edges,n)
        c.check_free_representatives(full)
        protocols=[window(full,c.Strip(m,edges,L)) for L in range(2,n+1)]
        raw_test(m,edges,responses,protocols,count)
    graph_exhaustive(count)
    paths(count)
    for key,value in sorted(count.items()):
        print(key,value)
    assert all(count[t] for t in ('mixed beyond L','pure to omitted','pure to right'))
    contrast()
    posterior_test()
    if not args.quick:
        certificate()
    print("PASS", "quick" if args.quick else "complete")

if __name__=="__main__":
    main()
