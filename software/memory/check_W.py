"""Deterministic tests for the two-width theorem. Python -B check_W.py."""
from collections import Counter,defaultdict,deque
from fractions import Fraction as F
from itertools import product
from math import prod
from check_all_T import c,window,parts,verify_path,local_records,certificate
import argparse
if not __debug__:raise RuntimeError("Assertions required")

def constants():
    # Outward rounding in the full certificate from check_all_T.
    v=F(11,5);g=F(1001,1000)
    H=F(21130130008,10**9)
    M=F(10518196148968684,10**9)
    far=2*H/v**2/(1-1/(g*v))
    assert far<H and 2*H<43 and M+far<10_520_000
    assert 10_520_000<=F(96,100)*11_000_000 and 43<=F(4,100)*11_000_000
    print("Omitted seam prefactor <=",float(far),"two constants",10520000,43)

def leaf_check(cnt):
    # All partial assignments including missing, nonconsecutive coordinates.
    # A leaf under fixed exterior information is one such cylinder.
    for n,m in [(3,3),(5,2)]:
        for p in (F(1,2998),F(1,5),F(2,5)):
            d=p/(1-p)
            f=lambda a:(1-d**a)/(1+d**a)
            cells=[]
            for leaf in product((-1,0,1),repeat=n-1):
                masses=[0,0]
                u=leaf.index(-1)+1 if -1 in leaf else n
                q=n-1-leaf.count(-1)
                for x in range(1<<n):
                    if all(z in (-1,((x>>i)^(x>>(i+1)))&1) for i,z in enumerate(leaf)):
                        a=x.bit_count()
                        masses[x&1]+=p.numerator**a*(p.denominator-p.numerator)**(n-a)
                        y=x^((1<<u)-1)
                        assert all(z in (-1,((y>>i)^(y>>(i+1)))&1) for i,z in enumerate(leaf))
                        assert (x^y)&1
                assert sum(masses)>0
                cells.append((u,q,F(abs(masses[0]-masses[1]),sum(masses))))
            for z in product(cells,repeat=m):
                w,q,bias=zip(*z)
                a,r=divmod(sum(q),m)
                assert prod(bias)<=prod(map(f,w))<=f(a+1)**(m-r)*f(a+2)**r
                cnt['leaf cylinders']+=1

def raw_prefix(m,signatures,cnt):
    n,k=m.n,m.n//2
    raw=m.responses([1<<i for i in range(len(m.rec_owners))])
    central=sum(1<<m.final[q] for q in m.row)
    faces={u:c.xor(1<<m.final[m.data[e]] for e in edges if e in m.data) for u,edges in m.faces.items()}
    for y in range(n):
        if y==k: continue
        side=int(y>k)
        row=sum(1<<m.final[m.data['h',x,y]] for x in range(n))
        # A whole row is the hidden input translation times the faces between rows.
        assert row==central^c.xor(faces[x,z] for x in range(n) for z in range(min(k,y),max(k,y)))
        assert c.xor(m.rec_masks[r] for r in c.bits(row))==m.flag
        for t in range(m.T):
            changed=delta=0
            for w in range(1,n+1):
                j=m.idles[t,m.data['h',w-1,y]]
                changed^=c.effect(raw[j],'X')
                delta^=c.effect(signatures[j],'X')
                star=0 if w==n else sum(1<<m.meas[z,'Z',w,y][0] for z in range(t,m.T))
                suffix=sum(1<<m.final[m.data['h',x,y]] for x in range(w,n))
                assert changed^row==star^suffix
                assert all(m.rec_owners[r]==side for r in c.bits(changed|row))
                expected=m.flag|(1<<m.xy.index((w,y,t)) if w<n else 0)
                assert delta==expected==c.xor(m.rec_masks[r] for r in c.bits(changed))
                cnt['row transformations']+=1

def witness(m,strip,W,E,A,B,S,cnt):
    k=m.n//2;L=strip.L
    D=E^A^B^S
    sink=lambda v:v[0]==W or (v[1]==k and v[0]>=L)
    assert all(v[0]==0 or sink(v) for v in c.boundary(D))
    if not c.left(D):return
    adj=defaultdict(list)
    for a,b in sorted(D):
        adj[a].append(b);adj[b].append(a)
    par={v:None for v in adj if v[0]==0}
    q=deque(par)
    while q:
        v=q.popleft()
        if sink(v):break
        for u in adj[v]:
            if u not in par:par[u]=v;q.append(u)
    else:raise AssertionError('unmatched left end')
    path=[]
    while v is not None:path.append(v);v=par[v]
    path.reverse()
    assert all(0<u[0]<W and not sink(u) for u in path[1:-1])
    verify_path(m,strip,path,E,A,B,S,Counter())
    tag='port' if any(u in strip.ports for u in path) else 'no port'
    target='real' if W==m.n and path[-1][0]==W else 'cut' if path[-1][0]==W else 'omission'
    cnt[tag+' -> '+target]+=1

def tests(cnt):
    for n,T in product((3,5,7),(1,2,3)):
        m=c.Memory(n,T)
        _,edges,signatures,_=c.inspect(m)
        raw_prefix(m,signatures,cnt)
        raw=m.responses([1<<i for i in range(len(m.rec_owners))])
        ref=sum(1<<i for i,b in enumerate(m.circuit(False).reference_sample()) if b)
        words={0:ref}
        for j,o in enumerate(m.ops):
            for pauli in c.paulis(o):
                d=c.effect(signatures[j],pauli)
                if d not in words:words[d]=ref^c.effect(raw[j],pauli)
        assert len(words)==len(edges)+1
        # Raw access: retain only the Z ancillas and data strictly inside the band.
        by_raw={m.final[q]:i for (_,i,_),q in m.data.items()}
        by_raw.update({r:x for (_,pa,x,_),rr in m.meas.items() if pa=='Z' for r in rr})
        assert all(r in by_raw and by_raw[r]<=x for (x,y,t),rr in zip(m.xy,m.checks) for r in rr)
        strips={i:c.Strip(m,edges,i) for i in range(2,n+1)}
        for s in strips.values():c.check_free_representatives(s)
        for W,wide in strips.items():
            band=sum(1<<r for r,x in by_raw.items() if x<W)
            for L in range(2,W+1):
                s=window(wide,strips[L])
                allowed=[set(wide.local[side].vertices)|set(s.ports) for side in (1,-1)]
                assert all(len(r)==((n//2)*(W-1)+L-1)*(T+1) for r in allowed)
                for d,word in words.items():
                    u,v=local_records(m,word)
                    u0,v0=local_records(m,word&band)
                    assert u0&allowed[0]==u&allowed[0] and v0&allowed[1]==v&allowed[1]
                    cnt['cropped raw cases']+=1
                    msg=s.send(u&allowed[0])
                    assert msg==s.send(u) and msg[0]==(L-1)*(T+1)+1
                    pred=s.receive(v&allowed[1],msg)
                    assert pred==s.receive(v,msg)
                    E=({c.endpoints(m,d)} if d else set()) & wide.edges
                    assert c.left(E)==bool(d&m.flag)
                    A,B,S=parts(s,u^v)
                    assert pred==c.left(A^B^S)
                    witness(m,s,W,E,A,B,S,cnt)
                    cnt['packet cases']+=1
                if n==3 and T==1:
                    basis=[{((i,y,t),(i+1,y,t)) for i in range(x)} for x,y,t in m.xy]
                    basis.append({((i,0,0),(i+1,0,0)) for i in range(n)})
                    seen=set()
                    for j in range(1<<len(basis)):
                        E=set()
                        for i in c.bits(j):E^=basis[i]
                        seen.add((frozenset(v for v in c.boundary(E) if 0<v[0]<n),c.left(E)))
                        reduced=E&wide.edges
                        assert c.left(reduced)==c.left(E)
                        witness(m,s,W,reduced,*parts(s,c.boundary(E)),cnt)
                        cnt['syndrome frame cases']+=1
                    assert len(seen)==1<<len(basis)

def routes(cnt):
    n=7;L=3;T=2;k=n//2
    m=c.Memory(n,T)
    _,edges,_,_=c.inspect(m)
    for W in (4,5,6,7):
        a=c.Strip(m,edges,W)
        s=window(a,c.Strip(m,edges,L))
        for mixed,h in product((False,True),(L,W-1,W)):
            begin=([(0,k,T),(1,k,T)] if mixed else [])
            path=begin+[(x,k+1,T) for x in range(int(mixed),h+1)]+([(h,k,T)] if h<W else [])
            seq=[tuple(sorted(edge)) for edge in zip(path,path[1:])]
            assert set(seq)<=a.edges
            for j in range(1<<len(seq)):
                E={seq[i] for i in c.bits(j)}
                witness(m,s,W,E,*parts(s,c.boundary(E)),cnt)
                cnt['synthetic paths']+=1
    for kind in ('port','no port'):
        for target in ('real','cut','omission'):assert cnt[kind+' -> '+target]>0

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--quick',action='store_true')
    cnt=Counter()
    constants();leaf_check(cnt);tests(cnt);routes(cnt)
    print(dict(cnt),flush=True)
    if not ap.parse_args().quick:certificate()
    print('PASS')
