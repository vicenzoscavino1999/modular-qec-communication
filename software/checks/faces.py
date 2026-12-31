"""Coarse chains, projection and boundary demands in six domains."""
from itertools import product,combinations
from collections import Counter
from math import comb
from functools import reduce
from operator import xor

def parity_sum(xs):
    return reduce(xor,xs,0)

def ones(z):
    while z:
        j=z&-z
        yield j.bit_length()-1
        z-=j

def face(u):
    x,y,t=u
    return (x, (1 if y>0 else -1)*max(0,abs(y)-t),max(t-abs(y),0))

def axis(u):
    return (u[0],0,0)

def segment(u,v):
    return tuple(sorted((u,v)))

def edges_at(sites,w):
    pool=set()
    for q in sites:
        x,y,t=q
        for col in (x-1,x+1):
            if (col,y,t) in sites or col in [0,w+1]:pool.add(segment(q,(col,y,t)))
        if y>0:pool.add(segment(q,(x,y-1,t)))
        if y<0:pool.add(segment(q,(x,y+1,t)))
        if t>0:pool.add(segment(q,(x,y,t-1)))
    return sorted(pool)

def tog(xs):
    out=set()
    for e in xs:out.symmetric_difference_update([e])
    return out

def conf(w,links):
    syn=tog(x for e in links for x in e if 1<=x[0]<=w)
    return syn,sum(a[0]==0 for a,b in links)%2

def projection(f,links):
    return tog(segment(f(a),f(b)) for a,b in links if f(a)!=f(b))

def pieces(links,sites):
    remaining=set(links)
    while remaining:
        P={remaining.pop()}
        while True:
            inside=sites&{x for e in P for x in e}
            add={e for e in remaining if e[0] in inside or e[1] in inside}
            if not add:break
            P.update(add);remaining.difference_update(add)
        yield P

def lookup(sites,w):
    # Búsqueda en anchura por síndromes, un paso por arista. El primer
    # camino descubierto sigue el orden de las aristas para desempatar.
    from collections import deque
    edges=edges_at(sites,w)
    atoms=[frozenset(e)&sites for e in edges]
    start=frozenset()
    queue=deque([start]);lut={start:set()}
    while queue:
        before=queue.popleft()
        for edge,inc in zip(edges,atoms):
            new=before^inc
            if new in lut:continue
            lut[new]=lut[before]|{edge}
            queue.append(new)
    assert len(lut)==2**len(sites)
    return edges,lut

def one_face(w,ys,ts,cap=None):
    sites=set(product(range(1,w+1),ys,ts))
    edges,lut=lookup(sites,w)
    parent=3 if 0 not in ys and 0 not in ts else 2
    f=face if parent==3 else axis
    hit=Counter()
    outputs=Counter()
    den=0
    for wt in range(len(edges)+1 if cap is None else cap+1):
        for inputs in combinations(edges,wt):
            E=set(inputs)
            demand,bit=conf(w,E)
            C=lut[frozenset(demand&sites)]
            paid,ans=conf(w,C)
            diff=E^C
            keep=set();contact_only=set()
            for P in pieces(diff,sites):
                assert 2*len(P&E)>=len(P)
                boundary,par=conf(w,P)
                assert not (boundary&sites)
                near=any((1<=z[0]<=w and z not in sites) for e in P for z in e)
                if near:contact_only.update(P)
                if near or par:keep.update(P)
                if not near and par:assert len(P)>=w+1
            changed=projection(f,keep)
            assert conf(w,changed)==(demand^paid,bit^ans)
            assert len(changed)<=2*wt
            if conf(w,projection(f,contact_only))[1]!=bit^ans:hit['lost']+=1
            if parent==3 and conf(w,projection(lambda q:(q[0],q[1],0),keep))[0]!=demand^paid:
                hit['flatten']+=1
            hit['tested']+=1
            if cap is None:
                # Ley con tasa 1/13, en unidades de 13**(-|E|).
                mass=12**(len(edges)-wt)
                outputs[frozenset(changed)]+=mass
                den+=mass
    if cap is None:
        assert den==13**len(edges)
        pool=set().union(*outputs)
        single={e:sum(c for P,c in outputs.items() if e in P) for e in pool}
        for a,b in combinations(pool,2):
            both=sum(c for P,c in outputs.items() if a in P and b in P)
            hit['pairs']+=1
            if both*den!=single[a]*single[b]: hit['dependent']+=1
    return hit

def test_faces():
    hits=Counter()
    for sign in (-1,1):
        ys=(sign,2*sign)
        for y,t in [(ys,(1,)),((sign,),(1,2)),(ys,(0,))]:
            hits.update(one_face(2,y,t))
        hits.update(one_face(3,ys,(1,2),3))
    hits.update(one_face(2,(0,),(1,2)))
    assert hits==Counter(tested=90010,flatten=65191,lost=4717,pairs=273,dependent=259)
    print("Projection and dependence",dict(hits))

def full_graph():
    w=2
    layers=[(1,1),(-1,1),(0,1),(1,0),(-1,0),(0,0)]
    regions=[set(product(range(1,w+1),(y,),(t,))) for y,t in layers]
    loc=[lookup(reg,w) for reg in regions]
    edges=sum((z[0] for z in loc),[])
    sites=sorted(set().union(*regions))
    labels={q:1<<j for j,q in enumerate(sites)}
    L=1<<len(sites)
    assert len(edges)==len(set(edges))==32 and len(sites)==12
    # Codificación de polinomios: una cifra de 33 bits por grado, sin acarreo.
    b=len(edges)+1
    def observation(C):
        sy,bit=conf(w,C)
        return sum(labels[y] for y in sy)+L*bit
    dist=[0]*(2*L)
    dist[0]=1
    for e in edges:
        v=observation([e])
        dist=[z+(dist[i^v]<<b) for i,z in enumerate(dist)]
    assert sum(dist)==(1+(1<<b))**len(edges)
    error=0; checked=0; old={}; old_A={}
    for s in range(L):
        D={z for z in sites if labels[z]&s}
        def local(index,extras):
            part=regions[index]; needed=(D^extras)&part
            return loc[index][1][frozenset(needed)]
        def contacts(C,i):return conf(w,C)[0]&regions[i]
        def vote(i,C):
            return (sum(z[0]==1 for z in D&regions[i])
                   +sum(u[0]==1 and v[0]==2 for u,v in C))%2
        a=local(0,set());a_out=(contacts(a,2),vote(0,a))
        y=local(1,set())
        seam=local(2,a_out[0]^contacts(y,2))
        early=a_out[1]^vote(1,y)^vote(2,seam)
        pending=(contacts(seam,5),contacts(y,4),early)
        pr=frozenset(D & set.union(*regions[:3]))
        assert old.setdefault(pr,pending)==pending
        assert old_A.setdefault(frozenset(D&regions[0]),a_out)==a_out
        p=local(3,contacts(a,3));post=(contacts(p,5),vote(3,p))
        q=local(4,pending[1])
        middle=local(5,pending[0]^post[0]^contacts(q,5))
        ans=pending[2]^post[1]^vote(4,q)^vote(5,middle)
        assert observation(a|y|seam|p|q|middle)==s+ans*L
        error+=dist[s+(1-ans)*L]; checked+=1
    bywt=[error>>(b*j)&((1<<b)-1) for j in range(len(edges)+1)]
    assert len(old)==64 and len(old_A)==4
    assert all(0<=c<=comb(len(edges),j) for j,c in enumerate(bywt))
    assert bywt[:3]==[0,0,100] and sum(bywt)==(1<<(len(edges)-1))
    print("Six domains, syndromes and grouped histories",checked,1<<len(edges))
    print("Failures at weights 0 to 5",bywt[:6],"out of",[comb(len(edges),j) for j in range(6)])

if __name__=='__main__':
    if not __debug__:raise SystemExit("Run without -O")
    test_faces()
    full_graph()
