"""Window repair, neutral components, selection and partial blocks."""
from itertools import product,combinations
from collections import Counter

def graph(w,h):
    V=set(product(range(w),range(h)))
    E=[]
    for x,y in sorted(V):
        if x==0:E.append(((x,y),(-1,y)))
        E.append(((x,y),(x+1,y)))
        E.append(((x,y),(x,y-1)))
    return V,E

def bits(x):
    while x:
        low=x&-x
        yield low.bit_length()-1
        x-=low

def parity_sum(v):
    ans=0
    for z in v:ans^=z
    return ans

def win_control():
    V,E=graph(3,2)
    idx={v:1<<i for i,v in enumerate(sorted(V))}
    full=63
    ve=[idx[u]|idx.get(v,0) for u,v in E]
    def arrays(win):
        m=sum(idx[z] for z in win)
        use=sum(1<<i for i,x in enumerate(ve) if x&m)
        cut=sum(1<<i for i in bits(use) if ve[i]&(full^m))
        adj=[]
        for e,x in enumerate(ve):
            adj.append(sum(1<<i for i in bits(use) if x&ve[i]&m))
        return m,use,cut,adj
    def parts(x,adj):
        while x:
            frontier=x&-x; block=0
            while frontier:
                block|=frontier;x^=frontier
                near=0
                for e in bits(frontier):near|=adj[e]
                frontier=near&x
            yield block
    def minimum(m,use,reverse=False):
        # Programación dinámica con desempate aditivo. Mismo orden global
        # en todas las ventanas, más un control que invierte las prioridades.
        dp={0:0}
        def key(z):return z.bit_count(),(-z if reverse else z)
        for i in bits(use):
            nex=dp.copy()
            for s,mask in dp.items():
                dest=s^(ve[i]&m)
                y=mask|1<<i
                if dest not in nex or key(y)<key(nex[dest]):nex[dest]=y
            dp=nex
        assert len(dp)==2**m.bit_count()
        return dp
    m0,all_e,_,a0=arrays(V)
    ref=minimum(m0,all_e)
    counts=Counter()
    for u,v in combinations(range(4),2):
        for h,k in combinations(range(3),2):
            win=set(product(range(u,v),range(h,k)))
            if win==V:continue
            m,use,cut,adj=arrays(win)
            good=minimum(m,use)
            bad=minimum(m,use,True)
            for s,ideal in ref.items():
                diff=(ideal&use)^good[s&m]
                for block in parts(diff,adj):
                    assert block&cut
                    counts['tocan_corte']+=1
                other=(ideal&use)^bad[s&m]
                counts['sin_corte_al_invertir']+=sum(not (comp&cut) for comp in parts(other,adj))
            for t in range(1<<len(E)):
                counts['pares']+=1
                sy=parity_sum(ve[i] for i in bits(t))
                loc=good[sy&m]
                assert all(2*(seg&t).bit_count()>=seg.bit_count() for seg in parts(loc|(t&use),adj))
                occ=t^ref[sy];fine=loc^(t&use)
                if fine==(occ&use):continue
                union=0
                for comp in (*parts(occ,a0),*parts(fine,adj)):
                    assert 2*(comp&t).bit_count()>=comp.bit_count()
                    if comp&(fine^(occ&use)):union|=comp
                assert not ((fine^(occ&use))&~union)
                assert 4*(union&t).bit_count()>=union.bit_count()
                counts['diferencias']+=1
    assert counts==Counter(sin_corte_al_invertir=37,tocan_corte=394,pares=278528,diferencias=100096)
    print("Window minima",dict(counts))

def null_components():
    V,E=graph(3,3)
    L={i for i,e in enumerate(E) if e[1][0]<0}
    seams={i for i,e in enumerate(E) if e[1][1]<0}
    corr=lost=trials=0
    for j in range(7):
        for indices in combinations(range(len(E)),j):
            trials+=1
            rem=set(indices)
            while rem:
                piece={rem.pop()}
                while True:
                    vs={v for i in piece for v in E[i] if v in V}
                    add={i for i in rem if not vs.isdisjoint(E[i])}
                    if not add: break
                    rem-=add;piece|=add
                if any(sum(v in E[i] for i in piece)%2 for v in vs):continue
                # R=2. Las costas exteriores distan dos.
                if any(max(p)-min(p)>=2 for p in zip(*vs)):continue
                if all(y>0 for x,y in vs):
                    assert not (piece&seams) and len(piece&L)%2==0
                    corr+=1
                elif len(piece&L)%2:lost+=1
    assert (trials,corr,lost)==(82160,1310,4309)
    print("Differences, neutral pieces and losses without a contact mark",trials,corr,lost)

def isolate():
    # Todos los pares (lista, posición) para un ejemplo explícito modular.
    maps=[[(a+b*j)%5+5*j for j in range(4)] for a,b in product(range(5),repeat=2)]
    phases=Counter()
    def packet(i):
        val=i+1
        for k in maps[i]:val=val*32+k
        return val
    def recover(i):
        dest=[]
        for _ in range(4):
            dest.append(i%32)
            i//=32
        return i-1,dest
    for s in range(1,6):
        for S in combinations(range(25),s):
            ct=[0]*20;val=[0]*20
            for i in S:
                for k in maps[i]:
                    ct[k]+=1
                    val[k]^=packet(i)
            out=[]
            while any(ct):
                batch=sorted((recover(val[k]) for k in range(20) if ct[k]==1))
                remove=[]
                prev=None
                for i,dest in batch:
                    if prev==i:continue
                    prev=i;out.append(i)
                    for k in dest:remove.append((k,packet(i)))
                assert 2*len(remove)>=sum(ct) and remove
                for k,p in sorted(remove):
                    ct[k]-=1;val[k]^=p
                phases['rondas']+=1
                if any(ct):phases['no_inmediatos']+=1
            assert sorted(out)==list(S) and not any(val)
            phases['soportes']+=1
    assert phases['no_inmediatos']==6000 and phases['soportes']==68405
    for S in combinations(range(25),6):
        c=Counter(k for i in S for k in maps[i])
        if sum(any(c[k]==1 for k in maps[i]) for i in S)<3:break
    else:raise AssertionError
    print("Selector",dict(phases),"negative control above the quota",S)

def scale():
    B=10**8
    assert B>10*256*28*11**3
    assert 2*B**3*1025**3 < 2**128
    assert 2*24*4<512
    assert 4*(512+3)<B
    # Probar que en ventanas parciales un bloque no toca dos cortes elegidos.
    count=0
    for R in range(2,28):
        for w in range(R+1,13*R+1):
            pos=range(R,w,R)
            assert len({(x-1)//R for x in pos})==len(pos)
            count+=1
    print("Partial block alignment",count)
if __name__=='__main__':
    if not __debug__:raise SystemExit("Run without -O")
    win_control()
    null_components()
    isolate()
    scale()
