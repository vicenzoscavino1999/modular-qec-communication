"""Independent interval, posterior and tie checks."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from math import comb


def cycle(c):
    # Two groups of four and five planes. K=2, w=4, cuts at 0,5,10.
    n,T=17,8
    m=c.Memory(n,T)
    k,x,t=n//2,5,3
    resp=m.responses(m.rec_masks)
    loc={op.rec:i for i,op in enumerate(m.ops) if op.gate=='M'}
    used=set()
    count=0
    for y in range(n):
        if y==k:
            continue
        sites=[m.idles[s,m.data['h',x,y]] for s in (t,t+1)]
        sites += [loc[m.meas[t,'Z',u,y][0]] for u in (x,x+1)]
        assert not used.intersection(sites)
        used.update(sites)
        single=[c.effect(resp[i],'X') for i in sites]
        assert all(single) and c.xor(single)==0
        E={c.endpoints(m,w) for w in single}
        assert len(E)==4 and not c.boundary(E) and not c.left(E)
        assert all(Y==y for e in E for _,Y,_ in e)
        P=c.projected(E,k)
        assert not c.boundary(P) and not c.left(P)
        # The projection toggles both cut bits and both temporal edges.
        assert P=={((x,k,s),(x+1,k,s)) for s in (t,t+1)} | {
            ((u,k,t),(u,k,t+1)) for u in (x,x+1)}
        count+=1
    assert count==16
    # A target reset flip is equivalent to IX after the link.
    total=0
    for i in range(n):
        anc=tuple(m.qid['X',i,k-1,j] for j in (0,1))
        for j,o in enumerate(m.ops):
            if o.noise=='link' and o.qs==anc:
                assert m.ops[j-2].gate=='R' and m.ops[j-2].qs==(anc[1],)
                assert c.effect(resp[j-2],'X')==c.effect(resp[j],'IX')
                total+=1
    assert total==n*T
    print('Physical four-edge cycles with identical projection:',count,'reset/link pairs:',total)


def grouping():
    # Two rows with four horizontal edges each and distinct free ends.
    J=4
    ends=[(i,i+1) for i in range(4)]+[(i,i+1) for i in range(5,9)]+[(i,5+i) for i in (1,2,3)]
    def bitset(S):
        return sum(1<<x for x in S)
    L=bitset([0,4])
    vertical=bitset(range(8,11))
    free=bitset([0,4,5,9])
    def boundary(a):
        b=0
        for i,(x,y) in enumerate(ends):
            if a>>i&1:
                b ^= (1<<x)^(1<<y)
        return b&~free
    def parity(a):
        return (a&L).bit_count()%2
    def simple(a):
        if a==0:
            return False
        nbr=defaultdict(list)
        for i,(x,y) in enumerate(ends):
            if a>>i&1:
                nbr[x].append(y)
                nbr[y].append(x)
        if max(map(len,nbr.values()))>2:
            return False
        seen=set()
        todo=[next(iter(nbr))]
        while todo:
            x=todo.pop()
            if x not in seen:
                seen.add(x)
                todo.extend(nbr[x])
        return len(seen)==len(nbr)
    cosets=defaultdict(list)
    for x in range(1<<len(ends)):
        cosets[boundary(x)].append(x)
    zero=cosets[0]
    assert len(zero)==32 and len(cosets)==64
    paths=[s for s in zero if simple(s)]
    sub={z:[s for s in paths if z&s==s] for z in zero}
    for z in zero:
        assert all(any(s>>i&1 for s in sub[z]) for i in range(len(ends)) if z>>i&1)
        if parity(z):
            assert any(parity(s) for s in sub[z])
    runs=ends_bad=ties=0
    for D in (2,3,9):
        for mask in range(256):
            strong=vertical|mask
            w=[i.bit_count()+(D-1)*(i&strong).bit_count() for i in range(1<<len(ends))]
            for group in cosets.values():
                best=min(w[i] for i in group)
                opt=[i for i in group if w[i]==best]
                ties+=int(len(opt)>1)
                for C in opt:  # all ties, including unreachable states
                    ask=C&~strong
                    for res in zero:
                        E=C^res
                        runs+=1
                        if not ask and parity(res):
                            ends_bad+=1
                        for P in sub[res]:
                            j=P.bit_count()
                            assert w[P&C]<=w[P&E] and j<=(D+1)*(P&E).bit_count()
                            if not ask and parity(P):
                                u=(P&~strong).bit_count()
                                h=(P&E&strong).bit_count()
                                f=(P&C&strong).bit_count()
                                assert j==u+h+f and j>=J and D*f<=u+D*h
                                assert (D+1)*(u+2*h)>=D*j
    assert (runs,ties,ends_bad)==(2029312,11138,207984)
    print('Grid states incl. all minimizers:',runs,'tie classes:',ties,'odd terminal residuals:',ends_bad)


def affine():
    # All constraint matrices on four bits up to row equivalence.
    spaces={frozenset({0})}
    for x in range(1,16):
        spaces |= {R|frozenset(a^x for a in R) for R in spaces}
    assert len(spaces)==67
    # p=1/5, r=1/12, theta=7/25. The posterior flags given N=0,1
    # have rates 7/40 and 7/10. One-way uses the marginal 7/25.
    flips=[(h,(3 if h&1 else 0)^(12 if h&2 else 0),
            (1 if h&1 else 3)*(2 if h&2 else 3)) for h in range(4)]
    def minority(d,a,b):
        # Repetitions of a bit with unnormalized masses a,b
        return sum(comb(d,i)*min(a*11**(d-i),b*11**i) for i in range(d+1))
    def prob_flags(f,N):
        if N==-1:
            return 7**f.bit_count()*18**(4-f.bit_count())
        out=1
        for i in range(4):
            u=28 if (N>>i)&1 else 7
            out*=u if (f>>i)&1 else 40-u
        return out
    def tail(rank,j,numer,den):
        if not rank:
            return Q(0)
        k=rank+j-1
        return Q(sum(comb(k,i)*numer**i*(den-numer)**(k-i) for i in range(rank)),den**k)
    weights={N:[prob_flags(f,N) for f in range(16)] for N in range(-1,16)}
    tails={(rank,j,N):tail(rank,j,7,25 if N==-1 else 40)
           for rank in range(5) for j in range(1,5) for N in range(-1,16)}
    post=counts=0
    for R in spaces:
        rank=len(R).bit_length()-1
        kernel=[u for u in range(16) if not any((a&u).bit_count()%2 for a in R)]
        assert len(kernel)*len(R)==16
        ds=[]
        for f in range(16):
            # A surviving coordinate occurs in a constraint avoiding all flags.
            S=0
            for a in R:
                if not a&f:
                    S|=a
            assert not S&f
            ds.append(S.bit_count())
            # One cell per space, since translating U translates V as well.
            # Reveal W=(H^rep xor N) on the surviving columns.
            # Sum joint masses before normalizing.
            masses=defaultdict(lambda:[0,0])
            for h,hh,prior in flips:
                for N in range(16):
                    weight=prior*11**(4-f.bit_count()-(N&~f).bit_count())
                    W=(hh^N)&S
                    for U in kernel:
                        masses[U^N^hh,W][h.bit_count()%2]+=weight
            for (V,W),m in masses.items():
                # The posterior after revealing W factors by row.
                prediction=[0,0]
                for h,hh,prior in flips:
                    prediction[h.bit_count()%2]+=prior*11**(S.bit_count()-((hh^W)&S).bit_count())
                assert m[0]*prediction[1]==m[1]*prediction[0]
                post+=1
            d1,d2=(S&3).bit_count(),(S&12).bit_count()
            p1=Q(minority(d1,3,1),4*12**d1)
            p2=Q(minority(d2,3,2),5*12**d2)
            err=sum(min(m) for m in masses.values())
            total=sum(sum(m) for m in masses.values())
            assert Q(err,total)==p1+p2-2*p1*p2
        for N in range(-1,16):
            den=sum(weights[N])
            for j in range(1,5):
                assert Q(sum(w for w,d in zip(weights[N],ds) if d>=j),den)<=tails[rank,j,N]
                counts+=1
    assert (post,counts)==(22352,4556)
    print('Distinct row spaces:',len(spaces),'flag cases:',len(spaces)*16,
          'conditional parity laws:',post,'tails:',counts)
    # Two bits identify a cell in the partition 0**, 10*, 110, 111.
    # Maximum rank 3. The number of cells bounds the tail under uniform U.
    assert sum(Q(1,2**k) for k in (1,2,3,3))==1
    # Counterexample with only marginal uniformity of U. Revealing the row
    # differences cancels most of the mask without revealing the first bit.
    for U in range(16):
        for _,hh,_ in flips:
            for N in range(16):
                V=U^hh^N
                base=(3 if U&1 else 0)^(12 if U&4 else 0)
                public=U^base
                assert V^public==base^hh^N
    print('Side-information identity: OK')


def log_bounds(x):
    """Rational logarithm bounds from rescaling and an odd series with a geometric tail."""
    assert x>=1
    def local(z):
        assert 1<=z<=2
        t=(z-1)/(z+1)
        s=Q(0)
        for j in reversed(range(24)):
            s=Q(2,2*j+1)+t*t*s
        lo=t*s
        return lo,lo+2*t**49/(49*(1-t*t))
    k=0
    while x>2:
        k+=1
        x/=2
    return tuple(a+k*b for a,b in zip(local(x),local(Q(2))))


def arithmetic(floors):
    from decimal import Decimal, localcontext
    def ratio(n,d):
        lo,hi=log_bounds(d)
        return n/hi,n/lo
    def C(p):
        return ratio(4*(p*(1-p)/(1-2*p))**2,Q(2))
    def display(pair):
        lo,hi=pair
        assert 0<=hi-lo<Q(1,10**20)
        with localcontext() as context:
            context.prec=30
            return f'{Decimal(lo.numerator)/Decimal(lo.denominator):.14f}'
    z=Q(1,1000)
    q=Q(2,375)
    w=z/(3-2*z)
    u=z/(15-14*z)
    g=4*z/(15-8*z)
    def p(r):
        return (1-(1-2*w)*(1-2*z)*(1-2*r)*(1-2*u)*(1-2*g)**3)/2
    data=[
        ('depolarizing',p(q),95,94,118,(33019,95764,191347,479625)),
        ('worst_case_example',p(Q(1,100)),166,164,210,(87371,168340,336124,861941)),
        ('X_only',q,64,64,79,(16592,64554,129026,319023))]
    for name,t,A,B,F,col in data:
        a,b,f=(Q(x,10**5) for x in (A,B,F))
        assert tuple(floors[name])==col
        assert all(0<x<t<Q(1,2) for x in (a,b,f))
        cells=(C(t),ratio((t-a)/((1-2*t)*(1-a)),(1-a)/a),
               ratio(2*(t-b)/(1-2*t),(1-b)/b),ratio(4*(t-f)/(1-2*t),1/(4*f*(1-f))))
        for value,(lo,hi) in zip(col,cells):
            assert value<=lo*10**8<=hi*10**8<value+1
        print('parity bounds',name,*(f'0.{v:08d}' for v in col))
    for factor,(lo,hi),floor in zip([2,4,8],cells[1:],col[1:],strict=True):
        assert factor*C(q)[1]<Q(floor,10**8)<=lo
    # Independent Bell phase label and reset error at A.
    law=Counter()
    for e,f,mass in [(0,0,1-3*q/2),(0,1,q/2),(1,1,q/2),(1,0,q/2)]:
        for reset in (0,1):
            law[e^reset,f]+=mass*(z if reset else 1-z)
    t=q+(1-2*q)*z
    assert sum(law.values())==1 and law[1,1]==law[0,1]==q/2
    assert law[1,0]+law[1,1]==t and q<2*t*(1-t) and C(t)[0]>C(q)[1]
    print('Reset 0.001, p=',t,'C(p)=',display(C(t)))
    assert (Q(1,3)+1+Q(1,15)+3*Q(4,15))*z+q==Q(113,15000)
