"""Parity transport and admissible contact changes."""
from fractions import Fraction as Q
import collections
import itertools as it
import bell_bounds as v
import contact_code as poly

def graph(h,w):
    return [((1<<(x+y*w))^(1<<(x+dx+(y+dt)*w))) for x in range(w) for y in range(h)
             for dx,dt in ((1,0),(0,1),(1,1)) if x+dx<w and y+dt<h]
def probabilities(edges,size,den):
    m=[1]+[0]*((1<<size)-1)
    for z in edges:m=[(den-1)*p +m[x^z] for x,p in enumerate(m)]
    return m

E=graph(3,3)
def mass_test():
    # r=1/16 only for this finite identity, not the path-count regime.
    P=probabilities(E,9,16)
    counts=[0]*512
    for z in range(65536):
        x=poly.xsum(E[i] for i in range(16) if z>>i&1)
        counts[x]+=15**(16-z.bit_count())
    assert P==counts and sum(P)==16**16
    assert sum(bool(p) for p in P)==256
    groups=collections.defaultdict(set)
    for z in [0]+E:groups[P[z].bit_length()-1].add(z)
    S=max(groups.values(),key=lambda U:sum(P[z] for z in U))
    assert S==set(E)
    minimum=min(P[x] for x in S)
    assert max(P[z] for z in S)<2*minimum
    for x,p in enumerate(P):
        for edge in E: assert 15*P[x^edge]>=p
    images=[]
    for k in range(4):
        D=set(poly.choices(E,k))
        R={x^y for x in S for y in D}
        assert min(P[z] for z in R)*15**k>=minimum
        assert len(R)*minimum<=16**16*15**k
        images.append(len(R))
    return dict(chains=65536,comparisons=len(P)*len(E),stratum=len(S),enlargements=images)

colours=(0,1,2,4,4,6,6,0,6)
def colour(x):return poly.xsum(c for i,c in enumerate(colours) if x>>i&1)
leader={colour(z):z for z in E}
assert len(leader)==8
def representative(a):return a^leader[colour(a)]
def packet(A,field,e):
    U=[representative(a) for a in A]
    return [x>>4 for x in U],field.synd(U,e)
def guess(b,head):
    x=head<<4
    x|=colour(x)<<1
    return x^((x^b).bit_count()&1)
def restore(B,msg,field,e):
    heads,check=msg
    U=[guess(b,m) for b,m in zip(B,heads,strict=True)]
    delta=field.recover([y^z for y,z in zip(check,field.synd(U,e))],len(U))
    if delta is None:return None
    return [x^y for x,y in zip(U,delta)]
def blocks_test():
    # A 3 by 3 algebraic covering. Information bits 4..8. Bit 0 via parity at B.
    for a in range(512):
        u=representative(a)
        assert colour(u)==0 and (u^a) in E
        for d in range(512):
            assert guess(a^d,u>>4)==u^(d.bit_count()&1)
    F=poly.GF(9)
    A=[(177*i+41)%512 for i in range(16)]
    U=list(map(representative,A))
    e=2
    msg=packet(A,F,e)
    tests=0
    for k in (0,1,2):
        for odd in it.combinations(range(16),k):
            B=[a^E[i]^int(i in odd) for i,a in enumerate(A)]
            assert restore(B,msg,F,e)==U
            tests+=1
    assert tests==137
    return dict(words=512,pairs=512**2,outer=tests,raw=16*9,sent=16*5+4*9)

def circuit_test(c):
    # Collapse only identical Z-detector/frame responses. Scan every single physical Pauli.
    n,T=9,2
    m=c.Memory(n,T)
    sig=collections.Counter()
    for op,r in zip(m.ops,m.responses(m.rec_masks)):
        for tag in c.paulis(op):sig[c.effect(r,tag)]+=1
    edges={c.endpoints(m,z) for z in sig if z}
    strip=c.Strip(m,edges,n)
    def nodes(z):return {(3+i%3,n//2,i//3) for i in range(9) if (z>>i)&1}
    for e in E:assert tuple(sorted(nodes(e))) in edges
    logical={}
    tests=0
    for z in sig:
        odd={m.xy[i] for i in c.bits(z&(m.flag-1))}
        A=strip.local[1].solve(odd)
        B=strip.local[-1].solve(odd)
        demand={v for v in (odd^c.boundary(A)^c.boundary(B)) if v in strip.ports}
        for artificial in [0]+E:
            key=frozenset(demand^nodes(artificial))
            if key not in logical:
                logical[key]=c.left(strip.local[0].solve(set(key)))
            answer=c.left(A)^c.left(B)^logical[key]
            assert answer==bool(z&m.flag),(z,artificial)
            tests+=1
    return dict(n=n,T=T,labels=sum(sig.values()),distinct=len(sig),decisions=tests,
                weighted=sum(sig.values())*(len(E)+1))


def parity_likelihoods():
    # Three differences from four independent A measurement flips. Verify staggered
    # subfamilies and the exponential tilt for each possible tag vector, exactly.
    p=Q(1,1000)
    p2=2*p*(1-p)
    def diff(x):return (x^(x>>1))&7
    dist=collections.Counter()
    for n in range(16):
        dist[diff(n)]+=p**n.bit_count()*(1-p)**(4-n.bit_count())
    assert sum(dist.values())==1
    assert dist[7]!=p2**3
    checks=0
    for I in [(0,2),(1,)]:
        for y in range(8):
            val=Q(0)
            for z,pr in dist.items():
                ratio=Q(1)
                for i in I:
                    u=Q(7,2) if y>>i&1 else Q(2,3)
                    ratio*=u**(z>>i&1)/(1+p2*(u-1))
                val+=pr*ratio
            assert val==1
            checks+=1
    # Internal information inequality under selection. Small experiment
    # enumerated with 3-bit private detector strings and 4 underlying flips.
    from math import log2
    def H(L):
        total=sum(L.values())
        return -sum(float(v/total)*log2(float(v/total)) for v in L.values() if v)
    def kl(u,v):
        if u==0:return -log2(1-v)
        if u==1:return -log2(v)
        return u*log2(u/v)+(1-u)*log2((1-u)/(1-v))
    total=0
    bound=0
    for first in range(1,8):
        for second0 in range(1,8):
            for second1 in range(1,8):
                good=[]
                for x in range(8):
                    for z,mass in dist.items():
                        y=x^z
                        b=(x&first).bit_count()%2
                        r=(y&(second1 if b else second0)).bit_count()%2
                        msg=(b<<1)|r
                        # Common word on this preselected event, even though
                        # each party can normally produce a different answer.
                        ua=(x&6)|r
                        ub=(y&6)|r
                        if ua==ub and (x^ua).bit_count()<=1 and ((y+msg)%5!=1):
                            good.append((x,y,msg,ua,mass/8))
                prob=sum(row[-1] for row in good)
                if not prob:continue
                hm=0
                for i in (0,1):
                    D=collections.Counter()
                    A=collections.Counter()
                    for row in good:
                        D[row[i],row[2]]+=row[-1]
                        A[row[i]]+=row[-1]
                    hm+=H(D)-H(A)
                assert hm<=2+1e-10
                mismatch=sum((x^y).bit_count()*u for x,y,m,w,u in good)
                errors=sum(((x^w).bit_count()+(y^w).bit_count())*u for x,y,m,w,u in good)
                if 0<errors<6*prob:
                    j=(float(errors)*kl(float(mismatch/errors),float(p2))
                      +float(6*prob-errors)*kl(float(mismatch/(6*prob-errors)),float(p2)))
                    lhs=j/(2*float(prob))
                    assert lhs<=hm-2*log2(float(prob))+1e-10
                    bound+=1
                total+=1
    return dict(tilts=checks,interactive=total,nondegenerate=bound)

def estimates():
    l2=v.ln2_lo
    def digits(x):
        lower,upper=x/v.ln2_hi,x/l2
        return [f"0.{int(y):014d}" for y in (lower*10**14//1,-(-upper*10**14//1))]
    assert 24**4<2**19 and 48**8<2**48
    assert Q(16,2**19)<Q(1,100)
    result={}
    for name,u,w in [('depolarizing',294,336),('pauli',434,476)]:
        beta=Q(u,15000)
        result[name]=dict(B=digits(4*beta),P=digits(4*Q(w,15000)),
            sqrt_noise=digits(2*beta),delta_001_weak_noise_cap=str(8*19*Q(w+8,15000)),
            s_condition_3d_count=str(Q(1,24**8)/(Q(68,15000)+Q((80 if u==294 else 150),15000))))
    return result



def check(c):
    mass=mass_test()
    blocks=blocks_test()
    physical=circuit_test(c)
    info=parity_likelihoods()
    assert info['tilts']==16 and info['nondegenerate']>0
    assert physical['decisions']==17*physical['distinct']
    limits=estimates()
    for name,expected in [('depolarizing','6536/1875'),('pauli','9196/1875')]:
        assert limits[name]['delta_001_weak_noise_cap']==expected
        assert 0<Q(limits[name]['s_condition_3d_count'])<1
    assert 2*3*Q(1,2**19)<Q(5,1000)
    print('PASS parity transport:',mass['chains'],'chains,',blocks['pairs'],'word pairs,',
          physical['decisions'],'decisions. Small-noise upper coefficients 6536/1875 and 9196/1875')
