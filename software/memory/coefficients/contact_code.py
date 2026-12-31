"""Contact lists, polynomial repair and the physical port census."""
from functools import reduce
from operator import xor
from fractions import Fraction as Q
from itertools import product, combinations
import random
import bell_bounds as v

def xsum(words):return reduce(xor,words,0)
def mod(x,f):
    while x.bit_length()>=f.bit_length():x ^= f<<(x.bit_length()-f.bit_length())
    return x
def gcd(x,y):
    while y:x,y=y,mod(x,y)
    return x

class GF:
    """Binary extension field with an irreducibility check."""
    def __init__(self,a):
        self.a=a
        for g in range(3,1<<a,2):
            self.f=(1<<a)|g
            t=2
            for j in range(1,a//2+1):
                t=self.mul(t,t)
                if gcd(t^2,self.f)!=1:break
            else:return
        raise ArithmeticError('No irreducible polynomial found')
    def mul(self,x,y):
        u=0
        while y:
            if y&1:u^=x
            x<<=1
            if x>>self.a:x^=self.f
            y>>=1
        return u
    def power(self,x,n):
        r=1
        while n:
            if n&1:r=self.mul(r,x)
            x=self.mul(x,x)
            n//=2
        return r
    def solve(self,L,b):
        A=[u[:]+[y] for u,y in zip(L,b,strict=True)]
        dim=len(L[0])
        r=0
        sol=[0]*dim
        lead=[]
        for i in range(dim):
            k=next((j for j in range(r,len(A)) if A[j][i]),None)
            if k is None:continue
            A[r],A[k]=A[k],A[r]
            inv=self.power(A[r][i],(1<<self.a)-2)
            A[r]=[self.mul(inv,z) for z in A[r]]
            for j in range(len(A)):
                if j==r or not A[j][i]:continue
                A[j]=[x^self.mul(A[j][i],z) for x,z in zip(A[j],A[r])]
            lead.append(i)
            r+=1
        if any(not any(row[:-1]) and row[-1] for row in A):return None
        for r,i in enumerate(lead):sol[i]=A[r][-1]
        return sol
    def synd(self,X,e):
        assert len(X)<1<<self.a
        return [xsum(self.mul(x,self.power(i,j)) for i,x in enumerate(X,1))
                for j in range(2*e)]
    def recover(self,s,N):
        e=len(s)//2
        if not any(s):return [0]*N
        coeff=self.solve([s[j:j+e] for j in range(e)],s[e:])
        if coeff is None:return None
        roots=[]
        for x in range(1,N+1):
            r=1
            for c in reversed(coeff):r=self.mul(x,r)^c
            if not r:roots.append(x)
        if not roots or len(roots)>e:return None
        z=len(roots)
        vals=self.solve([[self.power(i,j) for i in roots] for j in range(z)],s[:z])
        if vals is None:return None
        out=[0]*N
        for x,u in zip(roots,vals):out[x-1]=u
        return out if self.synd(out,e)==s else None

def exact_outer():
    f=GF(3)
    N=7
    seen=set()
    for k in (0,1,2):
        for loc in combinations(range(N),k):
            for vals in product(range(1,8),repeat=k):
                word=[0]*N
                for i,v0 in zip(loc,vals):word[i]=v0
                s=f.synd(word,2)
                assert f.recover(s,N)==word
                seen.add(tuple(s))
    assert len(seen)==1+7*7+21*49
    return len(seen)

def atoms(w,h,d):
    dx,dt=d
    X={(x,t) for x in range(w) for t in range(h)}
    def bit(x,t):return 1<<(x+w*t) if (x,t) in X else 0
    U=X | {(x-dx,t-dt) for x,t in X}
    assert len(U)==2*w*h-max(w-abs(dx),0)*max(h-abs(dt),0)
    return [bit(x,t)^bit(x+dx,t+dt) for x,t in sorted(U)]
def choices(A,k):
    return [xsum(z) for i in range(k+1) for z in combinations(A,i)]
def local_list(w,h,weights,eta):
    a=w*h
    q=Q('0.000003015')
    cap=((2*q+2*eta)*a)//1
    factors=[choices([1<<j for j in range(a)],cap)]
    for d,p in sorted(weights.items()):
        s=atoms(w,h,d)
        cap=((p+eta)*len(s))//1
        if cap:factors.append(choices(s,cap))
    book={xsum(t) for t in product(*factors)}
    return book, [len(u) for u in factors]
def H(x,mat):
    return sum(((x&mask).bit_count()&1)<<i for i,mask in enumerate(mat))
def encode(A,mats,F,e):
    return [H(x,mat) for x,mat in zip(A,mats,strict=True)],F.synd(A,e)
def decode(B,msg,mats,F,e,book):
    heads,syn=msg
    guess=[]
    for x,ht,mat in zip(B,heads,mats,strict=True):
        target=ht^H(x,mat)
        hits=[d for d in book if H(d,mat)==target]
        guess.append(x^(hits[0] if len(hits)==1 else 0))
    s=[i^j for i,j in zip(syn,F.synd(guess,e))]
    repair=F.recover(s,len(B))
    if repair is None:return None,None
    return [x^y^z for x,y,z in zip(B,guess,repair)],sum(bool(x) for x in repair)


def sample(c,tables):
    # Finite coding example only. It does not estimate logical risk.
    w=h=10
    a=w*h
    eta=Q(1,1000)
    N=15
    e=2
    out={}
    F=GF(a)
    for l,name in [(Q(8,1500),'depolarizing'),(Q('0.01'),'worst_case_example')]:
        _,_,short,mid=tables
        table=c.seam_jump_tables(Q(1,1000),l,Q(1),Q(1),mid,{(6,2):short[6,2]})[6,2]
        weights={k:u for k,u in table.items() if k>(0,0) and u>0}
        assert len(weights)==423
        book,counts=local_list(w,h,weights,eta)
        assert counts==[1,111,111]
        b=(111**2-1).bit_length()+8
        rng=random.Random(23917)
        A=[rng.getrandbits(a) for _ in range(N)]
        mats=[[rng.getrandbits(a) for _ in range(b)] for _ in range(N)]
        # Horizontal crossing between first two tiles. Include a vertical crossing.
        D=[1<<(w-1),1]+[rng.choice(sorted(book)) for _ in range(N-2)]
        D[2]=1<<(a-1)
        assert all(x in book for x in D)
        # Atypical word and a deliberately ambiguous hash.
        D[3]=(1<<a)-1
        mats[4]=[0]*b
        D[4]=1
        assert D[3] not in book
        B=[x^y for x,y in zip(A,D)]
        msg=encode(A,mats,F,e)
        result,repaired=decode(B,msg,mats,F,e,book)
        assert result==D and repaired==2
        out[name]=dict(symbol_bits=a,modulus=hex(F.f),tiles=N,inner_bits=b,
            outer_symbols=2*e,bits=N*b+2*e*a,raw=N*a,corrected=repaired,
            list_size=len(book),raw_combinations=111**2)
    return out


def paired_faults(c):
    """Enumerate paired faults by XOR of physical Pauli responses."""
    from collections import Counter
    tests=Counter()
    for n,T in ((11,3),(17,5),(25,3)):
        m=c.Memory(n,T)
        k=n//2
        R=m.responses([1<<j for j in range(len(m.rec_owners))])
        Z=m.responses(m.rec_masks)
        Bmask=sum(1<<j for j,q in enumerate(m.rec_owners) if q==0)
        edges=set()
        for o,r in zip(m.ops,Z):
            for p in c.paulis(o):
                w=c.effect(r,p)
                if w:edges.add(c.endpoints(m,w))
        for W in range(7,n+1):
            base=c.Strip(m,edges,W)
            for L in sorted({W,max(7,W-3)}):
                l=2*((L-1)//2)
                mid=2*(l//4)+1
                assert l<L and l%2==0 and abs(mid-l/2)<=1 and mid%2==1
                keys0=[('h',x,k+1) for x in range(0,mid,2)]+[('v',mid,k)]
                keys1=[('h',x,k+1) for x in range(mid,l,2)]+[('v',mid,k),('v',l,k)]
                keys1 += [('h',x,k) for x in range(l,L)]
                assert 4*max(len(keys0),len(keys1))<=L+20
                for time in range(T):
                    for extra in ([],[('h',2,k+4),('h',1,k-2)]):
                        rows=[]
                        for ks,a,b in ((keys0,1,mid),(keys1,mid+1,l)):
                            js=[m.idles[time,m.data[v]] for v in ks+extra]
                            raw=xsum(c.effect(R[j],'X') for j in js)
                            zr=xsum(c.effect(Z[j],'X') for j in js)
                            own=xsum(m.rec_masks[r] for r in c.bits(raw & ~Bmask))
                            defects={m.xy[r] for r in c.bits(own&(m.flag-1))}
                            corr=base.local[1].solve(defects)
                            expected={((x,k+1,time),(x+1,k+1,time)) for x in range(a,b,2)}
                            if extra:expected.add(((2,k+4,time),(3,k+4,time)))
                            assert corr==expected,(n,time,L,W,corr,expected)
                            nbits,data=base.send(defects)
                            used=(L-1)*(T+1)
                            asint=int.from_bytes(data,'little')
                            contacts=asint&((1<<used)-1)
                            assert contacts==1<<((mid-1)*(T+1)+time)
                            rows.append((raw&Bmask,contacts,(asint>>(nbits-1))&1,bool(zr&m.flag)))
                        assert rows[0][:-1]==rows[1][:-1] and rows[0][-1] and not rows[1][-1]
                        tests['pairs']+=1
                        tests['wider']+=int(W>L)
                        tests['extra']+=bool(extra)
    assert tests==dict(pairs=486,wider=232,extra=243)
    return dict(tests)

def census(c):
    from collections import Counter
    tested=0
    for n,T in [(13,9),(17,5)]:
        m=c.Memory(n,T)
        k=n//2
        R=m.responses([1<<i for i in range(len(m.rec_owners))])
        xb=sum(1<<q for (t,typ,i,y),qs in m.meas.items() if typ=='X' and y<k-1 for q in qs)
        d,ix=Counter(),Counter()
        def port(v):
            x,y,t=v
            return (x-int(y<k),t)
        for j,(o,r) in enumerate(zip(m.ops,m.responses(m.rec_masks))):
            tags=list(c.paulis(o))
            for pa in tags:
                w=c.effect(r,pa)
                if not w:continue
                a,b=c.endpoints(m,w)
                if k not in (a[1],b[1]):continue
                aa,bb=sorted((port(a),port(b)))
                x,t=aa
                if aa==bb or not(4<=x<n-4 and 1<=t<T-2):continue
                delta=bb[0]-x,bb[1]-t
                side='S' if a[1]==b[1] else ('A' if max(a[1],b[1])>k else 'B')
                if side!='B':
                    assert not c.effect(R[j],pa)&xb
                d[aa,delta,side]+=(15//len(tags))*(10 if o.noise=='link' else 1)
                if o.noise!='link':ix[aa,delta,side]+=15//len(tags)
                elif pa=='IX':ix[aa,delta,side]+=150
        expected={((1,0),'S'):129,((0,1),'S'):141,((1,1),'S'):8,
                  ((1,0),'A'):8,((0,1),'A'):8,((1,0),'B'):34,((1,-1),'B'):8}
        adverse=expected.copy()
        for delta in ((1,0),(0,1)):adverse[delta,'S']+=70
        for x in range(4,n-4):
            for t in range(1,T-2):
                observed={(b,g):z for (a,b,g),z in d.items() if a==(x,t)}
                assert observed==expected,(x,t,observed)
                assert {(b,g):z for (a,b,g),z in ix.items() if a==(x,t)}==adverse
                tested+=1
    assert tested==48
    # A (1,-1) pair contributes two steps to the chain in the paired-fault count.
    assert sum(expected.values())+expected[(1,-1),'B']==344
    assert sum(adverse.values())+adverse[(1,-1),'B']==484
    assert sum(expected.values())==336
    assert sum(z for (b,g),z in expected.items() if g!='B')==294
    assert sum(adverse.values())==476
    assert sum(z for (b,g),z in adverse.items() if g!='B')==434
    return dict(ports=tested,per_15000={str(k):r for k,r in expected.items()},
                ix_per_15000={str(k):r for k,r in adverse.items()})


def limits():
    assert (336-294)*8==336
    # Linear terms for seven locations, and derivative of the flag law.
    out={}
    for key,bell,allx in [('depolarizing',80,336),('worst_case_example',150,476)]:
        hidden=5+15+bell+1+3*4
        flags=(80 if bell==80 else 0)+2*4+6
        assert 0<flags<2*hidden
        def interval(x):
            scale=10**14
            lower=int(x*scale//v.ln2_hi)
            upper=int(-(-x*scale//v.ln2_lo))
            assert 0<lower<upper<scale
            return [f"0.{u:014d}" for u in (lower,upper)]
        out[key]={'interactive_lower_quadratic':interval(4*Q(hidden,15000)**2),
            'packet_B_linear':interval(4*Q(allx-42,15000)),
            'packet_P_linear':interval(4*Q(allx,15000)),
            'selector_at_zero_limit':str(Q(flags,2*hidden))}
    for length in range(7,10007):
        l=2*((length-1)//2)
        m=2*(l//4)+1
        assert m<l<length and m%2 and abs(2*m-l)<=2
        kl=(m+1)//2+1
        kr=(l-m+1)//2+2+length-l
        assert 4*max(kl,kr)<=length+20
    return out



def check(c, tables):
    errors=exact_outer()
    examples=sample(c,tables)
    for ex in examples.values():
        assert (ex['bits'],ex['raw'],ex['corrected'])==(730,1500,2)
    print('PASS contact bounds: field repair on',errors,'error patterns and two coded examples')
    pairs=paired_faults(c)
    counts=census(c)
    estimates=limits()
    assert estimates['depolarizing']['selector_at_zero_limit']=='47/113'
    print('PASS parity transport: physical census at',counts['ports'],'ports and',pairs['pairs'],'paired fault tests')
