"""Independent bookkeeping for the 31 x 31 certificate, arbitrary precision integers."""
import json, gzip, hashlib
from collections import Counter,defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from path_counts import tables,archived,steps,D
if not __debug__:raise RuntimeError("Do not use -O")
H=Q(1281,500)
U=Q(1,15000)
W=Q(17)
@lru_cache(None)
def witness():
    raw=(D/'witnesses.json.gz').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='07c6cfcc7fcc68899aba77316673d0ac3d62c79273fbfa168968f074f51580d1'
    return json.loads(gzip.decompress(raw))
def up(x):
    return -(-x.numerator//x.denominator)
def groups(tab):
    grouped=defaultdict(list)
    for (x,y,t,f),v in tab.items():grouped[y].append((x,t,f,v))
    return grouped
def middle(A,P):
    # Two terminals joined directly, or separated by an internal word.
    m=Counter()
    for side in (1,-1):
        for n in range(7,13):
            left=groups(P[n//2][side])
            right=groups(P[(n+1)//2][side])
            for y in left:
                for x,t,f,u in left[y]:
                    for z,r,g,v in right[y]:
                        if f+g>=(n+1)//2 and (x,t)!=(z,r):
                            m[x-z,t-r,f+g]+=u*v
        # Pre-aggregate all differences at the ends. Drop impossible height changes.
        pairs=Counter()
        for (x,y,t,f),u in P[6][side].items():
            for (z,b,r,g),v in P[6][side].items():
                if f+g>=2:pairs[b-y,x-z,t-r,f+g]+=u*v
        for j in range(1,6):
            by_y=groups(A[j])
            for (dy,x,t,f),u in pairs.items():
                if f+j<6+(j+1)//2:continue
                for a,b,g,v in by_y[dy]:
                    if f+g>=6+(j+1)//2 and (x!=-a or t!=-b):m[x+a,t+b,f+g]+=u*v
    return m

def jumps(short,mid):
    D0=15000**17
    def weighted(tab):
        q=Counter()
        for (x,t,f),w in tab.items():
            assert f<=17
            q[x,t]+=w*15000**(17-f)
        return q
    common=weighted(mid)
    result={}
    for (remaining,elapsed),small in short.items():
        q=common+weighted(small)
        for s in [-1,1]:
            q[s,0]+=(19 if not remaining else (129 if elapsed else 140))*(D0//15000)
            q[0,s]+=141*(D0//15000)
            q[s,s]+=8*(D0//15000)
        assert (0,0) not in q
        result[remaining,elapsed]={k:Q(v,D0) for k,v in q.items()}
    return result

def packed(words,j,sg,hor):
    z=Counter()
    for (x,y,t,f),v in words.items():
        b=2*f-j
        dist=sg*(x if hor else y)
        z[dist,b%12]+=v*U**f*W**b*(H**dist if hor else 1)
    return z

def solve(scale,seed,rows):
    # Monotone iteration from 0. The returned vector is checked as an upper solution.
    init=[up(scale*e) for e in seed]
    def mult(v):return [sum(w*v[k] for w,k in row) for row in rows]
    assert max(sum(w for w,k in row) for row in rows)<scale
    v=[0]*len(rows)
    for _ in range(2000):
        w=[a+(b+scale-1)//scale for a,b in zip(init,mult(v))]
        if w==v:break
        assert all(a<=b for a,b in zip(v,w))
        v=w
    else:raise ArithmeticError('no convergence')
    assert all((x-y)*scale>=z for x,y,z in zip(v,init,mult(v)))
    return v,mult(v)
def exits(A,P,sg):
    E=[Q(0)]*31
    E[1]=148*U
    for j in range(1,6):
        for bit in [0,1]:
            for term in P[j].values():
                for (x,y,t,f),n in term.items():
                    i=1+sg*x
                    if 1<=i<=30 and f+bit>=(j+2)//2:
                        E[i]+=n*U**f*(53*U)**bit
    # Sum over all horizontal lengths congruent to the required distance.
    scale=10**9
    seed=[Q(0)]*(12*31)
    parts=Counter({(0,0):Q(1)})
    for j in range(1,5):parts.update(packed(A[j],j,sg,True))
    for term in P[6].values():
        for (x,r),q in packed(term,6,sg,True).items():
            for (z,b),p in parts.items():
                i=((x+1+z)%31)*12
                seed[i+(r+b+1)%12]+=q*p*H*W*53*U
                seed[i+(r+b-1)%12]+=q*p*H/W
    ker=[(k,r,up(scale*v)) for (k,r),v in packed(A[5],5,sg,True).items()]
    # Include negative and positive shifts that would wrap to the same residue separately.
    rows=[[(w,12*((x-k)%31)+(r-b)%12) for k,b,w in ker] for x in range(31) for r in range(12)]
    b,_=solve(scale,seed,rows)
    for i in range(1,31):
        E[i]+=sum(Q(b[12*i+r],scale*17**r) for r in range(12))/H**i
    return E
def long_returns(A,P):
    scale=10**15
    mass=Q(0)
    for side in (1,-1):
        def layer(tab,i):return packed(tab,i,side,False)
        start=layer(P[6][side],6)
        ker=[(k,b,up(scale*v)) for (k,b),v in layer(A[5],5).items()]
        assert sum(w for k,b,w in ker)<Q(202,1000)*scale
        heights=range(1,16)
        seed=[sum(v/W**((a+r)%12) for (k,a),v in start.items() if k==h)
              for h in heights for r in range(12)]
        rows=[[(w,12*(h+k-1)+(r+b)%12) for k,b,w in ker if h+k in heights]
              for h in heights for r in range(12)]
        _,end=solve(scale,seed,rows)
        for i in range(1,6):
            for (k,b),v in layer(A[i],i).items():
                for (h,r),u in start.items():
                    if k+h in heights:mass+=u*v*end[12*(k+h-1)+(b+r)%12]/scale**2
    return 480*mass

def no_port(A):
    vals=[]
    for sign in (-1,0,1):
        z=sum((W*(8 if dx*dy or dy*dt or dx*dt else 53)*U+1/W)*H**(sign*dx)
              for dx,dy,dt in steps)
        S=[sum(packed(A[j],j,sign,True).values()) for j in range(1,6)]
        assert S[4]<1
        vals.append(2*(1+z+z*z*(1+sum(S[:4]))/(1-S[4])))
    assert max(vals)<=86
    return 32*31*86/H**31
def cl(t):return min(6,31-t),min(2,t)
def generate_labels(J,E):
    q={}
    for i in range(448):
        x,t=divmod(i,32)
        x+=9
        left,right=E[0][x],E[1][31-x]
        for (u,v),p in J[cl(t)].items():
            if x+u<9:left+=p
            elif x+u>22:right+=p
            elif 0<=t+v<32:
                j=i+u*32+v
                if i<j:q[i,j]=p
        q[i,-1]=left
        q[i,-2]=right
    return q

def compressed(q):
    # Use multiplicities and binary powers. Bound the fourth power directly.
    counts=Counter(q.values())
    assert len(q)==70679 and 0<min(counts)<=max(counts)<Q(1,2)
    scale=10**26
    def root(p):
        a=p.numerator**4*scale**5
        d=p.denominator**4
        l,h=0,scale
        while h>l+1:
            mid=(l+h)//2
            if d*mid**5>=a:h=mid
            else:l=mid
        assert d*(h-1)**5<a<=d*h**5
        return h
    product=scale
    for value,times in counts.items():
        b=root(value)+root(1-value)
        while times:
            if times%2:product=-((-b*product)//scale)
            b=-((-b*b)//scale)
            times//=2
    bound=Q(222577080,10**12)
    assert Q(product,scale)**5<=2**192*bound**4
    return bound

@lru_cache(None)
def audit():
    A,P,h,m=tables()
    P[6]=archived()[1]
    assert middle(A,P)==m
    print('PASS lengths 7-17',flush=True)
    J=jumps(h,m)
    E=[exits(A,P,s) for s in (-1,1)]
    tail=long_returns(A,P)
    assert tail<Q(1446891786,10**12)
    # Check the actual terminal masses used to score the syndrome.
    official=[[Q(z) for z in a] for a in witness()['extremos']]
    assert len(official)==2 and all(len(row)==31 for row in official)
    gaps=[b-a for q,r in zip(E,official) for a,b in zip(q,r)]
    assert min(gaps)>=0 and max(gaps)<Q(26,10**19)
    print('PASS physical exits, max conservative gap',float(max(gaps)),flush=True)
    labels=generate_labels(J,official)
    other=dict(long_returns=tail,rough_to_rough=no_port(A),
               rough_to_omitted=32*sum(sum(e[23:]) for e in official),
               left_to_right_omitted=sum(p*max(0,min(8,u-14)) for t in range(32)
                   for (u,v),p in J[cl(t)].items()),
               compression=compressed(labels))
    print('PASS mass bounds',{k:up(v*10**12) for k,v in other.items()},flush=True)
    return J,official,other
if __name__=='__main__':audit()
