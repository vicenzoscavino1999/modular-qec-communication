"""Check the integer certificate by enumerating the geometry from vertices.
The two integer proposals U are read from the frozen witness file. All transitions
and accumulators below are reconstructed separately.
"""
from collections import Counter
from fractions import Fraction as Q
from label_masses import up,audit,cl,witness
import numpy as np
if not __debug__:raise RuntimeError("Use normal Python, without -O")
V=Q(12,5)
S=100000000
MOD=24
def norm(x,t):
    return (abs(x)+abs(t)+abs(x-t))//2
def axpath(x,y,u,v):
    # Is (x,y) a vertex of the unique straight path 0 -> (u,v)?
    axis=(u*v*(u-v)==0)
    return axis & (x*v==y*u) & (x*(x-u)<=0) & (y*(y-v)<=0)
def geometry(records,pts,j,relaxed):
    # Coordinates with origin at the departure vertex of jump j.
    # A=(p,q) -> 0 -> J=(u,v) -> B=(x,y). H=(r,s) denotes an earlier port.
    u,v=j
    p,q,r,s=np.asarray([(-a,-t,-a-k,-t-l) for (a,t),(k,l) in records],
                       dtype=np.int64).T[:,:,None]
    bx,bt=np.asarray(pts,dtype=np.int64).T
    x,y=bx+u,bt+v
    a,b,d=norm(p,q),norm(bx,bt),norm(u,v)
    AJ,OB,AB=norm(p-u,q-v),norm(x,y),norm(x-p,y-q)
    unique=(AJ!=0)&(OB!=0)&(AB!=0)
    good=unique&(a+b<=np.minimum(AJ+OB,AB+d))
    # A straight run that contains another endpoint would revisit that vertex.
    if not relaxed:
        good &= ~axpath(u,v,p,q) & ~axpath(x,y,p,q)
        good &= ~axpath(-u,-v,bx,bt) & ~axpath(p-u,q-v,bx,bt)
        memory=((p!=r)|(q!=s))
        good &= ~memory | ((norm(r-u,s-v)>0)&(norm(r-x,s-y)>0)&~axpath(r-u,s-v,bx,bt))
    rules=np.ones((len(records)+2,len(pts)+2),dtype=bool)
    rules[:-2,:-2]=good
    if not relaxed:
        # Compare the two possible re-pairings with a free left/right endpoint.
        rules[-1,:-2]=((OB>0)&(b<=np.minimum(OB+u,d+x)))
        rules[:-2,-1]=((AJ>0)&(a<=np.minimum(AJ+u,d+u-p))&
                      (~memory | (norm(r-u,s-v)>0))).ravel()
        rules[-1,-1]=(d>=15-u)
    return rules,(q.ravel(),s.ravel(),y)

def verify(J,E,relaxed):
    P=np.asarray(witness()['relajada' if relaxed else 'principal'],dtype=np.int64)
    pts=[(i,t) for i in range(-6,7) for t in range(-6,7) if norm(i,t)<=6]
    unit=[p for p in pts if norm(*p)==1]
    records=[(j,(0,0)) for j in pts]
    if not relaxed:records.extend((j,u) for j in pts if norm(*j)<=2 for u in unit)
    m=len(records)+2
    assert P.shape==(m,14,24) and m==(129 if relaxed else 243)
    assert P.dtype==np.int64 and 0<=P.min()<=P.max()<=S
    # Evaluate all possible correction segments starting from each column and excess.
    Y=np.zeros_like(P)
    cols=range(1,15)
    Z=range(24)
    def room(x):return min(x,15-x)
    # ceil(S v^-d) <= S. At most 14*14 far displacements of multiplicity <=15.
    assert S*S+S<2**63
    for idx,((dx,dt),_) in enumerate(records):
        d=norm(dx,dt)
        factor=up(S*V**(-d))
        for x in cols:
            y=x+dx
            if y in cols and d<=room(x)+room(y):
                Y[idx,x-1]=(factor*np.roll(P[idx,y-1],d)+S-1)//S
    # Enumerate temporal offsets individually, then group those of equal length.
    for x in cols:
        total=0
        for y in cols:
            counts=Counter(norm(y-x,z) for z in range(-14,15)
                           if 7<=norm(y-x,z)<=room(x)+room(y))
            for d,f in counts.items():
                factor=up(f*S*V**(-d))
                total+=factor
                assert total*S+S<2**63
                Y[-2,x-1]+=factor*np.roll(P[-2,y-1],d)
        Y[-2,x-1]=(Y[-2,x-1]+S-1)//S
        if x>=8:
            for i in Z:Y[-1,x-1,i]=up(S/V**(15-x+(i+x-15)%MOD))
    assert int(Y.min())>=0 and (len(pts)+2)*int(Y.max())<2**63
    ordinary=Y[:len(pts)].sum(axis=0)+Y[-2]
    anyrun=ordinary+Y[-1]
    # A terminal label can come from a physical end or an omitted port.
    def terminal(sign,d):
        mass=E[int(sign==1)][8+d]
        return V**d*(mass+max(sum(p for (x,t),p in v.items() if x*sign>=d) for v in J.values()))
    L={x:terminal(-1,x) for x in cols}
    R={x:terminal(1,15-x) for x in cols}
    rhs=np.asarray([[up(S*R[x]*V**(-((i+15-x)%MOD))) for i in Z] for x in cols],dtype=np.int64)
    assert int(rhs.max())<=S
    out=np.broadcast_to(rhs*S,P.shape).copy()
    cap=int(rhs.max())*S
    alt=[np.zeros_like(P) for t in range(4)]
    def indices(u,d):
        start=max(1,1-u)
        stop=min(15,15-u)
        return slice(start-1,stop-1),slice(start-1+u,stop-1+u),[(i+d)%MOD for i in Z]
    ranges=[(0,0),(1,29),(30,30),(31,31)]
    big=Counter()
    bypoint={h:i for i,h in enumerate(records)}
    for j in sorted(set().union(*(v.keys() for v in J.values()))):
        u,v=j
        if abs(u)>13:continue
        d=norm(u,v)
        w=max(val.get(j,0) for val in J.values())*V**d
        if d>6:
            big[u,d]+=w
            continue
        assert 1<=d<=6
        rules,(a,t,b)=geometry(records,pts,j,relaxed)
        dst=[bypoint.get((p,j),i) for i,p in enumerate(pts)]+[m-2,m-1]
        lo,hi,idx=indices(u,d)
        val=Y[dst][:,hi,:][:,:,idx]
        def accumulate(matrix,amount,output):
            nonlocal cap
            cap+=int(matrix.sum(axis=1).max())*int(val.max())*amount
            assert cap+S<2**63
            # Dot products performed before multiplying by the jump mass.
            if amount:
                output[:,lo,:]+=np.einsum('ab,bij->aij',matrix.astype(np.int64),val)*amount
        if d!=1:
            accumulate(rules,up(S*w),out)
        else:
            for l,(low,high) in enumerate(ranges):
                if low+v>31 or high+v<0:continue
                check=rules.copy()
                check[:-2,:] &= ((low+a<=31)&(high+a>=0)&(low+t<=31)&(high+t>=0))[:,None]
                check[:,:-2] &= (low+b<=31)&(high+b>=0)
                mass=max(J[cl(k)].get(j,0) for k in range(low,high+1))*V
                accumulate(check,up(S*mass),alt[l])
    out+=np.maximum.reduce(alt)
    for (u,d),z in big.items():
        lo,hi,idx=indices(u,d)
        amount=up(z*S)
        cap+=amount*int(anyrun.max())
        assert cap+S<2**63
        out[:,lo,:]+=amount*anyrun[hi,:][:,idx]
    assert out.min()>=0
    step=(out+S-1)//S
    margin=int((P-step).min())
    assert margin>=0
    # Initial conditions. The weight when a left label meets the right boundary
    # without a jump reduces exactly to L[x] v^-x.
    risk=Q(0)
    for x in cols:
        risk+=L[x]*int(ordinary[x-1,x])/S
        risk+=V**(-x)*(L[x] if x>=8 else Q(int(step[-1,x-1,-x%MOD]),S))
    risk*=32
    print('PASS separate geometry',P.size,'slack',margin,'risk units',up(risk*10**12),flush=True)
    return risk,int(P.size),margin
if __name__=='__main__':
    J,E,x=audit()
    for mode in [False,True]:verify(J,E,mode)
