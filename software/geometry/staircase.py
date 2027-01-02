"""Staircase transfer bounds and backward propagation. Requires Python and NumPy."""
from fractions import Fraction as F
from itertools import product
from math import prod
import numpy as np

if not __debug__:
    raise ValueError('Run without -O')

S, V, W = F(201,200), F(43,20), F(5,2)
P, D, K = 48, 10, 10**9
J, GAP = 10, 4096
ST = [(b*x,b*y,b*t) for b in (1,-1) for x,y,t in
      [(1,0,0),(0,1,0),(0,0,1),(1,-1,0),(1,0,1),(0,-1,1)]]
DIR = ST*2  # Physical directions, then correction directions.
def axis(u):
    return sum(map(abs,u))==1

def norm(x,t):
    return max(abs(x),abs(t),abs(x-t))

def up(x):
    return -((-x.numerator)//x.denominator)

def ceiling(x):
    return up(x*K)

def arr(it):
    return np.asarray(it,dtype=np.int64)

def plus(u,h):
    return tuple(a+b for a,b in zip(u,h))

def allowed(i,j):
    v=plus(DIR[i],DIR[j])
    return v!=(0,0,0) and (i<12 or j<12 or v not in ST)

G=arr([[allowed(i,j) for j in range(24)] for i in range(24)])
C=arr([(3 if axis(u) else 4)*(1 if i<12 else -1) for i,u in enumerate(DIR)])
VERT=[i for i,(x,y,t) in enumerate(DIR) if x==0 and t==0]

def mass(u,initial,side=0):
    x,y,t=u
    if not axis(u):
        return 8
    if t:
        return 46
    return (45 if initial else 34) + (8 if y else -8)*(side>0)

def coef(i,initial,side=0):
    x,y,t=DIR[i]
    if initial and t<0:
        return F(0)
    if side and i>=12 and i not in VERT:
        return F(0)
    c=int(C[i]) if not side else (3 if i<12 else -3)
    return (F(mass(DIR[i],initial,side),15000) if i<12 else F(1))*W**c

def weight(i,l):
    x,_,t=DIR[i]
    return S**x * V**(x,-x,t,-t,x-t,t-x)[l]

def shape(side):
    # Round all step weights up for each linear form and type of move.
    index=np.arange(P)
    table=[]
    for ini in (False,True):
        item=[]
        for dx in (0,-1,1):
            js=[i for i,u in enumerate(DIR) if u[0]==dx]
            choices=[]
            for bit in range(1+(dx!=0)):
                dz=arr([side*(y+bit*x) for x,y,t in DIR])
                ix=arr(js)
                z=np.arange(D)[:,None]+dz[ix]
                src=z.clip(0,D-1)
                q=arr([[ceiling(weight(i,l)*coef(i,ini)) for i in js] for l in range(6)])
                q=q[:,None,:,None]*(z[None,:,:,None]>=0)
                assert q.max()<=K
                # Only depth one can end the excursion.
                end=[i for i in js if dz[i]==-1]
                if end:
                    last=G[:,end].copy()
                    for h in range(12,24):
                        for k,i in enumerate(end):
                            if i>=12 and h not in VERT:
                                last[h,k]=0
                    stop=last @ arr([[[ceiling(weight(i,l)*coef(i,ini,side)
                                               *W**(-((r+(3 if i<12 else -3))%P)))
                                        for r in range(P)] for i in end] for l in range(6)])
                else:
                    stop=np.zeros((6,24,P),dtype=np.int64)
                assert 0<=stop.min()<=stop.max()<K
                enter=arr([i for i in js if dz[i]==1])
                first=arr([[ceiling(weight(int(i),l)*coef(int(i),ini,side))
                            for i in enter] for l in range(6)])
                assert first.size==0 or first.max()<K
                # An unmarked first step is vertical.
                inirow=DIR.index((0,side,0))+12
                rule=G[inirow,ix].copy()
                for k,i in enumerate(js):
                    if i>=12 and i!=inirow:
                        rule[k]=0
                choices.append((G[:,ix],ix,src,q,(index+C[ix,None])%P,stop,enter,first,inirow,rule))
            item.append(choices)
        table.append(item)
    return table

def dynamic(table, bound, stop=False, after_entry=False):
    # Class D covers depth D and above. A decrease can lead to D-1 or stay in D.
    assert bound.min()>=0 and bound.max()<=2*K
    def move(info):
        g,ii,depth,q,res,last,_,_,row,rule=info
        y=bound[:,depth[:,:,None],ii[None,:,None],res[None,:,:]]
        y[:,-1]=np.maximum(y[:,-1],bound[:,D-1,ii[:,None],res])
        # Each product is at most 2e18. Divide before summing the terms.
        y=(y*q+K-1)//K
        z=g@y
        if stop:
            z[:,0]+=last
        if after_entry:
            z[:,0,row]=rule@y[:,0]
        return z
    z=np.maximum.reduce([sum(np.maximum.reduce([move(a) for a in group])
                         for group in item) for item in table])
    return z

def returns(side):
    table=shape(side)
    f=np.zeros((6,D,24,P),dtype=np.int64)
    for turn in range(1200):
        nxt=dynamic(table,f,stop=True)
        if np.all(nxt<=f):
            break
        f=nxt+15
    else:
        raise ArithmeticError('No supersolution found')
    assert np.all(dynamic(table,f,stop=True)<=f)
    # Entry, three compulsory interior steps, then at least one exit.
    for i in range(3):
        f=dynamic(table,f,after_entry=(i==2))
    assert 0<=f.min() and f.max()<=2*K
    def start(info):
        i,q=info[6:8]
        a=f[:,0,i,np.where(i<12,3,-3)%P]
        return ((q*a+K-1)//K).sum(axis=1)
    val=np.maximum.reduce([sum(np.maximum.reduce([start(a) for a in group])
                            for group in item) for item in table])
    print('Long returns',side,'iterations',turn,'six numerators over',K,val,flush=True)
    return F(int(val.sum()),K)


def short():
    # Relax time and hold each of the eight drops fixed throughout the word.
    acc=[F(0) for _ in range(256)]
    full=(1<<256)-1
    index={}
    for x in range(-4,5):
        for y in range(-4,5):
            for sg in (0,1,-1):
                key=0
                for code in range(256):
                    h=((code>>(x+4)) & ((1<<(-x))-1)).bit_count() if x<0 else -(code>>4 & ((1<<x)-1)).bit_count()
                    if (sg==0 and y==h) or sg*(y-h)>0:
                        key |= 1<<code
                index[x,y,sg]=key
    sums={}
    for length in (3,4):
        for steps in product(range(12),repeat=length):
            path=[(0,0,0)]
            for i in steps:
                nxt=plus(path[-1],ST[i])
                if nxt in path:
                    break
                path.append(nxt)
            if len(path)!=length+1:
                continue
            x,y,t=path[-1]
            for sg in (-1,1):
                flags=full & index[x,y,0]
                for u,z,_ in path[1:-1]:
                    flags &= index[u,z,sg]
                if not flags:
                    continue
                val=0
                for bits in range(1<<length):
                    ids=[i+(0 if bits>>k&1 else 12) for k,i in enumerate(steps)]
                    if any(ids[k]>=12 and ids[k] not in VERT for k in (0,-1)):
                        continue
                    if any(ids[i]>=12 and ids[j]>=12 and ids[j] not in VERT for i,j in ((0,1),(-1,-2))):
                        continue
                    if not all(G[i,j] for i,j in zip(ids,ids[1:])):
                        continue
                    excess=sum(((3 if i<12 else -3) if k in (0,length-1) else int(C[i]))
                               for k,i in enumerate(ids))
                    if excess<0:
                        continue
                    val+=prod(mass(DIR[i],True,sg if k in (0,length-1) else 0)
                              if i<12 else 15000 for k,i in enumerate(ids))
                if val:
                    sums[flags]=sums.get(flags,F(0))+F(val,15000**length)*S**x*V**norm(x,t)
    for flags,val in sums.items():
        for i in range(256):
            if flags>>i&1:
                acc[i]+=val
    print('Lengths 3 and 4, numerator over',K,ceiling(max(acc)))
    return max(acc)

def middle_weights():
    # Direct jumps and two-step returns with one mark are resolved by direction.
    # Two marks contribute to the residual mass.
    mass2=2*F(130,15000)**2*(V*S)**2
    z={(1,0):185,(-1,0):185,(0,1):157,(0,-1):157,(1,1):16,(-1,-1):16}
    return {j:F(m,15000)*S**j[0]*V for j,m in z.items()},mass2

def belt(rest,multiple,R=9):
    # Group long and cross-profile runs into one extra state.
    z,_=middle_weights()
    pts=[(x,t) for x,t in product(range(-R,R+1),repeat=2) if norm(x,t)<=R]
    def n(a):
        return norm(*a)
    def ax(a):
        return 0 in a or a[0]==a[1]
    def ok(a,j,b):
        if a is None or b is None:
            return True
        l,r=plus(a,j),plus(j,b)
        f=plus(l,b)
        if not all(map(n,(l,r,f))):
            return False
        if n(a)+n(b)>min(n(f)+1,n(l)+n(r)):
            return False
        if ax(a) and (n(l)+1==n(a) or n(f)+n(r)==n(a)):
            return False
        if ax(b) and (n(r)+1==n(b) or n(f)+n(l)==n(b)):
            return False
        return True
    rays=[S/V,S/V,1/V,1/(S*V),1/(S*V),1/V]
    total=1+sum(r/(1-r)/(1-rays[(i+1)%6]) for i,r in enumerate(rays))
    runs=[S**x/V**norm(x,t) for x,t in pts]
    runs.append(total-sum(runs)+(2*total/(V**J-1) if multiple else 0))
    pts.append(None)
    assert min(runs)>0
    jumps=[[up(rest*K)+sum(ceiling(m) for j,m in z.items() if ok(a,j,b))
            for b in pts] for a in pts]
    # Floating point proposes a vector. The row checks use Python integers.
    mat=np.asarray(jumps,dtype=float)*np.array(list(map(float,runs)))/K
    p=np.ones(len(runs))
    for _ in range(32):
        p=mat@p
        p/=max(p)
    b=[max(1,round(10**9*u)) for u in p]
    rb=[ceiling(i*j) for i,j in zip(runs,b)]
    rho=max(F(sum(x*y for x,y in zip(row,rb)),K*K*v) for row,v in zip(jumps,b))
    print('Multiple' if multiple else 'Single', 'profile(s), states',len(pts),'contraction scaled by',K,ceiling(rho))
    return rho


def bulk():
    rho=F(0)
    for l in range(6):
        q=[ceiling(max(coef(i,False),coef(i,True))*weight(i,l)) for i in range(24)]
        mat=G*np.array(q,dtype=float)/K
        x=np.ones(24)
        for _ in range(60):
            x=mat@x
            x/=max(x)
        p=[max(1,round(K*i)) for i in x]
        r=max(F(sum(int(G[i,j])*q[j]*p[j] for j in range(24)),K*p[i]) for i in range(24))
        assert max(p)<=2*min(p)
        endpoint=sum(max(coef(i,t,h) for t in (True,False) for h in (-1,1))
                     *weight(i,l) for i in range(24))
        assert endpoint<=3
        rho=max(rho,r)
    print('Interior, largest contraction scaled by',K,ceiling(rho))
    assert rho < F(99,100)
    cross=6*3*2*3*100*V**J*F(99,100)**(GAP-2)
    print('Between profiles, upper bound scaled by',K,ceiling(cross))
    assert cross<F(1,K)
    return cross

def certificate():
    cross=bulk()
    r=returns(1)+returns(-1)+short()+middle_weights()[1]
    print('Unresolved mass, upper bound scaled by',K,ceiling(r))
    assert ceiling(r)<=31577204
    assert ceiling(belt(r,False))<=962490148
    assert ceiling(belt(r+cross,True))<=964490067


def circuit_tests():
    # Backward circuit propagation is separate from the transfer bounds.
    from layouts import signatures, projected, bits
    counts=[0,0]
    def trial(hs,swap,T=2,corrupt=False):
        n=len(hs[0])
        h=np.array(hs)
        H=np.sum(np.arange(n)[:,None]>=h[:,None,:],axis=0)%2
        v=H[:-1,1:].copy()
        if corrupt:
            H[n//2,:]=np.arange(n)%2
        owners=(np.r_[H.ravel(),v.ravel()]^swap).tolist()
        s=projected(signatures(n,T,owners,True),n,T,False)
        N=n*(n-1)
        length=(T+1)*N
        mask=(1<<length)-1
        if corrupt:
            return max((w&mask).bit_count() for w in s)
        def loc(i):
            return (i%(n-1)+1,i//(n-1)%n,i//N)
        def port(u):
            return any(b[u[0]]==u[1] for b in hs)
        for sig,w in s.items():
            path=[loc(i) for i in bits(sig&mask)]
            if len(path)==1:
                assert path[0][0]==(1 if sig>>length else n-1)
                continue
            assert len(path)==2 and sig>>length==0
            a,b=path
            u=tuple(y-x for x,y in zip(a,b))
            assert u in ST
            if port(a) and port(b):
                if axis(u):
                    limit=141 if u[2] else 140
                else:
                    limit=103 if u[1] else 8
            else:
                side=0
                if port(a) or port(b):
                    e,r=(a,b) if port(a) else (b,a)
                    g=next(g for g in hs if g[e[0]]==e[1])
                    side=r[1]-g[r[0]]
                    assert abs(side)==1
                limit=mass(u,min(a[2],b[2])==0,side)
            assert w<=limit,(hs,swap,a,b,w,limit)
        counts[0]+=1
        counts[1]+=len(s)
    for steps in product((0,1),repeat=7):
        start=4+(sum(steps)+1)//2
        hh=[start,start]
        for b in steps:
            hh.append(hh[-1]-b)
        if 1<=min(hh)<=max(hh)<=8:
            for swap in (0,1):
                trial([hh],swap)
    for swap in (0,1):
        trial([[5-(max(0,i-1)//4) for i in range(17)],
               [13-(max(0,i-1)//3) for i in range(17)]],swap,T=3)
    assert trial([[4]*9],0,corrupt=True)==4
    print('Circuit tests, layouts and signatures',counts,
          'four detectors in the alternating control',flush=True)


def test_phase():
    # This small winding band tests the phase sign and local weights.
    from layouts import lattice, mask, bits, projected, signatures
    n,T,w=35,2,14
    lower=np.array([18-max(0,(i-1)//2) for i in range(n)])
    y=np.arange(n)[:,None]
    H=(lower<=y)&(y<lower+w)
    assert not H.all(axis=1).any()
    B=np.r_[H.ravel(),H[:-1,1:].ravel()]
    g=lower+w//2
    q=w//2-5
    N=n*(n-1)
    l=N*(T+1)
    Z,X=lattice(n)
    for shift in range(w):
        P=lower+shift
        path=mask(int(i+n*gy) for i,gy in enumerate(P))
        path^=mask(int(n*n+i-1+(n-1)*P[i]) for i in range(1,n) if P[i]<P[i-1])
        assert all(B[i] for i in bits(path))
        assert all((path&mask(c)).bit_count()%2==0 for c in Z)
        assert (path&mask(n*i for i in range(n))).bit_count()%2==1
    sigs=projected(signatures(n,T,B.tolist(),False),n,T,True)
    # Deform the bottom logical X by the faces below g.
    # Sum over time to obtain the final face signs.
    low=mask(i for i in range(l) if (i%N)//n<g[i%n])
    axes={(1,0,0):34,(0,1,0):34,(0,0,1):66,(1,0,-1):8,(0,1,-1):8,(1,1,0):8}
    axes.update({tuple(-a for a in k):z for k,z in list(axes.items())})
    count=0
    for z,mass0 in sigs.items():
        pts=[(i%n,i%N//n,i//N) for i in bits(z&((1<<l)-1))]
        sep=[y-g[x] for x,y,t in pts]
        logical=((z&low).bit_count()^(z>>l))&1
        if not any(-q<=a<q for a in sep):
            assert not logical
            continue
        assert len(pts)==2 and logical==int((sep[0]<0)!=(sep[1]<0))
        d=tuple(b-a for a,b in zip(*pts))
        assert mass0<=axes[d],(pts,mass0)
        count+=1
    for a,b,c in [(35,34,97),(66,66,133),(8,8,47)]:
        assert (a+b)**2*10**6<=c*c*15000*a
    assert 4*97+2*133+6*47==936
    print('Phase, paths inside a band with no full row',w,'incident signatures',count,flush=True)

def test_short_bounds():
    from collections import Counter
    for left,right in product((0,1),repeat=2):
        heights={-1:left,0:0,1:-right}
        # Outgoing degree at a port and incoming degree from depth one.
        for side,start in product((1,-1),(0,1)):
            a=0
            for u in ST:
                x,y,t=u
                end=(side*start+y-heights[x])*side
                if end==1-start:
                    a+=mass(u,True,side)
            assert a<=130
        currents=Counter()
        for x,y,t in ST:
            if heights[x]==y:
                currents[x,t]+=141 if t and not x else (8 if t else (103 if y else 140))
        for i,j in product(range(12),repeat=2):
            for marked in (0,1):
                if (j,i)[marked] not in VERT:
                    continue
                x,y,t=plus(ST[i],ST[j])
                if (x,y,t)==(0,0,0) or heights[x]!=y:
                    continue
                side=ST[i][1]-heights[ST[i][0]]
                if side:
                    assert abs(side)==1
                    currents[x,t]+=mass(ST[(i,j)[marked]],True,side)
        z,_=middle_weights()
        assert currents.keys()==z.keys()
        assert all(F(m,15000)*S**j[0]*V<=z[j] for j,m in currents.items())

if __name__=='__main__':
    test_short_bounds()
    test_phase()
    circuit_tests()
    certificate()
    print('OK')
