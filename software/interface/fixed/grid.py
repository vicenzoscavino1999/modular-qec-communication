"""Integer construction and independent majorant check for the centred packet."""
from fractions import Fraction as Q
from pathlib import Path
import sys,hashlib,json
from collections import Counter
import numpy as np
if not __debug__:raise RuntimeError('Run without -O')
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'projection'/'independent'))
import label_masses,path_counts
V=Q(5,2)
C=range(1,13)
mod=22
res=range(mod)
scale=10**8
def up(z):return -(-z.numerator//z.denominator)
def rebuilt():
    _,_,small,medium=path_counts.tables()
    atlas=label_masses.jumps(small,medium)
    physical=[[Q(s) for s in row] for row in label_masses.witness()['extremos']]
    # Orient a crossing from the physical right to the left. Use the
    # active endpoint to count witnesses touching an absorbed region.
    start={};end={};J=Counter()
    out=Q()
    for k in C:
        right=[];left=[]
        for r in range(16):
            R=L=Q()
            group=Counter()
            for t in [2*r,2*r+1]:
                for (dx,dt),w in atlas[label_masses.cl(t)].items():
                    if 0<=t+dt<32:
                        dst=k-dx
                        if dst<1:R+=w
                        elif dst>12:L+=w
                        elif (dst,(t+dt)//2)!=(k,r):group[-dx,(t+dt)//2-r]+=w
            for v,w in group.items():J[v]=max(J[v],w)
            right.append(R);left.append(L)
        start[k]=2*physical[1][9+k]+max(right)
        end[k]=2*physical[0][22-k]+max(left)
    for t in range(32):
        for (dx,_),w in atlas[label_masses.cl(t)].items():out+=w*sum(1 for x in range(22,31) if x+dx<=9)
    extra=[Q(1446891786,10**12),32*31*86/Q('2.562')**31,
           32*(sum(physical[0][22:])+sum(physical[1][22:])),out]
    return start,end,J,extra

def length(u):return abs(u[0])+abs(u[1])
def cost2(x,y):return 254*abs(x)+255*abs(y)
def allowed(a,j,b):
    if a=='long' or b=='long':return True
    x,y=j
    if a=='wall' and b=='wall':return 254*(13-x)<cost2(x,y)
    if a=='wall' or b=='wall':
        h,t=b if a=='wall' else a
        return cost2(h,t)<=254*x+cost2(x+h,y+t) and cost2(h,t)<cost2(x,y)+254*(x+h)
    P,Q0,R,S=(-a[0],-a[1]),(0,0),j,(x+b[0],y+b[1])
    def span(i,k):return cost2(i[0]-k[0],i[1]-k[1])
    cost=span(P,Q0)+span(R,S)
    return cost<=span(P,R)+span(Q0,S) and cost<span(P,S)+span(Q0,R)


from fractions import Fraction as F
from collections import defaultdict
N=13
X=range(1,N)
def man(v):
    return abs(v[0])+abs(v[1])
def price(v):
    return 254*man(v)+abs(v[1])
def plus(a,b):
    return a[0]+b[0],a[1]+b[1]

def admissible(a,j,b,width=N):
    # 'side' is an initial or final boundary leg. 'far' forgets its displacement.
    # Rule 1 exchanges two pairings at no gain. Rule 2 bypasses the label:
    # equality there also allows one to erase the label.
    if 'far' in (a,b):return True
    if a==b=='side':
        return 254*(width-j[0])<price(j)
    if 'side' in (a,b):
        d=a if b=='side' else b
        return price(d)<=254*j[0]+price(plus(j,d)) and price(d)<price(j)+254*(j[0]+d[0])
    cost=price(a)+price(b)
    return cost<=price(plus(a,j))+price(plus(j,b)) and cost<price(j)+price(plus(a,plus(j,b)))

def old_rule(a,j,b):
    if 'far' in (a,b):return True
    if a==b=='side':return 254*(13-j[0])<=price(j)
    if 'side' in (a,b):
        d=a if b=='side' else b
        return price(d)<=254*j[0]+price(plus(j,d)) and price(d)<=price(j)+254*(j[0]+d[0])
    ax,at=a
    bx,bt=b
    dx,dt=j
    # Union of the projections of two closed intervals is separated if
    # their convex hull is longer than the sum of their two lengths.
    def apart(a,b,j):
        pp=(-a,0,j,j+b)
        return max(pp)-min(pp)>abs(a)+abs(b)
    if not (apart(ax,bx,dx) or apart(at,bt,dt)):return False
    return price(a)+price(b)<=min(price(plus(a,j))+price(plus(j,b)),
                                 price(j)+price(plus(a,plus(j,b))))

def solve(data,rad=6,lim=5,mod=22,scale=100000000,classic=False):
    start,end,jumps,other=data
    # Partition runs directly by start column and end column.
    short=sorted([(x,y) for x in range(-rad,rad+1) for y in range(-rad,rad+1)
                  if man((x,y))<=rad],key=lambda e:(man(e),e))
    states=short+['far','side']
    m=len(states)
    idx={s:i for i,s in enumerate(states)}
    regular=[]
    long=Counter()
    for src in X:
        for dst in X:
            for dt in range(-15,16):
                a=dst-src,dt
                length=man(a)
                floor=min(src,N-src)+min(dst,N-dst)
                if length>floor or (not classic and price(a)>254*floor):continue
                if length<=rad:
                    regular.append((idx[a],src-1,dst-1,length,up(scale/V**length)))
                else: long[src-1,dst-1,length]+=1
    i,x,y,d,f=np.array(regular,dtype=np.int64).T
    residues=np.arange(mod,dtype=np.int64)
    shifts=(residues[None,:]-d[:,None])%mod
    assert len(set(zip(i,x)))==len(i)
    group=defaultdict(Counter)
    for j,w in jumps.items():
        dx=j[0]
        length=man(j)
        group[dx,length][j]+=w*V**length
    # Each jump length contributes a matrix on run types,
    # Sum over both directions of time for the same cost and final column.
    near=[]
    distant=[]
    upper=0
    for (dx,l),tab in group.items():
        frm=slice(max(0,-dx),min(12,12-dx))
        to=slice(max(0,dx),min(12,12+dx))
        step=(residues+l)%mod
        factor=up(scale*sum(tab.values()))
        upper+=factor
        if l>lim:
            distant.append((frm,to,step,factor))
        else:
            assert sum(up(scale*v) for v in tab.values())<2**63
            matrix=np.zeros((m,m),dtype=np.int64)
            # Round each sign up to preserve an upper bound. Use integer matmul.
            for j,v in tab.items():
                check=old_rule if classic else admissible
                mask=np.array([[check(a,j,b) for b in states] for a in states],dtype=np.int64)
                matrix+=up(scale*v)*mask
            upper+=int(matrix.max())-factor
            near.append((frm,to,step,matrix))
    terminal=np.array([[up(scale*end[k]*V**(13-k-(r+13-k)%mod)) for r in residues.tolist()] for k in X],np.int64)
    last=np.array([[up(scale*V**(k-13-(r+k-13)%mod)) if k>=7 else 0 for r in residues.tolist()] for k in X],np.int64)
    deep=[(s,t,h,up(n*scale/V**h)) for (s,t,h),n in long.items()]
    bound=scale*max(sum(w for s,t,h,w in deep if s==u) for u in range(12))
    assert scale**2+scale<2**63 and bound+scale<2**63 and int(f.max())<=scale
    assert int(terminal.max())<=scale and int(last.max())<=scale
    # Increasing iteration on a finite integer grid. No floating point proposal.
    U=np.zeros((m,12,mod),np.int64)
    for iteration in range(1,501):
        assert 0<=int(U.min())<=int(U.max())<=scale
        R=np.zeros_like(U)
        R[i,x]=(f[:,None]*U[i[:,None],y[:,None],shifts]+scale-1)//scale
        for s,t,h,w in deep:
            R[-2,s]+=w*U[-2,t,(residues-h)%mod]
        R[-2]=(R[-2]+scale-1)//scale
        R[-1]=last
        assert int(R.max())*m<2**63
        sums=R.sum(axis=0)
        assert int(sums.max())*upper+scale*int(terminal.max())+scale<2**63
        acc=np.zeros_like(U)
        acc+=terminal*scale
        for frm,to,step,M in near:
            arg=R[:,to][:,:,step]
            acc[:,frm]+=(M@arg.reshape(m,-1)).reshape(arg.shape)
        for frm,to,step,w in distant:
            acc[:,frm]+=w*sums[to][:,step]
        nextU=(acc+scale-1)//scale
        assert (nextU>=U).all()
        if np.array_equal(nextU,U): break
        U=nextU
    else: raise ArithmeticError('fixed point')
    # Sum the first label or first correction run. All complete crossings
    # with a physical syndrome error have nonnegative balance.
    total=F()
    for k in X:
        if k<=6:total+=F(int(U[-1,k-1,(-k)%mod]),scale*V**k)
        total+=start[k]*V**k*F(int(sums[k-1,k%mod]),scale)
    charges=[up(w*10**12) for w in other+[16*total]]
    print('states, iterations, peak, correction classes',U.size,iteration,U.max(),m)
    print('ceilings at 1e-12',charges,'sum',sum(charges),'double',sum(charges)+charges[0],flush=True)
    return charges, U.astype(object)


def verify():
    old,T=solve(rebuilt())
    start,end,jumps,extra=rebuilt()
    small=sorted([(x,t) for x in range(-6,7) for t in range(-6,7) if abs(x)+abs(t)<=6],key=lambda v:(length(v),v))
    states=small+['long','wall']
    assert len(states)==len(T)
    # Exact common multiple for all corrections, including the last residue.
    den=scale*10**28
    R=np.zeros_like(T)
    for k in C:
        for dest in C:
            limit=254*(min(k,13-k)+min(dest,13-dest))
            for t in range(-15,16):
                v=dest-k,t
                if cost2(*v)>limit:continue
                b=length(v)
                typ=states.index(v) if b<=6 else 85
                f=Q(den,scale)/V**b
                assert f.denominator==1
                R[typ,k-1]+=np.roll(T[typ,dest-1],b)*int(f)
        if k>=7:
            for r in res:
                final=den/V**(13-k+(r-(13-k))%mod)
                assert final.denominator==1
                R[-1,k-1,r]=int(final)
    total=R.sum(axis=0)
    # Verify all 22,968 inequalities from the right endpoint. No int64 products.
    coeff=15000**17*2**26
    work=np.zeros_like(T)
    for k in C:
        for r in res:
            leg=13-k
            work[:,k-1,r]=up(end[k]*V**(leg-(leg+r)%mod)*den*coeff)
    for j,w in jumps.items():
        b=length(j)
        wt=coeff*w*V**b
        assert wt.denominator==1
        masking={}
        if b<=5:
            for i,a in enumerate(states):
                selected=tuple(idb for idb,B in enumerate(states) if allowed(a,j,B))
                masking.setdefault(selected,[]).append(i)
        for k in C:
            dest=k+j[0]
            if dest not in C:continue
            allterms=total[dest-1]
            if b>5:
                work[:,k-1]+=int(wt)*np.roll(allterms,-b)
            else:
                for selection,members in masking.items():
                    if selection:
                        term=R[list(selection),dest-1].sum(axis=0)
                        work[members,k-1]+=int(wt)*np.roll(term,-b)
    gaps=T*(den//scale*coeff)-work
    assert gaps.min()>=0
    cost=Q()
    for k in C:
        if k<7:cost+=Q(T[86,k-1,(-k)%mod],scale)/V**k
        cost+=start[k]*V**k*Q(total[k-1,k],den)
    terms=[up(w*10**12) for w in extra+[16*cost]]
    assert all(a<=b for a,b in zip(terms,old))
    assert sum(old)==7243022774 and sum(old)+old[0]==8689914560
    return dict(states=T.size,nonnegative=int(np.sum(gaps>=0)),equalities=int(np.sum(gaps==0)),jumps=len(jumps),
                numerator_per_trillion=terms,upper=sum(terms),claimed=sum(old),both_orientations=sum(old)+old[0],
                table_hash=hashlib.sha256(T.astype('<i8').tobytes()).hexdigest())
if __name__=='__main__':
    result=verify()
    print('PASS',result)
    assert result==json.loads((D/'grid.json').read_bytes())
