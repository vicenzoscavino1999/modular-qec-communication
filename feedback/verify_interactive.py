"""Finite interactive protocols, exact combinatorial witnesses and entropy checks.

Run with Python 3.12 and NumPy. Entropies of enumerated finite laws use natural logs.
"""
import itertools
import math
from collections import Counter
from decimal import Decimal, localcontext
from fractions import Fraction as Q

import numpy as np

TOL = 4e-11


def dotbit(x, y):
    return (x & y).bit_count() % 2


def tree(size, depth, mode=0):
    """Return decision-refined leaves. The second question depends on the first answer."""
    leaves = []
    def branch(a, b, path):
        if not a or not b:
            return
        level = len(path)
        key = sum((i+1)*(v+1) for i,v in enumerate(path))
        if level == depth or (mode == 2 and level == 2 and path == (1,0)):
            for action in (0,1,2):
                d = [x for x in b if (dotbit(x,3+key)+2*dotbit(x,(5+2*key) | 1)+key+x%2) % 3 == action]
                if d:
                    leaves.append((tuple(a),tuple(d),action,path))
            return
        speaker = (level+mode%2) % 2
        mask = 1+((6+5*key+3*mode+2*level) % (size-1))
        for bit in (0,1):
            local = b if speaker else a
            sub = [x for x in local if dotbit(x,mask) == bit]
            branch(a if speaker else sub,sub if speaker else b,path+(bit,))
    branch(list(range(size)), list(range(size)), ())
    cover=np.zeros((size,size),dtype=int)
    for a,b,_,_ in leaves:
        cover[np.ix_(a,b)] += 1
    assert np.all(cover==1) and len({p for *_,p in leaves})<=2**depth
    assert all(sum(z==i for _,_,z,_ in leaves)<=2**depth for i in range(3))
    return leaves


def entropy(values):
    v=np.asarray(values)
    pos=v[v>0]
    return -float(pos@np.log(pos))


def kl(left,right):
    mask=left>0
    assert np.all(right[mask]>0)
    return float(left[mask]@np.log(left[mask]/right[mask]))


def row_inputs(p):
    """Exact 2-site laws, first mix by symmetric flags, then check against the BSC."""
    weights=[]; left=[]; right=[[],[]]
    for s in itertools.product((-1,0,1),repeat=2):
        weights.append(math.prod(2*p if k==-1 else (1-2*p)/2 for k in s))
        a=[Q(int(all(k==-1 or (x>>i)&1==k for i,k in enumerate(s))),2**s.count(-1)) for x in range(4)]
        left.append(a)
        for z in (0,1):
            right[z].append([a[x^(3*z)] for x in range(4)])
    base=[]
    for z in (0,1):
        exact=[[sum(weights[j]*left[j][u]*right[z][j][v] for j in range(9)) for v in range(4)] for u in range(4)]
        for u,v in itertools.product(range(4),repeat=2):
            k=(u^v^(3*z)).bit_count()
            assert exact[u][v]==p**k*(1-p)**(2-k)/4
        base.append(exact)
    return tuple(np.asarray(x,dtype=float) for x in (weights,left,right,base))


def stats(law,kernel):
    joint=kernel*law
    mass=joint.sum(axis=(1,2))
    assert np.allclose(kernel.sum(axis=0)[law>0],1,atol=1e-14,rtol=0)
    def mutual(parts,prior):
        parts=parts.reshape(len(mass),-1)
        return sum(q*kl(a/q,prior.ravel()) for q,a in zip(mass,parts) if q>0)
    info=mutual(joint,law)
    iu=mutual(joint.sum(axis=2),law.sum(axis=1))
    iv=mutual(joint.sum(axis=1),law.sum(axis=0))
    return mass,iu,iv,info


def conditional_rows(p,leaves,bits):
    sw,la,lb,base=row_inputs(p)
    p=float(p); prior=[1-p,p]; K=max(2,math.ceil(1/(2*p)-1e-13))
    tensor=np.zeros((len(leaves),4,4,4,4))
    af=[]; bf=[]
    for i,(a,b,_,_) in enumerate(leaves):
        av=np.isin(np.arange(16),a).reshape(4,4)
        bv=np.isin(np.arange(16),b).reshape(4,4)
        af.append(av); bf.append(bv)
        tensor[i]=av[:,:,None,None]*bv[None,None,:,:]
    af,bf=np.array(af),np.array(bf)
    budget=bits*math.log(2)+math.log(3)
    direct=[0.,0.]; conditioned=[0.,0.]; reflect=[0.,0.]
    actions=np.array([l[2] for l in leaves])
    good=err=hm=0.
    for z0,z1 in itertools.product((0,1),repeat=2):
        joint=(base[z0][:,None,:,None]*base[z1][None,:,None,:])
        prob=np.einsum('iabcd,abcd->i',tensor,joint)
        good+=prior[z0]*prior[z1]*sum(prob[actions==(z0^z1)])
        err+=prior[z0]*prior[z1]*sum(prob[actions==(1^z0^z1)])
        for j,k in itertools.product(range(9),repeat=2):
            m=np.einsum('iab,a,b->i',af,la[j],la[k])
            n=np.einsum('iab,a,b->i',bf,lb[z0,j],lb[z1,k])
            hm+=prior[z0]*prior[z1]*sw[j]*sw[k]*entropy(m*n)
    for t in (0,1):
        aa,bb=(af,bf) if t==0 else (af.transpose(0,2,1),bf.transpose(0,2,1))
        for zo,j in itertools.product((0,1),range(9)):
            a=aa@la[j]; b=bb@lb[zo,j]
            kernel=a[:,:,None]*b[:,None,:]
            vals=[stats(base[z],kernel) for z in (0,1)]
            for z in (0,1):
                weight=prior[zo]*sw[j]*prior[z]
                mass,iu,iv,ix=vals[z]; opposite=vals[1-z][0]
                d=kl(mass,opposite)
                assert d<=K*(iu+iv)-ix+TOL and K*(iu+iv)-ix<=(2*K-1)*ix+TOL
                # Check Jensen cancellation leaf by leaf, including supports with exact zeros.
                for jleaf,q in enumerate(mass):
                    if q==0: continue
                    post=base[z]*kernel[jleaf]/q
                    r,h=post.sum(axis=1),post.sum(axis=0)
                    mu=np.full(4,.25)
                    positive=post>0
                    assert math.isclose(float(post[positive]@np.log(kernel[jleaf][positive])),
                                        math.log(q)+kl(post.ravel(),base[z].ravel()),abs_tol=TOL)
                    assert math.log(opposite[jleaf])+TOL>=math.log(q)+kl(post.ravel(),base[z].ravel())-K*(kl(r,mu)+kl(h,mu))
                cond=0.
                for sj in range(9):
                    law=np.outer(la[sj],lb[z,sj])
                    _,u,v,x=stats(law,kernel)
                    assert abs(x-u-v)<TOL
                    cond+=sw[sj]*x
                assert cond+TOL>=p/(1-p)*ix and cond<=ix+TOL
                direct[t]+=weight*ix; conditioned[t]+=weight*cond; reflect[t]+=weight*d
    assert sum(conditioned)<=hm+TOL and hm<=budget+TOL
    assert sum(direct)<=(1-p)/p*budget+TOL
    dpi=(1-2*p)*math.log((1-p)/p)
    # Enumerate the actual, prior-weighted physical atoms independently in integer arithmetic.
    pi=Q(str(p)); h=pi.denominator-pi.numerator; k=pi.numerator
    den=16*pi.denominator**6
    decisions={(u,v):z for A,B,z,_ in leaves for u in A for v in B}
    joint_mass=[0,0,0]; mirror_mass=[0,0,0]
    for z0,z1,u,v in itertools.product(range(2),range(2),range(16),range(16)):
        label=z0^z1
        obs=decisions[u,v]
        flips=(u^v^((12*z0)^(3*z1))).bit_count()+z0+z1
        atom=k**flips*h**(6-flips)
        event=2 if obs==2 else int(obs!=label)
        joint_mass[event]+=atom
        mirror_mass[2 if event==2 else 1-event]+=atom
    assert sum(joint_mass)==den and mirror_mass==[joint_mass[1],joint_mass[0],joint_mass[2]]
    assert abs(good-joint_mass[0]/den)<TOL and abs(err-joint_mass[1]/den)<TOL
    assert good>0 and err>0
    lhs=(good-err)*math.log(good/err)
    assert lhs<=dpi+min(reflect)+TOL and lhs<=dpi+(2*K-1)*(1-p)*budget/(2*p)+TOL
    return len(leaves)


def channel_checks(p):
    sw,a,b,base=row_inputs(p)
    law=base[0].ravel()
    cond=np.array([np.outer(x,y).ravel() for x,y in zip(a,b[0])])
    def hb(x):
        x=np.clip(x,0,1)
        with np.errstate(divide='ignore',invalid='ignore'):
            return -np.where(x>0,x*np.log(x),0)-np.where(x<1,(1-x)*np.log1p(-x),0)
    def check(c):
        hy=hb(c@law)
        ix=hy-hb(c)@law
        i_s=hy-hb(c@cond.T)@sw
        assert np.all(ix-i_s+TOL>=float(p/(1-p))*ix)
    for start in range(0,65536,1024):
        check(((np.arange(start,start+1024)[:,None]>>np.arange(16))&1).astype(float))
    # All quarter-grid stochastic bit channels on a single pair, lifted to two sites.
    grid=np.array(list(itertools.product((0,.25,.5,.75,1),repeat=4)))
    check(grid[:,[2*(x&1)+(y&1) for x,y in itertools.product(range(4),repeat=2)]])
    K=max(2,math.ceil(1/(2*p)))
    for z in (0,1):
        for f,h in itertools.product(((0,0,0,4),(0,2,0,2),(1,2,3,4),(0,1,4,0),(2,2,2,2)),repeat=2):
            exact=Q(0)
            for a,b in itertools.product(range(4),repeat=2):
                j=(a^b^(3*z)).bit_count()
                exact+=f[a]**K*h[b]**K*p**j*(1-p)**(2-j)/4
            assert exact >= (Q(sum(f),4)*Q(sum(h),4))**K
            f=np.array(f,dtype=float); h=np.array(h,dtype=float)
            assert f@base[z]@h+TOL>=(np.mean(f**(1/K))*np.mean(h**(1/K)))**K


def alternating_checks():
    cases=0
    for k in (1,2):
        n=4*k+1; size=2**k; laws={}
        for s,v in itertools.product(range(size),repeat=2):
            spin=lambda x,j:1-2*((x>>j)&1)
            aa=[spin(s,j) for j in range(k) for _ in range(2)]
            bb=[1]+[x for j in range(k) for x in (spin(v,j),(-1)**(j+1))]
            word=[1]+[x for i in range(2*k) for x in (aa[i]*bb[i],aa[i]*bb[i+1])]
            d=(s^v).bit_count()
            assert word.count(-1)==k+2*d and word.count(1)==k+1+2*(k-d)
            # Recover both alternating prefix records from each physical lift.
            for sign in (1,-1):
                y=[sign*x for x in word]
                ap=bp=1
                for i in range(2*k):
                    ap*=y[2*i]*y[2*i+1]; bp*=y[2*i+1]*y[2*i+2]
                    assert ap==aa[i] and bp==bb[i+1]
            laws[s,v]=(word.count(-1),word.count(1))
        # Exhaust every directed rectangle with sufficiently massive projections, both decisions.
        for b in range(0,k+2):
            rad=math.ceil(math.sqrt(k*b*math.log(2)/2)+math.sqrt(k))
            for a_mask,d_mask in itertools.product(range(1,1<<size),repeat=2):
                C=[x for x in range(size) if a_mask>>x&1]
                D=[x for x in range(size) if d_mask>>x&1]
                if len(C)*2**b<size or len(D)*2**(b+1)<size: continue
                for z in (0,1):
                    assert min(laws[a,v][1-z] for a in C for v in D)<=k+1+4*rad
                cases+=1
        assert n in (5,9)
    print('Alternating row: all physical lifts and',cases,'directed rectangle tests.')


def odd_modes():
    p=Q(1,10); uniform=Q(1,8)
    A=[[Q(0) for _ in range(8)] for _ in range(4)]
    for x in range(32):
        s=dotbit(x,11)+2*dotbit(x,22)
        A[s][x%8]+=p**x.bit_count()*(1-p)**(5-x.bit_count())
    prob=[sum(row) for row in A]
    wal=[[sum(m*(-1)**dotbit(j,x) for x,m in enumerate(row))/q for j in range(8)] for row,q in zip(A,prob)]
    lam=[(1-2*p)**(2*j.bit_count())*sum(q*r[j]**2 for q,r in zip(prob,wal))**2 for j in (1,2,4,7)]
    ref=[q*uniform for q in prob for _ in range(8)]
    signed=[]; cache={}
    for i,j in itertools.product(range(32),repeat=2):
        u,U=divmod(i,8); v,V=divmod(j,8)
        def physical(w):
            return sum(a*b*p**(w^x^y).bit_count()*(1-p)**(3-(w^x^y).bit_count())
                       for x,a in enumerate(A[u]) for y,b in enumerate(A[v]))/(prob[u]*prob[v])
        w=U^V
        # Direct physical convolution cached below by syndrome and difference.
        key=u,v,w
        if key not in cache:
            cache[key]=4*(physical(w)-physical(w^7))
        K=cache[key]
        assert K==sum((1-2*p)**k.bit_count()*wal[u][k]*wal[v][k]*(-1)**dotbit(k,w) for k in (1,2,4,7))
        signed.append(ref[i]*ref[j]*K*(-1)**(w&1))
    def record(i):
        s,U=divmod(i,8)
        return 4*s+(s^((U^(U>>1))&3))
    for b in (1,2,3):
        sb=sum(sorted(lam,reverse=True)[:2**b])
        for mode in range(3):
            rules=tree(16,b,mode)
            out={(u,v):z for A0,B0,z,_ in rules for u in A0 for v in B0}
            adv=sum(signed[i*32+j]*(1 if z==0 else -1 if z==1 else 0)
                    for i,j in itertools.product(range(32),repeat=2) for z in [out[record(i),record(j)]])
            assert adv**2<=sb
    print('Bell n=3: all 1024 weighted kernel entries and nine exact signed tree bounds.')

def row_reconstruction():
    n=3
    edges=[((x,y),(x+1,y)) for y in range(3) for x in range(3)]
    edges += [((x,y),(x,y+1)) for y in range(2) for x in (1,2)]
    def contribution(part):
        out=Counter()
        for word in range(1<<len(part)):
            interior=seam=0
            for j,edge in enumerate(part):
                if not (word>>j)&1: continue
                for x,y in edge:
                    if x in (0,n): continue
                    if y==1: seam^=1<<(x-1)
                    else: interior^=1<<((0 if y==0 else 2)+x-1)
            if not interior: out[seam]+=1
        return out
    a=contribution([e for e in edges if e[0][1]>=1])
    b=contribution([e for e in edges if e[0][1]<1])
    assert len(a)==len(b)==4 and len(set(a.values()))==len(set(b.values()))==1
    def diff(u): return (u^(u>>1))&3
    def prefix(u): return (u^((u<<1)&2))
    for x,y in itertools.product(range(8),repeat=2):
        for am,bm in itertools.product(range(4),repeat=2):
            # Time-2 cumulative syndrome is the XOR of both physical rows.
            bs=bm^diff(x^y)
            for first,second,raw in ((am,am^diff(x),x),(am^bm,(am^diff(x))^bs,y)):
                assert prefix(first)^prefix(second)==((raw>>1)^(3*(raw&1)))
            assert sum(a[bm^r]*b[bs^r] for r in range(4))==2**7
    print('Destructive row: two local raw-word fibers, 64 histories and all 16 mask pairs.')


def pairings():
    tests=0
    for N in (2,4,6):
        size=2**N
        for depth in (1,2,3):
            for mode in range(3):
                leaves=tree(size,depth,mode)
                for threshold in range(1,N):
                    rad=(threshold-1)//2
                    bound=(N+1)*sum(math.comb(N,i) for i in range(rad+1))
                    for C,D,z,_ in leaves:
                        if z==2: continue
                        for p in (Q(1,10),Q(1,3)):
                            num=p.numerator; other=p.denominator-num
                            kernel=[num**j*other**(N-j) for j in range(N+1)]
                            mass={u:sum(kernel[(u^v).bit_count()] for v in D) for u in C}
                            remaining=set(C)
                            while True:
                                eligible={u for u in remaining if any((u^a).bit_count()>=threshold for a in remaining)}
                                if not eligible: break
                                a=max(sorted(eligible),key=mass.get)
                                a1=next(i for i in sorted(remaining) if (a^i).bit_count()>=threshold)
                                assert a1 in eligible and mass[a]>=mass[a1]
                                H=N-(a^a1).bit_count()
                                for v in D:
                                    assert kernel[N-(a1^v).bit_count()]*other**H>=kernel[(a^v).bit_count()]*num**H
                                remaining.difference_update((a,a1)); tests+=1
                            assert len(remaining)<=bound
                            assert all((u^v).bit_count()<threshold for u in remaining for v in remaining)
    print('Rate converse:',tests,'greedy pairs; all receiver atoms checked by integer products.')


def spatial_floors():
    for p in (Q(1,20),Q(3,20),Q(3,10),Q(9,20)):
        K=max(2,math.ceil(1/(2*p)))
        for b in (0,1,2,3):
            for style in (0,1,2):
                c=e=Q(0)
                for A,B,z,_ in tree(4,b,style):
                    if z==2: continue
                    for i,prior in ((0,1-p),(1,p)):
                        cell=sum(p**k*(1-p)**(2-k)/4 for a in A for v in B for k in [(a^v^(3*i)).bit_count()])
                        assert cell>=(Q(len(A)*len(B),16))**K
                        c+=prior*cell
                        if z!=i: e+=prior*cell
                if c: assert e/c>=p*(c/8)**(2*K+1)*Q(1,2**(2*K*b))


def small_comb(p,w,rho):
    b=int(w*rho); den=p.denominator; m=p.numerator; h=den-m
    def cutoff(reverse):
        words=0; k=-1
        for i in range(w//2):
            new=words+math.comb(w,i)
            if (2*new+1 if reverse else new+1)>2**(b-(2 if reverse else 0)): break
            k=i;words=new
        return k
    kr,kf=cutoff(True),cutoff(False)
    bins=[Counter(),Counter()]
    powers={z:[z**k for k in range(w+1)] for z in (h*h,m*m,h*m)}
    den_all=den**(2*w+1)
    for n00 in range(w+1):
        for n01 in range(w-n00+1):
            left=w-n00-n01
            base=math.comb(w,n00)*math.comb(w-n00,n01)*powers[h*m][left]
            P=h*base*powers[h*h][n00]*powers[m*m][n01]
            W=m*base*powers[m*m][n00]*powers[h*h][n01]
            for n11 in range(left+1):
                count=math.comb(left,n11); vweight=n01+n11; score=n00-n01
                if min(vweight,w-vweight)<=kr:
                    for z,value in ((0,P),(1,W)): bins[0][score,z]+=count*value
                key=(0,score) if left<=kf else (1,vweight)
                for z,value in ((0,P),(1,W)): bins[1][key,z]+=count*value
    alpha=min(Q(9,10),Q(sum(bins[0].values()),den_all))
    assert alpha>0 and sum(bins[1].values())==den_all
    def risk(table):
        atoms=[]
        for key in {k for k,z in table}:
            x,y=table[key,0],table[key,1]
            atoms.append((Q(min(x,y),x+y),Q(x+y,den_all)))
        remain=alpha; error=Q(0)
        for post,weight in sorted(atoms):
            take=min(remain,weight); error+=take*post;remain-=take
        assert remain==0
        return error/alpha
    return b,alpha,risk(bins[0]),risk(bins[1])


def entropy_greater(x,r):
    """h2(x)>r, with rational x,r and integer powers only."""
    k,n=x.numerator,x.denominator
    return n**(n*r.denominator)>(k**k*(n-k)**(n-k))**r.denominator*2**(n*r.numerator)


def finite_comb():
    w=10**12
    for p,rho in ((Q(1,20),Q(38,100)),(Q(1,10),Q(57,100)),(Q(1,5),Q(81,100))):
        q=2*p*(1-p); a=1-2*p**2/(p**2+(1-p)**2)
        # Strict upper comparisons follow also using a smaller right-hand threshold.
        assert not entropy_greater(p+Q(5,1000),rho-Q(6,1000))
        assert entropy_greater(q-Q(1,1000),rho+Q(65,1000))
        assert not entropy_greater(Q(5,1000),Q(49,1000))
        assert 0<p<q<Q(1,2) and a*(Q(5,4000)-Q(1,100000))-Q(1,10000)>Q(8,10000)
        assert (w+1).bit_length()+5 < w*Q(5,1000)
        # Bound rejection and discarded masses by negative powers of two, truncating at 20.
        def exp_upper(x): return Q(1,2**min(20,math.floor(x)))
        assert exp_upper(2*w*Q(5,1000)**2)+exp_upper(w*Q(2,10000)**2/2)<Q(1,10)
        omitted=2*exp_upper(2*w*Q(1,100000)**2)+exp_upper(w*Q(1,10000)**2/2)
        lost=int(w*Q(15,1000))-2*(w+1).bit_length()
        assert lost>20 and omitted+Q(1,2**20)<Q(1,10)
        d=(1-p)/p
        assert d.denominator==1 and d**min(3,int(w*Q(12,10000))-2)>2
        print(f'All-forward strict separation: w={w}, p={p}, bits={int(w*rho)}, coverage=9/10.')
        for n in (40,80):
            b,c,r,f=small_comb(p,n,rho)
            print(f'  w={n}, b={b}, c={float(c):.6f}, reverse={float(r):.9g}, forward-index={float(f):.9g}')



CUT=120
class Interval:
    """Decimal enclosure. Algebra and correctly rounded transcendentals are padded by one ulp."""
    def __init__(self, lo, hi=None):
        self.lo=Decimal(str(lo));self.hi=self.lo if hi is None else Decimal(str(hi))

    @staticmethod
    def bounds(lo,hi):
        return Interval(lo.next_minus(),hi.next_plus())

    def __add__(self,other):
        if not isinstance(other,Interval):other=Interval(other)
        return self.bounds(self.lo+other.lo,self.hi+other.hi)

    __radd__=__add__

    def __neg__(self):
        return Interval(self.hi.copy_negate(),self.lo.copy_negate())

    def __sub__(self,other):
        return self+(-other)

    def __rsub__(self,other):
        return (-self)+other

    def __mul__(self,other):
        if not isinstance(other,Interval):other=Interval(other)
        v=[a*b for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        return self.bounds(min(v),max(v))

    __rmul__=__mul__

    def __truediv__(self,other):
        if not isinstance(other,Interval):other=Interval(other)
        assert other.lo>0
        return self*self.bounds(1/other.hi,1/other.lo)

    def exp(self):
        return self.bounds(self.lo.exp(),self.hi.exp())

    def ln(self):
        assert self.lo>0
        return self.bounds(self.lo.ln(),self.hi.ln())

    def sqrt(self):
        assert self.lo>=0
        return self.bounds(self.lo.sqrt(),self.hi.sqrt())


def interval_witness(row):
    """Outward-round finite certificates, independently of binary64 optimization."""
    with localcontext() as ctx:
        ctx.prec=64
        p,u,d1,d2,t=[Interval(row[k]) for k in ('p','u','d1','d2','t')]
        a=Interval(row['a1']);one=Interval(1)
        lam=(u*(1-p)/(p*(1-u))).ln()
        I=u*(u/p).ln()+(1-u)*((1-u)/(1-p)).ln()
        ratio=3*(-I).exp()
        assert ratio.hi<1 and lam.lo>a.hi
        def powers(z,n):
            seq=[one]
            for _ in range(n):seq.append(seq[-1]*z)
            return seq
        pp=powers(p,CUT);pc=powers(1-p,CUT)
        ea=powers(a.exp(),CUT);eu=powers((-a*u).exp(),CUT)
        weighted=Interval(0)
        for j in range(1,CUT+1):
            for k in range(int(u.lo*j)+1,j+1):
                weighted+=pp[k]*pc[j-k]*(3**(j-1)*math.comb(j,k))*(ea[k]*eu[j]-1)
        tail=a*powers(ratio,CUT+1)[-1]/(3*(1-ratio)*one.exp()*(lam-a))
        assert (a*d1-(1+weighted+tail).ln()).lo>0
        a=Interval(row['a2'])
        th=2*(p*(1-p)).sqrt();y=3*th;ep=a.exp()
        assert (y*ep).hi<1
        growth=th*th*y*(ep-1)/((1-y)*(1-y*ep))
        assert (a*d2-(1-p+p*ep).ln()-2*(1+growth).ln()).lo>0
        x=(1-u)*t-(1-p+p*t.exp()).ln()
        z=(x.exp()+3*(-x).exp())/2-1
        spatial=(z+(z*z-1).sqrt()).ln()
        score=spatial-(2*d1+(1-u)*d2)*t
        assert float(score.hi-score.lo)<1e-45
        assert score.lo>Decimal('9.3091')
        assert (score+th.ln()).lo>0
        return score.lo,score.hi



def rate_check():
    row=dict(p='0.00001',u='0.142857143',a1='0.0000001',a2='0.0000001',
             d1='0.00560609',d2='0.00001168',t='13.21588692')
    lo,hi=interval_witness(row)
    with localcontext() as ctx:
        ctx.prec=64
        one=Interval(1); p=Interval(row['p'])
        # Strict lower bracket on delta; h2 is strictly increasing here.
        delta=Interval('.1100278')
        h=(0-delta*delta.ln()-(1-delta)*(1-delta).ln())/Interval(2).ln()
        assert h.hi<Decimal('.5')
        cap=(1-2*delta)*((1-p)/p).ln()
        assert cap.hi<Decimal('8.9795') and cap.hi<lo
        print('Rate-one lower >',str(lo)[:12],'; half-rate upper <',cap.hi.next_plus(),'.')


def block_laws():
    """Enumerate alternating blocks after the endpoint and local parity revelations."""
    for m in (2,3):
        side=1<<m
        for endpoint,parity in itertools.product((0,1),repeat=2):
            laws=[]
            for z in (0,1):
                mass=np.zeros((side,side))
                for tail in range(1<<(2*m)):
                    x=[z]+[(tail>>j)&1 for j in range(2*m)]
                    a=sum((x[2*j]^x[2*j+1])<<j for j in range(m))
                    b=sum((x[2*j+1]^x[2*j+2])<<j for j in range(m))
                    if x[-1]^z!=endpoint or a.bit_count()%2!=parity: continue
                    mass[a,b]+=math.prod((1 if x[j] else (3 if j%2 else 4)) for j in range(1,2*m+1))
                laws.append(mass/mass.sum())
            mask=laws[0]>0
            assert np.array_equal(mask,laws[1]>0)
            rows=mask.any(axis=1);cols=mask.any(axis=0)
            P,W=(x[np.ix_(rows,cols)] for x in laws)
            assert np.all(P>0) and np.all(W>0)
            def transport(src,dst,window):
                # Maximal coupling on the exterior, followed by target disintegration.
                idx=np.flatnonzero(rows if window==1 else cols)
                key=idx & ((side-1)^window)
                vals=np.unique(key)
                x=np.array([sum(src[key==k]) for k in vals])
                y=np.array([sum(dst[key==k]) for k in vals])
                common=np.minimum(x,y); mat=np.diag(common)
                if sum(x-common)>1e-14: mat+=np.outer(x-common,y-common)/sum(x-common)
                return np.array([[mat[np.searchsorted(vals,i),np.searchsorted(vals,j)]/x[np.searchsorted(vals,i)]
                                  *dst[l]/y[np.searchsorted(vals,j)] for l,j in enumerate(key)] for i in key])
            left=transport(W.sum(1),P.sum(1),1)
            right=transport(W.sum(0),P.sum(0),1<<(m-1))
            T=left.T@W@right
            assert np.all(T>0) and np.allclose(T.sum(1),P.sum(1)) and np.allclose(T.sum(0),P.sum(0))
            assert kl(T.ravel(),W.ravel())>=-TOL


def main():
    row_reconstruction()
    alternating_checks()
    block_laws()
    spatial_floors()
    odd_modes()
    pairings()
    for p in (Q(1,20),Q(3,20),Q(3,10),Q(9,20)):
        channel_checks(p)
        n=0
        for bits,mode in itertools.product((2,3),range(3)):
            n+=conditional_rows(p,tree(16,bits,mode),bits)
        print(f'Row p={p}: 65536 deterministic and 625 stochastic channels, 6 trees, {n} directed leaves.')
    rate_check()
    finite_comb()
    print('PASS')


if __name__=='__main__':
    main()
