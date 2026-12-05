"""Deterministic finite checks and exponent witnesses for the rate-one Bell patch."""
import math
from fractions import Fraction as Q
from decimal import Decimal, localcontext

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import gammaln

LOG3 = math.log(3)
LOG2 = math.log(2)
RATES = (1e-3, 1e-4, 1e-5, 1e-6, 1e-9, 1e-12)
CUT = 120
TILT = 1e-7
COVERAGE_TILTS = (TILT, 1e-6, 1e-5, 1e-4, .001, .01, .1, .25, .5, 1.)
MARGIN = 1e-7

def entropy(x):
    if x in (0, 1):
        return 0.
    return -x*math.log(x)-(1-x)*math.log1p(-x)

def kl(x, p):
    return -entropy(x)-x*math.log(p)-(1-x)*math.log1p(-p)

def mgf(p,t):
    return math.log1p(p*math.expm1(t))

def phi(x):
    if x <= LOG3:
        return 0.
    return math.acosh((math.exp(x)+3*math.exp(-x))/2-1)

def first_masses(p):
    j,k=np.tril_indices(CUT+1)
    j,k=j[1:],k[1:]
    logmass=(j-1)*LOG3+gammaln(j+1)-gammaln(k+1)-gammaln(j-k+1)+k*math.log(p)+(j-k)*math.log1p(-p)
    return j,k,np.exp(logmass)

def thresholds(p,u,masses,a1=TILT,a2=TILT):
    j,k,mass=masses
    a=a1
    lam=math.log(u*(1-p)/(p*(1-u)))
    gap=kl(u,p)-LOG3
    if gap<=0 or lam<=a:
        raise ValueError("No summable path bound")
    gain=k-u*j
    use=gain>0
    finite=np.dot(mass[use],np.expm1(a*gain[use]))
    tail=a*math.exp(-(CUT+1)*gap)/(3*(-math.expm1(-gap))*math.e*(lam-a))
    delta1=math.log1p(finite+tail)/a+MARGIN
    theta=2*math.sqrt(p*(1-p))
    a=a2
    y=3*theta
    if y*math.exp(a)>=1:
        raise ValueError("No residual coverage bound")
    growth=theta**2*y*math.expm1(a)/((1-y)*(1-y*math.exp(a)))
    delta2=(mgf(p,a)+2*math.log1p(growth))/a+MARGIN
    return delta1,delta2

def optimize_row(p):
    masses=first_masses(p)
    u0=brentq(lambda u:kl(u,p)-LOG3,p,.95)
    joint=kl(1-u0,p)-LOG3
    def candidate(u,a1=TILT,a2=TILT):
        d1,d2=thresholds(p,u,masses,a1,a2)
        loss=2*d1+(1-u)*d2
        if loss>=1-u-p or kl(1-u,p)<=LOG3:
            return -10.,0.,d1,d2
        tstar=math.log((1-u)*(1-p)/(p*u))
        def score(t):
            x=(1-u)*t-mgf(p,t)
            return phi(x)-loss*t
        # Search only over useful inclinations up to the maximizer of x.
        lower=brentq(lambda t:(1-u)*t-mgf(p,t)-LOG3,0,tstar)
        opt=minimize_scalar(lambda t:-score(t),bounds=(lower,tstar),method='bounded',
                            options={'xatol':2e-11})
        return score(opt.x),opt.x,d1,d2
    grid=np.linspace(u0+2e-5,min(.72,u0+.25),181)
    scores=[candidate(v)[0] for v in grid]
    ix=int(np.argmax(scores))
    left=grid[max(0,ix-1)];right=grid[min(len(grid)-1,ix+1)]
    u=minimize_scalar(lambda z:-candidate(z)[0],bounds=(left,right),method='bounded',
                      options={'xatol':1e-12}).x
    # Piecewise-smooth finite sums have kinks at k/j.
    tried=[u,grid[ix]]+[k/j for j in range(1,36) for k in range(1,j) if left<k/j<right]
    u=max(tried,key=lambda z:candidate(z)[0])
    u=round(float(u),9)
    # Each coverage tilt affects only its own quota. Minimize them separately.
    best=[]
    for index in (0,1):
        feasible=[]
        for tilt in COVERAGE_TILTS:
            a1,a2=(tilt,TILT) if index==0 else (TILT,tilt)
            try:
                quotas=thresholds(p,u,masses,a1,a2)
            except ValueError:
                continue
            feasible.append((quotas[index],tilt))
        best.append(min(feasible)[1])
    a1,a2=best
    score,t,d1,d2=candidate(u,a1,a2)
    # Decimal upper envelopes for the two quotas are checked independently below.
    d1=math.ceil(d1*1e8)/1e8;d2=math.ceil(d2*1e8)/1e8;t=round(float(t),8)
    loss=2*d1+(1-u)*d2
    score=phi((1-u)*t-mgf(p,t))-loss*t
    return dict(p=p,u=u,a1=a1,a2=a2,d1=d1,d2=d2,t=t,score=score,joint=joint,
                full=-math.log(2*math.sqrt(p*(1-p))))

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
        assert abs(float(score.lo)-row['score'])<1e-10
        assert (score+th.ln()).lo>0
        return score.lo,score.hi


def kleitman_max(n,d):
    if d>=n:return 1<<n
    k=d//2
    return (1+d%2)*sum(math.comb(n-d%2,j) for j in range(k+1))

def ball(n,r,center=0):
    return {v for v in range(1<<n) if (v^center).bit_count()<=r}

def pair_checks():
    cases=0
    for n in (4,6,8,10):
        cube=np.arange(1<<n);w=np.array([int(v).bit_count() for v in cube])
        def diameter(data):
            vs=np.array(sorted(data));dist=w[vs[:,None]^vs[None,:]]
            i,j=np.unravel_index(np.argmax(dist),dist.shape)
            return int(vs[i]),int(vs[j]),int(dist[i,j])
        for d in range(n+1):
            family=ball(n,d//2)
            if d%2:family|=ball(n,d//2,1)
            if d==n:family=set(range(1<<n))
            assert len(family)==kleitman_max(n,d) and diameter(family)[2]==d
        # Exhaustively test all nonempty subsets in dimension four.
        if n==4:
            for mask in range(1,1<<16):
                family={int(v) for v in cube if (mask>>int(v))&1}
                assert len(family)<=kleitman_max(n,diameter(family)[2])
        for rho in (.125,.25,.5,.75):
            b=int(n*rho)
            for mode in ('prefix','nonlinear','weight'):
                cells=(cube%(1<<b) if mode=='prefix' else
                       ((cube*cube+3*cube+7)^(cube>>2))%(1<<b) if mode=='nonlinear' else w%(1<<b))
                for m in np.unique(cells):
                    C=cube[cells==m]
                    # Decision set includes a near-neighbour of each sender in C'.
                    D=(cube[(cube*7+3)%13<7] if mode!='weight' else cube[w<=n//2])
                    dist=w[C[:,None]^D[None,:]]
                    good=C[dist.min(axis=1)<=1]
                    if not len(good):continue
                    a,bword,delta=diameter(good)
                    assert len(good)<=kleitman_max(n,delta)
                    v=int(D[np.argmin(w[a^D])])
                    assert (v^bword).bit_count()>=delta-1
                    for p in (Q(1,1000),Q(1,10),Q(1,3)):
                        # Integer numerators for the alternative BSC, denominator den^n.
                        num,den=p.numerator,p.denominator
                        dist_alt=n-(bword^v).bit_count()
                        alt_atom=num**dist_alt*(den-num)**(n-dist_alt)
                        k=min(n,n-delta+1)
                        assert alt_atom>=num**k*(den-num)**(n-k)
                        weights=[num**j*(den-num)**(n-j) for j in range(n+1)]
                        k0=w[a^D]; k1=n-w[bword^D]
                        mass0=sum(weights[i] for i in k0);mass1=sum(weights[i] for i in k1)
                        assert mass1>=alt_atom
                        # Uniform likelihood cap on a tested event and exact change of measure.
                        cap=max(int(j)-int(i) for i,j in zip(k0,k1))
                        multiplier=((den-num)/Q(num))**cap
                        assert mass0<=mass1*multiplier
                    cases+=1
                # Greedy pairing leaves an anticode in every remainder.
                cutoff=max(1,n//3)
                used=0
                for m in np.unique(cells):
                    rest=set(cube[cells==m].tolist());original=len(rest)
                    while len(rest)>=2:
                        a,c,dm=diameter(rest)
                        if dm<cutoff:break
                        rest.remove(a);rest.remove(c);used+=2
                    assert len(rest)<=kleitman_max(n,cutoff-1)
                assert used>=len(cube)-(1<<b)*kleitman_max(n,cutoff-1)
    return cases

def posterior_checks():
    # Top half of n=3: three horizontal edges then two vertical contact edges.
    # Interior checks: {h0,h1,v0} and {h1,h2,v1}.
    size=32
    syn=[((i&11).bit_count()%2)+2*((i&22).bit_count()%2) for i in range(size)]
    count=0
    for p in [Q(str(x)) for x in RATES]+[Q(1,10),Q(1,3)]:
        prob=[p**i.bit_count()*(1-p)**(5-i.bit_count()) for i in range(size)]
        sectors=[sum(v for i,v in enumerate(prob) if syn[i]==s) for s in range(4)]
        residual=[Q(0)]*size
        for j in range(size):
            marginal=Q(0)
            for i in range(size):
                if syn[i]==syn[j]:
                    mass=prob[i]*prob[j]/sectors[syn[i]]
                    marginal+=mass;residual[i^j]+=mass
            assert marginal==prob[j]
        for mask in range(size):
            occupied=sum(v for i,v in enumerate(residual) if i&mask==mask)
            # Square to use only rationals, including at the empty mask.
            assert occupied**2<=(4*p*(1-p))**mask.bit_count()
            count+=1
    return count

def geometry_checks():
    # Coordinates (x,y), rough terminals at x=0,3; y=0 is the three-edge seam.
    def horizontal(y,mask):
        return [((x,y),(x+1,y)) for x in range(3) if mask>>x&1]
    def half(y,mask):
        return horizontal(y,mask)+[((x,0),(x,y)) for x in (1,2) if mask>>(x+2)&1]
    syn=lambda i:((i&11).bit_count()%2,(i&22).bit_count()%2)
    residual=[i for i in range(32) if syn(i)==(0,0)]
    checked=0
    for a in residual:
        for b in residual:
            for seam in range(8):
                projection=(a^b^seam)&7
                hat=min((projection,7^projection),key=int.bit_count)
                if hat==projection:continue
                graph={}
                for v,z in half(1,a)+half(-1,b)+horizontal(0,seam^hat):
                    graph.setdefault(v,[]).append(z);graph.setdefault(z,[]).append(v)
                def paths(v,path):
                    if v[0]==3:yield path;return
                    for z in graph.get(v,[]):
                        if z not in path:yield from paths(z,path+[z])
                logical=next(path for v in graph if v[0]==0 for path in paths(v,[v]))
                j=len(logical)-1
                seam_length=sum(x[1]==y[1]==0 for x,y in zip(logical,logical[1:]))
                assert j>=3 and projection.bit_count()+hat.bit_count()==3
                for u,delta in ((Q(1,4),Q(1,3)),(Q(2,5),Q(3,4))):
                    assert u*(j-seam_length)+min(seam_length,3*delta)<=u*j+(1-u)*3*delta
                checked+=1
    # Generating function for unrestricted nonbacktracking walks at exp(lambda)=2.
    dirs=((1,0),(-1,0),(0,1),(0,-1))
    weights=(Q(2),Q(1,2),Q(1),Q(1));A=sum(weights)
    terms=[Q(1),A]
    last=list(weights)
    for j in range(2,11):
        last=[weights[i]*sum(last[k] for k in range(4) if
               (dirs[k][0]+dirs[i][0],dirs[k][1]+dirs[i][1])!=(0,0))
              for i in range(4)]
        terms.append(sum(last))
        assert terms[-1]==A*terms[-2]-(4 if j==2 else 3)*terms[-3]
    return checked


def frontier_checks():
    for n in (5,7,9,11,15):
        h=(n-1)//2; col=h+2
        # BFS to all free terminals from the single defect in the outermost row.
        from collections import deque
        start=(col,h);q=deque([start]);dist={start:0};ways={start:1};term=[]
        while q:
            x,y=q.popleft();v=(x,y)
            if x in (0,n) or y==0:
                term.append((dist[v],v,ways[v]));continue
            for z in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if z[1]>h:continue
                if z not in dist:
                    dist[z]=dist[v]+1;ways[z]=ways[v];q.append(z)
                elif dist[z]==dist[v]+1:ways[z]+=ways[v]
        best=min(t[0] for t in term);wins=[t for t in term if t[0]==best]
        assert wins==[(h-1,(n,h),1)]
        true=set(range(col));sample=set(range(col,n))
        assert (true^sample)==set(range(n)) and 0 not in sample and 0 in true
    return 5

def main():
    print('Exact posterior subset tests:',posterior_checks(),flush=True)
    print('Finite diametral decision cells:',pair_checks(),flush=True)
    print('Sewn logical witnesses:',geometry_checks(),flush=True)
    print('Hard-contact collisions:',frontier_checks(),flush=True)
    for p in (*RATES,0.0056518):
        row=optimize_row(p);interval_witness(row)
        delta=brentq(lambda d:entropy(d)/LOG2-.5,1e-10,.5)
        dp=(1-2*p)*math.log((1-p)/p)
        print(' '.join(f'{k}={v:.10g}' for k,v in row.items()),
              f'joint_path={phi(row["joint"]+LOG3):.10f}',
              f'Kleitman(rho=.5)={(1-2*delta)*dp:.10f}',flush=True)
    print('PASS')

if __name__=='__main__':
    main()
