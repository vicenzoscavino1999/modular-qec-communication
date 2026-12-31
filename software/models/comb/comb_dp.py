"""Exact comb type masses. No stochastic calculation in the finite-size curves."""

from __future__ import annotations

from decimal import Decimal,localcontext

from fractions import Fraction as F

from functools import lru_cache

from math import comb,log,log2

from pathlib import Path

import sys

from models.common import work
HERE = work()

WORK=HERE/'.comb'

WIDTHS=(4,6,8,12,16,24,32,48,64,96,128,160,200)

PS=(F(1,10),F(1,5))

COVER=('90','100')

def dec(x):
    return Decimal(x.numerator)/Decimal(x.denominator)

@lru_cache(None)
def constants(p):
    q=2*p*(1-p)
    with localcontext() as ctx:
        ctx.prec=85
        P=dec(p);Q=dec(q);one=Decimal(1);ln2=Decimal(2).ln()
        D=(1-2*P)*((1-P)/P).ln()
        H=-(Q*Q.ln()+(1-Q)*(1-Q).ln())/ln2
        # Positive root of the quadratic, with a cancellation-free formula.
        A=1-2*P; B=(1-Q-P)*(1-P)**2+(P+Q)*P**2
        C=Q*P**3
        x=2*C/(B+(B*B+4*A*C).sqrt())
        assert abs(x*(1-Q-P+x)*(1-P)**2-(Q-x)*(P-x)*P**2)<Decimal('1e-78')
        E0=sum(i*(i/j).ln() for i,j in zip((1-Q-P+x,P-x,Q-x,x),
                            (P*P,(1-P)**2,P*(1-P),P*(1-P))))
        ch=-(2*(P*(1-P)).sqrt()).ln()
        return dict(q=str(q),D=str(D),E0=str(E0),joint=str(2*D),H=str(H),
                    chernoff_zero=str(ch),chernoff_joint=str(2*ch),minimizer=str(x))

def entropy(x):return -x*log2(x)-(1-x)*log2(1-x) if 0<x<1 else 0.

def envelope(p,rho):
    c=constants(p);D,E,H=map(float,(c['D'],c['E0'],c['H']))
    if rho<=0:return dict(lower=D,upper=D,inverse_entropy=None)
    if rho>=H:return dict(lower=2*D,upper=2*D,inverse_entropy=0.)
    lo=0.;hi=.5
    for _ in range(70):
        x=(lo+hi)/2
        if entropy(x)>H-rho:hi=x
        else:lo=x
    d=(lo+hi)/2
    r=float(p*p/(p*p+(1-p)**2));ell=log((1-r)/r)
    return dict(lower=max(E+(2*D-E)*rho/H,2*D-2*ell*d),
                upper=2*D-(.5-r)*ell*d/2,inverse_entropy=d)

def typ(w,p,j):
    # |j/w-q| <= w^(-1/3); exact, including endpoints.
    if not w:return True
    q=2*p*(1-p)
    return abs(j*q.denominator-w*q.numerator)**3<=w*w*q.denominator**3

@lru_cache(None)
def bin_mass(n,p):
    a=p.numerator;c=p.denominator-a
    return tuple(comb(n,j)*a**j*c**(n-j) for j in range(n+1))

@lru_cache(maxsize=512)
def by_v(n,p,lo,hi):
    """Return masses by |V| for lo <= |U| <= hi under z=0, denominator den^(2n).
    Given the V word, the U weight polynomial exchanges one linear factor per step."""
    a=p.numerator;c=p.denominator-a
    poly=list(bin_mass(n,p));v_mass=bin_mass(n,p)
    out=[]
    for v in range(n+1):
        out.append(v_mass[v]*sum(poly[max(0,lo):hi+1]))
        if v==n:break
        quot=[poly[0]//c]
        for j in range(1,n):quot.append((poly[j]-a*quot[-1])//c)
        poly=[a*quot[0]]+[a*quot[j]+c*quot[j-1] for j in range(1,n)]+[c*quot[-1]]
    return tuple(out)

def mirrored(m):return [(x,m[len(m)-1-i]) for i,x in enumerate(m)]

@lru_cache(None)
def suffix(w,p):
    js=[i for i in range(w+1) if typ(w,p,i)]
    inside=by_v(w,p,min(js),max(js))
    total=[x*p.denominator**w for x in bin_mass(w,p)]
    outside=[x-y for x,y in zip(total,inside)]
    return tuple(mirrored(outside)+mirrored(inside))

@lru_cache(None)
def prefix_spec(k,p):
    if k==0:return (0,0,1)
    q=2*p*(1-p)
    # Escape <= 1/(20+floor(sqrt(k))), a deterministic vanishing allowance.
    from math import isqrt
    g=20+isqrt(k);N=q.denominator**k;cum=words=0
    for j,mass in enumerate(bin_mass(k,q)):
        cum+=mass;words+=comb(k,j)
        if g*(N-cum)<=N:break
    alphabet=words+int(j<k)
    if (alphabet-1).bit_length()>=k:return k,k,1<<k
    return (alphabet-1).bit_length(),j,alphabet

@lru_cache(None)
def prefix(k,p):
    bits,K,_=prefix_spec(k,p)
    if K==k:return tuple(mirrored(bin_mass(2*k,p)))
    a=p.numerator;c=p.denominator-a
    counts=[0]*(2*k+1)
    for u in range(K+1):
        factor=comb(k,u)<<u
        for j in range(k-u+1):counts[u+2*j]+=factor*comb(k-u,j)
    success=[m*a**i*c**(2*k-i) for i,m in enumerate(counts)]
    accepted=by_v(k,p,0,K)
    esc=[s*p.denominator**k-t for s,t in zip(bin_mass(k,p),accepted)]
    assert sum(success)+sum(esc)==p.denominator**(2*k)
    return tuple(mirrored(success)+mirrored(esc))

def spec(w,p,b):
    # A public split. Longest admissible prefix; exact type code or raw prefix,
    # one binary typicality bit for a nonempty suffix.
    if b==0:return dict(k=0,bits=0,cutoff=None,alphabet=1,suffix=0)
    k=max(i for i in range(w+1) if prefix_spec(i,p)[0]+int(i<w)<=b)
    bits,K,M=prefix_spec(k,p)
    return dict(k=k,bits=bits+int(k<w),cutoff=K,alphabet=M,suffix=int(k<w))

def encode(u,w,p,b,k_choice=None):
    """Explicit on-wire integer and its worst-case bit length; little-endian sites."""
    s=spec(w,p,b) if k_choice is None else split_spec(w,p,k_choice)
    if b==0 or s['bits']==0:return 0,0
    if s['bits']>b:raise ValueError('Split exceeds budget')
    k=s['k'];raw=u&((1<<k)-1);i=raw.bit_count();K=s['cutoff']
    if K==k:index=raw
    elif i>K:index=s['alphabet']-1
    else:
        # Colexicographic rank within the weight class.
        index=sum(comb(k,j) for j in range(i));j=0
        for pos in range(k):
            if raw>>pos&1:
                j+=1
                if pos>=j:index+=comb(pos,j)
    if k<w:index=2*index+int(typ(w-k,p,(u>>k).bit_count()))
    assert 0<=index<1<<s['bits']
    return index,s['bits']

def prior(cells,p):
    a=p.numerator;c=p.denominator-a
    return [(c*x,a*y) for x,y in cells if x or y]

def combine(X,Y,p):
    return prior(((a*c,b*d) for a,b in X if a or b for c,d in Y if c or d),p)

def basic(w,p,mode):
    if mode=='zero':return prior(mirrored(bin_mass(w,p)),p)
    if mode=='joint':return prior(mirrored(bin_mass(2*w,p)),p)
    if mode=='flag':return prior(suffix(w,p),p)
    raise ValueError(mode)

def split_spec(w,p,k):
    if k<0:return dict(k=-1,bits=0,cutoff=None,alphabet=1,suffix=0)
    size,K,M=prefix_spec(k,p)
    return dict(k=k,bits=size+int(k<w),cutoff=K,alphabet=M,suffix=int(k<w))

def split_cells(w,p,k):
    if k<0:return basic(w,p,'zero')
    if k==0:return basic(w,p,'flag')
    return combine(prefix(k,p),suffix(w-k,p) if k<w else [(1,1)],p)

def compressed(w,p,b):
    s=spec(w,p,b);k=s['k']
    if b==0:return basic(w,p,'zero'),s
    cells=combine(prefix(k,p),suffix(w-k,p) if k<w else [(1,1)],p)
    return cells,s

def evaluate(cells):
    """Exact selective MAP. Logarithms only propose a threshold; integer checks certify it."""
    T=sum(a+b for a,b in cells);e=sum(min(a,b) for a,b in cells)
    # Weighted selection on posterior risk. Approximate log odds propose a
    # median pivot. Every partition, tie, decision and sum is integer-exact.
    import numpy as np
    pool=[(min(a,b),a+b,abs(log(a)-log(b))) for a,b in cells]
    A=E=0
    while True:
        n=len(pool)
        if n==1:
            l,s,_=pool[0];equal=s;break
        scores=np.fromiter((v[2] for v in pool),dtype=float,count=n)
        k=int(np.argpartition(scores,n//2)[n//2])
        l,s,_=pool[k]
        def partition(l,s):
            before=[];after=[];mass=err=eq=0
            for triple in pool:
                m,t,_=triple;d=m*s-l*t
                if d<0:
                    before.append(triple);mass+=t;err+=m
                elif d>0:after.append(triple)
                else:eq+=t
            return before,after,mass,err,eq
        before,after,mass,err,equal=partition(l,s)
        if max(len(before),len(after))*4>3*n:
            # If rounding spoiled the median, use an exact order statistic.
            keys=np.array([F(m,t) for m,t,_ in pool],dtype=object)
            cut=np.partition(keys,n//2)[n//2];l,s=cut.numerator,cut.denominator
            before,after,mass,err,equal=partition(l,s)
        if 9*T<10*(A+mass):pool=before
        elif 9*T>10*(A+mass+equal):
            A+=mass+equal;E+=err+equal*l//s;pool=after
        else:
            A+=mass;E+=err;break
    assert equal and 10*A<=9*T<=10*(A+equal)
    cut=F(l,s);take=F(9*T-10*A,10*equal)
    return {'100':F(e,T),'90':F(10*E*s+(9*T-10*A)*l,9*T*s)},(cut,take)

def pack(r,w):
    # Large rational outputs are strings, including extremely small probabilities.
    with localcontext() as ctx:
        ctx.prec=65
        val=dec(r);ln=val.ln()
        return dict(rational=str(r),risk=format(val,'.22E'),minus_log_per_w=float(-ln/w),
                    log10_risk=float(val.log10()))

def rf(cells,w):
    rr,_=evaluate(cells)
    return {a:pack(r,w) for a,r in rr.items()}

def hetero(w,near_fair):
    # Single exceptionally reliable A1. Other 2w sites (including the pivot)
    # share the stated high rate. None of these rates is zero or one half.
    p=F(w,2*w+1) if near_fair else F(1,10)
    odds=9**(2*w+2)
    return dict(p_high=str(p),p_low=str(F(1,1+odds)),
        zero=rf(basic(w,p,'zero'),w),
        one=rf(combine(mirrored(bin_mass(w,p)),[(odds,1),(1,odds)],p),w),
        joint=rf(combine(mirrored(bin_mass(2*w-1,p)),[(odds,1),(1,odds)],p),w))

def decode(w,p,k,message,v):
    """Unnormalized posterior for Bob, given just the public split, message and V."""
    if k<0:
        if message:raise ValueError('Nonempty zero-bit message')
        return basic(w,p,'zero')[v.bit_count()]
    info=split_spec(w,p,k);K=info['cutoff'];bits=info['bits']
    if not 0<=message<(1<<bits):raise ValueError('Message outside bit budget')
    if k<w:
        flag=message&1;index=message//2;s=w-k
        m0,m1=suffix(s,p)[flag*(s+1)+(v>>k).bit_count()]
    else:index=message;m0=m1=1
    if index>=info['alphabet']:raise ValueError('Unused codeword')
    vpre=v&((1<<k)-1);a=p.numerator;c=p.denominator-a
    if K<k and index==info['alphabet']-1:
        j=vpre.bit_count();esc=by_v(k,p,0,K);full=bin_mass(k,p)
        l0=full[j]*p.denominator**k-esc[j]
        l1=full[k-j]*p.denominator**k-esc[k-j]
    else:
        if K==k:raw=index
        else:
            weight=0
            while index>=comb(k,weight):
                index-=comb(k,weight);weight+=1
            raw=0;pos=k-1
            while weight:
                while pos>=weight and comb(pos,weight)>index:pos-=1
                raw|=1<<pos
                if pos>=weight:index-=comb(pos,weight)
                pos-=1;weight-=1
        j=vpre.bit_count()+(vpre^raw).bit_count()
        l0=c**(2*k-j)*a**j;l1=c**j*a**(2*k-j)
    return c*l0*m0,a*l1*m1

def literal_flag(w,p):
    """The literal two-window Stein test; achievable at target alpha only if c>=alpha."""
    ins=suffix(w,p)[w+1:]
    mass=err=0
    for v,(x,y) in enumerate(ins):
        a=(p.denominator-p.numerator)*x;b=p.numerator*y
        left=abs(v*p.denominator-w*p.numerator)**3<=w*w*p.denominator**3
        right=abs((w-v)*p.denominator-w*p.numerator)**3<=w*w*p.denominator**3
        if left or right:
            mass+=a+b;err+=min(a,b) if left and right else b if left else a
    cov=F(mass,p.denominator**(2*w+1))
    return dict(coverage=str(cov),risk=pack(F(err,mass),w),feasible90=cov>=F(9,10),feasible100=cov==1,
                overlap_rule='MAP between both candidate signs; only needed at small width')
