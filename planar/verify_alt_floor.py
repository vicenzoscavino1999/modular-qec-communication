"""Finite audits for the alternating-row proof. No simulation or manuscript inputs."""
import math
from fractions import Fraction
from itertools import product
from collections import Counter

import numpy as np


RATES = (Fraction(1, 1000), Fraction(1, 100), Fraction(1, 20),
         Fraction(1, 10), Fraction(1, 5), Fraction(3, 10))
TOL = 4e-12


class Audit:
    def __init__(self):
        self.count = Counter()
        self.max_gap = 0.0

    def lower(self, name, lhs, rhs):
        """Check lhs >= rhs in the units used by the particular identity."""
        delta = np.asarray(rhs) - np.asarray(lhs)
        assert np.all(np.isfinite(delta)), name
        self.count[name] += delta.size
        worst = float(delta.max())
        self.max_gap = max(self.max_gap, worst)
        assert worst <= TOL, (name, worst)

    def equal(self, name, actual, expected):
        self.lower(name, 0, np.abs(np.asarray(actual) - np.asarray(expected)))


def words(n):
    return (np.arange(1 << n)[:, None] >> np.arange(n)) & 1


def index(x):
    return x @ (1 << np.arange(x.shape[1]))


def pair_table(x, y, weights):
    t = np.zeros((1 << x.shape[1], 1 << y.shape[1]))
    np.add.at(t, (index(x), index(y)), weights)
    return t / t.sum()


def h(r):
    if r == 0:
        return 1.0
    log_d = 12 * (math.log1p(-r) - math.log1p(r))
    return math.exp(log_d) / (1 + math.sqrt(-math.expm1(log_d)))


def exponent(r):
    """Conservative truncation of the infinite-product exponent, in log space."""
    partial = 0.0
    while r > 1e-23:
        partial -= 2 * math.log(h(r))
        r = r**3
    root = math.sqrt(r)
    tail = 4*math.sqrt(24)*root/(1-root*root)
    return math.exp(-(partial+tail)), (partial+tail)/math.log(10)


def log_norm(x, prob, q):
    """For q near zero, center the nonzero logs before taking the power mean."""
    ok = (x > 0) & (prob > 0)
    if not np.any(ok):
        return -math.inf
    weights = prob[ok] / prob[ok].sum()
    excluded = prob[~ok].sum()/prob.sum()
    # Small accepted mass is obtained from the sum on its own support.
    mass_log = math.log1p(-excluded) if excluded < .5 else math.log(prob[ok].sum()/prob.sum())
    logs = np.log(x[ok])
    centre = logs.max()
    offset = weights @ np.expm1(q*(logs-centre))
    if offset < -.95:
        moment = math.log(weights @ np.exp(q*(logs-centre)))
    else:
        moment = math.log1p(offset)
    return centre + (mass_log+moment)/q


def norm(x, prob, q):
    return math.exp(log_norm(x, prob, q))


def check_rh(test, name, table, f, g, q):
    lhs = float(f @ table @ g)
    log_rhs = log_norm(f, table.sum(1), q) + log_norm(g, table.sum(0), q)
    if lhs == 0:
        assert log_rhs == -math.inf
        test.count[name] += 1
    elif np.isfinite(log_rhs):
        test.lower(name, math.log(lhs), log_rhs)
    else:
        test.count[name] += 1


def adversaries(size):
    i = np.arange(size)
    parity = np.array([x.bit_count() % 2 for x in range(size)])
    return [np.ones(size), np.zeros(size), (i == 0).astype(float),
            (i == size-1).astype(float), parity.astype(float),
            (i < max(1, size//2)).astype(float), np.exp(5*np.cos(2*i)),
            1+1e-6*np.cos(3*i)]


def bridges(test, p):
    r = 1-2*float(p)
    # Leading/trailing free ends, equal/opposite pins, and heterogeneous signed edges.
    for k in range(1, 7):
        x = words(k)
        for left,right in product((None,0,1), repeat=2):
            edges = k-1+int(left is not None)+int(right is not None)
            if edges > 6:
                continue
            parts = ([np.full((len(x),1),left)] if left is not None else [])+[x]
            if right is not None:
                parts.append(np.full((len(x),1),right))
            path = np.column_stack(parts)
            changes = path[:,1:] != path[:,:-1]
            for signed in (False, True):
                # Integer weights implement both the minimum-ratio and support checks exactly.
                # In the signed case every third edge is fair and others can be antiferromagnetic.
                num, den = p.numerator, p.denominator
                probs = ([Fraction(1,2) if j%3==2 else 1-p if j%3 else p for j in range(edges)]
                         if signed else [p]*edges)
                w = np.ones(len(x),dtype=object)
                for j,v in enumerate(probs):
                    w *= np.where(changes[:,j], v.numerator, v.denominator-v.numerator).astype(object)
                for discard in (False, True):
                    odd = x[:,::2] if not discard else x[:,::4]
                    even = x[:,1::2]
                    counts=np.zeros((1 << odd.shape[1],1 << even.shape[1]),dtype=object)
                    np.add.at(counts,(index(odd),index(even)),w)
                    total=counts.sum()
                    marg_prod=np.outer(counts.sum(1),counts.sum(0))
                    assert np.all(counts*total*(den-num)**12 >= marg_prod*num**12)
                    test.count['exact bridge cells']+=counts.size
                    joint = counts.astype(float)/float(total)
                    mu,nu=joint.sum(1),joint.sum(0)
                    density=joint/np.outer(mu,nu)
                    actual_min=min(1.,density.min())
                    if actual_min > 1-1e-12:
                        test.equal('independent bridge',joint,np.outer(mu,nu))
                        continue
                    # The strongest minorization from this actual table is more demanding.
                    keep=1-actual_min
                    residual=(joint/mu[:,None]-actual_min*nu)/keep
                    test.lower('residual kernel',residual,0.)
                    test.equal('refresh factorization',keep*residual+actual_min*(mu@residual),joint/mu[:,None])
                    test.equal('residual marginal',mu@residual,nu)
                    sb=actual_min/(1+math.sqrt(keep))
                    test.lower('uniform bridge exponent',sb,h(r))
                    fs=adversaries(len(mu)); gs=adversaries(len(nu))
                    for j,f in enumerate(fs):
                        check_rh(test,'bridge functions',joint,f,gs[(j+3)%len(gs)],sb)
                        check_rh(test,'bridge functions',joint,f,gs[j][::-1],sb)


def path_law(probabilities):
    x=words(len(probabilities)+1)
    diff=x[:,1:]!=x[:,:-1]
    return x,.5*np.prod(np.where(diff,probabilities,1-np.asarray(probabilities)),axis=1)


def check_decomposition(test,x,law,pins):
    """Compare the *whole* conditional path pmf with the product of bridge pmfs."""
    anchor=index(x[:,pins])
    breaks=[-1,*pins,x.shape[1]]
    for state in np.unique(anchor):
        keep=anchor==state
        probs=law[keep]/law[keep].sum()
        prod=np.ones(keep.sum())
        for lo,hi in zip(breaks,breaks[1:]):
            word=index(x[keep,lo+1:hi])
            marginal=np.bincount(word,weights=probs,minlength=1 << (hi-lo-1))
            prod*=marginal[word]
        test.equal('conditional product',probs,prod)


def glue(test,x,law,i,j,pins,f,g,s,t):
    """Test each Jensen step after rooting on a subrecord of the first input."""
    xi,yi=index(x[:,i]),index(x[:,j])
    anchor=index(x[:,pins]); count=1 << len(pins)
    mu=np.bincount(xi,weights=law,minlength=len(f));nu=np.bincount(yi,weights=law,minlength=len(g))
    # Positive functions allow direct comparisons in first-power units, even for tiny s.
    anchor_p=np.bincount(anchor,weights=law,minlength=count)
    fmeans=[];gmeans=[]
    for v in range(count):
        where=anchor==v
        w=law[where]/anchor_p[v]
        fm=norm(f[xi[where]],w,s);gm=norm(g[yi[where]],w,s)
        fmeans.append(fm);gmeans.append(gm)
        test.lower('conditional RH',w @ (f[xi[where]]*g[yi[where]]),fm*gm)
    fmeans,gmeans=np.array(fmeans),np.array(gmeans)
    after=norm(fmeans*gmeans,anchor_p,s)
    test.lower('outer Jensen',anchor_p@(fmeans*gmeans),after)
    stronger=norm(fmeans,anchor_p,s*t)*norm(g,nu,s*t)
    test.lower('coarse pair',after,stronger)
    test.lower('inner Jensen',norm(fmeans,anchor_p,s*t),norm(f,mu,s*t))
    test.lower('glued pair',law @ (f[xi]*g[yi]),norm(f,mu,s*t)*norm(g,nu,s*t))


def multiscale(test,p):
    pf=float(p);r=1-2*pf
    s=h(r);s3,_=exponent(r**3)
    for n in (2,3,4,6,7,9,12,13):
        for heterogeneous in (False,True):
            pp=np.array([pf if not heterogeneous or j%3==0 else 1-pf if j%3==1 else (.5+pf)/2
                         for j in range(n-1)])
            x,law=path_law(pp);odd=np.arange(0,n,2);even=np.arange(1,n,2)
            a=np.arange(0,n,6);b=np.arange(3,n,6)
            check_decomposition(test,x,law,a)
            check_decomposition(test,x,law,b)
            keep=np.arange(0,n,3)
            rr=[np.prod(1-2*pp[j:j+3]) for j in keep[:-1]]
            if rr:test.lower('coarse edge',r**3,np.abs(rr))
            expected=path_law(np.array([(1-z)/2 for z in rr]))[1]
            actual=np.bincount(index(x[:,keep]),weights=law,minlength=1<<len(keep))
            test.equal('coarse path law',actual,expected)
            for freq in (.7,1.8):
                f=np.exp(.8*np.sin(freq*np.arange(1<<len(odd))))
                g=np.exp(.9*np.cos(freq*np.arange(1<<len(even))))
                glue(test,x,law,odd,even,a,f,g,s,s*s3)
                hh=np.exp(.9*np.sin(.6*np.arange(1<<len(a))))
                glue(test,x,law,even,a,b,g,hh,s,s3)
            if n==13:
                test.equal('coarse endpoint',rr[0],np.prod(1-2*pp[:3]))
    # Check the infinite-product tail allowance against a long finite partial sum.
    rx=r
    true_partial=0.
    for _ in range(12):
        true_partial-=2*math.log(h(rx))
        rx=rx**3
    sigma,k=exponent(r)
    test.lower('tail budget',k*math.log(10)+1e-12,true_partial)
    return sigma,k


def rectangle_table(test,p,sigma):
    # n=7 original square: six unpinned spins, eight words at each module.
    a,d=p.numerator,p.denominator
    x=words(6);u=index(x[:,::2]);v=index(x[:,1::2])
    switches=(x[:,1:]!=x[:,:-1]).sum(1)
    joint=np.zeros((8,8),dtype=object)
    for i,k in enumerate(switches):
        joint[u[i],v[i]]=a**int(k)*(d-a)**(5-int(k))
    denom=2*d**5
    # W_1 is the low bit of the odd subrecord.
    pinned=joint * np.array([2*(a if k&1 else d-a) for k in range(8)],dtype=object)[:,None]
    pden=denom*d
    assert pinned.sum()==pden and joint.sum()==denom
    assert np.all(pinned>=2*a*joint) and np.all(pinned<=2*(d-a)*joint)
    test.count['exact pinned cells']+=joint.size
    # Independently reconstruct physical parity maps given x0, including the inverse prefixes.
    direct=np.zeros((2,8,8),dtype=object)
    for z in (0,1):
        for raw in product((0,1),repeat=6):
            row=np.array([z,*raw])
            aa=np.bitwise_xor.accumulate(row[:-1:2]^row[1::2])
            bb=np.bitwise_xor.accumulate(row[1::2]^row[2::2])
            mass=a**sum(raw)*(d-a)**(6-sum(raw))
            direct[z,index(aa[None,:])[0],index(bb[None,:])[0]]+=mass
    assert np.array_equal(2*direct[0],pinned) and np.array_equal(2*direct[1],pinned[::-1])
    test.count['exact physical cells']+=direct.size
    sets=words(8)[1:]  # all nonempty subsets
    pi=joint.astype(float)/denom
    laws=np.stack((pinned.astype(float)/pden,pinned[::-1].astype(float)/pden))
    pi_rect=sets@pi@sets.T
    mu=sets@pi.sum(1);nu=sets@pi.sum(0)
    test.lower('all stationary rectangles',sigma*np.log(pi_rect),np.log(mu)[:,None]+np.log(nu)[None,:])
    test.equal('translated odd mass',sets[:,::-1]@pi.sum(1),mu)
    rect=sets@laws@sets.T
    for z in (0,1):
        test.lower('all opposite rectangles',sigma*np.log(rect[1-z]/(2*float(p))),
                   2*np.log(rect[z]/(2*(1-float(p)))))
    return laws


def selectors(test,p,laws,sigma):
    """All binary partitions at M=3 and every Bayes acceptance breakpoint, including silence."""
    pp=float(p);enc=words(7)
    enc=np.column_stack((np.zeros(len(enc)),enc))
    points=[]
    for f in enc:
        mask=np.stack((1-f,f))
        cells=np.stack(((1-pp)*(mask@laws[0]),pp*(mask@laws[1])))
        mass=cells.sum(0).ravel();error=cells.min(0).ravel()
        keep=mass>0
        i=np.argsort(error[keep]/mass[keep]);c=mass[keep][i].cumsum();e=error[keep][i].cumsum()
        assert np.all(e>0)
        # Equivalent log-scaled form of the bound before using c>=alpha, R<=1/2.
        B=4
        test.lower('one-bit accepted error',sigma*np.log(e/(2*pp**2*B)),
                   2*np.log((c-e)/(2*(1-pp)*B)))
        points.append((c[0],e[0],c[-1],e[-1]))
    for a,b in zip(points,points[::-1]):
        # Public coin, asymmetric coverage in its branches, including partial rejection.
        c=.32*a[0]+.47*b[2];e=.32*a[1]+.47*b[3]
        test.lower('mixed selective error',sigma*math.log(e/(8*pp**2)),
                   2*math.log((c-e)/(8*(1-pp))))


def further_scales(test, p):
    # Fixed sparse paths further down the recursion test exponents near one,
    # where preservation of the product lower bound is most demanding.
    r = 1 - 2*float(p)
    for depth in (1, 2, 4, 6):
        coarse_r = r**(3**depth)
        q = (1-coarse_r)/2
        x, law = path_law(np.full(8,q))
        i = np.arange(0,9,2)
        j = np.arange(1,9,2)
        table = pair_table(x[:,i],x[:,j],law)
        exponent_here,_ = exponent(coarse_r)
        for f in adversaries(table.shape[0]):
            for g in adversaries(table.shape[1]):
                check_rh(test,'coarse adversaries',table,f,g,exponent_here)
        f = np.exp(np.cos(np.arange(1<<len(i))))
        g = np.exp(np.sin(np.arange(1<<len(j))))
        next_exponent,_ = exponent(coarse_r**3)
        glue(test,x,law,i,j,np.arange(0,9,6),f,g,h(coarse_r),h(coarse_r)*next_exponent)


def physical_limits(test, p):
    for xi in (Fraction(1,10), Fraction(1,10000)):
        # X has fixed marginal p while Z predicts it as accurately as desired.
        joint = {(x,z): (p if x else 1-p)*(xi if x!=z else 1-xi)
                 for x,z in product((0,1), repeat=2)}
        assert min(joint.values()) > 0 and joint[1,0]+joint[1,1] == p
        assert joint[0,1]+joint[1,0] == xi
        test.count['correlated Pauli examples'] += 1
    for size in (1,2,3,4):
        bits = words(size)
        for syndrome in bits:
            aa = bits ^ (syndrome*(np.arange(size)%2==0))
            bb = bits ^ (syndrome*(np.arange(size)%2==1))
            assert np.all((aa^bb)==syndrome)
            assert np.array_equal(np.sort(index(aa)),np.arange(1<<size))
            test.count['Bell mask realizations'] += len(bits)


def main():
    for p in RATES:
        test=Audit()
        bridges(test,p)
        sigma,logk=multiscale(test,p)
        further_scales(test,p)
        physical_limits(test,p)
        laws=rectangle_table(test,p,sigma)
        selectors(test,p,laws,sigma)
        print(f'p={float(p):.3f} | log10 K upper ~ {logk:.3f} | '
              f'exact bridge entries {test.count["exact bridge cells"]:,} | '
              f'stationary rectangles {test.count["all stationary rectangles"]:,} | '
              f'worst positive numerical residual {test.max_gap:.2e}',flush=True)
    print('PASS (exact integer identities and finite numerical comparisons)')

if __name__=='__main__':
    main()
