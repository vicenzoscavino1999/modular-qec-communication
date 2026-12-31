"""Right-strip orientation plus exact, simultaneous, one-sided binomial bounds."""
from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
import sys,hashlib,json,math
import numpy as np
from scipy.stats import beta
if not __debug__:raise RuntimeError('Keep assertions enabled')
D=Path(__file__).resolve().parent
spec=(D/'design.json').read_bytes()
assert hashlib.sha256(spec).hexdigest()=='b55112b903ee488a14d319755f0551bd67142ede7be00b69f5575066cbb0b37a'
cfg=json.loads(spec)
n=cfg['denominator']
alpha=Q(1,200)
grid=10**8
assert n==200000 and n==cfg['group_size']*len(cfg['seeds'])

@lru_cache(None)
def binom_tail(x,p):
    # Exact integer numerator and denominator at fixed p. No factorials or floating-point tests.
    assert 0<=x<n and 0<p<1
    a,g=p.numerator,p.denominator
    b=g-a
    val=m=1
    for j in range(1,x+1):
        m,rem=divmod(m*(n-j+1)*a,j)
        assert rem==0
        val=b*val+m
    return val*pow(b,n-x),pow(g,n)

def below(x,p,size=alpha):
    top,bot=binom_tail(x,p)
    return size.denominator*top<size.numerator*bot

def upper(x,size=alpha):
    if x==n:return Q(1)
    z=math.ceil(grid*beta.ppf(1-float(size),x+1,n-x))
    assert below(x,Q(z,grid),size)
    assert not below(x,Q(z-1,grid),size)
    return Q(z,grid)

def lower(x,size):
    if x==0:return Q(0)
    z=math.floor(grid*beta.ppf(float(size),x,n-x+1))
    assert not below(x-1,Q(z,grid),1-size)
    assert below(x-1,Q(z+1,grid),1-size)
    return Q(z,grid)

def comparison(y):
    # Secondary analysis after observing the paired data. This family stands alone.
    # Use BOTH tails of BOTH marginal distributions, regardless of observed order.
    size=Q(1,400)
    intervals=[]
    for j in (0,1):
        x=int(y[:,j].sum())
        intervals.append([lower(x,size),upper(x,size)])
    lo9,up9=intervals[0]
    lo7,up7=intervals[1]
    assert 0<lo9<=up9<lo7<=up7<Q(1,2)
    # Same auxiliary error rate q. For d9<d7, (d9-q)/(d7-q) <= d9/d7.
    ratio=up9/lo7
    assert 2*ratio<1 and up9<Q(4,1000) and up7<Q(1,100)
    return dict(post_hoc=True,joint_confidence=float(1-4*size),tail=float(size),
        intervals_d9_d7=[list(map(float,row)) for row in intervals],
        counts_00_01_10_11=np.bincount(2*y[:,0]+y[:,1],minlength=4).tolist(),
        risk_ratio_ceiling_rounded=(ratio*10**5).__ceil__()/10**5,
        min_risk_reduction_absolute=float(lo7-up9))

def checks():
    r=json.loads((D/'orientation.json').read_text())
    supp=json.loads((D/'supports.json').read_text())
    assert r['slack']>0 and r['rows']==79920 and r['upper_millionths']<500000
    assert (r['circuits'],r['cuts'],r['groups'])==(40,320,16160)
    assert supp['total']==468877 and supp['circuit']==cfg['circuit_sha256']
    assert all(supp[str(w)]['counts'][-1]==0 for w in (9,7)) and supp['overlap_control']>0
    assert all(sum(supp[str(w)]['counts'])==supp['total'] for w in (9,7))
    # A coarse bound using only the displayed (rounded upward) coefficient.
    gamma=Q(61,53)
    s=Q(61,50)
    v=Q(21,10)
    assert r['A_including_left_cut']<.07674
    coarse=32*(Q(7674,100000)*s**(-21)+gamma*86*31*(s*v)**(-21))
    assert coarse<Q(38,1000)<Q(1,2)
    return Q(r['upper_millionths'],10**6)

def optional_rule(i,k):
    # Optional deployment, distinct from the two fixed-window confidence statements.
    # The full-width risk ceiling is the Note 2 result for width 31, independently rerun in point C.
    s=Q(61,50);v=Q(21,10)
    F=32*(Q(83694,10**6)*s**(-31)+86*31*(s*v)**(-31))
    t=[Q(56324,10**7),Q(98,10000)][i]
    z=[Q(1,10**30),Q(45,1000)][i]
    assert F<t<Q(1,2) and Q(k+1,n+1)<=t
    assert below(k,t,z)
    assert F+2*t*z<t
    return float(t)

def compute():
    q=checks()
    data=(D/'pairs.bin').read_bytes()
    assert len(data)*8==2*n
    y=np.unpackbits(np.frombuffer(data,np.uint8),bitorder='little').reshape(n,2)
    out=dict(n=n,sha256=hashlib.sha256(data).hexdigest(),q_upper=float(q),joint_confidence=.99,
             family_noncoverage=float(2*alpha),reference_bits=641,alignment_bits=1,frame_bits=193,
             routes=[])
    for i,((w,l),goal,k) in enumerate(zip(cfg['left'],cfg['targets'],cfg['max_disagreements'],strict=True)):
        t=Q(str(goal))
        assert below(k,t) and not below(k+1,t)
        x=int(y[:,i].sum())
        u=upper(x)
        # d=(1-2q)r+q. For d<=u<1/2 and q<1/2 one gets r<=u.
        limit=u if u<Q(1,2) else min(Q(1),(u-q)/(1-2*q))
        assert (x<=k)==(limit<t)
        groups=y[:,i].reshape(-1,cfg['group_size']).sum(axis=1).astype(int).tolist()
        assert sum(groups)==x
        out['routes'].append(dict(W=w,L=l,disagreements=x,by_group=groups,observed_disagreement=x/n,
            upper_d=float(u),upper_risk=float(limit),target=float(t),max_disagreements=k,
            success=bool(x<=k),old_rule_updated_ceiling=optional_rule(i,k),
            covariance_tolerance_if_other_assumptions_hold=float(max(Q(0),(t-limit)/2))))
    out["secondary"]=comparison(y)
    return out
if __name__=='__main__':
    a=compute()
    f=D/'result.json'
    if f.exists():assert json.loads(f.read_text())==a
    else:f.write_bytes((json.dumps(a,indent=2)+'\n').encode())
    print(json.dumps(a,indent=2))
