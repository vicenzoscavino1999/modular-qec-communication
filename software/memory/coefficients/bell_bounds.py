"""Bell reductions and contact bounds.

Run python -B verify.py --coefficients from the extracted software root.
The full run supplies the same path counts it builds for the path bounds in Supplementary Note 2.
"""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import gzip
import hashlib
import itertools
import json

if not __debug__:
    raise RuntimeError("Run with assertions enabled")


# Integers encode bit and phase in the order I,X,Z,Y. First qubit in high bits.
def pauli(s):
    a=0
    for ch in s:a=4*a+"IXZY".index(ch)
    return a

def spin(a):
    assert 0<=a<1
    return [1-a,a]

def symmetric(D,a):
    return [1-a]+[a/(D-1)]*(D-1)

def subgroup(D,gens,rate):
    """Factor a depolarizing law by a subgroup. Verify all cosets by convolution."""
    target=symmetric(D,rate)
    span=[0]
    for x in gens:span.extend([s^pauli(x) for s in span])
    k=len(span)
    assert k==len(set(span)) and max(span)<D
    normal=sum(target[a] for a in span)
    restricted=[target[a]/normal for a in span]
    residual=[Q(0) if a in span else v for a,v in enumerate(target)]
    residual[0]=normal
    assert sum(residual)==sum(restricted)==1
    assert [sum(v*residual[i^a] for a,v in zip(span,restricted)) for i in range(D)]==target
    assert restricted[1:]==[rate/(D-1-(D-k)*rate)]*(k-1)
    return restricted

def bell_law(link):
    out=[Q(0)]*4
    for a,v in enumerate(symmetric(16,link)):out[(a//4)^(a%4)]+=v
    assert out==[1-4*link/5]+[4*link/15]*3
    return out

def drop_invisible(a):
    return [s+t for s,t in zip(a[:4],a[4:],strict=True)]

def compose(sources):
    # Keep distinct flag bits. The X coordinates on the same row edge add modulo two.
    P=Counter({(0,0):Q(1)})
    for src in sources:
        assert sum(src)==1 and len(src) in (2,4,8)
        out=Counter()
        for (x,f),mass in P.items():
            for b,r in enumerate(src):
                out[x^(b&1),f*(len(src)//2)+(b>>1)]+=mass*r
        P=out
    assert sum(P.values())==1
    return P

def two_copies(P):
    """Exact local encoding from two column pairs with the same hidden row sign."""
    p=sum(r for (x,f),r in P.items() if x)
    assert 0<p<Q(1,2)
    J={f for x,f in P if f}
    assert all(P[1,f]==P[0,f] for f in J)
    selector={f:P[1,f]/(p*(1-p)) for f in J}
    selector[0]=1-sum(selector.values())
    assert min(selector.values())>=0
    # Check the conditional joint law, including the sign and both local computations.
    for h in (0,1):
        R=Counter()
        for u,v,i,j in itertools.product(range(2),repeat=4):
            A1,A2=u,v
            B1,B2=u^h^i,v^h^j
            for g,mass in selector.items():
                FA,FB=(A1^A2)*g,(B1^B2)*g
                x=A1^B1^h
                R[x,FA^FB]+=spin(p)[i]*spin(p)[j]*mass/4
        assert R==P
    return p,1-selector[0]

def laws():
    a=Q(1,1000)
    ell=Q(1,100)
    idle=subgroup(4,['X'],a)
    split=drop_invisible(subgroup(16,['IX','ZI','XI'],a))
    plain=subgroup(16,['IX'],a)
    west=subgroup(16,['XX','IX','ZZ'],a)
    east=drop_invisible(subgroup(16,['XI','IX','IZ'],a))
    assert split==east
    assert [sum(A[1::2]) for A in (idle,split,plain,west,east)]==[
        Q(1,2998),Q(1,3748),Q(1,14986),Q(1,3748),Q(1,3748)]
    links={'depolarizing':bell_law(ell),'worst_case_example':spin(ell),'uniform_lower':spin(Q(0))}
    out={}
    for k,L in links.items():
        P=compose([idle,spin(a),L,split,plain,west,east])
        p,w=two_copies(P)
        q=sum(L[1::2])
        assert p==(1-(1-2*idle[1])*(1-2*a)*(1-2*q)*(1-2*plain[1])*(1-2*Q(1,3748))**3)/2
        aux = 1-(1-(q if k=='depolarizing' else 0))*(1-Q(1,3748))**2*(1-Q(3,7496))
        assert sum(v for (x,f),v in P.items() if f)==aux
        assert w==aux/(2*p*(1-p)) and w<Q(421,1000)
        out[k]=p,w
    x_only=two_copies(compose([bell_law(ell)]))
    # Both pivot priors conditioned on its phase flag have full support.
    assert x_only==(Q(2,375),Q(375,746)) and all(v>0 for v in bell_law(ell))
    for total in (Q(1,1000000),Q(1,5),Q(9,10)):
        q=Q(8,15)*total
        assert two_copies(compose([bell_law(total)]))==(q,1/(2*(1-q)))
    # Condition on the phase bit of the pivot.
    a00,a10,a01,a11=bell_law(ell)
    q=x_only[0]
    assert (a10/(a00+a10),a11/(a01+a11))==(q/(2*(1-q)),Q(1,2))
    out['X_only']=x_only
    # Negative control. A rare flag perfectly revealing the bit is not covered.
    try:two_copies(Counter({(0,0):1-ell,(1,1):ell}))
    except AssertionError:pass
    else:raise AssertionError('Unbalanced flag should have failed')
    return out

def check_physical(c):
    totals=Counter()
    for n,T in itertools.product(range(3,18,2),range(1,6)):
        k=n//2
        m=c.Memory(n,T)
        R=m.responses([1<<i for i in range(len(m.rec_owners))])
        D=m.responses(m.rec_masks)
        def delta(idx,tag):return c.effect(R[idx],tag)
        def share(t,kind,i,y):
            indices=m.meas[t,kind,i,y]
            assert len(indices)==2 and {m.rec_owners[j] for j in indices}=={0,1}
            return 1<<next(j for j in indices if m.rec_owners[j]==1)
        # Match shifts up to a common flip of the two halves, which is an independent mask.
        mask_basis=c.basis([sum(1<<i for i in pair) for pair in m.meas.values() if len(pair)==2])
        used=set()
        for i,q in enumerate(m.row):
            gates=[[],[]]
            anc=tuple(m.qid['X',i,k-1,j] for j in (0,1))
            links=[]
            for j,o in enumerate(m.ops):
                if o.noise=='two' and q in o.qs:gates[o.qs.index(q)].append(j)
                if o.noise=='link' and o.qs==anc:links.append(j)
            assert len(links)==T
            for t,link in enumerate(links):
                idle=m.idles[t,q]
                ref=delta(idle,'X')
                assert delta(link,'IX')==ref
                assert c.in_span(delta(link,'IZ')^share(t,'X',i,k-1),mask_basis)
                assert delta(link-2,'X')==ref
                totals['link_sites']+=1
                if not t or i in (0,n-1):continue
                west,east=gates[0][2*t],gates[0][2*t-1]
                split,plain=gates[1][2*t:2*t+2]
                assert east<idle<split<plain<west
                assert m.ops[west].qs[1]==m.qid['Z',i+1,k,1]
                assert m.ops[east].qs[1]==m.qid['Z',i,k,1]
                assert m.ops[split].qs[0]==anc[1]
                sites=[idle,link-2,link,split,plain,west,east]
                assert len(set(sites))==7 and used.isdisjoint(sites)
                used.update(sites)
                flags={(split,'ZI'):share(t,'X',i,k-1),(split,'XI'):0,
                       (east,'IX'):share(t-1,'Z',i,k),(east,'IZ'):0,
                       (west,'IX'):share(t,'Z',i+1,k),
                       (west,'ZZ'):c.xor(share(u,'X',x,k-1) for u in range(t+1,T) for x in (i,i+1))}
                for (j,tag),s in flags.items():
                    assert c.in_span(delta(j,tag)^s,mask_basis)
                    assert c.effect(D[j],tag)&m.flag==0
                for j,tag in [(split,'IX'),(plain,'IX'),(west,'XX'),(east,'XI')]:
                    assert delta(j,tag)==ref
                    assert c.effect(D[j],tag)==c.effect(D[idle],'X')
                totals['seven_locations']+=1
                totals['flag_or_invisible_generators']+=len(flags)
        totals['circuits']+=1
    assert totals==dict(circuits=40,link_sites=1200,seven_locations=640,flag_or_invisible_generators=3840)
    return dict(totals)

def encode_counts(tables):
    a,b,c,d=tables
    def rows(table):return [list(k)+[x] for k,x in sorted(table.items())]
    def encode(obj):return [[k,rows(v)] for k,v in sorted(obj.items())]
    payload=json.dumps([encode(a),encode(b),encode(c),rows(d)],separators=(',',':')).encode()
    return payload


def decode_counts(payload):
    a,b,c,d=json.loads(payload)
    def rows(items):return Counter({tuple(u[:-1]):u[-1] for u in items})
    return ({k:rows(v) for k,v in a},{k:rows(v) for k,v in b},
            {tuple(k):rows(v) for k,v in c},rows(d))

def path_counts(rebuilt):
    raw=gzip.decompress(Path(__file__).with_name('path_counts.json.gz').read_bytes())
    assert hashlib.sha256(raw).hexdigest()=='032df78fd05515bc6772e49e204a89a2f7acde92fd088684fcdbc211b1cca3c2'
    if rebuilt is None:
        return decode_counts(raw)
    assert encode_counts(rebuilt)==raw, 'Rebuilt path counts differ from the stored coefficients'
    print('PASS contact bounds: path counts independently rebuilt from the circuit, identical canonical bytes')
    return rebuilt


# Logarithms. Rescale x>=1 into [1,2], then bound the positive atanh series with rationals.
def unit_log(x):
    assert 1<=x<=2
    z=(x-1)/(x+1)
    r=z*z
    # Directed truncation of every summand to multiples of 10^-32.
    scale=10**32
    acc=0
    M=31
    for j in range(M):
        acc+=2*scale*z//(2*j+1)
        z*=r
    return Q(acc,scale),Q(acc+M,scale)+2*z/((2*M+1)*(1-r))
ln2_lo,ln2_hi=unit_log(Q(2))
def log_interval(x):
    assert x>=1 and isinstance(x,Q)
    k=max(0,x.numerator.bit_length()-x.denominator.bit_length())
    if 2**k>x:k-=1
    # Round the input as well to limit denominator growth.
    scale=10**25
    f=x/(1<<k)
    lb=unit_log(Q(f*scale//1,scale))[0]+k*ln2_lo
    ub=unit_log(Q(-(-f*scale//1),scale))[1]+k*ln2_hi
    return lb,ub

def entropy_hi(p):
    assert 0<p<Q(1,2)
    # -(1-p)*ln(1-p) <= p-p^2/2. Round each term upward to 16 decimal places.
    value=(p*log_interval(1/p)[1]+p-p*p/2)/ln2_lo
    return Q(-(-value*10**16//1),10**16)
def coef_lo(p):return (2*p*(1-p)/(1-2*p))**2/ln2_hi

def compression(c,tables):
    blocks,ends,short,mid=tables
    rb=Q(1,1000)
    # At unit tilt the six terms in the earlier comparison coincide.
    tail6,K=c.long_returns(blocks,ends,rb,Q(1),Q(17),Q(1),terminal_length=6)
    long=tail6/6
    assert K<Q('0.202') and long<Q('0.00000301436')
    result={}
    for mode,rl,s,v in [('depolarizing',Q(8,1500),Q('1.24'),Q('2.10')),
                        ('worst_case_example',Q('0.01'),Q('1.11'),Q('2.21'))]:
        h=s*v
        H=c.end_series(blocks,rb,h,Q(17),Q(1))
        assert H<43 and h>Q('2.45')
        tail=long+4*H/h**40
        assert tail<Q('0.000003015')
        table=c.seam_jump_tables(rb,rl,Q(1),Q(1),mid,{(6,2):short[6,2]})[6,2]
        assert (0,0) not in table and all(c.seam_distance(x,t)<=17 for x,t in table)
        # The oriented edge set includes every relative displacement only once.
        weights={k:u for k,u in table.items() if k>(0,0) and u>0}
        assert len(weights)==423
        # Some reverse bounds can be smaller. Using the forward bound alone is sufficient.
        rate=sum(entropy_hi(u) for u in weights.values())+entropy_hi(2*Q("0.000003015"))
        bound=rate/log_interval(s)[0]
        pair_cap,rate_cap,goal={
            'depolarizing':('0.011505','0.197457','0.917929'),
            'worst_case_example':('0.016172','0.255729','2.450450')}[mode]
        assert max(weights.values())<Q(pair_cap)
        assert rate<Q(rate_cap) and bound<Q(goal)
        result[mode]=(goal,pair_cap,rate_cap)
    return result


def check(c,tables):
    print('PASS Bell supports: physical supports', check_physical(c))
    law=laws()
    q=law['X_only'][0]
    num=(2*q*(1-q)/(1-2*q))**2
    assert Q('0.000165921181')<num/ln2_hi<=num/ln2_lo<Q('0.000165921182')
    print('PASS split links: split X links alone, q = 2/375, C(q) = 0.000165921181...')
    estimates=compression(c,tables)
    print('contact bounds: lower / upper / pair bound / bits per contact')
    for name,lower,eff,gap in [
            ('depolarizing','0.0003301972','0.0075070969',2780),
            ('worst_case_example','0.0008737198','0.0121532563',2805)]:
        p=law[name][0]
        assert Q(eff)<=p<Q(eff)+Q(1,10**10)
        assert coef_lo(p)>Q(lower)
        upper,pair,rate=estimates[name]
        assert Q(upper)/Q(lower)<gap
        print('  ',name,lower,upper,pair,rate)
    assert coef_lo(law['uniform_lower'][0])>Q('0.0000279826')
    print('PASS contact bounds: 423 positive displacements per channel and common floor 0.0000279826')
    return law

def memory_tail():
    # Lengths 3 and 4 cost 30 q^2, then lengths 5 and 6 cost 7290 q^3.
    from math import comb
    q=Q(1,1500)
    def term(j):
        c=2 if j<=4 else 3**(j-2)
        k=(j+1)//2
        return (j-2)*c*comb(j,k)*q**k
    assert term(3)+term(4)==30*q*q and term(5)+term(6)==7290*q**3
    assert 30+7290*q/(1-60*q)<36
    p=q+36*q*q
    assert Q('0.000002693')<coef_lo(p)<(2*p*(1-p)/(1-2*p))**2/ln2_lo<Q('0.000002694')
    print('PASS parity transport: data-memory-only tail at q = 1/1500')
