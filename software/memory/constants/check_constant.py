"""Local checks for the sharp hidden-row constant. Python 3.12 -B.
Rational laws and Pauli masks, decimal binary projections, natural-log KL checks.
No stochastic runs. No writes to the project.
"""
import sys,math,itertools
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as Q
from math import log,prod,comb,fsum
from decimal import Decimal as D,localcontext

if not __debug__: raise RuntimeError('Assertions required')
sys.dont_write_bytecode=True
root=Path(__file__).resolve().parents[2]
def coefficient(p):
    return float((2*p*(1-p)/(1-2*p))**2)/log(2)

def channel(a,count):
    p=a/(count-1-(count-2)*a)
    masses=[1-a]+[a/(count-1)]*(count-1)
    for k in range(1,count):
        rest=[((1-p)*masses[i]-p*masses[i^k])/(1-2*p) for i in range(count)]
        assert min(rest)>=0 and sum(rest)==1
        assert all((1-p)*rest[i]+p*rest[i^k]==masses[i] for i in range(count))
    return p

def pauli():
    # Compare every measurement record, including the unmasked destructive readout.
    sys.path.insert(0,str(root/'modular_qec'))
    import verify_circuit_area as c
    assert Path(c.__file__).resolve().parent==root/'modular_qec'
    count=0
    for n,T in itertools.product((3,5,7,9),(2,3,5)):
        m=c.Memory(n,T)
        resp=m.responses([1<<i for i in range(len(m.rec_owners))])
        used=set()
        for i,q in enumerate(m.row):
            layers=[]
            for t in range(T):
                beg=m.idles[t,q]
                end=m.idles[t+1,q] if t+1<T else len(m.ops)
                ops=[j for j in range(beg,end) if m.ops[j].noise=='two' and q in m.ops[j].qs]
                xs=[j for j in ops if m.ops[j].qs[1]==q]
                zs=[j for j in ops if m.ops[j].qs[0]==q]
                assert len(xs)==2 and len(zs)==(1 if i in (0,n-1) else 2) and max(xs)<min(zs)
                layers.append((xs,zs))
            for t in range(1,T):
                loc=m.idles[t,q]
                ref=c.effect(resp[loc],'X')
                xs,zs=layers[t]
                channels=[(j,'IX') for j in xs]+[(zs[0],'XX')]
                if len(zs)==2: channels.append((layers[t-1][1][-1],'XI'))
                for j,tag in channels:
                    assert j not in used
                    used.add(j)
                    assert c.effect(resp[j],tag)==ref
                    count+=1
    print('Full-record Clifford identities:',count)

def binary():
    # D(P||P_r) at fixed marginal spin means x,y. Re-solve at opposite correlation.
    def calc(x,y,r):
        z=2*r/(1+r*r)
        b=z*(1-x*x-y*y)+2*x*y
        k=b/(1+(1-z*b).sqrt())
        d=D(0); inv=D(0)
        for i,j in itertools.product((-1,1),repeat=2):
            p=(1+i*x+j*y+i*j*k)/4
            assert p>0
            d+=p*(4*p/(1+i*j*r)).ln()
            inv+=1/p
        return d,k,16/inv
    def marg(x):return ((1+x)*(1+x).ln()+(1-x)*(1-x).ln())/2
    count=0
    with localcontext() as ctx:
        ctx.prec=62
        levels=[D(s) for s in ['0','1e-6','.02','.25','.65','.95','.9999999']]
        levels+= [-v for v in levels[1:]]
        for r in [D(1)/1000,D(1)/4,D(1)/2,D(4)/5,D(99)/100,D(1498)/1499,D(1)-D('1e-8')]:
            C=(2*r/(1-r*r))**2
            B=2*r*(1+r*r)/(1-r*r)**2
            for x,y in itertools.product(levels,repeat=2):
                d,k,w=calc(x,y,r); alt=calc(x,y,-r)[0]
                phi=2*d-marg(x)-marg(y)
                assert phi+D('1e-38')>=(1-r*r-w)/2
                assert alt-d<=C*phi+B*(k-r)+D('1e-28')
                # Positive displacement h, with tanh(h/2) equal to lam.
                for lam in (D(1)/11,D(2)/3):
                    raised=calc(x,y,(r+lam)/(1+r*lam))[0]
                    assert raised-d<=(lam*lam*phi-lam*(k-r))/(1-lam*lam)+D('1e-28')
                count+=1
        # The centred term is necessary at a single leaf.
        d,k,w=calc(D('.1'),D('.1'),D('.5'))
        assert calc(D('.1'),D('.1'),D('-.5'))[0]-d>(D(4)/3)**2*(2*d-2*marg(D('.1')))
    print('Binary curvature and reflection inequalities (62 decimal digits):',count)

def geometry():
    # All simple seam-return words of lengths 3 and 4. Incidence and frame identities.
    for j in [3,4]:
        paths=[]
        for steps in itertools.product([(0,1),(0,-1),(1,0),(-1,0)],repeat=j-2):
            pts=[(0,0),(0,1)]
            for dx,dy in steps:
                x,y=pts[-1];pts.append((x+dx,y+dy))
            x,y=pts[-1]
            if y==1 and all(t>0 for _,t in pts[1:]) and len(set(pts))==len(pts) and x!=0:
                paths.append(pts)
        assert len(paths)==2
    # Independence tails. The odd and even terms each have ratio <=60 q beyond j=5.
    q=Q(1,1500)
    def term(j):return (j-2)*(2 if j<=4 else 3**(j-2))*comb(j,(j+1)//2)*q**((j+1)//2)
    assert (term(3)+term(4))/q**2==30
    assert all(term(j+2)<=60*q*term(j) for j in range(5,120))
    assert 30+(term(5)+term(6))/q**2/(1-60*q)<36
    # n=3, arbitrary data chain. Use a min-size free correction from all edge subsets.
    n=3; edges=[('h',i,y) for i in range(n) for y in range(n)]
    edges+=[('v',i,y) for i in (1,2) for y in (0,1)]
    def boundary(e):
        t,x,y=e
        return sum(1<<(2*Y+X-1) for X,Y in [(x,y),(x+(t=='h'),y+(t=='v'))] if 0<X<n)
    def val(e):
        k,x,y=e
        return boundary(e)^((1<<(6+x)) if k=='h' else 0)
    def vals(f):
        out=[0]
        for e in f:out.extend([v^val(e) for v in out])
        return out
    def decoder(side):
        subset=[e for e in edges if (e[0]!='h' or e[2]!=1) and (e[2]>=1)==side]
        loc=48 if side else 3
        opts=vals(subset)
        return [min((i.bit_count(),z) for i,z in enumerate(opts) if z&loc==w&loc)[1] for w in range(64)]
    A,B=decoder(True),decoder(False)
    for rec in vals(edges):
        k=rec&63;corr=A[k]^B[k];res=rec^corr
        assert res&51==0
        word=(corr>>6)&1
        for i in range(3):
            if i:word^=(res>>(1+i))&1
            assert word==(((rec>>6)^(res>>(6+i)))&1)
    print('Memory-only projection identities: 8192 chains. Short paths and rational tail: PASS')

def crossed():
    # True signs, maps that mix two rounds, and selection on *all* crossed views.
    # No flag is disclosed to the original players. The proof conditions on the flag.
    pairs=list(itertools.product(range(4),repeat=2))
    views=bridges=partial=0
    def tree(u,v,a):
        i=(u[0]^((u[1]>>1)&u[0])^a)&1
        j=((v[0]>>i)^(v[1]&v[0])^a)&1
        if i==j==0:return i,j
        z=u if j else v
        return i,j,((z[0]>>1)^z[1])&1
    for p,a,select in itertools.product((Q(1,5),Q(1,10),Q(1,2998)),range(2),range(2)):
        prior=Q(1,5)
        def factor(x,y,h):
            k=(x^y).bit_count()
            if h==-1:k=2-k
            return p**k*(1-p)**(2-k)/4
        rows={}
        cuts=defaultdict(lambda:[Q(0),Q(0)])
        for u,v,h in itertools.product(pairs,pairs,itertools.product((1,-1),repeat=2)):
            m=tree(u,v,a)
            # B accepts using both private observations and the original transcript.
            accept=int(not select or ((v[0]+v[1]+m[0]+2*m[1])%4!=0))
            m=m+(accept,)
            w=prod(factor(u[i],v[i],h[i])*(prior if h[i]==-1 else 1-prior) for i in range(2))
            keys=[(m,u[:j],v[j:]) for j in range(3)]
            rows[u,v,h]=(m,w,keys)
            for j,key in enumerate(keys):
                cuts[key][0]+=w
                cuts[key][1]+=w*prod(h[j:])
        r={k:y/x for k,(x,y) in cuts.items()}
        initial=sum(abs(y) for (m,u,v),(x,y) in cuts.items() if not u and m[-1])
        coverage=sum(x for (m,u,v),(x,y) in cuts.items() if not u and m[-1])
        assert 0<initial<coverage<=1 and bool(select)==(coverage<1)
        for delta in [initial/(2*coverage), Q(4,5)]:
            good=wrong=weighted=Q(0)
            xlaw=Counter();ylaw=Counter();mx=Counter();my=Counter()
            bins=defaultdict(Counter)
            for (u,v,h),(m,w,keys) in rows.items():
                if not m[-1]:continue
                g=[1 if r[k]>=0 else -1 for k in keys]
                mistakes=[j for j in range(2) if g[j]*g[j+1]!=h[j]]
                weighted+=w*sum(abs(r[keys[j+1]]) for j in mistakes)
                if min(abs(r[key]) for key in keys)<delta:continue
                good+=w;wrong+=w*len(mistakes)
                xlaw[u,h]+=w;ylaw[v,h]+=w;mx[m,u,h]+=w;my[m,v,h]+=w
                for j in range(2):
                    bins[j,h,m,u[:j],v[j+1:],g[j],g[j+1]][u[j],v[j]]+=w
            assert good>=max(0,(initial-coverage*delta)/(1-delta))
            assert weighted==(coverage-initial)/2 and wrong*delta<=weighted
            partial+=int(0<good<coverage)
            if not good:continue
            # Conditional expectation under P(.|E). The tests keep the *original* event.
            rho=1-2*p
            lam=Q(1,11)
            p_raise=(1-(rho+lam)/(1+rho*lam))/2
            joint_cost=centred=upper_kl=lower_kl=0.
            for (j,h,m,up,vs,g0,g1),z in bins.items():
                key=(j,h[:j]+(-h[j],)+h[j+1:],m,up,vs,g0,g1)
                assert key in bins
                tilt=Counter({(x,y):w/factor(x,y,h[j]) for (x,y),w in z.items()})
                ref=next(iter(z))
                for x in {a0 for a0,b0 in z}:
                    for y in {b0 for a0,b0 in z}:
                        assert tilt[x,y]>0
                        assert tilt[x,y]*tilt[ref]==tilt[x,ref[1]]*tilt[ref[0],y]
                views+=1
                for x,y in z:
                    assert z[x,y]*factor(x,y,-h[j])*(prior if h[j]==1 else 1-prior)==bins[key][x,y]*factor(x,y,h[j])*(prior if h[j]==-1 else 1-prior)
                # Reassemble the joint distribution using the crossed conditional tables.
                left=Counter();right=Counter();mid=Counter()
                for (x,y),w in z.items():
                    left[x//2,y]+=w;right[x,y%2]+=w;mid[x//2,y%2]+=w
                for (x,y),w in z.items():assert w*mid[x//2,y%2]==left[x//2,y]*right[x,y%2]
                bridges+=len(z)
                # Change a single channel, comparing both reflection and *positive*
                # displacement with the original selection, keys and priors.
                mass=sum(z.values())
                new_mass=reflected=score=Q(0)
                for (x,y),w in z.items():
                    k=(x^y).bit_count()
                    if h[j]<0:k=2-k
                    new_mass+=w*(p_raise/p)**k*((1-p_raise)/(1-p))**(2-k)
                    reflected+=w*factor(x,y,-h[j])/factor(x,y,h[j])
                    score+=w*(2-2*k-2*rho)
                sites=defaultdict(Counter)
                for (x,y),w in z.items():
                    sites[0,y%2][x//2,y//2]+=w
                    sites[1,x//2][x%2,y%2]+=w
                cost=0.
                for tab in sites.values():
                    for (a0,b0),v in tab.items():
                        row=tab[a0,0]+tab[a0,1];col=tab[0,b0]+tab[1,b0]
                        cond=p if ((a0^b0)^(h[j]<0)) else 1-p
                        cost+=float(v/mass)*log(v*v/(row*col*cond**2))
                assert cost>=-1e-12 and sum(t.total() for t in sites.values())==2*mass
                assert log(mass/new_mass)<=(float(lam**2)*cost-float(lam*score/mass))/float(1-lam**2)+1e-10
                assert log(mass/reflected)<=float((2*rho/(1-rho*rho))**2)*cost+float(2*rho*(1+rho*rho)/(1-rho*rho)**2*score/mass)+1e-8
                joint_cost+=float(mass/good)*cost
                centred+=float(score/good)
                upper_kl+=float(mass/good)*log(mass/new_mass)
                lower_kl+=float(mass/good)*log(mass/reflected)
            d=-log(good)
            assert min(upper_kl,lower_kl)>=-2*d-1e-11
            cost_ic=fsum(float(v/good)*log(tot[k,h]/v)
                         for tab,tot in [(mx,xlaw),(my,ylaw)] for (m,k,h),v in tab.items())
            assert cost_ic<=(3+select)*log(2)+1e-11
            assert joint_cost<=cost_ic+2*2*log(2)+2*d+1e-11
            assert centred<=float(lam)*joint_cost+2*d*float((1-lam*lam)/lam)+1e-11
    assert partial
    print('Selected transcript cells, bridge atoms, nontrivial conditioning cases:',views,bridges,partial)

def gaussian():
    # Rational feasibility of strict exponents without simulating Gaussian vectors.
    # Let z be the threshold for A's maximum, d for B and R the log dictionary rate.
    for p in (Q(1,2998),Q(1,5),Q(2,5)):
        rho=1-2*p; D=1-rho**2
        for i in range(2,10):
            e=Q(1,10**i)
            z2=D*(1+e)**2/(4*rho**2)
            d2=rho**2*z2*(1-e)**2
            R=z2*(1+e)
            assert R>z2 and rho**2*z2>d2 and rho**2*z2*(2-e)**2>D
            assert R-d2>D**2/(4*rho**2)
        assert (R-d2)/(D**2/(4*rho**2))<Q(100001,100000)
    print('Gaussian exponent limits, strict rational slacks: PASS')

def report():
    a=Q(1,1000)
    p=channel(a,4); u=channel(a,16)
    r=(1-(1-2*p)*(1-2*u)**4)/2
    q=2*a/3
    baseline=.9/(2997**2*log(2))
    print('Lower bound from the direct parity argument:',baseline)
    for label,e in [('idle',p),('idle + CNOT',r),('memory only, constructive',q+36*q*q)]:
        print(label, 'rate',float(e),'coefficient',coefficient(e),'vs previous',coefficient(e)/baseline)
    print('Old strip coefficient',1/math.log1p(.001))
    for z in (37283,37285,42137,42139):
        print('Unclipped full-width bound at',z,11000000*z*(z+1)*float(Q(1000,1001)**z))

if __name__=='__main__':
    report()
    binary()
    pauli()
    geometry()
    crossed()
    gaussian()
    print('PASS')
