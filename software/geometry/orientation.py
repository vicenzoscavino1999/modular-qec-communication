"""Frame risk for horizontal and vertical cuts with the same Bell budget."""
from collections import Counter
from fractions import Fraction as F
import hashlib
import itertools
from pathlib import Path


SOURCE = 'modular_qec/verify_circuit_area.py'
FINGERPRINT = '110803dbb1d9a3dafcd8cbfa093b3c2f224e681f4094040b81585f1f0f6cf6c5'
BASE = Path(__file__).resolve().parents[1]
if not __debug__:
    raise RuntimeError("Run without -O.")

def circuit(vertical):
    data = (BASE/SOURCE).read_bytes()

    assert hashlib.sha256(data).hexdigest() == FINGERPRINT
    code = data.decode().split('def check_crossing_geometry(')[0]
    if vertical:
        for j in ('h','v'):
            test = 'i <= k'
            original = f"wire(('{j}',i,y), int(y >= k))"
            assert code.count(original) == 1
            code = code.replace(original, original.replace('y >= k', test))
    ns = {'__name__': '__main__'}
    exec(compile(code, SOURCE, 'exec'), ns)
    return ns

def splits(m):
    return tuple(sum(len(v)==2 and t==0 and a==typ for (t,a,x,y),v in m.meas.items()) for typ in ('Z','X'))

def vertical_check(n,T):
    g = circuit(True)
    m = g['Memory'](n,T)
    k, W = n//2, n//2-1
    assert splits(m)==(n,n-1)
    assert sum(m.owners[i] for i in m.data.values())==n*(k+1)+(n-1)*k
    assert all(x==(k+1 if typ=='Z' else k) for (t,typ,x,y),v in m.meas.items() if len(v)==2)
    assert all(m.owners[q]==1 for q in m.logical)
    assert all(m.owners[m.data['h',n-1,y]]==0 for y in range(n))
    # Use separate output masks for the two physical columns.
    masks = m.rec_masks.copy()
    for y in range(n):
        masks[m.final[m.data['h',n-1,y]]] ^= 2*m.flag
    resp=m.responses(masks)
    mass=Counter()
    mask=m.flag-1
    nbits=len(m.checks)
    alternatives=0
    for o,r in zip(m.ops,resp):
        if o.gate in ('M','R'):
            cases = [(r[0][0],15)]
        else:
            a,b=r[0]
            vals=(0,a,b,a^b)
            if len(r)==1:
                cases=[(x,5) for x in vals[1:]]
            else:
                c,d=r[1]
                cases=[(x^y,1) for x in vals for y in (0,c,d,c^d)][1:]
        alternatives+=len(cases)
        for word,count in cases:
            if not word: continue
            # Small keys avoid systematic collisions for powers of two.
            z=word & mask
            hi=z.bit_length()-1
            assert hi>=0
            rem=z^(1<<hi)
            assert rem&(rem-1)==0
            mass[hi,rem.bit_length()-1,word>>nbits,o.noise=='link']+=count
    maxima=Counter()
    for (hi,lo,flags,link),weight in mass.items():
        locs=[m.xy[hi]] + ([m.xy[lo]] if lo>=0 else [])
        left,right=bool(flags&1),bool(flags&2)
        assert len(locs)+left+right==2 and locs, (locs,left,right)
        if left or right:
            x,y,t=locs[0]
            locs.append((0 if left else n,y,t))
        a,b=sorted(locs)
        assert (a[0]==0)==left and (b[0]==n)==right
        if not any(0<x<W or n-W<x<n for x,y,t in locs): continue
        assert not link, (a,b)
        step=tuple(j-i for i,j in zip(a,b))
        assert step in g['OFFSETS'], step
        if left or right:
            assert step==(1,0,0)
            case, cap='exit',53
        elif sum(bool(x) for x in step)==1:
            case, cap='axis',46
        else:
            case, cap='diag',8
        assert weight<=cap, (a,b,weight,cap)
        maxima[case]=max(maxima[case],weight)
    if n>=13 and T>=3: assert set(maxima)=={'exit','axis','diag'}
    print('Vertical', (n,T),'(Z,X)',splits(m),'alternatives',alternatives,'maxima',dict(maxima),flush=True)

def horizontal_check(n,T):
    g=circuit(False)
    m=g['Memory'](n,T)
    assert splits(m)==(n-1,n)
    assert sum(m.owners[i] for i in m.data.values())==n*(n//2+1)+(n-1)*(n//2)
    resp=m.responses(m.rec_masks)
    pairs=[r for o,r in zip(m.ops,resp) if o.noise=='link']
    assert len(pairs)==(2*n-1)*T
    for t,i in itertools.product(range(T),range(n)):
        r=pairs[(2*n-1)*t+i]
        expected=resp[m.idles[t,m.data['h',i,n//2]]][0][0]
        assert expected and r==((expected,0),(expected,0))
    print('Horizontal',(n,T),'(Z,X)',splits(m),'pivots and columns checked',n*T,flush=True)

def analytic(n=31,T=31):
    W=n//2-1
    a,d,c,h=F(111,1000),F(47,1000),F(119,1000),F(43,20)
    assert all(z*z >= F(4*b,15000) for z,b in [(a,46),(d,8),(c,53)])
    steps=[(v[0],d if diag else a) for *v,diag in circuit(True)['PATH_STEPS']]
    t=[w*h**x for x,w in steps]
    f=[(1-t[i^1])/(1-w*w) for i,(x,w) in enumerate(steps)]
    assert min(f)>0
    assert all(f[i]+t[i^1]*f[i^1]==1 for i in range(12))
    s=sum(x*y for x,y in zip(t,f))
    assert s < 1
    assert all(s-t[i^1]*f[i^1] <= f[i] for i in range(12))
    assert min(f[i] for i,(x,w) in enumerate(steps) if x==1)==f[steps.index((1,a))]
    assert h > F(124,100)**2
    r1=c*n*(T+1)/h**(W-1)
    r0=(1-F(998,1000)**n)/2
    p=F(2,375)
    # The extra selector reproduces the joint bit and phase law.
    selector = 1/(2*(1-p))
    joint = Counter()
    for e,noise,g in itertools.product(range(2),repeat=3):
        joint[e, g*(e^noise)] += (p if e else 1-p)*(p if noise else 1-p)*(selector if g else 1-selector)
    assert joint=={(0,0):F(372,375),(0,1):F(1,375),(1,0):F(1,375),(1,1):F(1,375)}
    mu=(1-2*p)**T
    assert mu>=F(1,2)
    horizontal=(1-mu)*(1-mu*mu)/2
    alpha=F(9,10)
    selective=(horizontal-(1-alpha)/2)/alpha
    assert r0>F(1,100)>r1 and horizontal>selective>F(1,100)
    print('Tilted sum',s,float(s))
    print('n,T,W',n,T,W,'queries at A in local protocol',n*(W-1)*(T+1))
    print('Vertical, R with no message >=',float(r0),'one-bit risk <=',float(r1))
    print('Horizontal, mu',float(mu),'one-bit full-coverage risk >=',float(horizontal),
          'at 90% >=',float(selective))


def bell_test():
    # Enumerate three phases and two relative signs.
    p=F(2,375)
    w=1/(2*(1-p))
    original=Counter()
    simulated=Counter()
    def add(table,e,ph,pr):
        table[e[0],e[0]^e[1],e[1]^e[2],*ph]+=pr
    for bits in itertools.product(range(2),repeat=6):
        e,ph=bits[:3],bits[3:]
        nz=sum(x|y for x,y in zip(e,ph))
        add(original,e,ph,F(372**(3-nz),375**3))
        for sel in itertools.product(range(2),repeat=3):
            obs=tuple(u*(v^a) for u,v,a in zip(sel,e,ph))
            l,m=sum(bits),sum(sel)
            add(simulated,e,obs,p**l*(1-p)**(6-l)*w**m*(1-w)**(3-m))
    assert original==simulated and sum(original.values())==1
    print('X link, n=3. Exact law of 64 joint outcomes reproduced.',flush=True)

def tiny_one_bit():
    """Cuatro bits de entrada. Probar todas las funciones de A y el MAP de B."""
    import numpy as np
    # T=2 with two columns per row and p=1/8. Common denominator 8**6.
    kernel=[0]*16
    for key in range(64):
        h,j=key>>4, key&15
        offset=(3 if h&1 else 0) ^ (12 if h&2 else 0)
        kernel[j^offset]+=(-1)**h.bit_count()*7**(6-key.bit_count())
    denom=8**6
    mu_num=denom*9//16
    assert sum(kernel)==mu_num
    C=np.array([[kernel[u^v] for v in range(16)] for u in range(16)],dtype=np.int64)
    # The absolute value of each coefficient is at most mu.
    assert max(abs(sum((-1)**((x&b).bit_count())*k for x,k in enumerate(kernel)))
               for b in range(16))==mu_num
    peak=0
    for start in range(0,65536,4096):
        signs=1-2*((np.arange(start,start+4096,dtype=np.int64)[:,None]>>np.arange(16))&1)
        # Sum both absolute signed masses for each message.
        signed1=((signs+1)//2)@C
        adv=np.abs(signed1)+np.abs(mu_num-signed1)
        assert np.array_equal(adv,np.maximum(mu_num,np.abs(signs@C)))
        peak=max(peak,int(adv.sum(axis=1).max()))
    mu=F(mu_num,denom)
    assert F(peak,16*denom)<=mu+(1-mu)*mu**2
    print('Control with 65536 Boolean messages, optimal risk',
          float((1-F(peak,16*denom))/2),flush=True)

def paths_tiny():
    """Compare paths and measurement fibres for every split at n=3."""
    from collections import deque
    def crossing(vertices,start,goal,near):
        prev={u:None for u in start if u in vertices}
        queue=deque(prev)
        while queue:
            v=queue.popleft()
            if goal(v):
                path=[]
                while v is not None:
                    path.append(v)
                    v=prev[v]
                return path[::-1]
            for u in near(v):
                if u in vertices and u not in prev:
                    prev[u]=v
                    queue.append(u)
        return []
    n=3
    sites={(x,y) for x in range(1,n) for y in range(n)}
    edges=[((x,y),(x+1,y)) for x in range(n) for y in range(n)]
    edges+=[((x,y),(x,y+1)) for x in range(1,n) for y in range(n-1)]
    all_sites=set.union(sites,*[set(e) for e in edges])
    def adjacent(v,diag):
        x,y=v
        return [(x+i,y+j) for i in (-1,0,1) for j in (-1,0,1)
                if abs(i)+abs(j)==1 or (diag and i*j)]
    # Face translations decide whether measuring the complement reveals logical Z.
    faces=[]
    for x in range(n):
        for y in range(n-1):
            corners={(x+i,y+j) for i in range(2) for j in range(2)}
            faces.append(sum(1<<j for j,e in enumerate(edges) if set(e)<=corners))
    span={0}
    for v in faces:
        span |= {w^v for w in span}
    assert len(span)==2**(n*(n-1))
    logical=sum(1<<j for j,(v,u) in enumerate(edges) if v[1]==u[1]==0)
    both=0
    for assignment in itertools.product(range(2),repeat=len(edges)):
        g=[{v:[] for v in all_sites} for _ in range(2)]
        for c,(v,u) in zip(assignment, edges):
            g[c][u].append(v)
            g[c][v].append(u)
        mix={v for v in sites if g[0][v] and g[1][v]}
        pure = crossing(sites-mix,[(x,0) for x in range(1,n)],lambda v:v[1]==n-1,
                        lambda v:adjacent(v,False))
        chain = crossing(mix,[(1,y) for y in range(n)],lambda v:v[0]==n-1,
                         lambda v:adjacent(v,True))
        assert bool(pure) != bool(chain)
        survives=[]
        for i in (0,1):
            x_path=bool(crossing(all_sites,[(0,y) for y in range(n)],lambda v:v[0]==n,g[i].get))
            measured=sum(1<<j for j,c in enumerate(assignment) if c!=i)
            invisible=any(((logical^w)&measured)==0 for w in span)
            assert x_path==invisible
            survives.append(invisible)
        if all(survives):
            both+=1
            assert chain
    assert both>0
    print('Distance 3. Partitions',2**len(edges),'X paths in both',both,flush=True)

if __name__=='__main__':
    analytic()
    bell_test()
    tiny_one_bit()
    paths_tiny()
    for n,T in [(9,1),(9,4),(13,3),(17,6),(31,4),(9,31),(31,31)]:
        vertical_check(n,T)
        horizontal_check(n,T)
