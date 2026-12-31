"""Checks for the physical Bell corollary. Run with Python -B check_bell.py.
--quick checks the channel identities, raw records and local simulation.
Default also rebuilds the physical path counts from the Theorem 9 enumerator.
No samples or fitted coefficients are used. No files are written.
"""
import argparse, hashlib
import sys, math, itertools
from fractions import Fraction as Q
from collections import Counter
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np
if not __debug__: raise RuntimeError('Run with assertions enabled')
root = Path(__file__).resolve().parents[2]/'modular_qec'
sys.path.insert(0,str(root))
import verify_circuit_area as c
assert Path(c.__file__).resolve()==root/'verify_circuit_area.py'

def coef(p):
    return float((2*p*(1-p)/(1-2*p))**2)/math.log(2)

def parity(ps):
    return (1-math.prod(1-2*p for p in ps))/2

def pauli(a,b):
    # Pauli indices 0=I, 1=X, 2=Z, 3=Y. Disregard global phases.
    return 4*a+b

def quotient(rate, size, class_map, flip):
    masses=Counter()
    for word in range(size):
        masses[class_map(word)]+=rate/(size-1) if word else 1-rate
    x=class_map(flip)
    assert x and all(class_map(w^flip)==class_map(w)^x for w in range(size))
    def bound(v): return masses[v]/(masses[v]+masses[v^x])
    u=min(map(bound,masses))
    residual={v:((1-u)*q-u*masses[v^x])/(1-2*u) for v,q in masses.items()}
    assert 0<=u<1/2 and min(residual.values())>=0 and sum(residual.values())==1
    assert all((1-u)*residual[v]+u*residual[v^x]==q for v,q in masses.items())
    return u

def channels():
    a=Q(1,1000); ell=Q(1,100)
    p=quotient(a,4,lambda i:i,1)
    u=quotient(a,16,lambda i:i,pauli(0,1))
    v=quotient(a,16,lambda i:i&~pauli(1,0),pauli(0,1))
    assert v==quotient(a,16,lambda i:i&~pauli(0,2),pauli(1,0))
    b=quotient(ell,16,lambda i:(i//4)^(i%4),pauli(0,1))
    assert (p,u,v,b)==(Q(1,2998),Q(1,14986),Q(1,7494),Q(1,373))
    # Prove the Bell quotient directly on each of the four Bell basis vectors.
    def action(x,z,word):
        a,t=divmod(word,4)
        state=[0]*4
        for i in (0,1):
            j=i^x
            state[2*(i^(a&1))+(j^(t&1))]=(-1)**(z*i+(a>>1)*i+(t>>1)*j)
        return tuple(d*next(b for b in state if b) for d in state)
    for x,z,w in itertools.product((0,1),(0,1),range(16)):
        assert action(x,z,w)==action(x,z,(w//4)^(w%4))
    prev=.9/(2*2997**2*math.log(2)*math.log(2/.9))
    print('Physical switch / coefficient / factor over original 90% lower estimate')
    for name,ps in [('idle+4 gates',[p]+4*[u]),('add Bell',[p,b]+4*[u]),
                    ('add reset',[p,b,a]+4*[u]),
                    ('quotient, no link assumption',[p,u,u,v,v,a]),
                    ('quotient, depolarizing',[p,u,u,v,v,a,b]),
                    ('quotient, adversarial example',[p,u,u,v,v,a,ell]),
                    ('pure Bell X',[ell]),('X factories only: depolarizing lower',[b]),
                    ('X factories only: depolarizing upper',[8*ell/15])]:
        e=parity(ps)
        print(f'{name:36} {float(e):.12g} {coef(e):.12g} {coef(e)/prev:.6g}')

def raw():
    cells=interior=0
    for n,T in itertools.product(range(3,18,2),range(1,6)):
        m=c.Memory(n,T)
        k=n//2
        full=m.responses([1<<r for r in range(len(m.rec_owners))])
        det=m.responses(m.rec_masks)
        xs={q:[] for q in m.row}
        zs={q:[] for q in m.row}
        links={}
        for j,o in enumerate(m.ops):
            if o.noise=='link':links.setdefault(o.qs,[]).append(j)
            if o.noise!='two':continue
            if o.qs[1] in xs:xs[o.qs[1]].append(j)
            if o.qs[0] in zs:zs[o.qs[0]].append(j)
        used=set()
        for i,q in enumerate(m.row):
            anc=tuple(m.qid['X',i,k-1,h] for h in (0,1))
            assert len(links[anc])==T and len(xs[q])==2*T
            for t,j in enumerate(links[anc]):
                idle=m.idles[t,q]
                ref=c.effect(full[idle],'X')
                assert ref and c.effect(full[j],'IX')==ref
                assert m.ops[j-2].qs==(anc[1],) and m.ops[j-2].noise=='reset'
                assert c.effect(full[j-2],'X')==ref
                exp=sum(1<<r for r,pos in enumerate(m.xy) if pos in ((i,k,t),(i+1,k,t)))
                exp |= m.flag if i==0 else 0
                assert c.effect(det[j],'IX')==exp
                for tag in ['II',*c.paulis(m.ops[j])]:
                    bit=(tag[0] in 'XY')^(tag[1] in 'XY')
                    assert c.effect(det[j],tag)==exp*bit
                cells+=1
                if i in (0,n-1) or not t:continue
                assert len(zs[q])==2*T
                x,y=xs[q][2*t:2*t+2]
                last,first=zs[q][2*t-1:2*t+1]
                assert last<idle<x<y<first
                assert m.ops[x].qs[0]==anc[1]
                assert m.ops[last].qs[1]==m.qid['Z',i,k,1]
                tags={idle:'X',j:'IX',j-2:'X',x:'IX',y:'IX',last:'XI',first:'XX'}
                assert len(tags)==7 and not used.intersection(tags)
                used.update(tags)
                assert all(c.effect(full[a],z)==ref for a,z in tags.items())
                assert c.effect(full[x],'XI')==c.effect(full[last],'IZ')==0
                for a0,zero in [(x,'XI'),(last,'IZ')]:
                    for alpha in range(16):
                        def tag(index):return 'IXZY'[index//4]+'IXZY'[index%4]
                        mask=4 if zero=='XI' else 2
                        assert c.effect(full[a0],tag(alpha))==c.effect(full[a0],tag(alpha^mask))
                interior+=1
    assert cells==1200 and interior==640
    print(f'Raw Clifford, all 40 templates: {cells} link/reset pairs, {interior} seven-location groups')

def fibres():
    # Equal affine supports and independent masks prove equality of uniform laws.
    tests=hist=0
    for n,T in itertools.product((3,5,7),range(1,5)):
        k=n//2
        m=c.Memory(n,T);N=len(m.rec_owners)
        full=m.responses([1<<r for r in range(N)])
        ideal=m.circuit(noise=False)
        gen=[]
        for x,y in m.faces:
            gen.append(c.xor(1<<m.meas[t,'X',x,y][0] for t in range(T)))
            gen.append(c.xor(1<<m.final[m.data[e]] for e in m.faces[x,y] if e in m.data))
        gen.extend(c.xor(1<<r for r in rs) for rs in m.meas.values() if len(rs)==2)
        ideal_dim=2*n*(n-1)+(2*n-1)*T
        assert len(c.basis(gen))==N-ideal.count_determined_measurements()==ideal_dim
        # Work directly with the deterministic stabilizer flow generators.
        constraints=[]
        for f in ideal.flow_generators():
            if f.input_copy().weight==f.output_copy().weight==0:
                assert f.input_copy().sign==f.output_copy().sign
                constraints.append(c.xor(1<<r for r in f.measurements_copy()))
        assert len(c.basis(constraints))==N-ideal_dim
        assert all((h&g).bit_count()%2==0 for h in constraints for g in gen)
        shifted=sum(1<<m.final[q] for q in m.row)
        assert c.effect(full[m.idles[0,m.row[0]]],'X')!=0
        assert c.xor(c.effect(full[m.idles[0,q]],'X') for q in m.row)==shifted
        support=c.basis([*gen,shifted])
        assert len(support)==ideal_dim+1
        star={v:i for i,v in enumerate(m.stars)}
        cols={q:c.xor(1<<star[v] for v,es in m.stars.items() if e in es) for e,q in m.data.items()}
        free=[]
        for side in (0,1):
            qs=[q for q in m.data.values() if m.owners[q]==side]
            for mask in c.kernel([cols[q] for q in qs]):
                free.append(c.xor(1<<m.final[qs[i]] for i in c.bits(mask)))
        def lift(side,x):
            qs=[m.data['h',j,k-1+side] for j in range(x)]
            if not side:qs.append(m.data['v',x,k-1])
            assert all(m.owners[q]==side for q in qs)
            assert c.xor(cols[q] for q in qs)==1<<star[x,k]
            return c.xor(1<<m.final[q] for q in qs)
        free.extend(lift(0,x)^lift(1,x) for x in range(1,n))
        assert len(c.basis(free))==len(m.data)-len(m.stars)
        assert all(c.in_span(w,support) for w in free)
        # Every physical switch has the affine shift constructed from B's Z shares alone.
        for t,i in itertools.product(range(T),range(n)):
            shift=c.effect(full[m.idles[t,m.row[i]]],'X')
            rec=0
            for x in (i,i+1):
                if not 0<x<n:continue
                for u in range(t,T):
                    rec ^= 1<<next(r for r in m.meas[u,'Z',x,k] if m.rec_owners[r]==0)
                rec^=lift(0,x)
            assert c.in_span(shift^rec,support)
            assert sum((shift>>r)&1 for r in m.obs)%2==int(i==0)
            tests+=1
        if n==3:
            for history in range(1<<(n*T)):
                cum=old=0
                for t in range(T):
                    word=(history>>(n*t))&((1<<n)-1)
                    cum^=word
                    val=(cum^(cum>>1))&((1<<(n-1))-1)
                    for i in range(1,n):
                        assert ((val^old)&((1<<i)-1)).bit_count()%2==(word^(word>>i))&1
                    old=val
                hist+=1
    print(f'Local fibre spans: 12 circuits, {tests} translations, {hist} complete switch histories')

def bridge(t5,t6):
    # Lengths eleven and twelve, with the ends directed to the same depth.
    ans=Counter()
    for left in (t5,t6):
        for side in (1,-1):
            groups={}
            for (u,v,w,g),b in t6[side].items():
                groups.setdefault(v,[]).append((u,w,g,b))
            for (x,y,t,f),mass in left[side].items():
                for u,w,g,b in groups.get(y,()):
                    if f+g>=6 and (x!=u or t!=w):
                        ans[x-u,t-w,f+g]+=mass*b
    return ans

def build():
    blocks = {j:c.labelled_blocks(j) for j in range(1,6)}
    terminals = {j:{k:c.labelled_blocks(j,k) for k in (1,-1)} for j in (3,4,5,6)}
    print('Computed terminal words through length 6 and interior words through length 5.',flush=True)
    short = {(i,j):c.short_physical(i,j) for i in range(7) for j in range(3) if i or j}
    mid = c.midpoint_returns(terminals)
    mid.update(bridge(terminals[5],terminals[6]))
    mid.update(c.medium_returns(blocks,terminals[6],terminal_length=6))
    return blocks, terminals[6], short, mid

def tilt_tail(blocks,ends,v,s):
    wb = {j:{k:n*s**k[0] for k,n in t.items()} for j,t in blocks.items()}
    wt = {j:{k:n*s**abs(k[0]) for k,n in t.items()} for j,t in ends.items()}
    return c.long_returns(wb,wt,Q(1,1000),v,Q(17),Q(1),terminal_length=6)

from verify_circuit_area import ceil_int, seam_distance, avoids_previous_port
from fractions import Fraction

def jump_tables(rb,rl,mid,short,v,s,tail,rmax):
    # Unresolved displacements are rigorously dominated using nonnegativity.
    T=c.seam_jump_tables(rb,rl,v,Q(1),mid,short)
    extra={}
    weights={}
    for key,tab in T.items():
        weights[key]={h:b*s**h[0] for h,b in tab.items() if seam_distance(*h)<=rmax}
        extra[key]=tail+sum(b*s**h[0] for h,b in tab.items() if seam_distance(*h)>rmax)
    return weights,extra

def seam(tables, tail, v, s, radius=11):
    """Bound the seam series for all time classes with one positive integer vector."""
    scale = 10**8
    z = 1/v
    unknown = (0, 0)
    points = [(x,t) for x in range(-radius,radius+1) for t in range(-radius,radius+1)
              if seam_distance(x,t) <= radius]
    unit = [p for p in points if seam_distance(*p) == 1]
    states = [(a,unknown) for a in points]
    states.extend((a,k) for a in points if seam_distance(*a) <= 2 for k in unit)
    index = {state:i for i,state in enumerate(states)}
    size = len(states) + 1  # the last state aggregates all runs beyond the radius
    incoming = np.array([(*a,*k) for a,k in states], dtype=np.int32).T
    ax, at, kx, kt = incoming[:, :, None]
    bx, bt = np.array(points, dtype=np.int32).T
    known = (kx != 0) | (kt != 0)
    def norm(x,t):
        return np.maximum(np.maximum(abs(x),abs(t)),abs(x-t))
    ar, br = norm(ax,at), norm(bx,bt)
    # On an axis of the triangular lattice the shortest run is unique.
    axial_a = (ax==0) | (at==0) | (ax==at)
    axial_b = (bx==0) | (bt==0) | (bx==bt)
    # Use alternating disjoint pairs of consecutive jumps to shorten the seam exchange.
    unit_scale = 10**7
    root = 1 + math.isqrt((unit_scale**2*v.denominator)//v.numerator)
    assert root**2*v >= unit_scale**2 and root<=unit_scale
    matrices = [np.zeros((size,size), dtype=np.int64) for _ in tables]
    untracked = np.arange(len(points))
    for M,key in zip(matrices,tables):
        M[:,untracked] = ceil_int(scale*tail[key])
        M[:,-1] = ceil_int(scale*tail[key])
    jumps = set().union(*(tab.keys() for tab in tables.values()))
    # Even the sum before geometry filters fits in every fixed-width coefficient.
    total_cap = ceil_int(scale*max(tail.values())) + sum(ceil_int(scale*max(t.get(h,0) for t in tables.values())) for h in jumps)
    assert total_cap < 2**63
    for dx, dt in sorted(jumps):
        length = seam_distance(dx,dt)
        left, right = norm(ax+dx,at+dt), norm(bx+dx,bt+dt)
        far = norm(ax+bx+dx,at+bt+dt)
        allowed = (left>0) & (right>0) & (far>0) & (ar+br<=far+length) & (ar+br<=left+right)
        # The endpoints of either run cannot be inside a forced path of the other.
        allowed &= ~axial_a | ((left+length!=ar) & (far+right!=ar))
        allowed &= ~axial_b | ((right+length!=br) & (far+left!=br))
        columns = untracked
        allowed &= ~known | avoids_previous_port(kx,kt,ax,at,dx,dt,bx,bt)
        back = norm(kx+ax+dx,kt+at+dt)
        allowed &= ~(known & axial_b) | (back+norm(kx+ax+dx+bx,kt+at+dt+bt)!=br)
        if length == 1:
            columns = np.array([index[b,(dx,dt)] if seam_distance(*b)<=2 else index[b,unknown] for b in points])
        for M, ((remaining,since),tab) in zip(matrices,tables.items()):
            if (remaining<6 and dt>remaining) or (since<2 and dt< -since):
                continue
            mass = ceil_int(scale*tab.get((dx,dt),0))
            if not mass:
                continue
            feasible = np.ones(len(points), dtype=bool)
            if remaining<6:
                feasible &= dt+bt<=remaining
            if since<2:
                feasible &= dt+bt>=-since
            dmass=mass
            if length==1:
                discount = known & (ar==0) & (back==1)
                dmass = np.where(discount, (mass*root+unit_scale-1)//unit_scale, mass)
            M[:-1,columns] += dmass*(allowed & feasible)
            M[-1,columns] += mass*feasible
            M[:,-1] += mass
    for M, (remaining,since) in zip(matrices,tables):
        if remaining<6:
            M[np.flatnonzero((-at>remaining) | (known & (-at-kt>remaining))),:] = 0
        if since<2:
            M[np.flatnonzero((at>since) | (known & (at+kt>since))),:] = 0
    # Half-open decomposition into unimodular cones with radial steps of unit length.
    rays = [s**dx/v for dx in (1,1,0,-1,-1,0)]
    assert 0<min(rays)<=max(rays)<1
    first_run = 1+sum(h/((1-h)*(1-rays[(i+1)%6])) for i,h in enumerate(rays))
    def run(a):return z**seam_distance(*a)*s**a[0]
    far_weight = first_run - sum(map(run,points))
    assert far_weight>0
    run_weights = [run(a) for a,_ in states] + [far_weight]
    # Floating point proposes a vector. Each final inequality is checked over integers.
    assert len(states)+1==512
    weights = np.array(run_weights, dtype=float)
    p = np.ones(size)
    for _ in range(55):
        val = np.maximum.reduce([M@(p*weights)/scale for M in matrices])
        p = val/val.max()
    pv = [max(1,round(100000*a)) for a in p]
    rounded = np.array([ceil_int(1000*q*a) for q,a in zip(run_weights,pv)], dtype=object)
    ratios = [Fraction(int(total),scale*1000*a) for M in matrices for total,a in zip(M.astype(object)@rounded,pv)]
    contraction = max(ratios)
    assert contraction < 1, ('seam comparison fails',float(contraction))
    # The very first run has unknown history, so its mass is counted once.
    return contraction, Fraction(max(pv),min(pv))*first_run/(1-contraction)




def geometry():
    # Six directions in cyclic order, with unique axial shortest walks.
    steps=((1,0),(1,1),(0,1),(-1,0),(-1,-1),(0,-1))
    dist=lambda z:c.seam_distance(*z)
    for i,(x,t) in enumerate(steps):
        a,b=steps[(i+1)%6]
        assert x*b-a*t==1
        for length in range(1,7):
            end=x*length,t*length
            for u,w in itertools.product(range(-length,length+1),repeat=2):
                same=dist((u,w))+dist((end[0]-u,end[1]-w))==length
                assert same==any((u,w)==(j*x,j*t) for j in range(length+1))
    # A run of consecutive unit jumps. Alternating replacements cannot beat
    # the shortest distance. For a left end, translation to x=0 fixes its port.
    words=0
    for walk in itertools.product(steps,repeat=5):
        x=t=0
        saved=[0,0]
        for i,(u,w) in enumerate(walk):
            x+=u;t+=w
            if i:
                a,b=walk[i-1]
                if dist((a+u,b+w))==1:saved[i%2]+=1
        assert dist((x,t))<=5-max(saved)<=5-sum(saved)/2
        assert sum(start+x==0 for start in range(1,7))==int(x<0)
        words+=1
    print('Axis and shortcut checks:',words,'five-step words')

def first_odd(C1,C2,s,h,risk,limit=1001):
    # Raw union bound for L=W=n=T without absorbing n in an asymptotic.
    for n in range(3,limit,2):
        value=(n+1)*(C1*s**(-n)+C2*n*h**(-n))
        if value<risk:return n
    raise AssertionError('scan did not reach target')

def certificate(blocks,ends,short,mid):
    rb=Q(1,1000); w=Q(17)
    assert len(short)==20
    for name,rl,v,s,limit in [
        ('arbitrary link Pauli',Q(1,100),Q(221,100),Q(111,100),Q(999,1000)),
        ('depolarizing link',Q(8,1500),Q(21,10),Q(31,25),Q(975,1000))]:
        tail,cap=tilt_tail(blocks,ends,v,s)
        tables,extra=jump_tables(rb,rl,mid,short,v,s,tail,6)
        ratio,core=seam(tables,extra,v,s)
        assert ratio<limit
        h=s*v
        H=c.end_series(blocks,rb,h,w,Q(1))
        J=1+6*s/v+6*h*(rl+rb*Q(68,15))
        # Sum the first-visit anchors, plus paths without a port ending on the omitted seam.
        C1=ceil_int(core*(J+2*H)**2+2*H/v**2/(1-1/h))
        C2=ceil_int(2*H)
        print(name, 's =',s,'h =',h)
        for label,value in [('5-step',cap),('unresolved 18+',tail),('ratio',ratio),('core',core),('half end',H)]:
            print(f'  {label:16s} < {ceil_int(value*10**8)/1e8:.8f}')
        print('  C1,C2 =',C1,C2,'  coefficient =',1/math.log(s))
        # The first segment's net offset determines the anchor column uniquely.
        # The note uses upward rounded constants for robustness of the proposal vector.
        A,B,expected=(45000000,57,(221,267)) if rl==Q(1,100) else (13000000,86,(99,121))
        assert C1<=A and C2<=B
        results=(first_odd(A,B,s,h,1),first_odd(A,B,s,h,Q(1,100)))
        assert results==expected
        print('  first odd n for the note bound <1, <1%:',results,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick',action='store_true',help='exclude the long physical path enumeration')
    args=parser.parse_args()
    print('Theorem 9 enumerator SHA-256',hashlib.sha256(Path(c.__file__).read_bytes()).hexdigest())
    channels()
    raw()
    fibres()
    geometry()
    if not args.quick:
        print('Rebuilding path counts. The two length-six terminal tables take several minutes.',flush=True)
        certificate(*build())
    print('PASS', 'quick' if args.quick else 'full')
