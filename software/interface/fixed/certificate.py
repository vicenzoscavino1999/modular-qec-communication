"""Reconstruct the 193-bit fixed matrix and bound both Pauli sectors."""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter, defaultdict
from itertools import product
from functools import reduce
import sys,os,json,hashlib,gzip,operator,math
if not __debug__: raise RuntimeError("usar Python sin -O")
D=Path(__file__).resolve().parent
R=D.parent/'projection'
def sha(b):return hashlib.sha256(b).hexdigest()
def parity(x):return x.bit_count()&1
def dot(x,y):return parity(x&y)
def mask(ids):return sum(1<<i for i in ids)
def val(rows,x):return sum(dot(r,x)<<j for j,r in enumerate(rows))
def rank(rows):
    pivot={}
    for x in rows:
        while x:
            i=x&-x
            if i not in pivot:
                pivot[i]=x
                break
            x^=pivot[i]
    return len(pivot)
def span(rows):
    v=[0]
    for r in rows:v+= [x^r for x in v]
    return v
def geometry(n):
    k=n//2; N=n*n+(n-1)**2; nb=(2*n-1)*k
    B=(1<<nb)-1; A=((1<<N)-1)^B
    h=lambda x,y:(2*n-1)*y+x
    v=lambda x,y:h(n+x-1,y)
    H=[mask(h(x,y) for x in range(n)) for y in range(n)]
    left=mask(h(0,y) for y in range(n))
    stars={(x,y):[j for j in [h(x-1,y),v(x,y),h(x,y),v(x,y-1)] if 0<=j<N]
           for y in range(n) for x in range(1,n)}
    faces={(x,y):[h(x,y+1)]+([v(x+1,y)] if x<n-1 else [])+
                 [h(x,y)]+([v(x,y)] if x else [])
           for y in range(n-1) for x in range(n)}
    return k,N,A,B,H,left,stars,faces

def decoder(n):
    k,N,A,B,H,left,stars,faces=geometry(n)
    star=list(map(mask,stars.values())); face=list(map(mask,faces.values()))
    ZA=[s&A for s in star if s&A]; ZB=[s&B for s in star if s&B]
    XB=[f for f in face if not f&A]
    assert rank(star)==rank(face)==n*(n-1)
    assert all(dot(f,s)==0 for f in face+H for s in star)
    assert val(face,left)==0 and all(dot(left,u)==1 for u in H)
    assert rank(face+H)==len(face)+1==N-rank(star)
    # Linear chart on B: syndrome, logical bit, suffix parities.
    W=[mask((2*n-1)*j+x for j in range(y+1,k))
       for y in range(k-1) for x in range(n)]
    assert len(XB)==len(W)==(k-1)*n
    L=left&B
    rows=ZB+[L]+W
    assert len(rows)==rank(rows)==B.bit_count()
    assert val(rows,H[0])==1<<len(ZB)
    assert all(val(rows,f)==1<<(len(ZB)+1+i) for i,f in enumerate(XB))
    # The computational fibers on A are feasible for every split syndrome.
    assert len(ZA)==rank(ZA)==(n-1)*(k+1)
    assert len(ZB)==(n-1)*(k+1)
    assert rank(f&A for f in face)==len(face)-len(XB)
    assert all(val(ZB,f)==0 for f in XB)
    assert len(ZA)+len(ZB)-(n-1)==len(star)
    assert N-len(ZA)-len(ZB)+(n-1)==len(face)+1
    for x in range(1,n):
        u=mask(stars[x,k])
        assert u&B==1<<((2*n-1)*(k-1)+n+x-1)
    out=dict(n=n,N_B=B.bit_count(),rank_Z=len(ZB),phase_qubits=len(W),
             coherent_chart_rank=rank(rows),mask_bits=n-1)
    if n<=5:
        # Check all noiseless encoded computational fibers, including both
        # logical inputs, and the exact character table of the phase subsystem.
        reps=span([u for u in face if u&A]); assert len(set(u&A for u in reps))==len(reps)
        fw=span(XB)
        assert [val(rows,u) for u in fw]==[i<<(len(ZB)+1) for i in range(len(fw))]
        for x in reps:
            assert dot(left&A,x)==dot(left&B,x)
            assert val(ZA,x&A)>>(n-1)==0
            assert (val(ZA,x&A) & ((1<<(n-1))-1))==(val(ZB,x&B)>>(k*(n-1)))
        # H on the W coordinates erases a common shift up to a global phase.
        d=len(fw)
        table=[[(-1)**dot(i,j) for j in range(d)] for i in range(d)]
        for shift,z,read in product(range(d),repeat=3):
            assert sum(table[z][j]*table[read][j^shift] for j in range(d))==(d*table[z][shift] if read==z else 0)
        out.update(A_branches=len(reps),B_fiber=d,phase_identities=d**3)
        if n==3:
            # Joint distribution of virtual words in the central-row reduction.
            # Compare the original experiment to local sampling side by side.
            wa=defaultdict(list);wb=defaultdict(list)
            for a in range(1<<A.bit_count()):
                a<<=B.bit_count()
                t=val(ZA,a)
                if t<(1<<(n-1)):wa[t].append(a)
            for b in range(1<<B.bit_count()):
                t=val(ZB,b)
                if t&((1<<(k*(n-1)))-1)==0:wb[t>>(k*(n-1))].append(b)
            pairs=0
            for row_errors in range(1<<n):
                e=row_errors<<((2*n-1)*k)
                sy=val(ZA,e)&((1<<(n-1))-1)
                original={(a^e^((H[0] if bit else 0)),bit) for a in reps for bit in (0,1)}
                for u in range(1<<(n-1)):
                    sim={(a^b,dot(left,a^b^e)) for r in range(1<<(n-1))
                         for a in wa[u^r] for b in wb[sy^u^r]}
                    assert sim==original and len(sim)==128
                    pairs+=len(sim)
            out['central_joint_atoms_n3']=pairs
    return out

def solveX(tight=False,m=13,n=31,T=31):
    # Infinite first-hit series in the y direction. Sum out the incoming
    # directions algebraically; only m rational unknowns remain.
    # Keep the same likelihood weights of the X decoder. For the tilted
    # Markov bound a path step costs (p_old+p_new)/sqrt(p_old).
    cts=[43,35,66,8]
    actual=[42,34,66,8] if tight else cts
    coeff=[105838,95230,132665,46189] if tight else [108000,97000,133000,47000]
    for a,b,c in zip(cts,actual,coeff,strict=True):
        assert F((a+b)**2,15000*a)<=F(c,10**6)**2
    bottom,space,time,diag=coeff
    d=[(0,space),(0,time),(1,space),(0,diag),(1,diag),(1,diag)]
    w=[(a*dy,F(v,10**6)) for dy,v in d for a in (1,-1)]
    assert sum(c for dy,c in w)<1
    A=[[F(i==j) for j in range(m)]+[F(0)] for i in range(m)]
    for i in range(m):
        for dy,c in w:
            if i+dy==m:A[i][-1]+=c
            if 0<=i+dy<m:
                A[i][i]+=c*c/(1-c*c)
                A[i][i+dy]-=c/(1-c*c)
    for i in range(m):
        assert A[i][i]>0
        A[i]=[z/A[i][i] for z in A[i]]
        for j in range(m):
            if j!=i:A[j]=[v-A[j][i]*u for v,u in zip(A[j],A[i])]
    H=[r[-1] for r in A]
    def Fdir(y,j):
        if not 0<=y<m:return F(y==m)
        dy,c=w[j];z=y-dy
        return ((H[y]-c*H[z])/(1-c*c) if 0<=z<m else H[y]-c*int(z==m))
    for y in range(m):
        for i in range(12):
            assert 0<=Fdir(y,i)<=1
            assert Fdir(y,i)==sum(c*Fdir(y+dy,j) for j,(dy,c) in enumerate(w) if j!=(i^1))
    # Independent tilted bound, no use of a finite cutoff.
    lam=F(9,4)
    u=[c*lam**dy for dy,c in w]
    a=[(1-u[i^1])/(1-c*c) for i,(_,c) in enumerate(w)]
    assert min(a)>0 and all(a[i]>=a[4] for i,(dy,c) in enumerate(w) if dy==1)
    ratios=[sum(u[j]*a[j] for j in range(12) if j!=(i^1))/a[i] for i in range(12)]
    assert max(ratios)<1 and H[0]<lam**(-m)
    ans=F(bottom,10**6)*n*(T+1)*H[0]
    return dict(infinite_series=str(ans),rounded=math.ceil(ans*10**12),max_tilt=float(max(ratios)))

def circuit_certificate():
    # One symbolic, forward sweep using only the frozen experimental circuit.
    # Independent unknowns are X,Z on entry and the generators on every gate.
    n=T=31
    k,N,A,B,H,left,stars,faces=geometry(n)
    raw=gzip.decompress((R/'independent/circuit.stim.gz').read_bytes())
    dig=sha(raw)
    assert dig=='19495cb20629bda0d2310288d15f36fceacf72edebef5fbc949a15cc178ebe08'
    ops=raw.split(b'DETECTOR')[0].decode('ascii').strip().splitlines()
    for q in range(N):
        assert ops[2*q:2*q+2]==['R '+str(q),'X_ERROR(0.001) '+str(q)]
        j=len(ops)-2*N+2*q
        assert ops[j:j+2]==['X_ERROR(0.001) '+str(q),'M(0) '+str(q)]
    rounds=ops[2*N:-2*N]
    size=len(rounds)//T
    assert size*T==len(rounds) and all(rounds[t*size:(t+1)*size]==rounds[:size] for t in range(T))
    x=defaultdict(set);z=defaultdict(set)
    for q in range(N):x[q]={2*q};z[q]={2*q+1}
    l=2*N
    loc=[]; partners={};data=defaultdict(list); anc={};types={}; seq=defaultdict(list)
    for ln in rounds[:size]:
        op,*ids=ln.split()
        ids=list(map(int,ids));i=ids[0]
        if op=='I':assert i<N
        elif op=='R':
            assert i>=N and i not in anc
            x[i]=set();z[i]=set()
        elif op=='H':x[i],z[i]=z[i],x[i]
        elif op=='CX':
            b=ids[1]
            x[b]^=x[i];z[i]^=z[b]
            if min(i,b)>=N:
                assert i not in partners and b not in partners
                partners[i]=b;partners[b]=i
            else:
                u=max(i,b);q=min(i,b)
                assert u>=N>q
                typ='X' if u==i else 'Z'
                assert types.setdefault(u,typ)==typ
                data[u].append(q);seq[q].append(typ)
        elif op=='M(0)':
            assert i>=N and i not in anc
            anc[i]=x[i].copy()
        else:
            assert op in {'X_ERROR(0.001)','DEPOLARIZE1(0.001)','DEPOLARIZE2(0.001)','DEPOLARIZE2(0.01)'}
            link=op.endswith('(0.01)')
            start=l
            for q in ids:
                x[q].add(l);l+=1
                if not op.startswith('X_ERROR'):
                    z[q].add(l);l+=1
            assert link==(len(ids)==2 and min(ids)>=N)
            loc.append((range(start,l),link))
    assert len(anc)==2*n*(n-1)+2*n-1 and len(partners)==2*(2*n-1)
    for q in range(N):
        assert {a for a in x[q] if a<2*N}=={2*q}
        assert {a for a in z[q] if a<2*N}=={2*q+1}
        assert ''.join(seq[q]) in {'XZ','XXZ','XZZ','XXZZ'}
    for y in range(n):
        for i in range(n):
            assert seq[(2*n-1)*y+i].count('Z')==1+int(i not in (0,n-1))
    index={mask(g):(s,xy,g) for s,tab in enumerate((stars,faces)) for xy,g in tab.items()}
    assert len(index)==2*n*(n-1)
    # Calculate two projected detection signatures for every generator.
    # Use the lower X strip, including its edges to the first outside row.
    sig=[[set() for _ in range(l)] for _ in range(2)]
    handled=set()
    for a in anc:
        if partners.get(a,a)<a:continue
        group=[a]+([partners[a]] if a in partners else [])
        supp=mask(q for b in group for q in data[b])
        sec,(i,y),support=index[supp]
        assert supp not in handled;handled.add(supp)
        assert len(group)==1+int(bool(supp&A) and bool(supp&B))
        measured=set()
        for b in group:
            assert data[b]==[q for q in support if q in data[b]]
            assert types[b]==('Z','X')[sec]
            assert all(q<B.bit_length() for q in data[b]) or all(q>=B.bit_length() for q in data[b])
            measured ^= anc[b]
        final=reduce(operator.xor,((x,z)[sec][q] for q in support))
        assert {v for v in measured if v<2*N}=={2*q+sec for q in support}
        for t,bits in enumerate((measured,final^measured)):
            for v in bits:sig[sec][v].add((i,y,t))
    assert len(handled)==len(index)
    for sec,logical in enumerate((left,H[0])):
        for q in range(N):
            if logical>>q&1:
                for v in (x,z)[sec][q]:sig[sec][v].symmetric_difference_update((None,))
    current=[Counter(),Counter()];num=0
    def edge(sec,points):
        if not points:return ()
        if None in points:
            a,=points-{None};i,y,t=a
            assert (y==0 if sec else i==1)
            return tuple(sorted((a,(i,-1,t) if sec else (0,y,t))))
        if len(points)==1:
            a,=points;i,y,t=a
            assert (y==n-2 if sec else i==n-1)
            return (a,(i,n-1,t) if sec else (n,y,t))
        assert len(points)==2
        return tuple(sorted(points))
    for ids,link in loc:
        patterns=[(set(),set())]
        for v in ids:
            patterns += [(p^sig[0][v],r^sig[1][v]) for p,r in patterns]
        num+=len(patterns)-1
        for pair in patterns[1:]:
            for sec,pts in enumerate(pair):
                e=edge(sec,pts)
                if e:
                    if link:
                        if sec:assert all(v[1]>=k-2 for v in e)
                        else:assert all(v[1]==k for v in e)
                    current[sec][e]+=(150 if link else 15)//(len(patterns)-1)
    assert num*T+2*N==3906715
    maxima=[Counter(),Counter()];counts=[]
    for sec in [0,1]:
        phys=Counter()
        for (a,b),u in current[sec].items():
            for t in range(T):
                phys[(a[0],a[1],t+a[2]),(b[0],b[1],t+b[2])]+=u
        # No data resets and no final physical measurements on B.
        if sec==0:
            for q in range(B.bit_length(),N):
                e=edge(0,sig[0][2*q])
                assert all(a[2]==0 for a in e)
                phys[tuple((i,y,T) for i,y,_ in e)]+=15
        for (a,b),u in phys.items():
            dx,dy,dt=(a1-a0 for a0,a1 in zip(a,b))
            if sec:
                if min(a[1],b[1])>=k-2:continue
                if min(a[1],b[1])<0:
                    assert (dx,dy,dt)==(0,1,0);tag,limit='bottom',43
                elif (dx,dy,dt)==(0,0,1):tag,limit='time',66
                elif (dx,dy,dt) in [(1,0,0),(0,1,0)]:tag,limit='space',35
                else:
                    assert (dx,dy,dt) in [(1,1,0),(1,0,-1),(0,1,-1)]
                    tag,limit='diagonal',8
            else:
                seam=a[1]==k==b[1]
                if a[0]==0 or b[0]==n:tag,limit='rough',148 if seam else 53
                elif (dx,dy,dt)==(0,0,1):tag,limit='time',141 if seam else 46
                elif (dx,dy,dt) in [(1,0,0),(0,1,0)]:
                    if a[2]==0:tag,limit='start',140 if seam else 45
                    elif a[2]==T:tag,limit='final',19
                    else:tag,limit='space',129 if seam else 34
                else:
                    assert (dx,dy,dt) in [(1,-1,0),(1,0,1),(0,1,-1)]
                    tag,limit='diagonal',8
                if seam:tag+='_seam'
            assert u<=limit,(sec,a,b,u,limit)
            maxima[sec][tag]=max(maxima[sec][tag],u)
        counts.append(len(phys))
    return dict(source_sha256=dig,T=T,locations=len(loc)*T+A.bit_count(),
                Pauli_alternatives=num*T+A.bit_count(),Z_X_edges=counts,
                max_mass_Z_per_15000=maxima[0],max_mass_X_per_15000=maxima[1])

def physicalZ(rebuild):
    # Data supplied by the old physical tables, before any compression.
    sys.path.insert(0,str(R/'independent'))
    import path_counts, label_masses, fault_model
    if rebuild:
        assert (R/'independent/ends.json').exists()
        assert fault_model.check()['edges']==171121
        path_counts.rebuild(True)
    A,P,small,medium=path_counts.tables()
    P[6]=path_counts.archived()[1]
    assert label_masses.middle(A,P)==medium
    table=label_masses.jumps(small,medium)
    left,right=([F(x) for x in row] for row in label_masses.witness()['extremos'])
    assert all(c<=d for side,r in [(-1,left),(1,right)] for c,d in zip(label_masses.exits(A,P,side),r,strict=True))
    tail=label_masses.long_returns(A,P)
    assert tail<F(1446891786,10**12)
    # Orient paths from physical x=31 down to x=0; coordinate i=22-x.
    ends={};tr=defaultdict(F)
    for bin_t in range(16):
        J=Counter()
        for t in [2*bin_t,2*bin_t+1]:
            for (dx,dt),v in table[label_masses.cl(t)].items():
                if 0<=t+dt<=31:J[-dx,(t+dt)//2-bin_t]+=v
        J.pop((0,0),None)
        for j,p in J.items():
            if abs(j[0])<12:tr[j]=max(tr[j],p)
        for i in range(1,13):
            init=2*right[9+i]+sum(p for (u,_),p in J.items() if i+u<=0)
            end=2*left[22-i]+sum(p for (u,_),p in J.items() if i+u>=13)
            a,b=ends.get(i,(0,0));ends[i]=max(a,init),max(b,end)
    across=sum(p*max(0,min(9,-dx-12)) for t in range(32)
               for (dx,dt),p in table[label_masses.cl(t)].items())
    assert len(tr)==340
    other=[tail,label_masses.no_port(A),32*(sum(left[22:])+sum(right[22:])),across]
    return tr,ends,other

def checkZ(rebuild):
    # Fresh fixed point for the finite packet. No previous table U, score
    # matrix or solver is used. Proof is by integer supersolution.
    import numpy as np
    M=(D/'matrix_192x448.txt').read_text('ascii').splitlines()
    assert sha((D/'matrix_192x448.txt').read_bytes())==json.loads((D/'reference.json').read_bytes())['Z']['matrix_sha256']
    assert len(M)==192
    assert all(len(w)==448 and int(w[::-1],2)==3<<(2*i) for i,w in enumerate(M))
    # Contracted syndrome and shifted frame on each basis input at the seam.
    # i=1 is physical x=21 and i=12 is x=10.
    for x,t in product(range(1,31),range(32)):
        i=22-x
        v=1<<(32*(x-10)+t) if 10<=x<=23 else 0
        assert val([int(w[::-1],2) for w in M],v)==(1<<(16*(12-i)+t//2) if 1<=i<=12 else 0)
        assert (x<=9)==(i>=13)
    jumps,walls,other=physicalZ(rebuild)
    lam=F(5,2)
    K=22
    precision=10**24
    cols=range(1,13)
    def norm(h,t):return abs(h)+abs(t)
    # Evaluate a path exchange by the four ends, including a zero run.
    def price(a,b):
        if a is None and b is None:return 0
        if a is None:return 254*b[0]
        if b is None:return 254*(13-a[0])
        return 254*abs(b[0]-a[0])+255*abs(b[1]-a[1])
    long='long';wall='side'
    runs=[p for p in product(range(-6,7),repeat=2) if norm(*p)<=6]+[wall,long]
    def admit(a,b,j):
        if long in (a,b):return True
        # First true end at x=7 in relative coordinates. Boundary terms
        # cancel in the comparisons, so this translation is harmless.
        p=None if a==wall else (7-a[0],-a[1])
        q=(7,0);r=(7+j[0],j[1])
        s=None if b==wall else (r[0]+b[0],r[1]+b[1])
        L=price(p,q)+price(r,s)
        return L<=price(p,r)+price(q,s) and L<price(p,s)+price(q,r)
    assert len(runs)==87
    unit=lambda z:math.ceil(z*precision)
    shape=(len(runs),12,K)
    # R is the sum after a true label. U is the sum before one. Each
    # positive coefficient is rounded UP separately on a 10^-24 grid.
    finish=np.zeros(shape,dtype=object)
    terminal=np.zeros((1,12,K),dtype=object)
    moves=defaultdict(list)
    for i in cols:
        d=13-i
        for z in range(K):
            if i>=7:finish[-2,i-1,z]=unit(lam**(-d-(z-d)%K))
            terminal[0,i-1,z]=unit(walls[i][1]*lam**(d-(z+d)%K))
        for j,dy in product(cols,range(-15,16)):
            h=j-i;l=norm(h,dy)
            if 254*l+abs(dy)>254*(min(i,13-i)+min(j,13-j)):continue
            a=runs.index((h,dy)) if l<=6 else len(runs)-1
            moves[l].append((a,i-1,j-1))
    ms=[]
    for d,entries in moves.items():
        w=unit(lam**(-d))
        a,i,j=map(np.array,zip(*entries))
        ms.append((a,i,j,d,w))
    # Aggregate labels with identical displacement cost, origin shift and
    # admissible pairs of neighbouring run types.
    link=defaultdict(lambda:np.zeros((87,87),dtype=object))
    distant=Counter()
    for (dx,dt),p in jumps.items():
        l=norm(dx,dt);a=unit(p*lam**l)
        if l<=5:
            allowed=np.array([[admit(u,v,(dx,dt)) for v in runs] for u in runs],dtype=bool)
            link[dx,l][allowed]+=a
        else:distant[dx,l]+=a
    # For the big integers, group identical rows to reduce the work.
    def groups(M):
        blocks=defaultdict(list)
        for h,r in enumerate(M):blocks[tuple(r)].append(h)
        return [(np.array(v),[(i,x) for i,x in enumerate(k) if x])
                for k,v in blocks.items() if any(k)]
    links=[(dx,l,M.astype(float)/float(precision),groups(M)) for (dx,l),M in link.items()]
    def eval_map(U,exact):
        div=lambda x:(x+precision-1)//precision
        H=finish.copy() if exact else finish.astype(float)/float(precision)
        add=np.add.at
        for a,i,j,d,w in ms:
            values=np.roll(U[a,j],d,axis=1)
            term=div(values*w) if exact else values*(w/precision)
            add(H,(a,i),term)
        V=np.broadcast_to(terminal,shape).copy()
        if exact:V*=precision
        else:V=V.astype(float)/float(precision)
        total=H.sum(axis=0)
        def src(dx):return slice(max(0,-dx),min(12,12-dx))
        for (dx,l),w in distant.items():
            V[:,src(dx)]+=np.roll(total[src(-dx)],-l,axis=1)*(w if exact else w/precision)
        for dx,l,M,blk in links:
            H1=np.roll(H[:,src(-dx)],-l,axis=2)
            if exact:
                for rows,terms in blk:
                    vec=sum((H1[i]*w for i,w in terms))
                    V[rows,src(dx)]+=vec
            else:
                V[:,src(dx)]+=(M@H1.reshape(87,-1)).reshape(H1.shape)
        return (div(V) if exact else V),total
    # Floats only propose a nonnegative table. The following integer pass
    # is required even if the floating iteration has apparently converged.
    U=np.zeros(shape)
    for it in range(1,2001):
        v,_=eval_map(U,False)
        v+=1.e-14
        if np.max(np.abs(v-U))<=1.e-16:break
        U=v
    else:raise ValueError("no proposal")
    assert np.isfinite(U).all() and U.min()>=0
    T=np.array([math.ceil(float(x)*precision) for x in U.flat],dtype=object).reshape(shape)
    exact,total=eval_map(T,True)
    assert all(type(y)==int for y in exact.flat)
    slack=T-exact
    print('Z',it,T.size,slack.min(),flush=True)
    assert slack.min()>=0
    v=F()
    for i in cols:
        if i<=6:v+=F(T[-2,i-1,(-i)%K],precision)*lam**(-i)
        v+=walls[i][0]*lam**i*F(total[i-1,i%K],precision)
    cost=[math.ceil(d*10**12) for d in other+[16*v]]
    print('Z charges',cost,sum(cost),flush=True)
    assert sum(cost)<=7243022774
    return dict(integer_tests=T.size,min_slack=int(slack.min()),den=precision,
                contributions_per_trillion=cost,rounded=sum(cost))

def residual_checks():
    # Four labels per site, with coordinates 1=X and 2=Z.
    p=F(1,1000); t=4*p/(15-12*p);s=p/(15-14*p)
    def channel(a,z):return 1-p if (a,z)==(0,0) else p/15
    space=list(product(range(4),repeat=2))
    for toggle in [True,False]:
        def hidden(i):
            if toggle:return [1-s,0,s,0][i]
            return t/4+(1-t if i==0 else 0)
        def rest(a,x):
            if toggle:return ((1-s)*channel(a,x)-s*channel(a,x^2))/(1-2*s)
            if a==0:return 1-12*p/15 if x==0 else 0
            return p/15
        assert sum(rest(a,x) for a,x in space)==1
        for a,x in space:
            assert rest(a,x)>=0
            assert sum(hidden(j)*rest(a,j^x) for j in range(4))==channel(a,x)
    # Direct convolution on the two bare signs, including their common site.
    n=31;d=1-t;g=1-2*s
    mass=[F(1),F(0),F(0),F(0)]
    def apply(A,B):
        return [sum(A[i]*B[i^j] for i in range(4)) for j in range(4)]
    for site in range(2*n-1):
        prob=[F(0)]*4
        for a in range(4):
            prob[a & (3 if site==0 else 1 if site<n else 2)]+=t/4+(1-t if not a else 0)
        mass=apply(mass,prob)
    for j in range(2*n-2):mass=apply(mass,[1-s,0,s,0])
    assert sum(mass)==1
    lower=1-max(mass)
    general=(3-d**n*(1+2*g**(2*n-2)))/4
    assert lower==(3-d**n-d**n*g**(2*n-2)-d**(2*n-1)*g**(2*n-2))/4
    assert lower>general>F(1,100)
    # Hidden-X switch used in BOTH classical reductions on data idles.
    p0=p/(3-2*p)
    probs=[1-p,p/3,p/3,p/3]
    residual=[((1-p0)*probs[j]-p0*probs[j^1])/(1-2*p0) for j in range(4)]
    assert min(residual)>=0 and sum(residual)==1
    assert all((1-p0)*residual[j]+p0*residual[j^1]==probs[j] for j in range(4))
    return dict(ancilla_only_bare_signs_pct=float(100*lower),
                ancilla_only_all_representatives_pct=float(100*general),idle_switch=str(p0))

def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--completo',action='store_true',help='Reenumerar también las tables de path_counts heredadas de Z')
    args=parser.parse_args()
    out={}
    out['geometry']=[decoder(n) for n in [3,5,7,9,15,25,31,41,65]]
    out['physical']=p=circuit_certificate()
    assert p['max_mass_X_per_15000']=={'time':66,'bottom':42,'space':34,'diagonal':8}
    assert p['locations']==466101 and p['Pauli_alternatives']==3903939
    out['bare']=residual_checks()
    out['X_reference']=x=solveX()
    out['X_unchanged_weights']=xt=solveX(True)
    print('PASS geometry, channel and phase',p,x['rounded'],xt['rounded'],flush=True)
    out['Z']=z=checkZ(args.completo)
    # Compare only after completing both computations.
    ref=json.loads((D/'reference.json').read_bytes())
    Z=ref['Z']['per_trillion'];X=ref['X']['walks_up_per_trillion']
    assert p['source_sha256']==ref['Z_base_sha256']
    assert X==x['rounded']==1762799279 and Z==7243022774
    assert xt['rounded']==1082701119 and z['rounded']<=Z
    assert z['contributions_per_trillion'][0]<=1446891786
    assert Z+X==9005822053 and Z+1446891786+xt['rounded']<10**10
    out['infidelity_per_trillion']=dict(original=Z+X,
                       tightened_X_only=Z+xt['rounded'],
                       conservative_double_long_returns=Z+1446891786+xt['rounded'])
    assert json.loads(json.dumps(out))==json.loads((D/'certificate.json').read_bytes())
    print('PASS',out['infidelity_per_trillion'])
if __name__=='__main__':main()
