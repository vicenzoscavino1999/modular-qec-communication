"""Independent forward propagation, path counts and flow tests for staircases."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import math
import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O")

# Assign a distinct label to every binary fault generator.
# Propagate X and Z label sets forward.
def forward(n, turns, profiles, flip=0, route=None, alternate=False):
    def horizontal(x,y):
        return (x,y,0)
    def vertical(x,y):
        return (x,y,1)
    data=[(x,y,k) for k in (0,1) for x in range(k,n) for y in range(n-k)]
    def owner(d):
        x,y,k=d
        sw=alternate and k==0 and y==n//2 and x%2==1
        return (sum(y>=curve[x] for curve in profiles)+flip+sw)%2
    faces={}
    stars={}
    for i,j,k in data:
        if i and not k:
            around=(horizontal(i-1,j),vertical(i,j),horizontal(i,j),vertical(i,j-1))
            stars[i,j]=[v for v in around if not v[2] or 0<=v[1]<n-1]
        if not k and j<n-1:
            around=(horizontal(i,j+1),vertical(i+1,j),horizontal(i,j),vertical(i,j))
            faces[i,j]=[v for v in around if not v[2] or 0<v[0]<n]
    ports={(i,g[i]) for g in profiles for i in range(1,n)}
    split=lambda chk:{pt for pt,ds in chk.items() if len(set(map(owner,ds)))==2}
    assert split(stars)==ports
    assert len(split(faces))==len(profiles)*n
    if not alternate:
        assert split(faces)=={(i,g[i]-1) for g in profiles for i in range(n)}
        for i in range(n-1):
            for g in profiles:
                d=faces[i,g[i]-1]
                high=[v for v in d if owner(v)==owner(d[0])]
                assert high==d[:1+g[i]-g[i+1]]
    locations=[]
    size=0
    state={d:(set(),set()) for d in data}
    def inject(kind,*wires):
        nonlocal size
        # Reset/readout, H/idle, CNOT and link CNOT.
        width,unit={'bit':(1,15),'one':(2,5),'cx':(4,1),'bell':(4,10)}[kind]
        locations.append((size,width,unit))
        for j in range(width):
            state[wires[j//2]][j%2].add(size+j)
        size+=width
    def had(a):
        state[a]=state[a][::-1]
        inject('one',a)
    def cx(c,t,kind='cx'):
        state[t][0].symmetric_difference_update(state[c][0])
        state[c][1].symmetric_difference_update(state[t][1])
        inject(kind,c,t)
    det=[{},{}]
    prior=[{},{}]
    def record(k,p,s,t):
        det[k][(*p,t)]=s^prior[k].get(p,set())
        prior[k][p]=s
    for d in data:
        inject('bit',d)  # Classical preparation flip.
    for t in range(turns):
        for d in data:
            inject('one',d)
        for k,checks in ((1,faces),(0,stars)):
            # The two roles are disjoint within a sweep. Preserve slot order for shared data.
            pulses=[[] for _ in range(4)]
            aux={}
            for (x,y),ds in checks.items():
                wires={a:(x,y,k,a) for a in set(map(owner,ds))}
                aux[x,y]=wires
                for a in wires.values():
                    state[a]=(set(),set())
                    inject('bit',a)
                if len(wires)==2:
                    had(wires[1])
                    cx(wires[1],wires[0],'bell')
                elif k:
                    had(next(iter(wires.values())))
                for d in ds:
                    i,j,v=d
                    if k:
                        slot=(1 if i>x else 3) if v else (0 if j>y else 2)
                    else:
                        slot=(3 if j<y else 1) if v else (0 if i<x else 2)
                    a=wires[owner(d)]
                    pulses[slot].append((a,d) if k else (d,a))
            for group in pulses:
                assert len({v for pair in group for v in pair})==2*len(group)
                for pair in group:
                    cx(*pair)
            for p,wires in aux.items():
                obs=set()
                for a in wires.values():
                    if k:
                        had(a)
                    inject('bit',a)
                    obs ^= state.pop(a)[0]
                record(k,p,obs,t)
    # Final classical readout adds X. The phase test uses ideal closure.
    for d in data:
        inject('bit',d)
    logical=[set(),set()]
    for d in data:
        if d[0]==0:
            logical[0]^=state[d][0]
    if route is not None:
        gate={horizontal(i,r) for i,r in enumerate(route)}
        gate|={vertical(i,route[i]) for i in range(1,n) if route[i]<route[i-1]}
        assert set(map(owner,gate))=={1}
        assert all(len(gate.intersection(ds))%2==0 for ds in stars.values())
        for d in gate:
            logical[1]^=state[d][1]
    for k,checks in enumerate([stars,faces]):
        for p,ds in checks.items():
            w=set()
            for d in ds:
                w ^= state[d][k]
            record(k,p,w,turns)
    def distribution(k):
        targets=[set() for _ in range(size)]
        for p,contributors in det[k].items():
            for i in contributors:
                targets[i].add(p)
        sig=Counter()
        for start,width,unit in locations:
            words=[(set(),0)]
            for gen in range(start,start+width):
                if not targets[gen] and gen not in logical[k]:
                    unit*=2
                else:
                    words += [(a^targets[gen],b^(gen in logical[k])) for a,b in words]
            for a,b in words:
                if a or b:
                    sig[tuple(sorted(a)),b]+=unit
        return sig
    return ports,distribution(0),distribution(1) if route is not None else {},len(locations)


def add(*tuples):
    return tuple(map(sum,zip(*tuples)))


def sub(a,b):
    return tuple(i-j for i,j in zip(a,b))


def signed(ds):
    return frozenset(ds)|frozenset(tuple(-x for x in d) for d in ds)


AX=signed([(1,0,0),(0,1,0),(0,0,1)])
BIT=AX|signed([(0,-1,1),(1,0,1),(1,-1,0)])
PHASE=AX|signed([(0,1,-1),(1,0,-1),(1,1,0)])


def check_records():
    total=Counter()
    def check(n,T,profiles,flip=0,band=None):
        if band:
            lo,hi=band
            w=min(b-a for a,b in zip(lo,hi))
            route=[a+w//2 for a in lo]
            q=w//2-5
            assert q>=1
        else:
            route=None
        ports,bit,phase,num=forward(n,T,profiles,flip,route)
        total.update(circuits=1,locations=num,bit=len(bit))
        for (cells,logical),v in bit.items():
            if len(cells)==1:
                assert cells[0][0]==(1 if logical else n-1)
                continue
            assert len(cells)==2 and not logical
            a,b=cells
            d=sub(b,a)
            assert d in BIT
            p=[u for u in cells if u[:2] in ports]
            if len(p)==2:
                assert (d[0],d[2]) in ((1,0),(0,1),(1,1))
                lim=141 if d==(0,0,1) else 8 if d[2] else 103 if d[1] else 140 if not a[2] else 129
            elif d not in AX:
                lim=8
            elif d[2]:
                lim=46
            else:
                lim=34+11*int(a[2]==0)
                if p:
                    g=next(g for g in profiles if g[p[0][0]]==p[0][1])
                    rest=next(z for z in cells if z!=p[0])
                    diff=rest[1]-g[rest[0]]
                    assert abs(diff)==1
                    if diff>0:
                        lim+=8 if d[1] else -8
            assert v<=lim,(a,b,v,lim)
        for (cells,logical),v in phase.items():
            depths=[j-route[i] for i,j,t in cells]
            if not any(-q<=y<q for y in depths):
                assert not logical
                continue
            total['phase']+=1
            assert len(cells)==2 and logical==((depths[0]<0)!=(depths[1]<0))
            # Count crossings of the interior logical X, including the syndrome contribution.
            out=sum(y < -q for y in depths)%2
            lower=sum(-q<=y<0 for y in depths)%2
            assert logical==(out^lower)
            if logical!=out:
                total['exit_differs']+=1
            if logical and not out and sorted(depths)==[-1,0]:
                total['middle_cross']+=1
            d=sub(*cells)
            assert d in PHASE and v<=(8 if d not in AX else 66 if d[2] else 34)
    for pat in product((0,1),repeat=5):
        g=[6,6]
        for x in pat:
            g.append(g[-1]-x)
        for flag in (0,1):
            check(7,3,[g],flag)
    # Include T=n as well as both exit neighbourhoods.
    check(19,19,[[11-max(i-1,0)//4 for i in range(19)]])
    for flip in (0,1):
        g=[19-max(0,i-1)//4 for i in range(31)]
        check(31,2,[g],flip,([0]*31,g) if flip and min(g)>=12 else None)
        low=[15-max(0,i-1)//2 for i in range(31)]
        up=[a+12 for a in low]
        assert max(low)>=min(up)
        check(31,3,[low,up],flip,(low,up) if not flip else None)
    check(23,3,[[15]*23],1,([0]*23,[15]*23))
    check(23,3,[[8]*23],0,([8]*23,[23]*23))
    ports,bit,_,_=forward(9,2,[[4]*9],alternate=True)
    assert total['middle_cross']>0
    assert len(ports)==8
    assert any(len(d)==4 and not l for d,l in bit)
    print('Forward propagation',dict(total),'four-detector control OK',flush=True)


# Interleave mark and correction for each direction.
base=sorted(BIT)
STEP=[(s,e) for s in base for e in (-1,1)]  # -1 correction, +1 physical
X,Y,Z=[np.array([u[k] for u,e in STEP]) for k in range(3)]
sign=np.array([e for u,e in STEP])
cost=np.array([e*(3 if u in AX else 4) for u,e in STEP])
allowed=np.array([[any(x+y for x,y in zip(s,t)) and
             (max(i,j)==1 or add(s,t) not in BIT)
             for s,i in STEP] for t,j in STEP],dtype=np.int64)
V=Q(43,20)
S=Q(201,200)
W=Q(5,2)
POT=[(1,0),(-1,0),(0,1),(0,-1),(1,-1),(-1,1)]
def tilt(d,k):
    return S**d[0]*V**(d[0]*POT[k][0]+d[2]*POT[k][1])

def price(s,initial,contact=0):
    if s not in AX:
        return 8
    if s[2]:
        return 46
    row=(45,37,53) if initial else (34,26,42)
    return row[0 if contact<=0 else 1+abs(s[1])]

def ceil(x):
    return -(-x.numerator//x.denominator)

def dot_weight(k,idx,zero,side=0):
    s,e=STEP[idx]
    if zero and s[2]<0:
        return Q(0)
    if side and e<0 and (s[2] or s[0]):
        return Q(0)
    mass=Q(price(s,zero,side),15000) if e>0 else 1
    return tilt(s,k)*mass*W**(3*e if side else int(cost[idx]))

def interior():
    # Positive integral power witness, with no eigensolver.
    c=10**12
    worst=Q(0)
    endpoint=Q(0)
    for k in range(6):
        cap=[ceil(c*max(dot_weight(k,i,u) for u in (0,1))) for i in range(24)]
        m=[[int(a)*v for a,v in zip(row,cap)] for row in allowed]
        end=sum(max(dot_weight(k,i,u,h) for u,h in product((0,1),(-1,1))) for i in range(24))
        endpoint=max(endpoint,end)
        def mul(x):
            return [sum(a*b for a,b in zip(row,x)) for row in m]
        x=[1]*24
        for _ in range(10):
            x=mul(x)
        assert max(x)<=2*min(x)
        worst=max(worst,max(Q(a,b*c) for a,b in zip(mul(x),x)))
    assert worst<Q(988,1000) and endpoint<3
    between=6*18*V**10*Q(99,100)**4094*100
    assert between<Q(31,10**12)
    print('Interior (rounded up in units of 1e-12)',ceil(worst*c),'endpoints',ceil(endpoint*c),flush=True)
    return between

def tail(h):
    # Maximise over eight local environments.
    # Test depth cap and cap+1 before merging them.
    cap=8
    period=57
    scale=1<<30
    environments=list(product((0,1),repeat=3))
    # Rows index the last step, columns the next step.
    m_end=allowed.copy()
    m_begin=allowed.copy()
    for i,(s,e) in enumerate(STEP):
        for j,(t,f) in enumerate(STEP):
            if e==f==-1:
                if s[0] or s[2]:
                    m_end[i,j]=0
                if t[0] or t[2]:
                    m_begin[i,j]=0
    assert m_begin.max()==1 and m_end.max()==1
    # The last index holds accumulated signed cost modulo 48.
    rate=np.empty((2,6,24),dtype=np.int64)
    enter=np.empty_like(rate)
    stop=np.empty((2,6,period,24),dtype=np.int64)
    for zero,k,i in product(range(2),range(6),range(24)):
        rate[zero,k,i]=ceil(scale*dot_weight(k,i,zero))
        x=scale*dot_weight(k,i,zero,h)
        enter[zero,k,i]=ceil(x)
        for a in range(period):
            stop[zero,k,a,i]=ceil(x/W**((a+3*STEP[i][1])%period))
    assert min(stop.min(),enter.min(),rate.min())>=0
    assert max(stop.max(),enter.max(),rate.max())<=scale
    delta={(l,r):h*(Y-l*(X<0)+r*(X>0)) for l,r,_ in environments}
    assert all(np.max(abs(a))<=1 for a in delta.values())
    ends={(l,r,z):((delta[l,r]==-1)*stop[z])@m_end.T for l,r,z in environments}
    cyclic=(np.arange(period)[:,None]+cost)%period
    pos=np.arange(24)
    depth=np.arange(1,cap+2)[:,None]
    nextrow={k:(depth+a-1).clip(0,cap-1) for k,a in delta.items()}
    def op(F,finish,initial_pair=False):
        assert F.max()<=4*scale and F.min()>=0
        # Evaluate the continuation at the updated depth, type and cost residue.
        shift=np.take_along_axis(F,cyclic[None,None,:,:],axis=2)
        q=np.empty((2,*F.shape),dtype=np.int64)
        for z in range(2):
            q[z]=(shift*rate[z,:,None,:]+scale-1)//scale
        # Check a complete option before taking the maximum.
        val=np.zeros((cap+1,6,period,24),dtype=np.int64)
        for l,r,z in environments:
            dest=q[z].transpose(0,3,1,2)[nextrow[l,r],pos].transpose(0,2,3,1)
            dest[0]*=(delta[l,r]!=-1)
            candidate=dest@allowed.T
            if initial_pair:
                candidate[0]=dest[0]@m_begin.T
            if finish:
                candidate[0]+=ends[l,r,z]
            np.maximum(val,candidate,out=val)
        val[cap-1]=np.maximum(val[cap],val[cap-1])
        return val[:cap]
    v=np.zeros((cap,6,period,24),dtype=np.int64)
    for it in range(500):
        nxt=op(v,True)
        if np.all(v>=nxt):
            break
        v=nxt+11
    else:
        raise ValueError("Missing supersolution")
    assert (op(v,True)<=v).all()
    for i in range(3):
        v=op(v,False,i==2)
    assert 0<=v.min()<=v.max()<=4*scale
    tail0=v[0].transpose(1,2,0)[(3*sign)%period,pos].T
    values=np.zeros(6,dtype=np.int64)
    for l,r,z in environments:
        vals=(tail0*enter[z]+scale-1)//scale
        values=np.maximum(values,(vals*(delta[l,r]==1)).sum(axis=-1))
    print('Tail',h, 'steps',it,'numerators /',scale,values,flush=True)
    return Q(int(sum(values)),scale)


def d(a):
    x,t=a
    return (abs(x)+abs(t)+abs(x-t))//2

UNIT={u:m for e,m in [((1,0),185),((0,1),157),((1,1),16)] for u in signed([e])}

def short():
    # Generate profiles by cumulative sums.
    heights=np.cumsum([[0,*step] for step in product((0,-1),repeat=8)],axis=1)
    heights-=heights[:,[4]]
    # Exact integer sums with common denominator.
    denom=15000**4*201**4*200**4*20**4
    total=[0]*256
    two=[Q(0)]*256
    small=[Counter() for i in range(256)]
    for L in range(1,5):
        for seq in product(base,repeat=L):
            path=[(0,0,0)]
            for s in seq:
                path.append(add(path[-1],s))
            if len(set(path))!=L+1:
                continue
            x,y,t=path[-1]
            if abs(y)>abs(x) or x*y>0 or not (x or t):
                continue
            at=heights[:,4+x]==y
            tilt0=S**x*V**d((x,t))
            if L==1:
                direct=141 if not x else 8 if t else 103 if y else 140
                for i in np.flatnonzero(at):
                    small[i][x,t]+=direct
                continue
            for h in (-1,1):
                compatible=at.copy()
                for xx,yy,_ in path[1:-1]:
                    compatible &= h*(yy-heights[:,4+xx])>0
                inds=np.flatnonzero(compatible)
                if not len(inds):
                    continue
                if L==2:
                    u,v=seq
                    mass=tilt0*price(u,True,h)*price(v,True,h)/15000**2
                    for i in inds:
                        two[i]+=mass
                        if not (u[0] or u[2]):
                            small[i][x,t]+=price(v,True,h)
                        if not (v[0] or v[2]):
                            small[i][x,t]+=price(u,True,h)
                    continue
                # Enumerate correction choices and check their total cost.
                cost0=[3]+[3 if s in AX else 4 for s in seq[1:-1]]+[3]
                weight=[price(s,True,h if r in (0,L-1) else 0) for r,s in enumerate(seq)]
                amount=0
                for chosen in product((False,True),repeat=L):
                    if 2*sum(c for c,e in zip(cost0,chosen) if e)>sum(cost0):
                        continue
                    bad=False
                    for end,near in [(0,1),(-1,-2)]:
                        if chosen[end]:
                            for r in (end,near):
                                if chosen[r] and (seq[r][0] or seq[r][2]):
                                    bad=True
                    if bad or any(chosen[r] and chosen[r+1] and add(seq[r],seq[r+1]) in BIT
                                  for r in range(L-1)):
                        continue
                    amount+=math.prod(15000 if a else w for a,w in zip(chosen,weight))
                mass=denom*tilt0*amount/15000**L
                assert mass.denominator==1
                for i in inds:
                    total[i]+=mass.numerator
    for c in small:
        assert set(c)==set(UNIT) and all(c[u]<=UNIT[u] for u in c)
    assert max(two)<=2*Q(130,15000)**2*(V*S)**2
    hi=Q(max(total),denom)
    print('Direct and singly marked', [max(c[u] for c in small) for u in [(1,0),(0,1),(1,1)]],
          'two marks, lengths 3 and 4 (1e-12)',ceil(max(two)*10**12),ceil(hi*10**12),flush=True)
    assert ceil(hi*10**9)==7584197
    return max(two)+hi

def belt(residual,radius=8):
    # BFS balls and explicit point tests on the axial geodesics.
    O=(0,0)
    dist={O:0}
    layer={O}
    for r in range(1,2*radius+2):
        layer={add(u,v) for u in layer for v in UNIT}-set(dist)
        assert len(layer)==6*r
        for u in layer:
            assert d(u)==r
            dist[u]=r
    ball=[u for u in dist if dist[u]<=radius]
    def points(u):
        n=dist[u]
        for a,b in UNIT:
            if u==(n*a,n*b):
                return {(a*j,b*j) for j in range(n+1)}
        return {O,u}
    coords={u:points(u) for u in ball}
    U=10**12
    calls=[(j,ceil(U*V*S**j[0]*m/15000)) for j,m in UNIT.items()]
    cap=ceil(residual*U)
    outer=cap+sum(k for j,k in calls)
    C=[]
    for a in ball:
        A=(-a[0],-a[1])
        left=coords[A]
        row=[]
        for b in ball:
            old=dist[a]+dist[b]
            val=cap
            for j,k in calls:
                B=add(j,b)
                if j in left or B in left or sub(O,j) in coords[b] or sub(A,j) in coords[b]:
                    continue
                if old<=dist[sub(A,B)]+1 and old<=dist[sub(A,j)]+dist[B]:
                    val+=k
            row.append(val)
        C.append(row+[outer])
    C.append([outer]*(len(ball)+1))
    pref=[S**u[0]/V**dist[u] for u in ball]
    # For distant shells use the largest possible advance in x.
    z=S/V
    tail=6*z**(radius+1)*((radius+1)-radius*z)/(1-z)**2
    for multi in (False,True):
        rem=tail+(2*(tail+sum(pref))/(V**10-1) if multi else 0)
        weights=[ceil(v*U) for v in pref+[rem]]
        M=[[(v*r+U-1)//U for v,r in zip(row,weights)] for row in C]
        # Round the transfer upwards before taking powers.
        def step(x):
            return [(sum(a*b for a,b in zip(row,x))+U-1)//U for row in M]
        x=[U]*len(weights)
        for _ in range(48):
            x=step(x)
        assert 0<min(x)<=max(x)<U
        rho=max(Q(a,b) for a,b in zip(step(x),x))
        assert rho<Q(99,100)
        print('Multiple' if multi else 'Single','states',len(weights),'norm at power 48 (1e-12)',
              max(x),'ratio (1e-12)',ceil(rho*U),flush=True)


def packing():
    # Unit capacities with symmetric residual edges. Check either receiving module.
    from collections import defaultdict,deque
    n=19
    def solve(curves,who):
        def inside(i,j):
            return sum(j>=g[i] for g in curves)%2==who
        def node(i,j):
            return i if i in (0,n) else (i,j)
        net=defaultdict(Counter)
        for i,j in product(range(n),repeat=2):
            if not inside(i,j):
                continue
            for a,b in [(i+1,j),(i,j+1)]:
                if b==n or (a==i and i==0):
                    continue
                v=node(i,j)
                u=node(a,b)
                net[v][u]+=1
                net[u][v]+=1
        flow=0
        while True:
            queue=deque([0])
            prev={0:None}
            while queue and n not in prev:
                v=queue.popleft()
                for u,cap in net[v].items():
                    if cap and u not in prev:
                        prev[u]=v
                        queue.append(u)
            if n not in prev:
                break
            u=n
            while u!=0:
                v=prev[u]
                net[v][u]-=1
                net[u][v]+=1
                u=v
            flow+=1
        sep=[[0]*n]+curves+[[n]*n]
        widths=[[u-l for l,u in zip(sep[i],sep[i+1])] for i in range(who,len(sep)-1,2)]
        assert flow==sum(map(min,widths))
        return flow<min(map(sum,zip(*widths)))
    # Different bands can attain minimum width in different columns.
    sets=[(),(2,3,4),(15,16,17),(2,8,16),(5,6,12)]
    total=0
    strict=0
    for a,b,c in product(sets,repeat=3):
        curves=[[h-sum(k<=i for k in steps) for i in range(n)]
                for h,steps in zip((5,10,15),(a,b,c))]
        for who in (0,1):
            strict+=int(solve(curves,who))
            total+=1
    assert strict>0
    print('Flows',total,'cases differing from a single-column cut',strict,flush=True)

def main():
    packing()
    check_records()
    for a,b,z in [(35,34,97),(66,66,133),(8,8,47)]:
        assert (a+b)**2*10**6<=z*z*15000*a
    assert 4*97+2*133+6*47==936
    bulk=interior()
    early=short()
    rest=tail(1)+tail(-1)
    assert rest<Q(23255,10**6)
    assert bulk+early+rest<Q(32,1000)
    print('Unresolved mass, rounded up (1e-12)',ceil((bulk+early+rest)*10**12),flush=True)
    belt(Q(32,1000))
    print("OK")

if __name__=="__main__":
    main()
