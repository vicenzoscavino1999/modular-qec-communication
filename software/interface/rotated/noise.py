"""Verify rotated-memory channel bounds for the five specified noise settings."""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from math import isqrt, lcm
from pathlib import Path
import argparse
import json
import sys

if not __debug__:
    raise RuntimeError("Do not use -O.")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
S, R = F(101,100), 80
# Caps in millionths, a=u/v, v, positive vector for signed heights -6..6.
CASES = [
    (200,200,F(15,4),F(7,5),[8406,10174,13044,17685,25075,43579,100000,
                              32626,19240,13659,10091,7872,6505]),
    (190,380,F(15,4),F(7,5),[6781,8500,11338,16032,23684,42807,100000,
                              32753,18616,12737,9017,6765,5396]),
    (160,800,F(7,2),F(3,2),[11674,13744,17020,22250,30291,49367,100000,
                             38407,24428,18308,14007,11335,9622]),
    (135,1350,F(7,2),F(3,2),[5821,7718,10896,16362,25404,46785,100000,
                              38570,21867,14585,9704,6912,5204]),
    (100,2000,F(13,4),F(8,5),[5897,8081,11739,18153,28635,51906,100000,
                               44657,26018,17370,11236,7818,5689]),
]
# (dx,dy,dt) in the padded square, lexicographically oriented. Rows give
# counts in fifteenths of a location rate at initial / middle / final time.
SP, SM = (1,1,0), (1,-1,0)
TP, TM, T0, J = (1,1,1), (1,-1,-1), (0,0,1), (0,2,1)
CAP = {SP:(41,42,31), SM:(29,18,19), TP:(8,)*3, TM:(16,)*3,
       T0:(46,)*3, J:(8,)*3}
CROSS = {(T0,0,0):8, (SP,-1,0):4, (SP,0,1):12, (SM,1,0):4,
         (TP,0,1):4, (TM,1,0):8, (J,-1,1):4}


def metric(x,y,t):
    return max(abs(x),abs(y),abs(t),abs(x+y),abs(y+t),abs(x-t),
               (abs(x-y+t)+1)//2)


@lru_cache(None)
def shell(d,y):
    """Exact number at distance d with given vertical displacement and x+y even."""
    def ball(m):
        if m<abs(y):
            return 0
        left=max(-m,-m-y)
        right=min(m,m-y)
        return sum(max(0, min(right,x+m,2*m-x+y)-max(left,x-m,-2*m-x+y)+1)
                   for x in range(left+(left+y)%2, right+1, 2))
    return ball(d)-ball(d-1)


def verify_shells_and_barrier():
    steps=[(1,0,0),(0,1,0),(0,0,1),(1,-1,0),(0,1,-1),(1,0,1)]
    assert all(metric(*v)==1 for v in steps)
    radius=9
    table=Counter((d,y) for x,y,t in product(range(-radius,radius+1),repeat=3)
                  if (x+y)%2==0 and (d:=metric(x,y,t))<=radius)
    assert all(shell(d,y)==table[d,y] for d in range(radius+1)
               for y in range(-radius,radius+1))
    counts=[sum(shell(d,y) for y in range(-d,d+1)) for d in range(5)]
    assert counts==[1,4,28,38,106]
    # Uniform bulk in this majorant only. Pair opposite powers of a by AM-GM.
    q=Counter()
    for d,N in enumerate(counts):
        for j,c in enumerate([0,92,148,16]):
            q[j-d]+=N*c
    num=q[0]+sum(2*isqrt(q[j]*q[-j]) for j in (1,2,3))
    assert num>15*1108
    # The seam submatrix on heights 0 and +1, keeping only crossing gates.
    h=Counter({1:1,0:2,-1:8})
    for d in range(1,7):
        h[0 if d==1 else -d]+=shell(d,1)
        if d>2:
            h[-d]+=shell(d,0)
    q=Counter()
    for j,c in h.items():
        q[j+2]+=20*c
        q[j+3]+=8*c
    link=q[0]+2*sum(isqrt(q[j]*q[-j]) for j in range(1,5))
    assert link>=2000
    return dict(shells=counts,bulk_floor=f'{num}/15',cross_floor=f'{link}/15')


def mark(z,w,p,extra,u,v):
    """Entry of the directed majorant, not including the leading gap."""
    h=abs(z)+abs(w)
    if z==w:
        W=92*p+(16*extra if z==0 else 0)
        return S*u**min(h,1)*v*W/15
    if abs(z-w)==1:
        W=(70 if h==1 else 50)+8+16*v
        X=(20+8*v if z+w==1 else 4 if z+w==-1 else 0)
        return S*u**min(h,2)*v*(W*p+X*extra)/15
    assert abs(z-w)==2
    W=8*p+(4*extra if z+w==0 else 0)
    return S*u**min(h,3)*v*W/15


def ceiling(q,digits=10):
    unit=10**digits
    a=-(-q.numerator*unit//q.denominator)
    return f'{a//unit}.{a%unit:0{digits}d}'


def certificate(local,cross,a,v,vector):
    assert 0<local<=cross and a>=v>S>1 and len(vector)==13 and min(vector)>0
    p=F(local,10**6)
    extra=F(cross-local,10**6)
    u=a*v
    def f(z): return vector[max(-6,min(6,z))+6]
    def mw(z):
        return sum(mark(z,w,p,extra,u,v)*f(w) for w in range(z-2,z+3))
    # Beyond +/-8, every neighbor is on the same constant plateau.
    M=[mw(z) for z in range(-8,9)]
    assert all(mw(z)==M[0 if z<0 else -1] for z in (-10,-9,9,10))
    def m(z): return M[8+max(-8,min(8,z))]
    # Compute K_R with a single integer denominator, even for near-seam rows.
    b,r=S/a,S/v
    den=lcm(b.denominator,r.denominator)**R*v.numerator**2
    def scaled(q):
        assert den%q.denominator==0
        return q.numerator*(den//q.denominator)
    gap_cost=[[scaled(b**k*r**(d-k)) for k in range(d+1)] for d in range(R+1)]
    @lru_cache(None)
    def entry(y,h,j):
        value=0
        for d in range(y,R+1):
            weight=gap_cost[d][min(h,d)]
            if d>h:
                assert weight%v.numerator**j==0
                weight=weight//v.numerator**j*v.denominator**j
            value+=shell(d,y)*weight
        return value
    # All gaps with d>R, including every possible ending height.
    ratio=r*F(2*R+5,2*R+3)**3
    assert ratio<1
    tail=(2*R+3)**3*r**(R+1)/(1-ratio)
    limit=R+9
    rows={}
    for z in range(-limit,limit+1):
        val=sum(entry(abs(z-w),min(R,abs(z)+abs(w)),int(z>0)+int(w>0))*m(w)
                for w in range(z-R,z+R+1))
        rows[z]=(val/den+tail*max(M))/f(z)
    lam=max(rows.values())
    assert 0<lam<F(99,100),(local,cross,ceiling(lam))
    # A uniform finite prefactor, kept separate from the contraction test.
    endpoint=1+24*r*(1+r)/(1-r)**3+2*r/(1-r)
    const=(1+S*u*v)**2*(1+endpoint*max(M)/min(vector)/(1-lam))
    cap=-(-const.numerator//const.denominator)
    if local==cross==200:
        for n in (31,3661,3663):
            assert (100*cap*(n+1)*(n+2)*100**n < 101**n)==(n==3663)
    return dict(local_ppm=local,cross_ppm=cross,a=str(a),v=str(v),
                max_row_up=ceiling(lam),height=max(rows,key=rows.get),
                outer_rows_up=[ceiling(rows[zz]) for zz in (-limit,limit)],
                checked_rows=len(rows),tail_up=ceiling(tail,14),
                endpoint_constant_up=str(cap))


def circuits():
    """Cross-check the local multiplicities and the comparison graph, not rates."""
    import propagation as va
    summary=Counter()
    max_base,max_extra=Counter(),Counter()
    for n,T in product((3,5,7,9,11,13),(1,2,4)):
        c,_,_=va.experiment.circuit(n,T,.00016,5)
        coords=c.get_final_qubit_coordinates()
        lab=1<<c.num_detectors
        mid=n//2+1
        sites={i:(int(y)//2,n-int(x)//2,t0) for i,(x,y,t0) in
               c.get_detector_coordinates().items() if (x+y)%4==0}
        sites={i:(x,y,int(t)) for i,(x,y,t) in sites.items()}
        mask=sum(1<<i for i in sites)
        _,loc,responses=va.forward(c)
        links=[]
        for op in c:
            if op.name not in ('X_ERROR','DEPOLARIZE1','DEPOLARIZE2'):
                continue
            qs=[q.value for q in op.targets_copy()]
            if op.name=='DEPOLARIZE2':
                for a,b in zip(qs[0::2],qs[1::2]):
                    crossed=(coords[a][0]<n-1)!=(coords[b][0]<n-1)
                    assert crossed==(op.gate_args_copy()[0]>.0005)
                    links.append(crossed)
            else:
                links.extend([False]*len(qs))
        assert len(links)==len(loc)
        base,extra=Counter(),Counter()
        for (a,b),cross in zip(loc,links,strict=True):
            for code in range(1,1<<(b-a)):
                w=va.linear(responses[a:b],code)
                summary['pauli_alternatives']+=1
                pts=[sites[i] for i in va.ones(w&mask)]
                if len(pts)==1:
                    assert pts[0][0]==(1 if w&lab else n-1)
                    continue
                assert not (w&lab)
                if not pts:
                    continue
                assert len(pts)==2
                key=tuple(sorted(pts))
                base[key]+=15//((1<<(b-a))-1)
                if cross:
                    extra[key]+=1
        geom=va.graph(n,T)
        for (A,B),mass in base.items():
            move=tuple(v-u for u,v in zip(A,B))
            phase=(0 if A[2]==B[2]==0 else 2 if A[2]==B[2]==T else 1)
            assert mass<=CAP[move][phase]
            max_base[move,phase]=max(mass,max_base[move,phase])
            key=(move,A[1]-mid,B[1]-mid)
            assert extra[A,B]<=CROSS.get(key,0)
            if extra[A,B]:
                max_extra[key]=max(extra[A,B],max_extra[key])
            if move==SM and phase!=2:
                assert (A,B) in geom
            if move==TM:
                assert tuple(sorted(((A[0],A[1],A[2]-1),B))) in geom
            if move==TP:
                assert (A,(A[0]+1,A[1],A[2]+1)) in geom
        # The lexicographically first free edge in the first positive layer
        # is perpendicular if it enters a port. Test every artificial width.
        for W in range(2,n+1):
            candidates={}
            for e in geom:
                if e[1][0]>W:
                    continue
                for u,v in (e,e[::-1]):
                    if 0<u[0]<W and u[1]==mid+1 and (v[1]==mid or v[0] in (0,W)):
                        candidates[u]=min(candidates.get(u,e),e)
            for u,e in candidates.items():
                v=e[1] if u==e[0] else e[0]
                if v[1]==mid and 0<v[0]<W:
                    assert (u[0],u[2])==(v[0],v[2])
                    summary['perpendicular_ports']+=1
        summary['circuits']+=1
        summary['detector_pairs']+=len(base)
    assert max_extra==Counter(CROSS)
    assert all(max_base[move,i]==cap for move,caps in CAP.items()
               for i,cap in enumerate(caps) if i==1 or move in (SP,SM))
    return dict(stim=va.stim.__version__,**summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--solo-cota',action='store_true')
    opt=parser.parse_args()
    doc=dict(s=str(S),cutoff=R,method_limits=verify_shells_and_barrier(),
             rows=[certificate(*case) for case in CASES])
    if not opt.solo_cota:
        doc['checks']=circuits()
    print(json.dumps(doc,indent=2))
    out=HERE/'rates.json'
    if out.exists():
        check=json.loads(out.read_text(encoding='utf8'))
        if opt.solo_cota:
            check.pop('checks')
        assert doc==check
    elif not opt.solo_cota:
        out.write_text(json.dumps(doc,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
