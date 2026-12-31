"""Full-width Bell circuit. Rebuild the witness bounds from the circuit enumerator.

python -B check_ends.py             rebuild counts and check all certificates
python -B check_ends.py --quick     check local contacts and final implications only
Run without -O. Read-only with respect to the existing project. No random shots.
"""
import argparse
import hashlib
import sys
import math
import itertools
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction as Q

import numpy as np
from threadpoolctl import threadpool_limits

if not __debug__:
    raise RuntimeError("Assertions must be enabled")
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bell_paths"))
import check_bell as b
c = b.c
for file, digest in [
    (b.__file__, "e4cc816ef51328848f928ce457dbd616dad49883a7ed8870144620c2c85c2b4c"),
    (c.__file__, "110803dbb1d9a3dafcd8cbfa093b3c2f224e681f4094040b81585f1f0f6cf6c5")]:
    assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest, file

RB = Q(1,1000)
DEP = Q(8,1500)
ANY = Q(1,100)
# link contribution, s, v, bound on U, two new constants, first crossing
ROWS = [(DEP,Q(31,25),Q(21,10),1553,101,86,63),
        (ANY,Q(111,100),Q(221,100),12005,820,57,157)]


def show(q):
    return c.bound_decimal(q,upper=True)


def contacts():
    tot=0
    for n,T in itertools.product(range(3,18,2),range(1,6)):
        m=c.Memory(n,T);k=n//2
        resp=m.responses(m.rec_masks)
        labels=set()
        for j,o in enumerate(m.ops):
            labels.update(c.effect(resp[j],tag) for tag in c.paulis(o))
        labels.discard(0)
        edges={c.endpoints(m,label) for label in labels}
        strip=c.Strip(m,edges,n)
        c.check_free_representatives(strip)
        # A physical left end can reach the seam beyond its midpoint.
        # No jump occurs before the free right correction in this example.
        x=k+1
        path={((i,k+1,0),(i+1,k+1,0)) for i in range(x)}
        path.add(((x,k,0),(x,k+1,0)))
        port={(x,k,0)}
        assert path<=edges and {v for v in c.boundary(path) if 0<v[0]<n}==port
        closure=strip.local[0].solve(port)
        assert len(closure)==n-x<x and c.left(path)==1 and c.left(closure)==0
        assert strip.receive(set(),strip.send(port))==0
        for u,v in edges:
            if u[0]==0 or v[0]==n:
                assert v[0]==u[0]+1 and v[1:]==u[1:]
        for side in (-1,1):
            local=strip.local[side];real=set(local.vertices)
            closed=set()
            for e in local.edges:
                if len(real.intersection(e))!=1:continue
                inside=next(iter(real.intersection(e)))
                if inside in closed:continue
                closed.add(inside)
                port=next(iter(set(e)-{inside}))
                if port[1]==k and 0<port[0]<n:
                    d=tuple(x-y for x,y in zip(inside,port))
                    assert d in [(0,1,0),(0,-1,1),(1,-1,0)]
                    tot+=1
    print('40 templates, permitted contacts',tot)

    assert tot==2560


def implications():
    for rl,s,v,U,A,B,n in ROWS:
        h=s*v
        risk=lambda j:(j+1)*(A*s**(-j)+B*j*h**(-j))
        assert b.first_odd(A,B,s,h,Q(1,100))==n
        assert s>(n+2)/Q(n+1) and h>(n+2)/Q(n)
        print("Link",rl,"first odd width below 1%:",n,"R <=",show(risk(n)),
              "at preceding width",show(risk(n-2)),"at 65",show(min(1,risk(65))))


qrough=Q(53,15000)
def half_bound(blocks,terms,h,sign,order=12,term=6):
    # count uncut runs from a seam port to the rough side in direction sign
    w=Q(17)
    ans=Q(0)
    for j in range(1,term):
        for side in [1,-1]:
            for (x,y,t,f),m in terms[j][side].items():
                if sign*x<0:continue
                for g in (0,1):
                    if 2*(f+g)>=j+1:
                        ans+=m*Q(1,15000)**f*qrough**g*h**(1+sign*x)
    def vector(row,j):
        tab=[Q(0)]*order
        for (x,y,t,f),m in row.items():tab[(2*f-j)%order]+=m*Q(1,15000)**f*h**(sign*x)*w**(2*f-j)
        return tab
    def plus(rows):return list(map(sum,zip(*rows)))
    def conv(a,d):return [sum(a[i]*d[(k-i)%order] for i in range(order)) for k in range(order)]
    first=plus([vector(tab,term) for tab in terms[6].values()])
    last=[Q(0)]*order;last[-1]+=h/w;last[1]+=qrough*h*w
    rep=vector(blocks[5],5)
    assert sum(rep)<1
    start=conv(conv(first,last),plus([[Q(1)]+[Q(0)]*(order-1)]+[vector(blocks[j],j) for j in range(1,5)]))
    # Summing on the cyclic group via the rational linear system: V(r)=w^-r+sum F(k)V(r+k)
    M=[[int(i==j)-rep[(j-i)%order] for j in range(order)]+[w**(-i)] for i in range(order)]
    for k in range(order):
        M[k]=[v/M[k][k] for v in M[k]]
        for i in range(order):
            if i!=k:M[i]=[a-M[i][k]*d for a,d in zip(M[i],M[k])]
    tail=sum(a*m[-1] for a,m in zip(start,M))
    return ans,tail,sum(rep)
def G(v,s):
    rays=[s**dx/v for dx in (1,1,0,-1,-1,0)]
    return 1+sum(h/((1-h)*(1-rays[(i+1)%6])) for i,h in enumerate(rays))

def uniform(blocks,terms,short,mid):
    ends=terms[6]
    for rl,s,v,U,A,B,n in ROWS:
        h=s*v
        tail,cap=b.tilt_tail(blocks,ends,v,s)
        M,ext=b.jump_tables(RB,rl,mid,short,v,s,tail,6)
        ratio,core=b.seam(M,ext,v,s)
        no_port=2*c.end_series(blocks,RB,h,Q(17),Q(1))
        assert ratio<1 and core<=U and no_port<=B
        print("Link",rl,"U <=",show(core),"B <=",show(no_port),"18+ <=",show(tail))
        e=[]
        for sign in (-1,1):
            a,d,rat=half_bound(blocks,terms,h,sign)
            e.append(a+d+h*(rl+Q(68,15000)))
            print("Side",sign,"short",show(a),"long",show(d),"kernel",show(rat),"total",show(e[-1]))
        J=max(sum(M[k].values())+ext[k] for k in M)
        z=s/v
        g0=(v+1)/(v-1)
        assert z*(g0+1)<=g0
        P=z/(1-z)+e[0]*G(v,s)
        D=z+e[1]*g0
        bound=P*D*(J+U*J**2)+z*sum(e)+g0*e[0]*e[1]
        assert bound<=A
        print("J",show(J),"G",show(G(v,s)),"A",show(bound),flush=True)


def ends_by_position(blocks,terms,sign,v,s,n,rl,mod=12):
    # e^{+/-} as functions of distance, tilted by the horizontal coordinate.
    unit=Q(1,15000); qo=53*unit
    w=Q(17);h=s*v
    E=[Q(0)]*n
    E[1]=h*(68*unit+rl)
    for j in range(1,6):
        for side in (-1,1):
            for (x,_,t,f),mass in terms[j][side].items():
                d=1+sign*x
                if not 0<d<n: continue
                for g in (0,1):
                    if 2*(f+g)>=j+1:E[d]+=unit**f*mass*qo**g*h**d
    def pack(tabs,j):
        out=Counter()
        for tab in tabs:
            for (x,y,t,f),mass in tab.items():
                out[(sign*x)%n,(2*f-j)%mod]+=mass*unit**f*w**(2*f-j)*h**(sign*x)
        return out
    def conv(a,bb):
        out=Counter()
        for (x,r),ma in a.items():
            for (y,q),mb in bb.items():out[(x+y)%n,(r+q)%mod]+=ma*mb
        return out
    P=pack(terms[6].values(),6)
    D={(1,1):h*w*qo,(1,mod-1):h/w}
    M=Counter({(0,0):Q(1)})
    for j in range(1,5):M.update(pack([blocks[j]],j))
    K=pack([blocks[5]],5)
    start=conv(conv(P,D),M)
    scale=10**9
    def vec(a):
        u=np.zeros((n,mod),dtype=np.int64)
        for key,pr in a.items():u[key]=c.ceil_int(scale*pr)
        return u
    assert all(0<=c.ceil_int(scale*q)<2**63 for q in start.values())
    assert sum(c.ceil_int(scale*q) for q in K.values())<scale
    mat=vec(K); st=vec(start); S=int(mat.sum())
    assert S<scale
    top=c.ceil_int(Q(int(st.max())*scale,scale-S))
    assert top*S+scale<2**63 and top+int(st.max())<2**63
    from scipy.sparse import csr_matrix
    shifts=np.arange(n*mod).reshape(n,mod)
    cells=[(int(z),np.roll(shifts,(x,k),(0,1)).ravel()) for (x,k),z in np.ndenumerate(mat) if z]
    A=csr_matrix((np.repeat(np.array([z for z,vv in cells],dtype=np.int64),n*mod),
                  (np.tile(shifts.ravel(),len(cells)),np.stack([vv for z,vv in cells]).ravel())),shape=(n*mod,n*mod))
    upper=np.full(n*mod,top,dtype=np.int64)
    for _ in range(120):upper=st.ravel()+(A@upper+scale-1)//scale
    assert np.all(upper>=st.ravel()+(A@upper+scale-1)//scale)
    for d in range(1,n):
        E[d]+=sum(Q(int(z),scale*17**r) for r,z in enumerate(upper.reshape(n,mod)[d]))
    return E


def finite(blocks,terms,short,mid,n,s,v=Q(21,10),R=8,H=6,mem=2,mod=8):
    """T=n. State (incoming run, remembered unit jump, slack residue, column)."""
    rl=DEP
    ends=terms[6]
    S=10**8
    def up(x):
        assert isinstance(x,(Q,int)) and x>=0
        return c.ceil_int(S*x)
    tail,cap=b.tilt_tail(blocks,ends,v,s)
    M,ext=b.jump_tables(RB,rl,mid,short,v,s,tail,20)
    assert all(p==tail for p in ext.values())
    eL,eR=[ends_by_position(blocks,terms,sg,v,s,n,rl) for sg in (-1,1)]
    Qtab={j:max(tab.get(j,0) for tab in M.values()) for j in set().union(*(tab.keys() for tab in M.values()))}
    assert 0<sum(up(q) for q in Qtab.values())<S
    dist=c.seam_distance
    points=[(x,t) for x in range(-R,R+1) for t in range(-R,R+1) if dist(x,t)<=R]
    unit=[p for p in points if dist(*p)==1]
    known0=(0,0)
    states=[(a,known0) for a in points]+[(a,k) for a in points if dist(*a)<=mem for k in unit]
    index={st:i for i,st in enumerate(states)}
    r=len(points);m=len(states)+2;F=m-1;far=m-2
    def norm(x,t):return np.maximum(np.maximum(abs(x),abs(t)),abs(x-t))
    ax,at,kx,kt=np.array([(*a,*k) for a,k in states],dtype=np.int32).T[:,:,None]
    bx,bt=np.array(points,dtype=np.int32).T
    ar,br=norm(ax,at),norm(bx,bt)
    known=(kx!=0)|(kt!=0)
    axialA=(ax==0)|(at==0)|(ax==at)
    axialB=(bx==0)|(bt==0)|(bx==bt)
    assert n>=9 and mod>=1
    ct=[[(6,0)],[(a,w) for a,w in M if (w==2 and a>=2) or (a,w)==(6,1)],[(1,2)],[(0,2)]]
    tm=[(n,0),(n,n),(1,n),(0,n)]
    assert n>2*H and set().union(*map(set,ct))=={(min(6,n-t),min(2,t)) for t in range(n+1)}
    # Ordinary origins use a common maximum. Only unit jumps need time filters.
    matrices=defaultdict(lambda:np.zeros((m,m),dtype=np.int64))
    farh=Counter()
    for (dx,dt),u in Qtab.items():
        d=dist(dx,dt)
        if d>H:
            farh[dx,d%mod]+=u
            continue
        left,right=norm(ax+dx,at+dt),norm(bx+dx,bt+dt)
        farpair=norm(ax+dx+bx,at+dt+bt)
        allowed=(left>0)&(right>0)&(farpair>0)&(ar+br<=d+farpair)&(ar+br<=left+right)
        allowed &= ~axialA | ((left+d!=ar)&(farpair+right!=ar))
        allowed &= ~axialB | ((right+d!=br)&(farpair+left!=br))
        back=norm(kx+ax+dx,kt+at+dt)
        allowed &= ~known | c.avoids_previous_port(kx,kt,ax,at,dx,dt,bx,bt)
        allowed &= ~(known & axialB) | (back+norm(kx+ax+dx+bx,kt+at+dt+bt)!=br)
        possible=np.ones((m,r+2),dtype=np.int64)
        possible[:far,:r]=allowed
        possible[F,:r]=(right>0)&(br<=right+dx)&(br<=d+dx+bx)
        possible[:far,r+1]=((left>0)&(ar<=left+dx)&(ar<=d+dx+ax)&(~known | (back>0))).ravel()
        possible[F,r+1]=int(n-dx<=d)
        dest=np.arange(r)
        if d==1:
            dest=np.array([index[p,(dx,dt)] if dist(*p)<=mem else index[p,known0] for p in points])
        for l in (range(4) if d==1 else [-1]):
            pp=possible.copy()
            if l>=0:
                rem,since=tm[l]
                if dt>rem or dt< -since:continue
                pp[:,:r]*=(dt+bt<=rem)&(dt+bt>=-since)
                pp[np.flatnonzero((-at>rem)|(at>since)|(known&((-at-kt>rem)|(at+kt>since)))),:]=0
                u=max(M[key].get((dx,dt),0) for key in ct[l])
            matrices[l,dx,d%mod][:,np.r_[dest,far,F]]+=up(u)*pp
    # A run after a jump goes from column x to dest. Free endpoints sit at 0,n.
    cols=np.arange(1,n)
    delta=np.array([a[0] for a,k in states],dtype=int)[:,None]
    length=np.array([dist(*a) for a,k in states])[:,None]
    def bd(x):return np.minimum(x,n-x)
    dest=cols+delta
    weight=np.array([up(s**a[0]*v**(-dist(*a))) for a,k in states],dtype=np.int64)[:,None]
    valid=(dest>=1)&(dest<n)&(length<=bd(cols)+bd(dest))
    shifts=np.clip(dest,1,n-1)-1
    weight=valid*weight
    farW=np.zeros((mod,n-1,n-1),dtype=np.int64)
    runs={(j,ell):up(s**j*v**(-ell)*(abs(j)+1 if abs(j)==ell else 2))
          for j in range(2-n,n-1) for ell in range(max(abs(j),R+1),n)}
    assert max(runs.values())*n*n<2**63
    for x in range(1,n):
        for y in range(1,n):
            j=y-x
            for ell in range(max(abs(j),R+1),bd(x)+bd(y)+1):
                farW[ell%mod,y-1,x-1]+=runs[j,ell]
    # Only the incoming F row or the outgoing F column is used, never a free-to-free run.
    z=s/v
    free=np.array([[up(z**d*v**(-((k-d)%mod))) if 2*d<=n else 0
                    for d in range(n-1,0,-1)] for k in range(mod)],dtype=np.int64)
    rhs=np.array([[up(eR[d]*v**(-((k+d)%mod))) for d in range(n-1,0,-1)]
                  for k in range(mod)],dtype=np.int64)
    ms=[(l,max(0,-d),min(n-1,n-1-d),d,k,A) for (l,d,k),A in matrices.items() if abs(d)<n-1]
    large=[(max(0,-d),min(n-1,n-1-d),d,k,up(q)) for (d,k),q in farh.items() if abs(d)<n-1]
    addr=(np.arange(far)[:,None,None]*mod+
          (np.arange(mod)[:,None]-length[:,None,:])%mod)*(n-1)+shifts[:,None,:]
    # Nonnegative products. Upper bounds below are evaluated in Python integers.
    # A row sum cannot exceed m*S. Summed groups include all four time bins.
    assert m*S<2**63
    budget=sum(int(A.sum(axis=1).max()) for _,_,_,_,_,A in ms)
    overflow=up(tail)+sum(row[-1] for row in large)
    assert int(rhs.max())<=S and int(free.max())<=S
    assert S*(S+max(int(weight.max()),int(farW.sum(axis=(0,1)).max())))<2**63

    def advance(u,exact):
        if exact:
            assert u.dtype==np.int64 and 0<=int(u.min())<=int(u.max())<=S
        val=np.empty_like(u)
        raw=weight[:,None,:]*np.take(u,addr)
        fraw=sum(np.roll(u[far],l,axis=0)@w for l,w in enumerate(farW))
        val[:far]=(raw+S-1)//S if exact else raw/S
        val[far]=(fraw+S-1)//S if exact else fraw/S
        val[F]=free
        if exact:
            assert int(val.max())*(r+2)<2**63
        total=val[:r].sum(axis=0)+val[far]
        any_run=total+free
        if exact:
            assert S*(int(rhs.max())+1)+budget*int(val.max())+overflow*int(any_run.max())<2**63
        # Unknown long excursion: maximize over the unknown new column and residue.
        base=rhs*S+up(tail)*any_run.max()
        if not exact:base=base.astype(float)
        for lo,hi,d,k,q in large:
            base[:,lo:hi]+=q*np.roll(any_run[:,lo+d:hi+d],-k,axis=0)
        out=np.broadcast_to(base,u.shape).copy()
        mats=np.zeros((4,m,mod,n-1),dtype=u.dtype)
        for l,lo,hi,d,k,A in ms:
            pr=np.roll(val[:,:,lo+d:hi+d],-k,axis=1).reshape(m,-1)
            target=mats[l] if l>=0 else out
            target[:,:,lo:hi]+=(A@pr).reshape(m,mod,hi-lo)
        out+=mats.max(axis=0)
        if exact:
            assert out.dtype==np.int64 and np.all(out>=0)
            return (out+S-1)//S,total
        return out/S,total

    # Numerical proposals have no evidentiary role. One INTEGER step certifies all rows.
    u=np.zeros((m,mod,n-1),dtype=float)
    with threadpool_limits(limits=1,user_api="blas"):
        for _ in range(200):
            fresh=advance(u,False)[0]+200
            if np.max(np.abs(fresh-u))<10:
                u=fresh
                break
            u=fresh
    assert np.all(np.isfinite(u)) and u.max()<S
    p=np.ceil(u).astype(np.int64)
    target,total=advance(p,True)
    margin=int((p-target).min())
    assert margin>=0,(n,margin)
    # The last integer update already bounds an initial free run.
    # For physical starts, total uses ordinary runs only (no free exit).
    a=sum(z**x*int(target[F,(-x)%mod,x-1]) for x in range(1,n//2+1))
    a+=sum(eL[x]*int(total[x%mod,x-1]) for x in range(1,n))
    a/=S
    # No jump, physical left end, free right run. Its length is n-x.
    # The full slack is x-(n-x), known here without reducing modulo mod.
    free_right=sum(eL[x]*z**(n-x)*v**(-(2*x-n)) for x in range(n//2+1,n))
    assert free_right>0
    a+=free_right
    B=2*c.end_series(blocks,RB,s*v,Q(17),Q(1))
    assert B<=86
    risk=(n+1)*(a*s**(-n)+86*n*(s*v)**(-n))
    print(f"n={n:2d}  rows={p.size}  min_slack={margin}  free_right={float(free_right):.9g}  A<={show(a)}  risk<={show(risk)}",flush=True)
    assert risk<Q(1,100)
    return risk


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick",action="store_true",help="only check contacts and arithmetic consequences")
    quick=parser.parse_args().quick
    contacts()
    implications()
    if quick:
        print("PASS quick (no path enumeration)")
        return
    print("Building physical words from scratch.",flush=True)
    blocks,ends,short,mid=b.build()
    terms={j:{side:c.labelled_blocks(j,side) for side in (-1,1)} for j in range(1,6)}
    terms[6]=ends
    uniform(blocks,terms,short,mid)
    values={}
    for n in range(29,63,2):
        if n<=33:
            values[n]=finite(blocks,terms,short,mid,n,Q(122,100))
        else:
            values[n]=finite(blocks,terms,short,mid,n,Q(119,100),R=6,H=4,mem=1,mod=4)
    assert values[29]<Q(9,1000) and values[31]<Q(655,100000)
    assert max(values.values())<Q(91,10000)
    print("PASS full. Depolarizing for all odd n>=29. Arbitrary Pauli for all odd n>=157.")


if __name__=="__main__":
    main()
