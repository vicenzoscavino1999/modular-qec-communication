"""Adaptation of the Note 2 finite path count for the auxiliary RIGHT strip.
The original check_ends.finite in memory/bell_endpoints is unchanged. We retain its positive
transfer with an artificial left exit, 32 time anchors and 31 potential rows.
The only decision sought here is whether the reference is better than chance.
"""
import sys,os,hashlib,json
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as Q
D=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError("Enable assertions")
sys.dont_write_bytecode=True
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
sys.path.insert(0,str(D.parents[1]/"memory"/"bell_strips"))
import check_strips as st
from check_ends import np,b,c,threadpool_limits,DEP,RB,ends_by_position,show

def left_strip(blocks,terms,short,mid,n,s,v=Q(21,10),R=8,H=6,mem=2,mod=8):
    """The transfer uses width n=21, height=31, T=31. Incoming states as in check_ends."""
    assert (n,s,v,R,H,mem,mod)==(21,Q(61,50),Q(21,10),8,6,2,12)
    height=T=31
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
    # Only physical left starts need the cut adjustment. No endpoint factor for free starts.
    eL=[st.GAMMA*q for q in eL]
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
    tm=[(T,0),(T,T),(1,T),(0,T)]
    assert n>2*H and set().union(*map(set,ct))=={(min(6,T-t),min(2,t)) for t in range(T+1)}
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
    # Both directions of the no-port sum already include all 12 directions at both ends.
    # An extra factor gamma here only enlarges that term.
    risk=(T+1)*(a*s**(-n)+st.GAMMA*86*height*(s*v)**(-n))
    assert a<Q(7674,100000) and risk<Q(38,1000)<Q(1,2)
    return dict(rows=int(p.size),slack=margin,A_including_left_cut=float(a),
                risk=float(risk),upper_millionths=(10**6*risk).__ceil__())

def left_exits():
    # Check all reflected cut environments without assuming time or reflection symmetry.
    maxima=defaultdict(lambda:[0,0]);circuits=groups=cuts=0
    for n in range(3,18,2):
        for T in range(1,6):
            circuits+=1
            m=c.Memory(n,T)
            weights=defaultdict(Counter);sites=defaultdict(set)
            for j,(o,r) in enumerate(zip(m.ops,m.responses(m.rec_masks))):
                counts=Counter(c.effect(r,t) for t in c.paulis(o))
                mult,rest=divmod(15,sum(counts.values()))
                assert not rest
                for word,v in counts.items():
                    if word:
                        weights[word][o.noise=="link"]+=mult*v
                        if o.noise=="link":sites[word].add(j)
            edges={c.endpoints(m,q):q for q in weights}
            assert len(edges)==len(weights)
            c.check_crossing_geometry(m,edges,weights)
            exits=defaultdict(list)
            for (u,v),word in edges.items():
                if 0<u[0]<v[0]<n:
                    assert v[0]-u[0]==1
                    exits[v].append((u,word))
            for start in range(1,n-1):
                cuts+=1
                def move(v):return (v[0]-start,v[1],v[2])
                E={(move(u),move(v)) for u,v in edges if start<=u[0]}
                band=c.Strip(m,E,n-start)
                used=st.free_columns(band)
                for y in range(n):
                    for t in range(T+1):
                        v=start+1,y,t
                        l=exits[v]
                        shifts={(u[1]-y,u[2]-t) for u,w in l}
                        assert (0,0) in shifts and shifts<={(0,0),(1,0),(0,-1)}
                        assert len(shifts)==len(l)
                        assert all((move(u),move(v)) in band.edges for u,_ in l)
                        assert sum((move(u),move(v)) in used for u,_ in l)<=1
                        seam=(y==n//2)
                        if seam:assert all((move(u),move(v)) not in used for u,w in l if u[1]!=y)
                        local=sum(weights[w][False] for u,w in l)
                        link=sum(weights[w][True] for u,w in l)
                        assert local<=(76 if seam else 61)
                        assert link<=(8 if seam else 0) and len(set().union(*(sites[w] for u,w in l)))<=int(seam)
                        cap=maxima[seam]
                        cap[0]=max(local,cap[0]);cap[1]=max(link,cap[1])
                        groups+=1
    assert (circuits,cuts,groups)==(40,320,16160)
    assert st.GAMMA==Q(61,53) and Q(76,68)<=st.GAMMA and st.GAMMA>=1
    print('PASS left exits',circuits,cuts,groups,dict(maxima),flush=True)
    return dict(circuits=circuits,cuts=cuts,groups=groups,half=maxima[False],seam=maxima[True])
def main():
    out=left_exits()
    st.e.contacts()
    data=st.full_counts()
    out.update(left_strip(*data,21,st.S,v=st.V,R=8,H=6,mem=2,mod=12))
    print(out,flush=True)
    dest=D/'orientation.json'
    if dest.exists():
        old=json.loads(dest.read_text())
        assert all(old[k]==v for k,v in out.items() if k not in ('risk','A_including_left_cut','slack'))
    else:dest.write_bytes((json.dumps(out,indent=2)+'\n').encode('ascii'))
if __name__=='__main__':main()
