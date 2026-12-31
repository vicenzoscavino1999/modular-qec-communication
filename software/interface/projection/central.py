"""Finite transfer for the central seam. See the 193-bit construction in Appendix F.4.
Real arithmetic only proposes a certificate. The checked update uses integers.
"""
from collections import Counter,defaultdict
from projection_data import Q,c,tabs,exits,np
from threadpoolctl import threadpool_limits

def bound(relaxed=False):
    n=15
    T=31
    s=Q(1)
    v=Q(12,5)
    R=6
    H=6
    mem=-1 if relaxed else 2
    mod=24
    S=10**8
    def up(x):
        assert isinstance(x,(Q,int)) and x>=0
        return c.ceil_int(S*x)
    # Only returns of length <=17. All longer ones are charged separately.
    M={key:{j:p*v**c.seam_distance(*j) for j,p in tab.items() if abs(j[0])<n-1}
       for key,tab in tabs.items()}
    edge=exits()
    def ep(sig,x):
        local=edge[int(sig==1)][x+8]
        jump=max(sum(p for (u,t),p in tab.items() if sig*u>=x) for tab in tabs.values())
        return (jump+local)*v**x
    eL,eR=[[0]+[ep(sg,x) for x in range(1,n)] for sg in (-1,1)]
    Qtab={j:max(tab.get(j,0) for tab in M.values()) for j in set().union(*(tab.keys() for tab in M.values()))}
    assert sum(up(q) for q in Qtab.values())<S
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
        if not relaxed:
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
        if relaxed:
            possible[F,:]=1
            possible[:,F]=1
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
    assert all(0<=int(A.min())<=int(A.max())<S for _,_,_,_,_,A in ms)
    budget=sum(int(A.sum(axis=1).max()) for _,_,_,_,_,A in ms)
    overflow=sum(row[-1] for row in large)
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
            assert 0<=int(val.min()) and int(val.max())*(r+2)<2**63
        total=val[:r].sum(axis=0)+val[far]
        any_run=total+free
        if exact:
            assert S*(int(rhs.max())+1)+budget*int(val.max())+overflow*int(any_run.max())<2**63
        # Jumps of displacement norm above H lose the preceding run constraint.
        base=rhs*S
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
            fresh=advance(u,False)[0]+55
            if np.max(np.abs(fresh-u))<3:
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
    risk=32*a
    print('Seam transfer:',p.shape,p.size,margin,'risk',float(risk),flush=True)
    assert risk<(Q(75,10000) if relaxed else Q(44,10000))
    return risk, p.size, margin

if __name__=='__main__':bound()
