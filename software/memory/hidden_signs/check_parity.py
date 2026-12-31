"""Finite checks for the hidden-sign proof. Python 3.12 -B, standard library.
Counts, probabilities and conditional identities are exact. Only information,
divergences and the numerical illustrations use floating-point logarithms.
"""
from collections import defaultdict, Counter
from fractions import Fraction as Q
from itertools import product
from math import ceil, fsum, log, log2, prod

if not __debug__:
    raise RuntimeError('Assertions must be enabled')

def sign(x): return 1 if x>=0 else -1

def close(a,b):
    assert abs(a-b)<2e-9*max(1,abs(a),abs(b)), (a,b)

def rows(n,p):
    """Integer weights (positive, negative) of H for each pair (u,v)."""
    r={}
    a=p.numerator
    b=p.denominator-a
    for u,v in product(range(1<<(n-1)),repeat=2):
        k=(u^v).bit_count()
        r[u,v]=a**k*b**(n-k),a**(n-k)*b**k
    assert sum(map(sum,r.values()))==(1<<(n-1))*p.denominator**n
    return r

def inputs(laws):
    # w P(H_i) and suffix moments, with one common integer denominator.
    for atoms in product(*(d.items() for d in laws)):
        pairs,counts=zip(*atoms)
        u,v=zip(*pairs)
        z=[x-y for x,y in counts]
        d=[x+y for x,y in counts]
        w=prod(d)
        tail=[prod(d[:k])*prod(z[k:]) for k in range(len(laws)+1)]
        single=[w//a*b for a,b in zip(d,z)]
        yield u,v,w,tail,single

def cross(law,protocol):
    """Check the two adjacent cuts cell by cell, before averaging."""
    T=len(law[0][0])
    post=[defaultdict(lambda:[0,0]) for _ in range(T+1)]
    obs=[]
    for u,v,w,tail,one in law:
        m=protocol(u,v)
        keys=[(m,u[:t],v[t:]) for t in range(T+1)]
        for t,key in enumerate(keys):
            l=post[t][key]
            l[0]+=w
            l[1]+=tail[t]
        obs.append((u,v,w,tail,one,keys))
    mass=[sum(abs(b) for a,b in m.values()) for m in post]
    assert mass[-1]==sum(x[2] for x in law)
    for j in range(T):
        parts=defaultdict(lambda:[0,0])
        for u,v,w,tail,one,keys in obs:
            prev=sign(post[j][keys[j]][1])
            a=parts[keys[j+1]]
            a[0]+=prev*one[j]
            a[1]+=prev*tail[j]
        for key,(l,joint) in parts.items():
            d,r=post[j+1][key]
            # E[H_t g_{t-1} H_{>t} | C_t] factors exactly.
            assert joint*d==l*r
        assert sum(a[1] for a in parts.values())==mass[j]
        assert mass[j]<=mass[j+1]
    return post,mass

def all_depth_two():
    # Two different correlated binary input laws. Each cell has both signs.
    # No assumption of independence within a row. All one-bit replies, both directions.
    r0={(0,0):(12,1),(0,1):(1,4),(1,0):(2,6),(1,1):(7,3)}
    r1={(0,0):(2,3),(0,1):(7,1),(1,0):(9,2),(1,1):(2,8)}
    law=list(inputs([r0,r1]))
    total=cells=0
    for rev,i,j,k in product(range(2),range(16),range(16),range(16)):
        def tree(x,y):
            if rev:x,y=y,x
            a=(i>>(2*x[0]+x[1]))&1
            return a,((k if a else j)>>(2*y[0]+y[1]))&1
        post,mass=cross(law,tree)
        total+=1
        cells+=sum(map(len,post[1:]))
    assert total==8192
    return total,cells

def ic(dist):
    """Weights indexed by (X,Y,public information and transcript). Bits."""
    S=sum(dist.values())
    def ent(where):
        hist=Counter()
        for tup,mass in dist.items():
            if mass:hist[tuple(tup[k] for k in where)]+=mass
        return -fsum(float(r/S)*log2(float(r/S)) for r in hist.values())
    return ent([0,2])+ent([1,2])+2*ent([0,1])-ent([0])-ent([1])-2*ent([0,1,2])

def protocol(law,n,p,tree,action,depth):
    post,mass=cross(law,tree)
    T=len(mass)-1
    N=mass[-1]
    table=rows(n,p)
    transcript=Counter()
    pre=[Counter() for _ in range(T)]
    accepted=score=0
    for u,v,w,tail,one in law:
        m=tree(u,v)
        transcript[u,v,m]+=w
        a=action(m,v)
        assert a in (-1,0,1) and len(m)<=depth
        accepted+=abs(a)*w
        score+=tail[0]*a
        for j in range(T):
            pre[j][u[j],v[j],(m,u[:j],v[j+1:])]+=w
    assert abs(score)<=mass[0]<N
    if accepted:
        coverage=Q(accepted,N)
        risk=Q(accepted-score,2*accepted)
        assert coverage*abs(1-2*risk)==Q(abs(score),N)
    base=ic(transcript)
    assert base<=depth+1.e-9
    embed=sum(ic(h) for h in pre)
    close(embed,base)  # equality holds for these rectangular transcripts
    K=max(2,ceil(1/(2*p)))
    D=float(1-2*p)*log((1-p)/p)
    A=float((2*K-1)*(1-p)/p)*log(2)
    cost=0.
    for j,law0 in enumerate(pre):
        out=Counter()
        coverage=correct=wrong=0
        for (x,y,(m,up,vs)),w in law0.items():
            d,r=post[j+1][m,up+(x,),vs]      # A sees this
            b=sign(post[j][m,up,(y,)+vs][1]) # B sees this
            a=sign(r)
            keep=w*Q(abs(r),d)
            l,h=table[x,y]
            coverage+=keep
            correct+=keep*Q(l if a*b==1 else h,l+h)
            wrong+=keep*Q(h if a*b==1 else l,l+h)
            out[x,y,(m,up,vs,a,b)]+=keep
            out[x,y,(m,up,vs,0,0)]+=w-keep
        assert sum(out.values())==N
        assert coverage==mass[j+1] and correct-wrong==mass[j]
        assert 2*wrong==mass[j+1]-mass[j] and wrong>0
        projected=ic(out)
        assert projected<=ic(law0)+log2(6)+1.e-9
        cost+=projected
        assert mass[j]/N*log(correct/wrong)<=D+A*projected+1.e-8
    assert cost<=depth+T*log2(6)+1.e-9
    exact=fsum(mass[j]/N*log((mass[j+1]+mass[j])/(mass[j+1]-mass[j])) for j in range(T))
    for x in (abs(score),mass[0]):
        jensen=x/N*T*log(1+2*T*x/(N-x))
        assert jensen<=exact+1.e-8
    assert exact<=T*D+A*cost+1.e-8
    return len(law),sum(map(len,post[1:])),accepted,score,N

def physical():
    howmany=rows_tested=cells=rounds=0
    for p in (Q(1,2998),Q(1,5),Q(2,5)):
        for n,T in [(3,1),(3,2),(3,3),(3,4),(5,2)]:
            law=list(inputs([rows(n,p)]*T))
            def silent(u,v):return ()
            def parity(u,v):return sum(u)%2,sum(v)%2
            def answer(m,v):return 0 if (sum(v)+sum(m))%5==0 else (-1)**(v[-1]+sum(m))
            def adaptive(u,v,f):
                # A, B, then a history-dependent early stop or choice of speaker.
                a=((u[0]&u[-1]).bit_count()+f)%2
                b=((v[-1]>>a)^sum(v))&1
                if a==b==0:return (a,b)
                w=u if a else v
                return a,b,((sum(w)+w[0]*w[-1])>>b)&1
            mixture=[]
            for i in range(4):
                tree=[silent,parity,lambda u,v:adaptive(u,v,0),lambda u,v:adaptive(u,v,1)][i]
                c,k,accept,score,N=protocol(law,n,p,tree,answer,[0,2,3,3][i])
                if i>=2:mixture.append((accept,score,N))
                howmany+=1; rows_tested+=c; cells+=k; rounds+=T
            # A private coin selects a bit with probability 1/3, disclosed in the proof.
            a,z,M=mixture[0];b,v,L=mixture[1]
            assert L==M and 0<2*a+b<3*M
            fail=Q(2*a+b-2*z-v,2*(2*a+b))
            assert Q(2*a+b,3*M)*abs(1-2*fail)==Q(abs(2*z+v),3*M)
    return howmany,rows_tested,cells,rounds

def counterexample():
    # Transcript-only conditioning fails even for the physical three-site law.
    w=[0]*4
    r=rows(3,Q(1,5))
    for ((u,v),x),((s,t),y) in product(r.items(),repeat=2):
        if (u^s)&1 or (v^t)&1: continue
        for j,k in product(range(2),repeat=2):
            w[2*j+k]+=x[j]*y[k]
    vec=[Q(t,sum(w)) for t in w]
    assert vec==[Q(j,353) for j in (272,32,32,17)]
    assert vec[0]*vec[3]-vec[1]*vec[2]==Q(3600,353**2)
    return str(Q(3600,353**2))

def product_check():
    # Two-site reverse product inequality. Test functions are f^K,g^K
    # for all f,g with values 0,1,2. Both correlation orientations.
    count=0
    for p in (Q(1,2998),Q(1,5),Q(2,5)):
        K=max(2,ceil(1/(2*p)))
        a,b=p.numerator,p.denominator-p.numerator
        fun=[(tuple(t**K for t in f),sum(f)**K) for f in product(range(3),repeat=4)]
        norm=16**K
        for (x,h),(y,g) in product(fun,repeat=2):
            q=[sum(x[i]*y[i^z] for i in range(4)) for z in range(4)]
            for i,j in ((0,3),(3,0)):
                z=b*b*q[i]+a*b*(q[1]+q[2])+a*a*q[j]
                assert z*norm>=4*(a+b)**2*h*g
                count+=1
    return count

def run():
    print('Negative control, transcript-only determinant:',counterexample(),flush=True)
    print('Reverse product inequality, exact cases:',product_check(),flush=True)
    print('Exhaustive binary trees and conditional cells:',all_depth_two(),flush=True)
    print('Physical cases, weighted input pairs, conditional cells, row protocols:',physical(),flush=True)
    A=2997**2*log(2)
    print('A, coefficient before, coefficient here:',A,.9/(2*A*log(2/.9)),.9/A)
    print('PASS')
if __name__=='__main__':run()
