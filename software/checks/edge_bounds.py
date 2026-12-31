"""Independent propagation of Pauli faults and the ten-step path bound."""
from collections import Counter,defaultdict
from itertools import product
from fractions import Fraction as F

def physical(n,T):
    k=n//2
    data=[('h',x,y) for x in range(n) for y in range(n)]
    data.extend(('v',x,y) for x in range(1,n) for y in range(n-1))
    stars=[(x,y) for x in range(1,n) for y in range(n)]
    faces=[(x,y) for x in range(n) for y in range(n-1)]
    def perimeter(kind,x,y):
        if kind=='f': # N, E, S, W
            return (('h',x,y+1),('v',x+1,y),('h',x,y),('v',x,y))
        # W, N, E, S
        return (('h',x-1,y),('v',x,y),('h',x,y),('v',x,y-1))
    data_set=set(data)
    X,Z={},{}
    log=[]
    outputs=[]
    idles=[]
    final={}
    prev={a:set() for a in stars}
    resp=[]
    def labels(width,cost):
        i=len(resp)
        log.append((i,width,cost))
        resp.extend([0]*width)
        return i
    def prep(q):
        X[q]={labels(1,15)}; Z[q]=set()
    def read(q):
        i=labels(1,15)
        outputs.append(X[q]|{i})
        return outputs[-1]
    def dep1(q):
        u=labels(2,5)
        X[q].add(u); Z[q].add(u+1)
        return u
    def had(q):
        X[q],Z[q]=Z[q],X[q]
        dep1(q)
    def cx(a,b,link=False):
        X[b]^=X[a]; Z[a]^=Z[b]
        i=labels(4,10 if link else 1)
        X[a].add(i); Z[a].add(i+1)
        X[b].add(i+2); Z[b].add(i+3)
    def observe(bit,seen):
        for label in seen: resp[label]|=1<<bit
    def diff(t,cur):
        for j,a in enumerate(stars):
            observe(t*len(stars)+j,prev[a]^cur[a])
        prev.update(cur)
    for q in data: prep(q)
    for t in range(T):
        g={q:dep1(q) for q in data}
        for y in range(n):idles.append(([g['h',x,y] for x in range(n)],y))
        for kind,centres in (('f',faces),('s',stars)):
            gates=[[] for _ in range(4)]
            pairs={}
            for x,y in centres:
                split=y==(k-1 if kind=='f' else k)
                b=(kind,x,y,0); a=(kind,x,y,1)
                prep(b)
                if split:
                    prep(a); had(b); cx(b,a,True)
                    pairs[x,y]=[a,b]
                else:
                    if kind=='f':had(b)
                    pairs[x,y]=[b]
                for order,q in enumerate(perimeter(kind,x,y)):
                    if q not in data_set: continue
                    anc=a if split and q[2]>=k else b
                    gates[order].append((anc,q) if kind=='f' else (q,anc))
            for layer in gates:
                assert len({q for g in layer for q in g})==2*len(layer)
                for c,target in layer:cx(c,target)
            row={}
            for xy,qubits in pairs.items():
                row[xy]=set()
                for q in qubits:
                    if kind=='f':had(q)
                    row[xy]^=read(q)
                    del X[q],Z[q]
            if kind=='s':diff(t,row)
    for q in data: final[q]=read(q)
    last={}
    for x,y in stars:
        last[x,y]=set()
        for q in perimeter('s',x,y):
            if q in data_set:last[x,y]^=final[q]
    diff(T,last)
    parity=set()
    for y in range(n):parity^=final['h',0,y]
    length=len(stars)*(T+1)
    observe(length,parity)
    coordinates=[(x,y,t) for t in range(T+1) for x,y in stars]
    strict=0
    for indices,y in idles:
        if y==k:continue
        bits=set(indices)
        pending=0
        for i in indices:pending^=resp[i]
        assert pending==1<<length
        assert all(len(bits & a)%2==0 for a in outputs[:-len(data)] if not a.isdisjoint(bits))
        assert all(len(bits&m)%2==int(q[0]=='h' and q[2]==y) for q,m in final.items())
        strict+=1
    assert strict==(n-1)*T
    edges=Counter()
    total=0
    for i,width,cost in log:
        masks=[0]
        for j in range(i,i+width):
            masks += [m^resp[j] for m in masks]
        for sig in masks[1:]:
            total+=1
            if not sig:continue
            frame=sig>>length
            sig^=frame<<length
            assert sig and sig.bit_count()<=2
            u=coordinates[(sig&-sig).bit_length()-1]
            if sig.bit_count()==1:
                assert u[0]==(1 if frame else n-1)
                continue
            assert not frame
            v=coordinates[sig.bit_length()-1]
            edges[tuple(sorted((u,v)))]+=cost
    caps=Counter()
    directions=set()
    for (u,v),z in edges.items():
        step=tuple(b-a for a,b in zip(u,v));directions.add(step)
        if sum(map(abs,step))==2:key='diag'
        elif step==(0,0,1):key='seam_t' if u[1]==k else 'bulk_t'
        elif u[1]==v[1]==k:key='seam_s'
        else:key='bulk_s'
        caps[key]=max(caps[key],z)
    return caps,directions,total,strict

def schedule():
    mx=Counter(); steps=set(); total=nr=0
    graphs=list(product(range(3,18,2),range(1,6)))+[(19,6)]
    for n,T in graphs:
        v,s,k,t=physical(n,T)
        total+=k; nr+=t;mx|=v;steps.update(s)
    print("Schedules, alternatives and interior rows",len(graphs),total,nr)
    print("Steps",sorted(steps),"weights",dict(mx))
    assert steps=={(0,0,1),(0,1,-1),(0,1,0),(1,-1,0),(1,0,0),(1,0,1)}
    limits=dict(diag=8,bulk_s=45,bulk_t=46,seam_s=140,seam_t=141)
    assert dict(mx)==limits and total==2088940 and nr==1188
    return steps

def walks(steps):
    # Avance desde la primera arista. El máximo por dirección prohibida se
    # obtiene retirando el grupo con peso menor al completar el recorrido.
    steps=sorted(steps|{tuple(-x for x in s) for s in steps})
    def factor(y,s):
        if sum(map(abs,s))==2:return 47
        if s[1]==0 and y==0:return 196
        return 112
    for c,a in [(8,47),(141,196),(46,112)]:
        assert F(a,1000)**2>=4*F(102,100)*c/15000
    peak=0
    for h in range(-10,11):
        byfirst=[]
        for first in steps:
            z={(h+first[1],first):factor(h,first)}
            for _ in range(9):
                nxt=defaultdict(int)
                for (y,d),w in z.items():
                    back=tuple(-v for v in d)
                    for s in steps:
                        if s!=back:nxt[y+s[1],s]+=w*factor(y,s)
                z=nxt
            byfirst.append(sum(z.values()))
        peak=max(peak,sum(byfirst)-min(byfirst))
    print("Maximum for ten steps",peak,"/ 10^30")
    assert peak<971*10**27
    assert peak==970433382815056611369850425337

if __name__=='__main__':
    if not __debug__:raise SystemExit("Run without -O")
    walks(schedule())
