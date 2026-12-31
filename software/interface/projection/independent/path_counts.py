"""Second enumeration of half-walks. No imports from the certified code."""
import gzip,json,itertools,math
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
from fault_model import OFF
D=Path(__file__).resolve().parent
O=(0,0,0)
steps=[tuple(h*z for z in v) for v in OFF for h in (-1,1)]
def archived():
    a,b,c,d=json.loads(gzip.decompress((D.parents[2]/'memory/coefficients/path_counts.json.gz').read_bytes()))
    def tab(v):
        r=Counter({tuple(row[:-1]):row[-1] for row in v})
        assert len(r)==len(v)
        return r
    return ({i:tab(v) for i,v in a},{i:tab(v) for i,v in b},
            {tuple(idx):tab(v) for idx,v in c},tab(d))
def paths(length,half,returning=False):
    # Paths for an internal word, a terminal word, or a return (both endpoints on seam).
    def go(p):
        x,y,t=p[-1]
        for dx,dy,dt in steps:
            v=(x+dx,y+dy,t+dt)
            left=length-len(p)
            if returning:
                if left==0:
                    if v[1]!=0:continue
                elif not (1<=v[1]*half<=left):continue
            elif half and v[1]*half<=0:continue
            if v in p:continue
            if left==0:yield p+(v,)
            else:yield from go(p+(v,))
    yield from go((O,))

@lru_cache(None)
def travel(a,b):
    # Explicit axis steps and the x/t and y/t diagonals. Spatial diagonals are unnecessary.
    dx,dy,dt=[j-i for i,j in zip(a,b)]
    amount=abs(dx)+abs(dy)+abs(dt)
    budget=abs(dt)
    for component in (dx,-dy):
        if dt*component>0:
            use=min(abs(component),budget)
            budget-=use
            amount-=use
    return amount

def shortcut(ends,n,free):
    if not n:return False
    if not ends:return True
    a,*rest=ends
    # For these small subproblems, branch on a pairing partner of a geometrically far point.
    if free and abs(a[1])<n and shortcut(rest,n-abs(a[1]),free):return True
    for i,b in enumerate(rest):
        cost=travel(a,b)
        if cost<n and shortcut(rest[:i]+rest[i+1:],n-cost,free):return True
    return False

@lru_cache(None)
def masks(n):
    # indices of error edges, indices of clean edges, odd vertices in the clean subpath
    items=[]
    for a in itertools.product((0,1),repeat=n):
        f=tuple(i for i,v in enumerate(a) if v)
        clean=tuple(i for i,v in enumerate(a) if not v)
        bits=(1,)+a+(1,)
        ends=tuple(i for i in range(n+1) if bits[i]!=bits[i+1])
        items.append((f,clean,ends))
    return items

def words(n,sign):
    winners={}
    for p in paths(n,sign):
        m=min(z[-1] for z in p)
        E=[(a,b) if a<b else (b,a) for a,b in zip(p,p[1:])]
        w=[8 if sum(i!=j for i,j in zip(a,b))>1 else 46 if a[2]!=b[2] else
           45 if a[2]==m else 34 for a,b in E]
        for f,e,ends in masks(n):
            if sign and 0 in e and (w[0]==8)!=(sign<0):continue
            sig=(p[-1],frozenset(E[i] for i in f))
            score=math.prod(w[i] for i in f)
            if winners.get(sig,0)>=score:continue
            if not shortcut([p[i] for i in ends if not sign or p[i][1]],len(e),bool(sign)):
                winners[sig]=score
    ans=Counter()
    for (end,F),v in winners.items():ans[(*end,len(F))]+=v
    return ans

def short_recount(key):
    remaining,elapsed=key
    out=Counter()
    best={}
    for sign in (-1,1):
        for n in range(2,7):
            for p in paths(n,sign,True):
                ymin=min(z[2] for z in p)
                if (elapsed<2 and ymin< -elapsed) or max(z[2] for z in p)>remaining:continue
                E=[tuple(sorted((a,b))) for a,b in zip(p,p[1:])]
                if any(a[2]==b[2]==remaining and a[0]!=b[0] and a[1]!=b[1] for a,b in E):continue
                w=[8 if sum(i!=j for i,j in zip(a,b))==2 else 46 if a[2]!=b[2] else
                   19 if a[2]==remaining else 45 if a[2]==ymin and a[2]<=-elapsed else 34 for a,b in E]
                forced=set()
                for edge,j,k in ((0,1,0),(n-1,n-1,n)):
                    x,y,t=p[j]
                    preferred=(x,0,t) if sign==1 else ((x,0,t-1) if t==remaining else (x-1,0,t))
                    if p[k]!=preferred:forced.add(edge)
                for f,e,ends in masks(n):
                    if len(e)>len(f) or not forced.issubset(f):continue
                    score=math.prod(w[i] for i in f)
                    end=p[-1][0],p[-1][2]
                    if len(f)>3:out[end+(len(f),)]+=score
                    else:
                        ix=(end,frozenset(E[i] for i in f))
                        if score>best.get(ix,0) and not shortcut([p[i] for i in ends if p[i][1]],len(e),True):
                            best[ix]=score
    for (end,f),v in best.items():out[end+(len(f),)]+=v
    return out

def tables():
    a,b,h,m=archived()
    if (D/'ends.json').exists():
        return a,{i+1:{int(s):Counter({tuple(r[:-1]):r[-1] for r in data}) for s,data in entry.items()}
                  for i,entry in enumerate(json.loads((D/'ends.json').read_bytes()))},h,m
    raise RuntimeError('Rebuild the terminal tables first')

def rebuild(complete):
    a,b,h,m=archived()
    p=[]
    for n in range(1,6):
        p.append({s:[list(k)+[v] for k,v in sorted(words(n,s).items())] for s in [-1,1]})
        print('Verified terminal length',n,flush=True)
    f=D/'ends.json'
    if f.exists():
        assert json.loads(f.read_bytes())==json.loads(json.dumps(p))
    else:f.write_bytes(json.dumps(p,separators=(',',':')).encode())
    if complete:
        for i in [1,2,3,4,5]:
            assert words(i,0)==a[i],i
            print('PASS internal words',i,flush=True)
        for s in (1,-1):
            assert words(6,s)==b[s],s
            print('PASS 6-step terminal table',s,flush=True)
        for key in h:
            fresh=short_recount(key)
            assert fresh==h[key],(key,(fresh-h[key]).most_common(3),(h[key]-fresh).most_common(3))
            print('PASS temporal class',key,flush=True)
if __name__=='__main__':
    rebuild(True)
