"""Frozen one-way MWPM for L0. Arrays are binary (shots, local detectors).
Only public model/geometry is shared; the parties exchange a packed Wire.
The score is a minimum-weight gap in the decomposed graph metric, in nats.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import math
import numpy as np
import pymatching as pm
import stim

SCALE=1000
@dataclass(frozen=True)
class Wire:
    data:np.ndarray
    nbits:int

def binary(s,n):
    s=np.asarray(s)
    if s.ndim!=2 or s.shape[1]!=n or not np.all((s==0)|(s==1)):
        raise ValueError(f'Expected binary batch with {n} columns')
    return np.ascontiguousarray(s,dtype=np.uint8)

def indices(mask):
    while mask:
        b=mask&-mask;yield b.bit_length()-1;mask-=b

def components(dem):
    """Marginal graph approximation to ^-separated components. Circuit shots retain correlations."""
    probs={}
    for ins in dem.flattened():
        if ins.type!='error':continue
        p=ins.args_copy()[0];ds=set();flag=0;parts=set()
        def add():
            if len(ds)>2:raise ValueError('Undecomposed hyperedge in graphlike input')
            if ds or flag:parts.symmetric_difference_update([(tuple(sorted(ds)),flag)])
        for t in ins.targets_copy():
            if t.is_separator():add();ds=set();flag=0
            elif t.is_relative_detector_id():ds.symmetric_difference_update([t.val])
            elif t.is_logical_observable_id() and t.val==0:flag^=1
        add()
        for key in parts:
            a=probs.get(key,0.);probs[key]=a*(1-p)+(1-a)*p
    return [(ds,f,p) for (ds,f),p in sorted(probs.items()) if p>0]

def energies(edges):
    """Normalize probabilities >1/2 to deterministic offsets and nonnegative residual costs."""
    ds=set();frame=0;out=[]
    for nodes,tags,p in edges:
        if p>.5:ds.symmetric_difference_update(nodes);frame^=tags;p=1-p
        if p:out.append((nodes,tags,round(SCALE*(math.log1p(-p)-math.log(p)))))
    return out,ds,frame

class Free:
    def __init__(self,n,k,edges):
        self.n=n;self.k=k
        self.edges,ds,f=energies(edges)
        self.base=np.zeros(n,np.uint8);self.base[list(ds)]=1
        self.tags=np.zeros(k,np.uint8);self.tags[list(indices(f))]=1
        self.m=pm.Matching();free={n};extra=n+1
        for uv,tag,weight in self.edges:
            if not uv:continue
            if len(uv)==1:
                a,b=uv[0],extra;free.add(extra);extra+=1
            else:a,b=uv
            self.m.add_edge(a,b,weight=weight,fault_ids=set(indices(tag)),merge_strategy='smallest-weight')
        self.m.set_boundary_nodes(free);self.m.ensure_num_fault_ids(k)
    def run(self,s):
        if self.n==0:return np.broadcast_to(self.tags,(len(s),self.k)).copy(),np.zeros(len(s))
        v,w=self.m.decode_batch(np.ascontiguousarray(s^self.base),return_weights=True)
        return v^self.tags,w

class Sector:
    """Free solve + opposite sector. Gauge general signed cycles use exact parity MILPs."""
    def __init__(self,n,edges):
        self.n=n;self.free=Free(n,1,edges);self.edges=self.free.edges
        adj=[[] for _ in range(n)]
        for uv,f,w in self.edges:
            if len(uv)==2:
                a,b=uv;adj[a].append((b,f));adj[b].append((a,f))
        gauge=np.full(n,-1,dtype=np.int8);self.generic=False
        for i in range(n):
            if gauge[i]>=0:continue
            gauge[i]=0;stack=[i]
            while stack:
                a=stack.pop()
                for b,f in adj[a]:
                    v=int(gauge[a])^f
                    if gauge[b]<0:gauge[b]=v;stack.append(b)
                    elif gauge[b]!=v:self.generic=True
        self.gauge=gauge.astype(np.uint8);self.con=pm.Matching()
        parent=list(range(n+2))
        def root(a):
            while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
            return a
        self.links=[]
        for uv,f,w in self.edges:
            if len(uv)==2:a,b=uv
            elif len(uv)==1:a=uv[0];b=n+(f^int(gauge[a]))
            elif f:a,b=n,n+1
            else:continue
            parent[root(a)]=root(b);self.links.append((a,b))
            self.con.add_edge(a,b,weight=w,merge_strategy='smallest-weight')
        self.flippable=root(n)==root(n+1)
        self.zero_components={}
        for i in range(n):
            j=root(i)
            if j not in (root(n),root(n+1)):self.zero_components.setdefault(j,[]).append(i)
        self._cache={}
    def feasible(self,s):
        v=s^self.free.base
        bad=np.zeros(len(s),bool)
        for ids in self.zero_components.values():bad|=np.bitwise_xor.reduce(v[:,ids],axis=1).astype(bool)
        return ~bad
    def _milp(self,row):
        from scipy.optimize import milp,Bounds,LinearConstraint
        from scipy.sparse import coo_matrix,eye,hstack
        key=row.tobytes()
        if key in self._cache:return self._cache[key]
        n=self.n;m=len(self.edges);ii=[];jj=[]
        for j,(uv,f,_) in enumerate(self.edges):
            for i in uv:ii.append(i);jj.append(j)
            if f:ii.append(n);jj.append(j)
        H=coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(n+1,m)).tocsr()
        A=hstack([H,-2*eye(n+1)],format='csr')
        bounds=Bounds(np.zeros(m+n+1),np.r_[np.ones(m),np.full(n+1,m)])
        costs=np.r_[[w for _,_,w in self.edges],np.zeros(n+1)];v=row^self.free.base
        vals=[]
        for z in (0,1):
            rhs=np.r_[v,z^self.free.tags[0]]
            r=milp(costs,integrality=np.ones(len(costs)),bounds=bounds,constraints=LinearConstraint(A,rhs,rhs),
                   options={'mip_rel_gap':0.0})
            if r.status==2:vals.append(math.inf)
            elif r.success:vals.append(round(r.fun))
            else:raise RuntimeError(r.message)
        if not any(map(math.isfinite,vals)):raise ValueError('Impossible detector view')
        result=(int(vals[1]<vals[0]),abs(vals[1]-vals[0])/SCALE)
        if len(self._cache)<4096:self._cache[key]=result
        return result
    def solve(self,s,gap=True):
        if self.generic:
            v=[self._milp(row) for row in s]
            return np.array([x for x,_ in v],np.uint8),np.array([g for _,g in v]) if gap else None
        f,w=self.free.run(s);f=f[:,0]
        if not gap:return f,None
        if not self.flippable:return f,np.full(len(s),np.inf)
        v=s^self.free.base
        target=f^self.free.tags[0]^1
        z=target^((v@self.gauge)&1)
        parity=np.bitwise_xor.reduce(v,axis=1,initial=np.uint8(0))
        both=np.ascontiguousarray(np.column_stack((v,parity^z,z)))
        _,other=self.con.decode_batch(both,return_weights=True)
        return f,np.maximum(0,np.rint(other-w))/SCALE

class Frontier:
    """cut_axis is the normal to the dividing plane; L counts retained detector
    coordinate lines along the seam (the transverse band). One selected layout
    is fixed before seeing any syndrome. All detector ID lists are public."""
    def __init__(self,dem,coordinates=None,*,cut_axis='auto',cut_coord=None,rho=1.,L=None,
                 mode='bell',band_side='auto'):
        if not isinstance(dem,stim.DetectorErrorModel):raise TypeError('Expected stim.DetectorErrorModel')
        if mode not in ('bell','single_owner'):raise ValueError('Unknown cut mode')
        self.mode=mode;self.N=dem.num_detectors;self.edges=components(dem)
        C=dem.get_detector_coordinates() if coordinates is None else coordinates
        self.xyz=np.array([C[i][:3] for i in range(self.N)],float).reshape((self.N,3))
        if self.xyz.shape!=(self.N,3) or not np.isfinite(self.xyz).all():raise ValueError('Need finite (x,y,t) for each detector')
        labels=[uv[0] for uv,f,_ in self.edges if f and len(uv)==1]
        if cut_axis=='auto':
            if not labels:raise ValueError('L0 orientation ambiguous; specify cut_axis and band_side')
            span=np.ptp(self.xyz[labels,:2],axis=0)
            if span[0]==span[1]:raise ValueError('L0 orientation tied; specify cut_axis')
            axis=int(np.argmax(span))
        elif cut_axis in ('x','y'):axis='xy'.index(cut_axis)
        else:raise ValueError('Invalid cut_axis')
        self.axis='xy'[axis];normal=self.xyz[:,axis];along=self.xyz[:,1-axis]
        planes=np.unique(normal);cols=np.unique(along)
        if not self.N:
            self.axis='xy'[axis];self.cut=float(cut_coord or 0);self.L=0;self.band_side='low'
            self.alice_ids=self.seam_ids=self.bob_ids=np.array([],int)
            self._A={};self._B={};self._build();return
        if cut_coord is None and mode=='single_owner' and len(planes)==1:
            cut_coord=float(planes[0])+.5
        if cut_coord is None:
            cut_coord=planes[(len(planes)-1)//2] if mode=='bell' else (planes[(len(planes)-1)//2]+planes[(len(planes)-1)//2+1])/2
        if mode=='single_owner' and np.any(normal==cut_coord):raise ValueError('Single-owner cut must lie between detector rows')
        self.cut=float(cut_coord)
        if L is None:
            if not 0<rho<=1:raise ValueError('rho must belong to (0,1]')
            L=max(1,math.floor(len(cols)*rho))
        if not isinstance(L,(int,np.integer)) or not 1<=L<=len(cols):raise ValueError('Invalid L')
        if band_side=='auto':
            band_side='low' if not labels or np.median(along[labels])<=(cols[0]+cols[-1])/2 else 'high'
        if band_side not in ('low','high'):raise ValueError('Invalid band_side')
        self.L=int(L);self.band_side=band_side
        keep=np.isin(along,cols[:L] if band_side=='low' else cols[-L:])
        self.alice_ids=np.flatnonzero(keep&(normal<self.cut))
        self.seam_ids=np.flatnonzero(keep&(normal==self.cut)) if mode=='bell' else np.array([],int)
        self.bob_ids=np.flatnonzero(keep&(normal>self.cut))
        self._A={int(i):j for j,i in enumerate(self.alice_ids)}
        self._B={int(i):j for j,i in enumerate(np.r_[self.seam_ids,self.bob_ids])}
        self._build()
    def _build(self):
        A,B=self._A,self._B;P=set(self.seam_ids);owned=[];remaining=[]
        for uv,f,p in self.edges:
            a=tuple(A[i] for i in uv if i in A);b=tuple(i for i in uv if i in B)
            if a:P.update(b);owned.append((a,b,f,p))
            else:remaining.append((tuple(B[i] for i in b),f,p))
        ports=[*self.seam_ids,*sorted(P-set(self.seam_ids))]
        self.port_ids=np.array(ports,int);self.nbits=len(ports)+1
        omap={i:j for j,i in enumerate(ports)};self._local_ports=np.array([B[i] for i in ports],int)
        self._owned=owned;self._remaining=remaining
        self.sender=Free(len(A),self.nbits,[(a,(f<<(self.nbits-1))|sum(1<<omap[i] for i in b),p) for a,b,f,p in owned])
        self.receiver=Sector(len(B),remaining)
        # Bob-only free seam and omitted Alice syndromes, for the predeclared local controls.
        loc={int(i):j for j,i in enumerate(self.bob_ids)}
        self.local_b=Free(len(loc),1,[(tuple(loc[i] for i in uv if i in loc),f,p) for uv,f,p in self.edges])
        self._repair=None
    def _repair_model(self):
        # Public zero-interior completion of Alice's side if the local residual is
        # infeasible on Bob alone. Requires no Alice data or additional messages.
        if self._repair is None:
            B=self._B;offset=len(B)
            edges=list(self._remaining)+[(tuple([offset+i for i in a]+[B[i] for i in b]),f,p) for a,b,f,p in self._owned]
            self._repair=Sector(len(B)+len(self._A),edges)
        return self._repair
    def send(self,alice,half_a):
        a=binary(alice,len(self.alice_ids));h=binary(half_a,len(self.seam_ids))
        if len(a)!=len(h):raise ValueError('Local batch lengths differ')
        z,_=self.sender.run(a);z[:,:h.shape[1]]^=h
        return Wire(np.packbits(z,axis=1,bitorder='little'),self.nbits)
    def local_vote(self,alice,half_a):
        # One fixed public parity: frame and the first masked seam/contact bit.
        pkt=self.send(alice,half_a);u=np.unpackbits(pkt.data,axis=1,bitorder='little',count=pkt.nbits)
        return u[:,-1]^(u[:,0] if pkt.nbits>1 else 0)
    def bob_scores(self,bob):
        """Local-only reference gap for ranking the 0/1-bit controls."""
        if not hasattr(self,'_bob_sectors'):
            loc={int(i):j for j,i in enumerate(self.bob_ids)}
            self._bob_sectors=Sector(len(loc),[(tuple(loc[i] for i in uv if i in loc),f,p) for uv,f,p in self.edges])
        return self._bob_sectors.solve(binary(bob,len(self.bob_ids)))
    def bob_vote(self,bob,half_b):
        v,_=self.local_b.run(binary(bob,len(self.bob_ids)))
        h=binary(half_b,len(self.seam_ids))
        return v[:,0]^(h[:,0] if h.shape[1] else 0)
    def receive(self,msg,bob,half_b,*,gap=True):
        if msg.nbits!=self.nbits:raise ValueError('Unexpected wire length')
        b=binary(bob,len(self.bob_ids));h=binary(half_b,len(self.seam_ids))
        if msg.data.dtype!=np.uint8 or msg.data.shape!=(len(b),(self.nbits+7)//8) or len(h)!=len(b):raise ValueError('Bad payload')
        u=np.unpackbits(msg.data,axis=1,count=self.nbits,bitorder='little')
        view=np.column_stack((h,b));view[:,self._local_ports]^=u[:,:-1]
        ok=self.receiver.feasible(view);pred=np.empty(len(b),np.uint8);g=np.empty(len(b)) if gap else None
        if np.any(ok):
            pred[ok],tmp=self.receiver.solve(view if np.all(ok) else view[ok],gap)
            if gap:g[ok]=tmp
        if np.any(~ok):
            v=np.column_stack((view[~ok],np.zeros((int((~ok).sum()),len(self._A)),np.uint8)))
            pred[~ok],tmp=self._repair_model().solve(v,gap)
            if gap:g[~ok]=tmp
        return pred^u[:,-1],g,~ok


    @classmethod
    def planar_g315(cls,dem,L,n):
        """Exact historical two-stage decision for a noiseless single readout.
        Requires coordinates (column,row,0), the unrotated rectangle and
        equal iid rates. Its decision convention differs from one-pass Bob MWPM.
        The optional confidence score remains Bob's one-pass sector gap."""
        return _PlanarReference(dem,L,n)

class _PlanarReference(Frontier):
    def __init__(self,dem,L,n):
        from functools import lru_cache
        import networkx as nx
        if n<3 or L<2:raise ValueError('Invalid rectangle')
        super().__init__(dem,cut_axis='y',cut_coord=n//2,mode='bell',band_side='low')
        coords=[tuple(p) for p in self.xyz]
        if coords!=[(x,y,0) for y in range(n) for x in range(L-1)]:
            raise ValueError('Expected row-major unrotated detectors')
        m=n//2;w=L-1;edges=[]
        for y in range(n):
            for x in range(L):edges.append((((x-1,y),(x,y)),int(x==0),'A' if y<m else 'B' if y>m else 'S'))
        for y in range(n-1):
            for x in range(w):edges.append((((x,y),(x,y+1)),0,'A' if y<m else 'B'))
        expected={(tuple(sorted(y*w+x for x,y in ends if 0<=x<w)),f) for ends,f,_ in edges}
        if {(u,f) for u,f,p in self.edges}!=expected or len({round(p,12) for _,_,p in self.edges})!=1:
            raise ValueError('Expected homogeneous G3-15 edge model')
        self._width=L;self._local={}
        for side in ('A','B'):
            graph=nx.Graph();graph.add_node(-1);info={}
            for i,(ends,f,owner) in enumerate(edges):
                if owner!=side:continue
                u,v=[(y*w+x if 0<=x<w and y!=m else -1) for x,y in ends]
                score=(1<<len(edges))+(1<<i)
                if u!=v and (not graph.has_edge(u,v) or graph[u][v]['weight']>score):
                    graph.add_edge(u,v,weight=score,idx=i)
                info[i]=sum(1<<x for x,y in ends if y==m and 0<=x<w)|(f<<w)
            def build(g,values,offset):
                @lru_cache(maxsize=4096)
                def solve(word):
                    odd=[offset+i for i in indices(word)]
                    if len(odd)%2:odd.append(-1)
                    complete=nx.Graph();paths={}
                    for j,u in enumerate(odd):
                        ds,route=nx.single_source_dijkstra(g,u)
                        for v in odd[:j]:
                            complete.add_edge(u,v,weight=ds[v]);paths[frozenset((u,v))]=route[v]
                    vote=0
                    for u,v in nx.min_weight_matching(complete):
                        path=paths[frozenset((u,v))]
                        for a,b in zip(path,path[1:]):vote^=values[g[a][b]['idx']]
                    return vote
                return solve
            self._local[side]=build(graph,info,0 if side=='A' else (m+1)*w)
    def _words(self,s,side):
        k=self._width
        return np.array([[(v>>j)&1 for j in range(k)] for v in
                 (self._local[side](int.from_bytes(x.tobytes(),'little')) for x in np.packbits(s,axis=1,bitorder='little'))],np.uint8)
    def send(self,alice,half_a):
        u=self._words(binary(alice,len(self.alice_ids)),'A');u[:,:-1]^=binary(half_a,len(self.seam_ids))
        return Wire(np.packbits(u,axis=1,bitorder='little'),self._width)
    def receive(self,msg,bob,half_b,*,gap=True):
        _,g,bad=super().receive(msg,bob,half_b,gap=gap)
        u=np.unpackbits(msg.data,axis=1,bitorder='little',count=self._width)^self._words(bob,'B')
        res=u[:,:-1]^half_b;pref=np.zeros((len(u),self._width),np.uint8);pref[:,1:]=np.bitwise_xor.accumulate(res,axis=1)
        h=pref.sum(axis=1);flip=(2*h>self._width)|((2*h==self._width)&(pref[:,-1]!=0))
        return u[:,-1]^flip,g,bad
