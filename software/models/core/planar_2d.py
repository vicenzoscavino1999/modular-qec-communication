"""Sparse Blossom backend for the one-way, L-bit, ideal Bell surface-code experiment."""

from __future__ import annotations

import hashlib

import math

from pathlib import Path

import numpy as np

import pymatching

from models.common import work
HERE = work()

SEED = 31919001

def rng(*keys):
    return np.random.default_rng(np.random.SeedSequence([SEED, *map(int,keys)]))

def draw(n,p,size,random):
    h=random.random((size,n,n),dtype=np.float32)<p
    v=random.random((size,n-1,n-1),dtype=np.float32)<p
    syn=h[:,:,:-1]^h[:,:,1:]
    syn[:,:-1]^=v
    syn[:,1:]^=v
    bell=random.integers(0,2,(size,n-1),dtype=np.uint8)
    return syn.view(np.uint8),bell,np.bitwise_xor.reduce(h[:,:,0],axis=1).view(np.uint8)

def physical_edges(L,n):
    mid=n//2
    for y in range(n):
        for x in range(L):
            yield ((y,x-1),(y,x),'A' if y<mid else 'B' if y>mid else 'S',x==0)
    for y in range(n-1):
        for x in range(L-1):
            yield ((y,x),(y+1,x),'A' if y<mid else 'B',False)

def graph(L,n,region,sector=False,witness=False):
    mid=n//2
    row_range={'A':range(mid),'B':range(mid+1,n),'receiver':range(mid,n),'global':range(n)}[region]
    local={(y,x):i for i,(y,x) in enumerate((y,x) for y in row_range for x in range(L-1))}
    left_node=len(local)
    first_free=left_node+int(sector)
    model=pymatching.Matching()
    free=[]
    edges=list(physical_edges(L,n))
    for i,(a,b,owner,left) in enumerate(edges):
        if region in ('A','B') and owner!=region or region=='receiver' and owner=='A':
            continue
        ends=[]
        for pos in (a,b):
            if pos in local:
                ends.append(local[pos])
            elif sector:
                ends.append(left_node + int(pos[1]>=0))
            else:
                ends.append(first_free+len(free))
                free.append(ends[-1])
        tags=set()
        if region in ('A','B'):
            for y,x in (a,b):
                if y==mid:
                    tags.add(x)
            if left:
                tags.add(L-1)
        elif left and not sector:
            tags.add(0)
        if witness:
            tags.add(L+i)
        model.add_edge(*ends,fault_ids=tags,weight=1)
    model.set_boundary_nodes(set(free))
    model.ensure_num_fault_ids(L+len(edges) if witness else L if region in ('A','B') else 1)
    return model

def flat(a):
    return np.ascontiguousarray(a.reshape(len(a),-1),dtype=np.uint8)

def complementary(model,syn,free=None,winning=None):
    # Both rough sides are ordinary parity-constrained nodes. Their XOR must
    # equal the parity of all defects. The free solve supplies one sector.
    if winning is None and free is not None:
        winning=free.decode_batch(syn,return_weights=True)
    z=np.empty((len(syn),syn.shape[1]+2),np.uint8)
    z[:,:-2]=syn
    parity=np.bitwise_xor.reduce(syn,axis=1)
    if winning is None:
        z[:,-2]=0
        z[:,-1]=parity
        _,w0=model.decode_batch(z,return_weights=True)
        z[:,-2]=1
        z[:,-1]^=1
        _,w1=model.decode_batch(z,return_weights=True)
        return np.abs(w1-w0).astype(np.int16)
    prediction,minimum=winning
    z[:,-2]=prediction[:,0]^1
    z[:,-1]=parity^z[:,-2]
    _,other=model.decode_batch(z,return_weights=True)
    return (other-minimum).astype(np.int16)

class Frontera:
    def __init__(self,L,n,witness=False):
        self.L,self.n,self.mid=L,n,n//2
        self.A=graph(L,n,'A',witness=witness)
        self.B=graph(L,n,'B',witness=witness)
        self.sectors=graph(L,n,'receiver',sector=True)
        self.b_free=graph(L,n,'receiver')

    def send(self,upper,half_a):
        correction=self.A.decode_batch(flat(upper))
        msg=correction[:,:self.L].copy()
        msg[:,:-1]^=half_a
        return msg

    def receive(self,lower,half_b,msg,with_gap=True):
        L=self.L
        cb=self.B.decode_batch(flat(lower))
        seam=msg[:,:-1]^half_b
        rem=seam^cb[:,:L-1]
        prefix=np.zeros((len(msg),L),np.uint8)
        prefix[:,1:]=np.bitwise_xor.accumulate(rem,axis=1)
        weight=prefix.sum(axis=1)
        # planar compares (weight, little-endian integer) against its complement.
        flip=(2*weight>L)|((2*weight==L)&(prefix[:,-1]!=0))
        frame=msg[:,-1]^cb[:,L-1]
        pred=frame^flip
        gap=None
        if with_gap:
            residual=np.concatenate((seam,flat(lower)),axis=1)
            gap=complementary(self.sectors,residual,self.b_free)
        return pred,gap,prefix^frame[:,None],cb[:,L-1]

    def decode(self,syn,bell,with_gap=True):
        L=self.L
        upper=syn[:,:self.mid,:L-1]
        lower=syn[:,self.mid+1:,:L-1]
        half_a=bell[:,:L-1]
        half_b=syn[:,self.mid,:L-1]^half_a
        msg=self.send(upper,half_a)
        return self.receive(lower,half_b,msg,with_gap)

    def one_bit(self,syn,bell,j):
        w=self.L-1
        ca=self.A.decode_batch(flat(syn[:,:self.mid,:w]))
        cb=self.B.decode_batch(flat(syn[:,self.mid+1:,:w]))
        ah=bell[:,:w]
        bh=syn[:,self.mid,:w]^ah
        def local(c,half):
            if j==0:
                return c[:,w]
            return c[:,w]^np.bitwise_xor.reduce((c[:,:j]^half[:,:j]),axis=1)
        return local(ca,ah)^local(cb,bh)

class Global:
    def __init__(self,n):
        self.model=graph(n,n,'global')
        self.sectors=graph(n,n,'global',sector=True)

    def decode(self,syn,with_gap=True):
        z=flat(syn)
        winning=self.model.decode_batch(z,return_weights=True)
        return winning[0][:,0],complementary(self.sectors,z,winning=winning) if with_gap else None

def widths(n,area):
    rates=(.25,.5,.75,1.) if area else (.25,.5,1.)
    out={'r'+str(r):max(2,math.floor(r*n)) for r in rates}
    if area:
        out.update({'log'+str(c):min(n,max(2,math.ceil(c*math.log(n)))) for c in (2,3)})
    return out

def reference_modules(round_number, modules):
    from importlib import import_module
    from models.common import manifest
    entries = {name: import_module("models.finite."+name) for name in modules}
    key = "finite/"+str(round_number)
    return entries, manifest()[key]["archive_sha256"]

def word(row):
    return int.from_bytes(np.packbits(np.asarray(row).reshape(-1),bitorder='little').tobytes(),'little')

def validate_reference():
    mods,digest=reference_modules(15,['patch','boundary_protocol'])
    stats=[]
    for L,n in ((3,3),(5,5),(7,7),(2,5),(4,7)):
        ref=mods['boundary_protocol'].Frontera(L,n,'blossom')
        fast=Frontera(L,n)

        s,a,label=draw(n,.105,112,rng(15,n,L))
        mid=n//2
        s=s[:,:,:L-1]; a=a[:,:L-1]; b=a^s[:,mid]
        msg=fast.send(s[:,:mid],a)
        pred,gap,_,_=fast.receive(s[:,mid+1:],b,msg)
        counts=dict(n=n,L=L,shots=len(s),reference_errors=0,fast_errors=0,
                    tie_patterns=0,different_messages=0,different_decisions=0)
        assert msg.shape==(len(s),L)
        pats=[]
        for side,z in [('A',s[:,:mid]),('B',s[:,mid+1:])]:
            standard,weights=getattr(fast,side).decode_batch(flat(z),return_weights=True)
            # Independent constrained witness: enforce the actual returned
            # interface parities and frame, leaving only the right rough edge free.
            h=z.shape[1]
            shift=0 if side=='A' else mid+1
            nc=h*(L-1)
            fixed=pymatching.Matching()
            edges=list(physical_edges(L,n))
            for j,(a0,b0,owner,left) in enumerate(edges):
                if owner!=side: continue
                def index(pos):
                    y,x=pos
                    if x<0: return nc+L-1
                    if x==L-1: return nc+L
                    if y==mid: return nc+x
                    return (y-shift)*(L-1)+x
                fixed.add_edge(index(a0),index(b0),fault_ids=j,weight=1)
            fixed.set_boundary_nodes({nc+L})
            fixed.ensure_num_fault_ids(len(edges))
            witness,cost=fixed.decode_batch(np.column_stack((flat(z),standard)),return_weights=True)
            assert np.array_equal(cost,weights)
            raw=np.column_stack((standard,witness))
            side_out=[]
            for i in range(len(s)):
                pattern=word(raw[i,L:])
                opt=ref.corregir(side,word(z[i]))
                assert pattern.bit_count()==opt.bit_count()==int(weights[i])
                syndrome=mods['patch'].fold(pattern,ref.syndrome)
                assert (syndrome>>(mid*(L-1)))&((1<<(L-1))-1)==word(raw[i,:L-1])
                start=0 if side=='A' else (mid+1)*(L-1)
                assert (syndrome>>start)&((1<<z[i].size)-1)==word(z[i])
                assert (pattern&ref.frame).bit_count()%2==raw[i,L-1]
                if pattern!=opt:
                    counts['tie_patterns']+=1
                side_out.append((pattern,opt))
            pats.append(side_out)
        for i in range(len(s)):
            rm=ref.emitir(word(s[i,:mid]),word(a[i]))
            rr=ref.decidir(word(s[i,mid+1:]),word(b[i]),rm)
            equal=[arr[i][0]==arr[i][1] for arr in pats]
            if equal[0]:
                assert word(msg[i])==rm
            if all(equal):
                assert pred[i]==rr
            # Recompose *the fast witnesses* using the independent sealed fold.
            ap,bp=(arr[i][0] for arr in pats)
            rem=word(s[i,mid])^((mods['patch'].fold(ap^bp,ref.syndrome)>>(mid*(L-1)))&((1<<(L-1))-1))
            row=0
            for j in range(1,L):
                row|=((rem&((1<<j)-1)).bit_count()%2)<<j
            best=min((row,row^((1<<L)-1)),key=lambda v:(v.bit_count(),v))
            assert int(pred[i])==(((ap^bp)&ref.frame).bit_count()%2)^(best&1)
            counts['different_messages']+=int(word(msg[i])!=rm)
            counts['different_decisions']+=int(pred[i]!=rr)
            counts['reference_errors']+=int(rr!=label[i])
            counts['fast_errors']+=int(pred[i]!=label[i])
        stats.append(counts)
    # Brute-force sector minima in 3x3 for every syndrome and local receiver view.
    edges=list(physical_edges(3,3))
    for mode,rows in [('global',range(3)),('receiver',range(1,3))]:
        terms=[]
        for u,v,owner,left in edges:
            if mode=='receiver' and owner=='A': continue
            z=sum(1<<((y-rows.start)*2+x) for y,x in (u,v) if y in rows and 0<=x<2)
            terms.append(z|(int(left)<<(len(rows)*2)))
        cost={0:0}
        for t in terms:
            nxt=cost.copy()
            for z,c in cost.items(): nxt[z^t]=min(nxt.get(z^t,999),c+1)
            cost=nxt
        N=2**(2*len(rows))
        v=(np.arange(N)[:,None]>>np.arange(2*len(rows)))%2
        gap=complementary(graph(3,3,mode,True),v.astype(np.uint8))
        oracle=[abs(cost[i]-cost[N+i]) for i in range(N)]
        assert list(gap)==oracle
        actual=complementary(graph(3,3,mode,True),v.astype(np.uint8),graph(3,3,mode))
        assert list(actual)==oracle
    vote_checks=0
    for n in (3,5,7):
        m=Frontera(n,n)
        syn,half,_=draw(n,.09,64,rng(19,n))
        pred,gap,votes,zero=m.decode(syn,half)
        for j in range(n):
            assert np.array_equal(votes[:,j],m.one_bit(syn,half,j))
            vote_checks+=len(syn)
        changed=m.decode(syn,half^1)
        assert all(np.array_equal(x,y) for x,y in zip((pred,gap,votes,zero),changed))
    return dict(archive_sha256=digest,points=stats,exhaustive_gap_views=80,one_bit_wire_comparisons=vote_checks)
