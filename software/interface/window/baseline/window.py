"""Single-width window at W=L=7 for the archived n=T=31 memory."""
from circuit import N,T,W,K,Z,pt,np,commit,core,get_circuit
from collections import defaultdict

def send(bits, size):
    # A fixed number of useful bits per block. Padding is for local storage.
    assert bits.dtype==np.uint8 and bits.ndim==2 and bits.shape[1]==size
    assert bits.max()<=1
    out=np.packbits(bits,axis=1,bitorder='little')
    assert out.shape==(len(bits),(size+7)//8)
    return out

def read(buf, size):
    assert buf.dtype==np.uint8 and buf.shape[1]==(size+7)//8
    words=np.unpackbits(buf,axis=1,bitorder='little')
    assert not words[:,size:].any()
    return words[:,:size]

class StripMemory(core.Memory):
    def __init__(self):
        self.n=N
        self.m,self.c=get_circuit()
        pr=pt.edges_from_dem(self.m,self.c)
        # The full layout is used only by the simulator. Both recipients see a prefix.
        whole=pt.c.Strip(self.m,pr,N)
        self.conv,self.ix=pt.layout(self.m,whole)
        self.full=st=pt.c.Strip(self.m,pr,W)
        pt.c.check_free_representatives(st)
        for side in (1,-1):
            assert st.local[side].vertices==whole.local[side].vertices[:Z]
        assert st.ports==whole.ports[:K] and K==(W-1)*(T+1) and Z==K*(N//2)
        a=st.local[1]
        self.old=np.array([t<T for x,y,t in a.vertices])
        self.oldp=np.array([t<T for x,y,t in st.ports])
        assert self.old.sum()==(W-1)*T*(N//2) and self.oldp.sum()==(W-1)*T
        self.K=K
        self.before=pt.c.Match(a.edges,{v for v in a.vertices if v[2]<T})
        assert self.before.vertices==[v for v in a.vertices if v[2]<T]
        # Structural check on the original measurement dependencies.
        first_final=min(self.m.final.values())
        for i,v in enumerate(self.m.xy):
            if v[2]<T:
                assert max(self.m.checks[i])<first_final
        self.ref_before=pt.sim.compact_local(self.before,st.ports)
        self.ref,self.bottom,self.seam=[pt.sim.compact_local(st.local[d],st.ports if d else [])
                                       for d in (1,-1,0)]

    def unpack(self,raw):
        det,_=self.conv.convert(measurements=raw,separate_observables=True)
        a,ap,b,bp=np.split(det.view(np.uint8),np.cumsum([len(g) for g in self.ix[:3]]),axis=1)
        return a[:,:Z],ap[:,:K],b[:,:Z],bp[:,:K]

    def sample(self,tapes,num,return_raw=False):
        a,ap,b,bp,_,truth,raw,hidden=self.shots(tapes,num)
        clipped=(a[:,:Z],ap[:,:K],b[:,:Z],bp[:,:K],truth)
        if return_raw:
            return clipped+(raw,hidden)
        return tuple(np.ascontiguousarray(v) for v in clipped)

class Window(commit.Plan):
    """Reuse the archived freeze/finish/receive_raw operations on the shorter strip."""
    def __init__(self,o,h,labels):
        self.n,self.h,self.K=N,h,K
        s=self.s=T+1-h
        self.D=(W-1)*(o.full.k+1)
        self.L=(W-1)*h
        self.P=(W-1)*s
        a=o.full.local[1]
        self.a_idx=commit.indices(a.vertices,s)
        self.p_idx=commit.indices(o.full.ports,s)
        self.past=np.flatnonzero([v[2]<s for v in o.full.ports])
        self.early_idx=np.flatnonzero([v[2]<s for v in o.full.ports if v[2]<T])
        self.ports=[o.full.ports[i] for i in self.p_idx]
        interior={a.vertices[i] for i in self.a_idx}
        self.tail=pt.c.Match([e for e in a.edges if commit.times(e)[0]>=s],interior)
        assert self.tail.vertices==[a.vertices[i] for i in self.a_idx]
        self.decoder=pt.sim.compact_local(self.tail,self.ports)
        assert self.decoder.num_fault_ids==self.L+1
        vertices=self.tail.vertices+self.ports
        self.order=np.argsort([v[2] for v in vertices],kind='stable')
        self.undo=np.argsort(self.order)
        ordered=[vertices[i] for i in self.order]
        assert [v[2] for v in ordered]==[u for u in range(s,T+1) for _ in range(self.D)]
        # A row in the prefix encoder indexes only measurements available before t=T.
        known=[v for v in a.vertices+o.full.ports if v[2]<T]
        final=[v for v in a.vertices+o.full.ports if v[2]==T]
        assert ordered[-self.D:]==final
        positions={v:i for i,v in enumerate(known)}
        self.known_idx=np.array([positions[v] for v in ordered[:-self.D]],dtype=int)
        loc={v:i for i,v in enumerate(vertices)}
        self.subtract=[]
        crosses=defaultdict(list)
        for j,e in enumerate(labels):
            lo,hi=commit.times(e)
            if lo>=s and e[0][0]==0:
                self.subtract.append(j)
            if lo<s<=hi:
                v,=[v for v in e if v[2]==s]
                if v in loc:
                    crosses[loc[v]].append(j)
                else:
                    assert v[0] in (0,W)
        self.dest=np.array(sorted(crosses),dtype=int)
        self.groups=[]
        for r in range(max(map(len,crosses.values()),default=0)):
            ds=[i for i,v in enumerate(self.dest) if len(crosses[v])>r]
            self.groups.append((ds,[crosses[self.dest[i]][r] for i in ds]))
        self.R=len(self.dest)
        self.state=self.R+1
        assert self.R<=self.D and self.P+self.L==K and self.D==96
        self.early_raw=self.P+self.state+(h-1)*self.D
        self.count=dict(h=h,early=self.P,late=self.L+1,total=K+1,
                        residual_slots=self.R,early_frame=1,raw_early=self.early_raw,
                        raw_late=self.D,raw_total=self.early_raw+self.D)

    def before_readout(self,earlier,frozen):
        prefix,frame,residual=frozen
        known=earlier[:,self.known_idx]
        early_contacts=send(prefix,self.P)
        early_raw=send(np.column_stack((prefix,residual,frame,known)),self.early_raw)
        return early_contacts,early_raw,(frame,residual,known)

    def after_readout(self,local_state,plane):
        frame,residual,known=local_state
        z=np.column_stack((known,plane))[:,self.undo]
        m=len(self.a_idx)
        late=self.finish(frame,residual,z[:,:m],z[:,m:])
        return send(late,self.L+1),send(plane,self.D)

    def receive_compact(self,pre,post):
        return commit.stitch(K,self.past,self.p_idx,read(pre,self.P),read(post,self.L+1))

    def receive_forwarded(self,pre,post):
        # B reconstructs the suffix using only the two received bit strings.
        data=read(pre,self.early_raw)
        b=self.P+self.state
        planes=np.column_stack((data[:,b:],read(post,self.D)))
        return self.receive_raw(data[:,:b],planes)

class Experiment(commit.Setup):
    def __init__(self):
        o=self.o=StripMemory()
        assert all(hi-lo<=1 for lo,hi in map(commit.times,o.full.local[1].edges))
        keep=set()
        for _,_,data in o.before.decoder.edges():
            j,=data['fault_ids']
            keep.add(o.before.edges[j])
        s=T+1-max(commit.HS)
        labels=sorted(e for e in keep if
                      (commit.times(e)[1]>=s and commit.times(e)[0]<commit.times(e)[1]) or
                      (e[0][0]==0 and commit.times(e)[0]>=s))
        self.read=core.CutChannels(o.before,o.full.ports,labels)
        self.plans=[Window(o,h,labels) for h in commit.HS]

    def early_packets(self,past,shares):
        _,frozen=self.early(past,shares)
        earlier=np.column_stack((past,shares))
        return [p.before_readout(earlier,f) for p,f in zip(self.plans,frozen,strict=True)]

    def evaluate(self,a,ap,b,bp,examples=False):
        o=self.o
        early=self.early_packets(a[:,o.old],ap[:,o.oldp])
        plane=np.column_stack((a[:,~o.old],ap[:,~o.oldp]))
        up,down=pt.solve([o.ref,o.bottom],a,b,Z)
        ref,wire=pt.close(up,down,ap,bp,o.seam,K)
        msg=read(wire,K+1)
        result=[]
        for p,(e1,e2,state) in zip(self.plans,early,strict=True):
            l1,l2=p.after_readout(state,plane)
            local=p.receive_compact(e1,l1)
            remote=p.receive_forwarded(e2,l2)
            assert np.array_equal(local,remote)
            yc=o.decision(down,bp,local[:,:K],local[:,K])
            yr=o.decision(down,bp,remote[:,:K],remote[:,K])
            assert np.array_equal(yc,yr)
            row=(yc,yr,np.any(local!=msg,axis=1),np.any(state[1],axis=1))
            result.append((row,local) if examples else row)
        return ref,result
