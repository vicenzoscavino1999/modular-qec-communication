"""One open plane. Matching uses W columns. Both sides can inspect only L-1 seam shares per plane."""
from collections import defaultdict
from model import T, N, pt, core, commit, np, pairs, widths, send, read, zcount, kcount

class Local:
    def __init__(self,mem,w):
        self.w=w
        self.st=s=mem.strips[w]
        self.dec=mem.decs[w]
        self.z=zcount(w)
        a=s.local[1]
        assert all(hi-lo<=1 for lo,hi in map(commit.times,a.edges))
        self.past=np.array([v[2]<T for v in a.vertices])
        self.before=pt.c.Match(a.edges,{v for v in a.vertices if v[2]<T})
        self.tail=pt.c.Match([e for e in a.edges if commit.times(e)[0]>=T],
                             {v for v in a.vertices if v[2]==T})
        assert self.before.vertices==[v for v in a.vertices if v[2]<T]
        assert self.tail.vertices==[v for v in a.vertices if v[2]==T]
        assert len(self.tail.vertices)==(w-1)*(N//2)
        # The prefix contains no edge entirely in the final plane.
        retained=set()
        for _,_,d in self.before.decoder.edges():
            j,=d['fault_ids']
            retained.add(self.before.edges[j])
        assert all(commit.times(e)[0]<T for e in retained)
        self.cross=sorted(e for e in retained if commit.times(e)[1]==T)
        self.marked=core.CutChannels(self.before,s.ports,self.cross)
        self.direct=pt.sim.compact_local(self.before,s.ports)
        self.m=kcount(w)

    def earlier(self,past):
        assert past.shape[1]==len(self.before.vertices)
        a=np.ascontiguousarray(past)
        tagged=self.marked.decode_batch(a)
        prior=tagged[:,:self.m+1]
        assert np.array_equal(prior,self.direct.decode_batch(a))
        return prior,tagged[:,self.m+1:]

class Route(commit.Plan):
    def __init__(self,mem,local,l):
        w=local.w
        self.w,self.l=w,l
        self.h=1
        self.s=T
        self.L=l-1
        self.P=(l-1)*T
        self.K=kcount(l)
        self.seam=mem.decs[l][2]
        ports=mem.strips[l].ports
        assert ports==local.st.ports[:self.K]
        self.past=np.flatnonzero([t<T for x,y,t in ports])
        self.p_idx=np.flatnonzero([t==T for x,y,t in ports])
        self.early_idx=np.arange(self.P)
        self.ports=[ports[j] for j in self.p_idx]
        self.tail=local.tail
        self.a_idx=np.flatnonzero(~local.past)
        self.decoder=pt.sim.compact_local(self.tail,self.ports)
        assert self.decoder.num_fault_ids==self.L+1
        vertices=self.tail.vertices+self.ports
        self.D=len(vertices)
        assert self.D==(w-1)*(N//2)+l-1
        self.undo=np.arange(self.D)
        index={v:i for i,v in enumerate(vertices)}
        self.subtract=[]
        crosses=defaultdict(list)
        for j,e in enumerate(local.cross):
            v,=[v for v in e if v[2]==T]
            if v in index:
                crosses[index[v]].append(j)
            else:
                # Free terminals and seam contacts outside the reported prefix.
                assert v[0] in (0,w) or (v[1]==local.st.k and v[0]>=l)
        self.dest=np.array(sorted(crosses),dtype=int)
        self.groups=[]
        for r in range(max(map(len,crosses.values()),default=0)):
            ds=[i for i,v in enumerate(self.dest) if len(crosses[v])>r]
            self.groups.append((ds,[crosses[self.dest[i]][r] for i in ds]))
        self.R=len(self.dest)
        self.state=self.R+1
        self.raw_early=self.P+self.state
        self.count=dict(W=w,L=l,queries=local.z+self.K,early=self.P,late=l,total=self.K+1,
                        late_queries=self.D,residual_slots=self.R,raw_early=self.raw_early,
                        raw_late=self.D,raw_total=self.raw_early+self.D)
        assert self.P+l==self.K+1 and self.D*(T+1)==self.count['queries']

    def encode_past(self,early_shares,prior,mask):
        assert early_shares.shape[1]==self.P
        prefix,frame,residual=self.freeze(early_shares,prior,mask)
        return (send(prefix,self.P), send(np.column_stack((prefix,residual,frame)),self.raw_early),
                (frame,residual))

    def encode_final(self,state,inside,shares):
        assert inside.shape[1]==len(self.a_idx) and shares.shape[1]==self.L
        return (send(self.finish(*state,inside,shares),self.l),
                send(np.column_stack((inside,shares)),self.D))

    def compact(self,pre,post):
        return commit.stitch(self.K,self.past,self.p_idx,read(pre,self.P),read(post,self.l))

    def forwarded(self,pre,post):
        return self.receive_raw(read(pre,self.raw_early),read(post,self.D))

    def receiver(self,packet,down,shares):
        assert shares.shape[1]==self.K
        syndrome=packet[:,:self.K]^shares^down[:,:self.K]
        return packet[:,self.K]^down[:,-1]^self.seam.decode_batch(syndrome)[:,0]

class Experiment:
    def __init__(self,mem):
        self.mem=mem
        self.local={w:Local(mem,w) for w in widths}
        self.routes=[Route(mem,self.local[w],l) for w,l in pairs]

    def early(self,apast,spast):
        # Inputs include previous planes only, separated by width.
        tags={w:loc.earlier(apast[w]) for w,loc in self.local.items()}
        return [r.encode_past(spast[r.l],*tags[r.w]) for r in self.routes]

    def prefix(self,a,ap):
        old_a={w:a[:,:loc.z][:,loc.past] for w,loc in self.local.items()}
        old_s={r.l:ap[:,:r.K][:,r.past] for r in self.routes}
        return self.early(old_a,old_s)

    def evaluate(self,a,ap,b,bp,details=False):
        early=self.prefix(a,ap)
        # Per W the two local matchings are shared across L; no seam shares used yet.
        sides={w:pt.solve(loc.dec,a[:,:loc.z],b[:,:loc.z],loc.z) for w,loc in self.local.items()}
        rows=[]
        for r,(pre,control,state) in zip(self.routes,early,strict=True):
            up,down=sides[r.w]
            aps,bps=ap[:,:r.K],bp[:,:r.K]
            y0,pack=pt.close(up,down,aps,bps,r.seam,r.K)
            post,raw=r.encode_final(state,a[:,r.a_idx],aps[:,r.p_idx])
            rec=r.compact(pre,post)
            other=r.forwarded(control,raw)
            assert np.array_equal(rec,other)
            y=r.receiver(rec,down,bps)
            yraw=r.receiver(other,down,bps)
            assert np.array_equal(y,yraw)
            flags=(y0,y,yraw,np.any(rec!=read(pack,r.K+1),axis=1),np.any(state[1],axis=1))
            rows.append((flags,rec,pack) if details else flags)
        return rows if details else np.array(rows,dtype=np.uint8)
