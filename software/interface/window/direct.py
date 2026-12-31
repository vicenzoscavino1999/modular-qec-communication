"""Independent projection check. Label cut endpoints directly, solve at W, then restrict to L.
Uses the same Stim circuit, sampler and MWPM library. Compute the result independently of the window packet encoder.
"""
from model import ROOT, Memory, cfg, pairs, widths, pt, np, T, kcount, zcount
from concurrent.futures import ProcessPoolExecutor
import argparse, time, hashlib, json

class Direct:
    def __init__(self,mem,w):
        st=mem.strips[w]
        a=st.local[1]
        self.old=np.array([v[2]<T for v in a.vertices])
        before=pt.c.Match(a.edges,{v for v in a.vertices if v[2]<T})
        final=pt.c.Match([e for e in a.edges if all(v[2]==T for v in e)],
                          {v for v in a.vertices if v[2]==T})
        pi={v:i for i,v in enumerate(st.ports)}
        self.k=kcount(w)
        fi={v:i+self.k+1 for i,v in enumerate(final.vertices)}
        labels=[]
        for e in before.edges:
            row=[pi[v] for v in e if v in pi]+[fi[v] for v in e if v in fi]
            if min(v[0] for v in e)==0:row.append(self.k)
            labels.append(row)
        self.first=pt.sim.matrices(before.edges,before.vertices,labels,1)
        self.last=pt.sim.compact_local(final,[v for v in st.ports if v[2]==T])
        self.cur=np.flatnonzero([v[2]==T for v in st.ports])
        assert self.first.num_fault_ids==len(fi)+self.k+1

    def process(self,a):
        tags=self.first.decode_batch(np.ascontiguousarray(a[:,self.old]))
        edge_state=tags[:,self.k+1:]
        last=self.last.decode_batch(np.ascontiguousarray(a[:,~self.old]^edge_state))
        answer=tags[:,:self.k+1].copy()
        answer[:,self.cur]^=last[:,:-1]
        answer[:,-1]^=last[:,-1]
        return answer

def check(indices):
    start=time.perf_counter()
    mem=Memory()
    dec={w:Direct(mem,w) for w in widths}
    for i in indices:
        file=ROOT/'results'/f'paired_{i+1}.npz'
        with np.load(file,allow_pickle=False) as d:
            content={f:d[f] for f in d.files}
        j=0
        for a,ap,b,bp,y in mem.sample(cfg['groups'][i],cfg['blocks_per_group'],cfg['batch']):
            sl=slice(j,j+len(y))
            assert np.array_equal(y,content['truth'][sl])
            loc={w:pt.solve(mem.decs[w],a,b,zcount(w)) for w in widths}
            up={w:dec[w].process(a[:,:zcount(w)]) for w in widths}
            for q,(w,l) in enumerate(pairs):
                seam=mem.decs[l][2]
                ref,pkt=pt.close(*loc[w],ap,bp,seam,kcount(l))
                value,late=pt.close(up[w],loc[w][1],ap,bp,seam,kcount(l))
                assert np.array_equal(ref,content['single'][q,sl])
                assert np.array_equal(value,content['compact'][q,sl])
                assert np.array_equal(value,content['forwarded'][q,sl])
                assert np.array_equal(np.any(pkt!=late,axis=1),content['changed'][q,sl])
            j+=len(y)
            if j%49152==0:print('Replay',i+1,j,int(time.perf_counter()-start),flush=True)
        assert j==cfg['blocks_per_group']
        print('PASS group',i+1,j,'x',len(pairs),'records',int(time.perf_counter()-start),flush=True)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--groups',nargs='+',type=int,choices=[1,2,3,4],default=[1,2,3,4])
    cli.add_argument('--workers',type=int,choices=[1,2],default=2)
    args=cli.parse_args()
    groups=[i-1 for i in args.groups]
    n=min(args.workers,len(groups))
    with ProcessPoolExecutor(max_workers=n) as pool:
        jobs=[pool.submit(check,groups[j::n]) for j in range(n)]
        for item in jobs:item.result()
