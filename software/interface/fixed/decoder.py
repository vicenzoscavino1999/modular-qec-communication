"""Both minimum-weight tie rules and the weighted closure."""
from pathlib import Path
import json, sys
import arrays as m
import geometric_rule as ext, baseline_rule as previous
D=C=Path(__file__).resolve().parent
sets=list(json.loads((D/'seeds.json').read_bytes()))
def datafile(part):
    assert part in sets
    return D/(part+'.npz')
import numpy as np
import pymatching
from scipy.sparse import csc_matrix

N,W=12000,288
if not __debug__: raise RuntimeError('Se requieren comprobaciones')

def tie_decoder():
    # Fuerza la paridad izquierda mediante el detector 192. Sólo el derecho es libre.
    c=pymatching.Matching()
    for j in range(192):
        x,t=divmod(j,16)
        if x==0:c.add_edge(192,j,weight=1)
        c.add_edge(j,193 if x==11 else j+16,weight=1)
        if t<15:c.add_edge(j,j+1,weight=1)
    c.set_boundary_nodes({193})
    dec=c._matching_graph.decode
    def fallback(hits):
        query=np.empty(len(hits)+1,np.uint64)
        query[:-1]=hits
        query[-1]=192
        d0=dec(hits)[1]
        d1=dec(query)[1]
        return np.array([2 if d0==d1 else int(d1<d0)],np.uint8),min(d0,d1)
    return fallback

def load(part,side):
    k='ab'[side]
    with np.load(C/'graphs.npz') as g:
        def mat(q,n):
            ix=g[k+q+'i'];p=g[k+q+'p']
            return csc_matrix((np.ones(len(ix),np.uint8),ix,p),shape=(n,len(p)-1))
        local=pymatching.Matching.from_check_matrix(mat('H',14400),weights=1,faults_matrix=mat('F',193),merge_strategy='keep-original')
        graph=g[k+'graph']
        mask=g[k+'map']
        nf=int(mask.max())
    with np.load(datafile(part)) as s:
        z=np.unpackbits(s[k+'z'],axis=2,bitorder='little')
        final=np.unpackbits(s[k+'f'],count=nf,axis=1,bitorder='little')
    assert z.shape==(N+W,31,472) and not z[:,:,471:].any()
    return (local._matching_graph.decode,tie_decoder(),m.closure()._matching_graph.decode), (np.pad(z,((0,0),(0,0),(0,8))),np.ascontiguousarray(np.pad(final,((0,0),(0,1)))),mask,graph)


def warm(fn,side):
    v=np.array([0,1,3],np.uint64)
    fn[0](v)
    fn[1](v)
    if side:fn[2](v)

def projection_data(part,side):
    fn,data=load(part,side)
    z,f,mask,g=m.split(data)
    return fn,(z[W:],f[W:],mask,g)

def central(part,revision=True):
    # Repetición sin cronometrar. Una sola copia, primero A y luego B.
    slots,trace,ch=m.raw(N)
    for side in (0,1):
        fns,(z,f,mask,g)=projection_data(part,side)
        warm(fns,side)
        engine=ext if revision else previous
        engine.race(N,side,0,1000,1,31000,f.shape[1]-1,0,*fns,
                 (z,f,mask,g,slots,trace[side],ch[side],np.arange(N,dtype=np.int32)))
    assert np.array_equal(ch[0,:,:25],slots[:,4:29])
    return trace,ch


if __name__=='__main__':
    import fast_rule
    for name in sys.argv[1:] or sets:
        with np.load(D/('decisions_'+name+'.npz')) as saved:
            for engine,channel in [(previous,'base'),(ext,'checks'),(fast_rule,'checks')]:
                ext=engine
                trace,ch=central(name)
                assert np.array_equal(trace[:,:,10],saved['cost'])
                assert np.array_equal(ch,saved[channel]), (name,engine.__name__)
        print('PASS packets, costs and decisions', name,flush=True)
