"""Reconstruct A+ detector records, sparse graphs and reference packets. No timer."""
from pathlib import Path
import hashlib, json, sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D/'base'))
from model import Memory, pt, cfg, np, HASH, pairs
from protocol import Local, Route
from scipy.sparse import csc_matrix

def project(out,name,graph,labels):
    idx={v:i for i,v in enumerate(graph.vertices)}
    def matrix(rows):
        ri,ci=zip(*((v,j) for j,row in enumerate(rows) for v in row))
        a=csc_matrix((np.ones(len(ri),np.uint8),(ri,ci)),shape=(max(ri)+1,len(rows)))
        out[name+'_i'+kind]=a.indices
        out[name+'_p'+kind]=a.indptr
        out[name+'_n'+kind]=np.asarray(a.shape[0])
        return a
    kind='H'
    h=matrix([[idx[v] for v in e if v in idx] for e in graph.edges])
    kind='F'
    f=matrix(labels)
    return pt.pymatching.Matching.from_check_matrix(h,weights=1,faults_matrix=f,merge_strategy='keep-original')

def compact(out,name,graph,ports):
    ix={v:i for i,v in enumerate(ports)}
    return project(out,name,graph,[[ix[v] for v in e if v in ix]+([len(ports)] if e[0][0]==0 else []) for e in graph.edges])

def build(m,w,out):
    loc=Local(m,w)
    r=Route(m,loc,7)
    t=str(w)
    out[t+'_old']=np.flatnonzero(loc.past)
    out[t+'_final']=r.a_idx
    out[t+'_dest']=r.dest
    out['past'],out['post']=r.past,r.p_idx
    sm=m.strips[7]
    pmap={sm.ports[v]:k for k,v in enumerate(r.past)}
    slots={v:r.P+i for i,v in enumerate(r.dest)}
    tail={v:j for j,v in enumerate(loc.tail.vertices+r.ports)}
    # Project each selected match edge directly onto prefix, carry positions and frame.
    # Only retained cross-edges are relevant. Duplicate-edge choices are not changed.
    cross=set(loc.cross)
    labels=[]
    for e in loc.before.edges:
        lab=[pmap[v] for v in e if v in pmap]
        if e in cross:
            lab.extend(slots[tail[v]] for v in e if v in tail and tail[v] in slots)
        if e[0][0]==0:lab.append(r.raw_early-1)
        labels.append(lab)
    first=project(out,t+'pre',loc.before,labels)
    for (_,_,orig),(_,_,new) in zip(loc.before.decoder.edges(),first.edges(),strict=True):
        j,=orig['fault_ids']
        assert new['fault_ids']==set(labels[j])
    assert first.num_fault_ids==r.raw_early
    taildec=compact(out,t+'tail',loc.tail,r.ports)
    top,bot=[compact(out,t+name,loc.st.local[d],loc.st.ports) for name,d in [('top',1),('bot',-1)]]
    seam=compact(out,t+'seam',sm.local[0],[])
    print('Verified graph',r.count,flush=True)
    return loc,r,first,taildec,top,bot,seam

def main():
    conf=json.loads((D/'design.json').read_text())
    out={'circuit':np.asarray(HASH)}
    m=Memory()
    methods={w:build(m,w,out) for w in conf['Ws']}
    data={}
    def add(key,x):
        data.setdefault(key,[]).append(x.copy())
    for g,seed in enumerate(cfg['groups']):
        with np.load(D/'base'/'results'/f'paired_{g+1}.npz',allow_pickle=False) as z:
            known={k:z[k] for k in ('truth','compact','forwarded','single','changed')}
        for j,(a,ap,b,bp,y) in enumerate(m.sample(seed,3072)):
            sl=slice(j*1024,(j+1)*1024)
            assert np.array_equal(known['truth'][sl],y)
            ap=ap[:,:192]
            bp=bp[:,:192]
            for field,x in zip(('a','ap','b','bp','truth'),(a,ap,b,bp,y)):add(field,x)
            for w,(loc,r,first,last,top,bot,seam) in methods.items():
                old=np.ascontiguousarray(a[:,:loc.z][:,loc.past])
                prior,mask=loc.earlier(old)
                pre,ctrl,state=r.encode_past(ap[:,r.past],prior,mask)
                post,raw=r.encode_final(state,a[:,r.a_idx],ap[:,r.p_idx])
                pkt=r.compact(pre,post)
                assert np.array_equal(pkt,r.forwarded(ctrl,raw))
                early=first.decode_batch(old)
                early[:,:r.P]^=ap[:,r.past]
                assert np.array_equal(ctrl,np.packbits(early,axis=1,bitorder='little'))
                z=np.column_stack((a[:,r.a_idx],ap[:,r.p_idx]))
                z[:,r.dest]^=early[:,r.P:-1]
                compacted=last.decode_batch(np.ascontiguousarray(z[:,:-6]))
                compacted[:,:6]^=z[:,-6:]
                compacted[:,6]^=early[:,-1]
                assert np.array_equal(post,np.packbits(compacted,axis=1,bitorder='little'))
                up,dn=pt.solve([top,bot],a,b,loc.z)
                one,full=pt.close(up,dn,ap,bp,seam,r.K)
                win=r.receiver(pkt,dn,bp)
                idx=pairs.index((w,7))
                for k,xx in [('single',one),('compact',win),('forwarded',win),
                             ('changed',np.any(np.packbits(pkt,axis=1,bitorder='little')!=full,axis=1))]:
                    assert np.array_equal(known[k][idx,sl],xx),k
                for key,x in [('pre',pre),('extended',ctrl),('suffix',post),('raw',raw),('full',full),
                              ('pkt',pkt),('ref',one),('win',win)]:add(str(w)+'_'+key,x)
        print('Checked all packet bits and predictions for A+ group',g+1,flush=True)
    for k,v in data.items():
        out[k]=np.concatenate(v)
        assert len(out[k])==12288
    np.savez_compressed(D/'inputs.npz',**out)
    print('Inputs ready',hashlib.sha256((D/'inputs.npz').read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
