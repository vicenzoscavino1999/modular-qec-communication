"""Geometric diagnostic on the same samples, without using the logical label.
Check a sufficient condition for agreement. Trace actual changed decisions across the strip."""
from compare import D,Memory,pt,T,N,cfg,np,kcount,zcount,read,Local,Route,shares
import json,argparse
from collections import Counter
from model import core
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from scipy.sparse import csc_matrix

def parity_decoder(seam):
    index={p:i for i,p in enumerate(seam.vertices)}
    m=len(index)
    # Constrain the total parity of left incidences by merging the left terminals.
    a=[];b=[]
    for j,e in enumerate(seam.edges):
        for v in e:
            if v in index or v[0]==0:
                a.append(index.get(v,m));b.append(j)
    H=csc_matrix((np.ones(len(a),np.uint8),(a,b)),shape=(m+1,len(seam.edges)))
    return pt.pymatching.Matching.from_check_matrix(H,weights=1,merge_strategy='keep-original')

def cost(dec,x):
    z,w=dec.decode_batch(x,return_weights=True)
    assert np.equal(w,np.rint(w)).all()
    return w.astype(int)

@lru_cache(None)
def labels(match,ports):
    # Preserve the short-output tie breaking of tail/port decoding.
    return core.CutChannels(match,ports,match.edges)

def selected(match,ports,odd):
    req=np.array([[v in odd for v in match.vertices]],np.uint8)
    selected_bits=labels(match,tuple(ports)).decode_batch(req)[0]
    rec={match.edges[i] for i in np.flatnonzero(selected_bits[len(ports)+1:])}
    bd=pt.c.boundary(rec)
    assert [v in bd for v in match.vertices]==req[0].tolist()
    assert [v in bd for v in ports]+[pt.c.left(rec)]==selected_bits[:len(ports)+1].tolist()
    plain=match.solve(odd)
    assert len(plain)==len(rec)
    return rec,plain

def cut_path(st,loc,v,s,sd,L,diff,g0,g1,agg):
    odd={loc.before.vertices[j] for j in np.flatnonzero(v[loc.past])}
    odd|={loc.tail.vertices[j] for j in np.flatnonzero(v[~loc.past])}
    single=st.local[1].solve(odd)
    pre=loc.before.solve(odd)
    post,alt=selected(loc.tail,[p for p in s.vertices if p[2]==T],odd ^ pt.c.boundary(pre))
    if alt!=post:
        agg['different_tied_tail_chains']+=1
        print('Equal weight, different tail choices',loc.w,sorted(post^alt),flush=True)
    dc=single^pre^post
    boundary=pt.c.boundary(dc)
    assert [int(p in boundary) for p in s.vertices]+[pt.c.left(dc)]==diff.tolist()
    s0,s1=[selected(s,[],{s.vertices[j] for j in np.flatnonzero(d)})[0] for d in sd]
    assert [pt.c.left(s0),pt.c.left(s1)]==[g0,g1]
    total=dc^s0^s1
    assert all(x==0 or x>=L for x,y,t in pt.c.boundary(total))
    assert all(sum(1 for u,v in total if u[0]<=i<v[0])%2==1 for i in range(L))
    # Check an actual connected crossing, not just a count.
    g={}
    for u,v in total:
        g.setdefault(u,[]).append(v)
        g.setdefault(v,[]).append(u)
    seen={v for v in g if v[0]==0}
    stack=list(seen)
    while stack:
        for u in g[stack.pop()]:
            if u not in seen:seen.add(u);stack.append(u)
    assert any(v[0]>=L for v in seen)

def group(seeds):
    m=Memory()
    paths=[]
    for w,l in cfg['windows']:
        loc=Local(m,w)
        paths.append((loc,Route(m,loc,l)))
    s=m.strips[7].local[0]
    dec=parity_decoder(s)
    # Empty syndrome with odd left incidence has minimum weight exactly 7.
    test=np.zeros((2,193),np.uint8);test[1,-1]=1
    assert np.array_equal(cost(dec,test),[0,7])
    saved=np.unpackbits(np.frombuffer((D/'decisions.bin').read_bytes(),np.uint8),bitorder='little').reshape(4,-1,5)
    agg=[Counter(),Counter()]
    for seed in seeds:
        targets=saved[cfg['seeds'].index(seed)]
        start=0
        for a,ap,b,bp in shares(m,seed):
            for i,(loc,r) in enumerate(paths):
                ac,bc=a[:,:loc.z],b[:,:loc.z]
                aps,bps=ap[:,:r.K],bp[:,:r.K]
                top,bottom=pt.solve(loc.dec,ac,bc,loc.z)
                single,p=pt.close(top,bottom,aps,bps,r.seam,r.K)
                p=read(p,193)
                q,mk=loc.earlier(ac[:,loc.past])
                pre,_,state=r.encode_past(aps[:,r.past],q,mk)
                post,_=r.encode_final(state,ac[:,r.a_idx],aps[:,r.p_idx])
                w=r.compact(pre,post)
                win=r.receiver(w,bottom,bps)
                assert np.array_equal(targets[start:start+len(a),1+2*i:3+2*i],np.column_stack((win,single)))
                ids=np.flatnonzero(np.any(w!=p,axis=1))
                agg[i]['blocks']+=len(a)
                agg[i]['changed_packets']+=len(ids)
                assert np.all(np.any(w!=p,axis=1) | (win==single))
                if not len(ids):continue
                diff=(p^w)[ids]
                z=p[ids,:-1]^bps[ids]^bottom[ids,:r.K]
                z1=z^diff[:,:-1]
                parity=single[ids]^p[ids,-1]^bottom[ids,-1]
                parity1=win[ids]^w[ids,-1]^bottom[ids,-1]
                gap=cost(dec,np.column_stack((z,1-parity)))-cost(dec,np.column_stack((z,parity)))
                gap1=cost(dec,np.column_stack((z1,1-parity1)))-cost(dec,np.column_stack((z1,parity1)))
                assert (gap>=0).all() and (gap1>=0).all()
                repair=cost(dec,diff)
                flip=win[ids]!=single[ids]
                stable=gap>2*repair
                stable2=(gap+gap1)>2*repair
                assert not ((stable|stable2)&flip).any()
                for key,what in [('certified_by_first_gap',stable),('certified_by_gap_sum',stable2),
                                 ('actual_flips',flip),('flips_with_tie',flip&((gap==0)|(gap1==0))),
                                 ('packet_changes_frame_only',~np.any(diff[:,:-1],axis=1))]:
                    agg[i][key]+=int(what.sum())
                for j in np.flatnonzero(flip):
                    cut_path(m.strips[loc.w],loc,ac[ids[j]],s,[z[j],z1[j]],7,diff[j],parity[j],parity1[j],agg[i])
            start+=len(a)
        assert start==len(targets)
        print('Checked geometry',seed,flush=True)
    return agg

def main(workers):
    seeds=cfg['seeds']
    if workers==1:res=group(seeds)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(group,seeds[i::workers]) for i in range(workers)]
            res=[sum(cols,Counter()) for cols in zip(*(j.result() for j in jobs),strict=True)]
    text=json.dumps([dict(W=w,L=l,**{s:c[s] for s in sorted(c)}) for (w,l),c in zip(cfg['windows'],res,strict=True)],indent=2)+'\n'
    print(text)
    out=D/'geometry.json'
    if out.exists():assert out.read_text()==text
    else:out.write_bytes(text.encode('ascii'))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,choices=(1,2,4),default=2)
    main(p.parse_args().workers)
