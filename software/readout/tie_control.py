"""Check instrumentation at n=7, with an independent all-edge reconstruction of disputed cases."""
from experiment import *
def run():
    o=Memory(7);n=o.n
    tapes=o.tapes(seed(n))
    full=marked(o.full.local[1],o.full.ports,o.cut)
    pre=marked(o.before,o.full.ports,o.cut)
    affected=[]
    counts=Counter()
    saved=np.load(DATA/'07.npz')
    for j in range(0,100000,BATCH):
        sz=min(100000-j,BATCH)
        a,ap,b,bp,_,truth,_,_=o.shots(tapes,sz)
        places=[]
        for label,matcher,observed,group,wide in [('past',o.before,np.ascontiguousarray(a[:,o.old]),o.early,pre),
            ('full',o.full.local[1],np.ascontiguousarray(a),o.final,full)]:
            u=group.decode_batch(observed)
            q,weights=wide.decode_batch(observed,return_weights=True)
            ref,wref=pt.sim.compact_local(matcher,o.full.ports).decode_batch(observed,return_weights=True) if j==0 else (
                group.plain.decode_batch(observed,return_weights=True))
            if q.shape[1]<u.shape[1]:q=np.pad(q,((0,0),(0,u.shape[1]-q.shape[1])))
            assert np.array_equal(wref,weights) and np.array_equal(ref,u[:,:o.K+1])
            different=np.flatnonzero(np.any(q!=u,axis=1))
            count=int(np.count_nonzero(np.any(q[:,:o.K+1]!=ref,axis=1)))
            counts[label+'_packet']+=count
            counts[label+'_cut']+=int(np.count_nonzero(np.any(q[:,o.K+1:]!=u[:,o.K+1:],axis=1)))
            places.append((different,observed,u,q,weights))
            if label=='full':
                dn=o.bottom.decode_batch(np.ascontiguousarray(b))
                y,_=pt.close(ref,dn,ap,bp,o.seam,o.K)
                yalt,_=pt.close(q[:,:o.K+1],dn,ap,bp,o.seam,o.K)
                assert np.array_equal(y,saved['original'][j:j+sz])
                counts['frame_change']+=int(np.count_nonzero(y^yalt))
                counts['original_errors']+=int(np.count_nonzero(y^truth))
                counts['wide_errors']+=int(np.count_nonzero(yalt^truth))
        for lab,(idx,obs,u,q,weights),mt in zip(['past','full'],places,[o.before,o.full.local[1]],strict=True):
            for i in idx:
                affected.append((lab,j+int(i),obs[i],u[i],q[i],int(weights[i])))
    for lab,mt in [('past',o.before),('full',o.full.local[1])]:
        rows=[row for row in affected if row[0]==lab]
        if not rows:continue
        obs=np.stack([row[2] for row in rows])
        extra=CutChannels(mt,o.full.ports,mt.edges).decode_batch(obs)
        baseline=mt.decoder.decode_batch(obs)
        for k,(_,j,syn,u,q,w) in enumerate(rows):
            S={mt.vertices[i] for i in np.flatnonzero(syn)}
            for bits,t in [(extra[k,o.K+1:],u),(baseline[k],q)]:
                chain={mt.edges[i] for i in np.flatnonzero(bits)}
                assert len(chain)==w and pt.c.boundary(chain)&set(mt.vertices)==S
                labels=[v in pt.c.boundary(chain) for v in o.full.ports]+[pt.c.left(chain)]+[e in chain for e in o.cut]
                assert np.array_equal(labels,t)
    result={'n':7,'shots':100000,'seed':seed(7),'counts':dict(counts),'indices_zero_based':[[lab,j,w] for lab,j,_,_,_,w in affected]}
    (DATA/'labels_07.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)

if __name__=='__main__':run()
