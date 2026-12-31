"""Regenerate CPU latency statistics from stored per-shot times, without downloads."""
from pathlib import Path
import csv,sys,json,argparse
sys.dont_write_bytecode = True
if not __debug__: raise RuntimeError('Run without -O')
from latency import tr, ex, np, SEED, sha, METHODS, LATIN, K, G, WARM, design, full_order, HERE

def intervals(delta, rng):
    # Paired percentile intervals. Resample the 50 file strata as whole blocks.
    z = delta.reshape(G,K,2)
    bootstrap = []
    for _ in range(20):
        ix = rng.integers(0,G,size=(250,G))
        sample = z[ix].reshape(250,K*G,2)
        bootstrap.append(np.median(sample,axis=1))
    return np.percentile(np.vstack(bootstrap),[2.5,97.5],axis=0)

def micro(v):
    return round(float(v)/1000,4)

def summarize(path):
    ex.frozen()
    assert sha(ex.HERE/'selection.json')==tr.SELECTION
    with np.load(path,allow_pickle=False) as data:
        pairs = [tuple(p) for p in json.loads(str(data['pairs']))]
        info = json.loads(str(data['meta']))
        assert sha(HERE/'latency.py')=='fbf297a5b9465d1f4c6c8af625dac1d02ba8da43f78a715e95dfcbb15e483680'
        assert info['timing_sha256']==('9a3ecb16a7f82f393ce7dd12038625ee65ed856f13ab0b11fd2d202b19865918' if path.name=='timings.npz' else sha(HERE/'latency.py'))
        assert sha(Path(tr.__file__))=='bc67dfc2bda982dac3c468cfef6ab8da1e46e3465527d68c8dd2e08d60399a10'
        assert info['protocol_sha256']==('0991c4b27d4c5dfa6d18bb43d4d0ac52e94b01989a65d19867d4db469c2a5dac' if path.name=='timings.npz' else sha(Path(tr.__file__)))
        assert info['methods']==METHODS and info['seed']==SEED and info['warm']==WARM
        assert pairs==full_order()
        times,ids,orders,pred = (data[n] for n in ('times','ids','orders','expected'))
    assert times.shape==(28,G*K,4,4) and np.all(times[:,:,:,:3]>0)
    assert np.all(times[:,:,:2,3]==-1) and np.all(times[:,:,2:,3]>0)
    assert np.all(times[:,:,2:,3]<times[:,:,2:,1])
    rows=[]
    for i,(b,T) in enumerate(pairs):
        warm,j,o = design(b,T)
        assert np.array_equal(j,ids[i]) and np.array_equal(o,orders[i])
        assert len(set(j))==K*G and not set(warm).intersection(j)
        assert np.all(np.bincount(j//1000)==K)
        with np.load(ex.name(b,T),allow_pickle=False) as prior:
            assert np.array_equal(prior['decision'][1,j],pred[i])
        a=times[i]
        post=a[:,:,1]+a[:,:,2]
        alltime=a[:,:,0]+post
        diffs=post[:,1::2]-post[:,::2]
        ci=intervals(diffs,np.random.default_rng([SEED,T,ord(b),111]))
        pos=LATIN[o].argsort(axis=1)
        for ix,mode in enumerate(('literal','prepared')):
            k=2*ix
            first=pos[:,k+1]<pos[:,k]
            assert first.sum()==K*G//2
            r=dict(basis=b,T=T,role='anchor' if T==10 else 'comparison',mode=mode,N=G*K,
                   old_late_bits=57 if b=='X' else 54,new_late_bits=12,
                   old_total_bits=10*T,new_total_bits=10*T+79)
            for label,values in [('early',a[:,:,0]),('window_join',a[:,:,1]),('common',a[:,:,2]),
                                 ('post',post),('total',alltime),('sender',a[:,:,3]),('after_send',post-a[:,:,3])]:
                skip=mode=='literal' and label in ('sender','after_send')
                for q,jj in [('old',k),('new',k+1)]:
                    vals=np.percentile(values[:,jj],[50,95])
                    for p,v in zip((50,95),vals):
                        r[f'{q}_{label}_p{p}_us']='' if skip else micro(v)
                r[f'delta_{label}_med_us']='' if skip else micro(np.median(values[:,k+1]-values[:,k]))
            r.update(post_lo95_us=micro(ci[0,ix]),post_hi95_us=micro(ci[1,ix]),
                     post_old_first_us=micro(np.median(diffs[~first,ix])),
                     post_new_first_us=micro(np.median(diffs[first,ix])))
            rows.append(r)
    return sorted(rows,key=lambda r:(r['T'],r['basis'],r['mode']))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',nargs='?',default='timings.npz')
    name=p.parse_args().input
    assert Path(name).name==name and name.endswith('.npz')
    src=HERE/name
    rows=summarize(src)
    with src.with_suffix('.csv').open('w',encoding='utf-8',newline='') as dest:
        out=csv.DictWriter(dest,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    for mode in ['literal','prepared']:
        sel=[r for r in rows if r['role']=='comparison' and r['mode']==mode]
        print(mode,len(sel),sum(r['N'] for r in sel),'paired records')
        for name in ('delta_early_med_us','delta_post_med_us','delta_total_med_us','delta_sender_med_us'):
            values=[r[name] for r in sel if r[name]!='']
            if values: print(name,min(values),np.median(values),max(values))
        print('Paired post-readout intervals containing 0:',
              sum(r['post_lo95_us']<=0<=r['post_hi95_us'] for r in sel))
    print('Verified',len(rows),'rows including T=10.')
if __name__=='__main__':
    main()
