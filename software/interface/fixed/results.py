"""Paired frame risks and the first usable result in a four-process CPU replay."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import binomtest

D=Path(__file__).resolve().parent
sets=list(json.loads((D/'seeds.json').read_bytes()))
if not __debug__:raise RuntimeError('Run without -O')

def decisions():
    rows=[]
    for name in sets:
        with np.load(D/f'decisions_{name}.npz',allow_pickle=False) as d:
            y=d['truth']
            assert y.shape==(12000,) and set(y)=={0,1}
            for key in ('checks','base'):
                assert d[key].shape==(2,12000,26)
                assert not (d[key][:,:,24]&254).any()  # 24 bytes and a single bit
            rows.append(np.stack([d[k][1,:,25]!=y for k in ('base','checks')]+[d['global_dem']!=y]))
    a=np.stack(rows)
    for label,x,exact in [('development',a[:6],[2,0,0]),('confirmation',a[6:],[2,2,0])]:
        old,new,glob=x.transpose(1,0,2).reshape(3,-1)
        assert [old.sum(),new.sum(),glob.sum()]==exact and len(old)==72000
        print(label, 'reference, geometric tie rule, global',exact)
        if label=='confirmation':
            fixed,added=(old&~new).sum(),(new&~old).sum()
            p=binomtest(fixed,fixed+added).pvalue if fixed+added else 1.
            assert fixed==added==0 and p==1
            for c in (old.sum(),new.sum(),fixed,added):
                lo,hi=binomtest(c,len(old)).proportion_ci(confidence_level=.998,method='exact')
                print('99.8% interval in percent',int(c),100*lo,100*hi)
    return a[:,1]

def delivery(mode,wrong,verbose=True):
    with np.load(D/(mode+'.npz'),allow_pickle=False) as data:
        times=data['times_ns'].astype(np.int64)
        seq=data['sequences']
        fallback=data['fallback']
    assert fallback.shape==(12,2,12000) and fallback.sum()==60
    assert times.shape==(7,72,12000)
    offered,arrived,ns=times[:3]
    assert np.array_equal(arrived,np.maximum.accumulate(offered+(31000-232)*np.arange(12000),axis=1)+232-(31000-232)*np.arange(12000))
    assert np.all(ns>=arrived) and (times[3:]>=0).all()
    busy=times[3:].mean(axis=2).max(axis=0)
    rel=np.arange(12000)*31000
    ordered=np.maximum.accumulate(ns+rel,axis=1)-rel
    waits=np.stack((ns,ordered))
    on_time=(waits<=31000).sum(axis=2)
    p99=np.percentile(waits,99,axis=2)
    ok=(on_time>=11880)&(p99<=31000)&(np.median(waits[:,:,-100:],axis=2)<=31000)&(busy<31000)
    timely=0
    assert seq.shape==(72,6)
    for j,name in enumerate(sets):
        used=set()
        for r in range(6*j,6*j+6):
            assert name==seq[r,0]
            used.add(tuple(map(int,seq[r,1:])))
            ix=np.random.default_rng([301220261915,1000,31,int(seq[r,-1])]).permutation(12000)
            timely+=int(np.sum((ns[r]<=31000)&~wrong[j,ix]))
        assert used=={cores+(rep,) for rep in range(3) for cores in [(4,6,8,10),(6,4,10,8)]}
    counts=ok.sum(axis=1)
    q=np.percentile(ns,[50,99,100])/1000
    if verbose:print(mode, 'series by release rule',counts,'timely, correct and timely',on_time[0].sum(),timely, 'p50/99/max us',q,'worst p99 us',p99.max(axis=1)/1000)
    expected={'initial':(71,861057,861050,4.9,12.,1783.,92.968),'optimized':(72,861043,861036,4.8,12.1,972.3,20.001)}
    assert np.allclose([counts[0],on_time[0].sum(),timely,*q,p99[0].max()/1000],expected[mode],atol=.00001,rtol=0)
    if mode=='optimized':
        assert list(counts)==[72,69] and list((on_time>=11880).sum(axis=1))==[72,69]
        assert abs(p99[1].max()/1000-67.682)<1e-6
    return 100.*on_time.T/12000

if __name__=='__main__':
    wrong=decisions()
    for name in ('initial','optimized'):delivery(name,wrong)
