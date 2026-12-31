"""Paired circular moving-block bootstrap, shared by all communication budgets."""

import numpy as np

REPS=2000

class Blocks:
    def __init__(self,lengths,seed,reps=REPS):
        self.n=sum(lengths);self.reps=reps
        gen=np.random.default_rng(seed);starts=[];ends=[];self.w=np.empty((reps,self.n),np.uint8)
        off=0
        for n in lengths:
            size=min(n,1000);lens=[size]*(n//size)+([n%size] if n%size else [])
            a=gen.integers(0,n,(reps,len(lens)));stop=a+np.array(lens)
            rows=np.arange(reps)[:,None];delta=np.zeros((reps,n+1),np.int16)
            np.add.at(delta,(rows,a),1);np.add.at(delta,(rows,stop%n),-1)
            delta[:,0]+=(stop>=n).sum(axis=1).astype(np.int16)
            mult=np.cumsum(delta[:,:n],axis=1,dtype=np.int16)
            assert mult.min()>=0 and mult.max()<256 and np.all(mult.sum(axis=1)==n)
            self.w[:,off:off+n]=mult
            starts.extend([a+off,np.full_like(a,off)]);ends.extend([np.minimum(stop,n)+off,np.maximum(stop-n,0)+off])
            off+=n
        self.starts=np.column_stack(starts);self.ends=np.column_stack(ends)
    def total(self,z,shot):
        v=np.bincount(shot,weights=z,minlength=self.n)
        c=np.r_[0.,np.cumsum(v)]
        return (c[self.ends]-c[self.starts]).sum(axis=1)

def analyze(error,score,tie,shot,blocks,k):
    """Joint block MAP errors; the same prediction/accepted subset is evaluated for every logical bit."""
    error=np.asarray(error,dtype=np.int64);n=len(error);keep=(9*n+9)//10
    order=np.lexsort((tie,-score));chosen=order[:keep];mark=np.zeros(n,bool);mark[chosen]=True
    bit=((error[:,None]>>np.arange(k))&1).astype(np.uint8)
    outcomes=np.column_stack((error!=0,bit))
    # All multiset bootstraps preserve the number of shots per preparation and chains per shot.
    actual=blocks.total(mark,shot);needs=keep-actual
    span=max(32,int(np.max(np.abs(needs)))*2+10)
    while True:
        lo=max(0,keep-span);hi=min(n,keep+span);ids=order[lo:hi]
        W=blocks.w[:,shot[ids]]
        target=needs+W[:,:keep-lo].sum(axis=1)
        if np.all((target>=0)&(target<=W.sum(axis=1))):break
        span*=2
    raw100=[];raw90=[]
    for v in outcomes.T:
        raw100.append(blocks.total(v,shot))
        raw90.append(blocks.total(v*mark,shot))
    b100=np.array(raw100).T;b90=np.array(raw90).T
    # Add/subtract only the fluctuating ranks around the sample cutoff. Split the last duplicate exactly.
    for start in range(0,blocks.reps,64):
        part=W[start:start+64];cum=np.cumsum(part,axis=1,dtype=np.int32)
        mass=np.minimum(part,np.maximum(0,target[start:start+len(part),None]-(cum-part))).astype(np.int16)
        mass[:,:keep-lo]-=part[:,:keep-lo]
        for j,v in enumerate(outcomes.T):b90[start:start+len(part),j]+=mass@v[ids].astype(np.int32)
    ds={100:b100/n,90:b90/keep};reports={}
    for a,sel in ((100,np.arange(n)),(90,chosen)):
        z=outcomes[sel].sum(axis=0).astype(int);tot=len(sel);arr=ds[a];bounds=np.quantile(arr,[.025,.975],axis=0).T
        reports[str(a)]=dict(n=tot,coverage=tot/n,block_errors=int(z[0]),risk=z[0]/tot,ci95=bounds[0].tolist(),
            per_logical_errors=z[1:].tolist(),per_logical_risks=(z[1:]/tot).tolist(),per_logical_ci95=bounds[1:].tolist(),
            mean_logical_risk=float(z[1:].sum()/(tot*k)),mean_logical_ci95=np.quantile(arr[:,1:].mean(axis=1),[.025,.975]).tolist())
    return reports,ds

def compare(left,right,a,b):
    x,xd=left;y,yd=right
    diff=xd[a]-yd[b]
    return dict(block=x[str(a)]['risk']-y[str(b)]['risk'],ci95=np.quantile(diff[:,0],[.025,.975]).tolist(),
        mean_logical=x[str(a)]['mean_logical_risk']-y[str(b)]['mean_logical_risk'],
        mean_logical_ci95=np.quantile(diff[:,1:].mean(axis=1),[.025,.975]).tolist())

def unit():
    g=np.random.default_rng(120);bb=Blocks([1023,250],901,12)
    shot=np.repeat(np.arange(1273),2);n=len(shot);v=g.integers(4,size=n);sc=g.integers(7,size=n);tie=g.permutation(n)
    r,ds=analyze(v,sc,tie,shot,bb,2)
    for j,m in enumerate(bb.w):
        ids=np.repeat(np.arange(n),m[shot]);ix=ids[np.lexsort((tie[ids],-sc[ids]))][:(9*n+9)//10]
        np.testing.assert_allclose(ds[90][j],[(v[ix]!=0).mean(),(v[ix]&1).mean(),((v[ix]>>1)&1).mean()])
