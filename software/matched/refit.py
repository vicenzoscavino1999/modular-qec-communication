"""Paired bootstrap with refitting on training blocks and a new 90% quota on test blocks."""
from concurrent.futures import ProcessPoolExecutor
from confidence import K,C,S,H,load_cell,features,np,expit,order,logistic,INTERVALS

def dist(x):
    return np.quantile(x,[.025,.975]).tolist()

NREP=2000
def setup(name):
    global d,n,nt,x,v,y,yt,tie,t0,rank,err,train_blocks,test_blocks,sels
    d,_=load_cell(name)
    n=K[name][2];nt=n*2//5
    a=(d['qa']+.5)*16/(1<<K[name][1])
    xx=features(d['g_Hard'],a)
    x=xx[:nt];v=xx[nt:]
    y=(d['y'][:nt]!=d['p_Hard'][:nt]).astype(float)
    yt=d['y'][nt:]
    tie=d['tie'][nt:]
    t0=logistic(x,y)
    z=d['p_Hard'][nt:];sp=d['p_S2-sparse'][nt:]
    g=d['g_Hard'][nt:];sg=d['g_S2-sparse'][nt:]
    scores={H:g,S:sg,'Signed':np.where(z==sp,sg,-sg),C:-(v@t0)}
    rank={k:order(score,tie) for k,score in scores.items()}
    err={k:(yt!=(sp if k==S else z)).astype(np.int64) for k in scores}
    # Resample evaluation and training blocks independently, in this order.
    rng=np.random.default_rng([32020261,int(d['seed'])+101,7])
    bt=(n-nt)//1000;bc=nt//1000
    test_blocks=rng.multinomial(bt,np.full(bt,1/bt),size=NREP)
    train_blocks=rng.multinomial(bc,np.full(bc,1/bc),size=NREP)
    sels={k:rank[k]//1000 for k in rank}
def fit_coef(w):
    t=t0.copy()
    penalty=np.ones(x.shape[1]);penalty[0]=0
    for i in range(20):
        p=expit(x@t)
        grad=x.T@(w*(p-y))+penalty*t
        if np.max(np.abs(grad))<1e-6: return t
        h=(x.T*(w*p*(1-p)))@x+np.diag(penalty)
        t-=np.linalg.solve(h,grad)
    raise ArithmeticError('Refit did not converge')
def replicate(j):
    coef=fit_coef(np.repeat(train_blocks[j],1000))
    idx=order(-(v@coef),tie)
    b=test_blocks[j]
    def risk(m,recalc=False):
        ii=idx if recalc else rank[m]
        mult=b[ii//1000 if recalc else sels[m]]
        quota=(n-nt)*9//10
        cumulative=np.cumsum(mult)
        last=np.searchsorted(cumulative,quota)
        e=err[m][ii[:last+1]]
        return int(mult[:last+1]@e-(cumulative[last]-quota)*e[-1])
    return risk(C,True),risk(H),risk(S),risk('Signed'),risk(C)

def run(workers=4):
    if not 1 <= workers <= 8:
        raise ValueError("Choose 1 to 8 workers")
    assert NREP==INTERVALS['replicates']
    for name in K:
        quota=K[name][2]*3//5*9//10
        print("Refits:",name,NREP,flush=True)
        with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(name,)) as pool:
            draws=np.array(list(pool.map(replicate,range(NREP),chunksize=20)))/quota
        fit,h,sp,sgn,fixed=draws.T
        z=INTERVALS['cells'][name]
        np.testing.assert_allclose(dist(fit),z['refit_risk_ci95'],atol=1e-12,rtol=0)
        for a,b,v,w in [(C,H,fit,h),(S,C,sp,fit),('Signed',C,sgn,fit),(S,'Signed',sp,sgn)]:
            ref=z['primary_and_controls'][a+' minus '+b]
            for label,probs in [('ci95',[.025,.975]),('ci975',[.0125,.9875])]:
                limits=np.quantile(v-w,probs)
                np.testing.assert_allclose(limits,ref[label],atol=1e-12,rtol=0)
                if a in (C,S) and b in (H,C):
                    print(name,a,b,label,100*limits,flush=True)
    print('PASS paired refits, both cohorts and both interval levels')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=4)
    run(p.parse_args().workers)
