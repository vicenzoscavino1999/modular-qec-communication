"""Paired block inference and deterministic sensitivity checks. No raw input required."""
import csv,json,sys
from datetime import datetime
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from extend import np,HERE,OLD,sha,TEST,LOCK,CANDIDATES,TOL,data_path,name,frozen
N=50_000
B=200_000
WINDOWS=(4,*CANDIDATES)
OLD_RESULTS={(r['basis'],int(r['T'])):r for r in csv.DictReader((OLD/'results.csv').open()) if r['h']=='4'}
PROBS=[.025,.975,.01/52,1-.01/52,.01/104,1-.01/104]
def verdict(lo,hi,spread):
    if not spread:return 'undetermined'
    return 'supported' if hi<=TOL else ('contradicted' if lo>TOL else 'undetermined')

def replay(events,seed):
    counts=events.reshape(50,1000,-1).sum(axis=1)
    rng=np.random.default_rng([seed,1000])
    draws=np.empty((B,counts.shape[1]),np.int32)
    for i in range(0,B,5000):
        draws[i:i+5000]=rng.multinomial(50,np.full(50,1/50),size=5000) @ counts
    return np.quantile(draws,PROBS,axis=0,method="inverted_cdf")/N, np.ptp(counts,axis=0)

def convolution(flags,size):
    blocks=flags.reshape(-1,size).sum(axis=1)
    n=len(blocks)
    probs=np.bincount(blocks)/n
    p=np.array([1.])
    for _ in range(n):p=np.convolve(p,probs)
    assert abs(p.sum()-1)<1e-10 and abs(p@np.arange(len(p))-flags.sum())<1e-7
    return np.searchsorted(np.cumsum(p),PROBS)/N, np.ptp(blocks)

def cell(args):
    b,t=args
    pick=frozen()
    old=data_path(b,t)
    with np.load(old,allow_pickle=False) as z:
        m=json.loads(str(z['meta']))
        assert m['selection_sha']==LOCK
        i=next(i for i,q in enumerate(m['bits']) if q['h']==4)
        y=z['truth'];ref=z['reference'];prior=z['decision'][i]
    with np.load(name(b,t),allow_pickle=False) as z:
        log=json.loads(str(z['meta']))
        assert (log['old_sha'],log['selection_sha'])==(sha(old),sha(HERE/'selection.json'))
        assert (log['basis'],log['T'],log['mask_seed'])==(b,t,m['mask_seed'])
        assert datetime.fromisoformat(log['started'])>datetime.fromisoformat(pick['utc'])
        out=np.vstack((prior,z['decision']))
        assert out.shape==(3,N) and np.all((z['decision']==ref)|z['changed_packet'].astype(bool))
    assert ref.shape==y.shape==(N,) and max(out.max(),y.max(),ref.max())<=1
    base=ref!=y
    flags=out!=ref
    err=out!=y
    delta=err.astype(np.int32)-base
    gain=flags.astype(np.int32)-flags[0]
    seed=616403000+2*t+int(b=='Z')
    q,spread=replay(np.vstack((flags,err,delta,gain,base)).T,seed)
    orig=OLD_RESULTS[b,t]
    assert int(orig['change'])==int(flags[0].sum())
    assert tuple(q[:2,0])==(float(orig['change_lo95']),float(orig['change_hi95']))
    if t!=10:
        assert tuple(q[2:4,0])==(float(orig['change_lower_simul']),float(orig['change_upper_simul']))
    result=[]
    for j,info in enumerate([m['bits'][i],*log['bits']]):
        h=WINDOWS[j]
        assert h==info['h'] and info['total']==10*t==info['early']+info['late']
        assert info['late']==(7 if b=='X' else 4)+10*(h-1)
        loss=int((err[j]&~base).sum())
        rescue=int((~err[j]&base).sum())
        added=int((flags[j]&~flags[0]).sum())
        removed=int((~flags[j]&flags[0]).sum())
        assert loss+rescue==flags[j].sum() and loss-rescue==delta[j].sum()
        assert added-removed==gain[j].sum()
        intervals=26 if j==0 else 52
        lo,hi=q[2:4,j] if j==0 else q[4:6,j]
        def mark(a,c,s):
            return 'descriptive' if t==10 else verdict(a,c,s)
        row=dict(basis=b,T=t,role='anchor' if t==10 else 'exploratory',N=N,seed=seed,**info,
                 change=int(flags[j].sum()),change_rate=flags[j].mean(),lo95=q[0,j],hi95=q[1,j],
                 family=intervals,lo=lo if t!=10 else '',hi=hi if t!=10 else '',status=mark(lo,hi,spread[j]),
                 lo26=q[2,j] if t!=10 else '',hi26=q[3,j] if t!=10 else '',status26=mark(*q[2:4,j],spread[j]),
                 introduced_vs4=added,removed_vs4=removed,delta_change_vs4=gain[j].mean(),
                 delta_change_lo95=q[0,9+j],delta_change_hi95=q[1,9+j],
                 reference=int(base.sum()),reference_rate=base.mean(),reference_lo95=q[0,-1],reference_hi95=q[1,-1],
                 errors=int(err[j].sum()),risk=err[j].mean(),risk_lo95=q[0,3+j],risk_hi95=q[1,3+j],
                 lost=loss,rescued=rescue,delta_risk=delta[j].mean(),delta_risk_lo95=q[0,6+j],delta_risk_hi95=q[1,6+j],
                 repairs=m['repair_window'][i] if j==0 else log['repairs'][j-1])
        for size in [500,1000,2000]:
            qq,sp=convolution(flags[j],size)
            l,r=qq[2:4] if j==0 else qq[4:6]
            row[f'conv_lo{size}']=l if t!=10 else ''
            row[f'conv_hi{size}']=r if t!=10 else ''
            row[f'conv_status{size}']=mark(l,r,sp)
        if j==0:assert row['status']==orig['status']
        result.append(row)
    return result

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as ex:
        rows=[r for block in ex.map(cell,[(b,t) for t in (10,*TEST) for b in 'XZ']) for r in block]
    with (HERE/'results.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    for h in WINDOWS:
        for basis in 'XZ':
            sel=[r for r in rows if r['h']==h and r['role']=='exploratory' and r['basis']==basis]
            assert len(sel)==13
            print(h,basis,'changes',sum(r['change'] for r in sel),'largest upper',max(r['hi'] for r in sel),
                  Counter(r['status'] for r in sel),[sum(r[k]=='supported' for r in sel) for k in ('status26','conv_status500','conv_status1000','conv_status2000')])
