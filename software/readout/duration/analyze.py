"""Paired estimates and simultaneous decisions across durations. Rebuild directly from saved bits."""
import csv, json
from functools import lru_cache
from itertools import product
from scipy.stats import beta
from duration import (np,NS,TS,HS,N,HERE,ALPHA,TOL,FAMILY,DESIGN,BATCH,seed,selected)

@lru_cache(maxsize=None)
def cp(k):
    a = ALPHA/(2*FAMILY)
    return (0. if k==0 else float(beta.ppf(a,k,N-k+1)),
            1. if k==N else float(beta.isf(a,k+1,N-k)))

def classify(lo,hi):
    return 'sufficient' if hi<=TOL else ('excluded' if lo>TOL else 'undetermined')

def records():
    stress = selected()
    assert len(NS)*len(TS)*2*(1+len(HS)*4)==FAMILY
    seeds = set()
    pilot=json.loads((HERE/'pilot.json').read_text(encoding='utf8'))
    for r in pilot['runs']:
        seeds.update([r['seed'],r['seed']+1])
    records = []
    for n,u,T in product(NS,(1,stress),TS):
        f=HERE/'data'/f'{n:02d}_{T:03d}_{u}.npz'
        with np.load(f,allow_pickle=False) as z:
            m=json.loads(str(z['meta']))
            assert m['design']==DESIGN and not m['pilot']
            assert (n,T,u,N,BATCH,seed(n,T,u),seed(n,T,u)+1)==tuple(
                m[k] for k in ('n','T','u','N','batch','seed','hidden_seed'))
            assert not seeds.intersection([m['seed'],m['hidden_seed']])
            seeds.update([m['seed'],m['hidden_seed']])
            if T==25:
                same,=[r for r in pilot['runs'] if (r['n'],r['u'])==(n,u)]
                assert m['circuit']==same['circuit']
            ref,y=z['reference'],z['truth']
            dec,packet,carry=z['decisions'],z['packet_changed'],z['carry_nonzero']
            assert dec.shape==packet.shape==carry.shape==(len(HS),N)
            assert ref.shape==y.shape==(N,) and all(v.max()<=1 for v in (ref,y,dec,packet,carry))
            err=ref!=y
            for i,h in enumerate(HS):
                b=m['counts'][i]
                assert b['s']==T+1-h and b['h']==h
                assert b['early']==(T+1-h)*(n-1) and b['late']==h*(n-1)+1
                assert b['early']+b['late']==b['total']==(n-1)*(T+1)+1
                D=(n*n-1)//2
                assert b['raw_late']==D*h and b['raw_asap_late']==D
                assert b['raw_early']==b['early']+1+b['carry']
                assert b['raw_total']==b['raw_early']+b['raw_late']==b['raw_asap_early']+b['raw_asap_late']
                change=dec[i]!=ref
                bad=dec[i]!=y
                lost=(~err)&bad
                rescued=err&(~bad)
                assert np.array_equal(change,lost|rescued)
                assert np.all(packet[i][change])
                row=dict(n=n,T=T,local=u/1000,bell=.01,N=N,**b,seed=m['seed'],
                         packet_changed=int(packet[i].sum()),residual_nonzero=int(carry[i].sum()))
                for name,a in [('reference',err),('changed',change),('errors',bad),('lost',lost),('rescued',rescued)]:
                    k=int(a.sum())
                    row[name]=k
                    row[name+'_rate']=k/N
                    row[name+'_lo'],row[name+'_hi']=cp(k)
                row['delta']=(row['lost']-row['rescued'])/N
                row['delta_lo']=max(-row['changed_hi'],row['lost_lo']-row['rescued_hi'])
                row['delta_hi']=min(row['changed_hi'],row['lost_hi']-row['rescued_lo'])
                row['status']=classify(row['changed_lo'],row['changed_hi'])
                assert row['delta_lo']<=row['delta']<=row['delta_hi']
                assert row['errors']-row['reference']==row['lost']-row['rescued']
                records.append(row)
    assert len(records)==len(NS)*len(TS)*2*len(HS)
    return records

def worst(rows):
    # Simultaneous bounds for the maximum over the tested times, not a fit in T.
    out=[]
    for n,u,h in product(NS,(1,selected()),HS):
        series=[x for x in rows if (x['n'],x['local'],x['h'])==(n,u/1000,h)]
        assert len(series)==len(TS)
        high=max(x['changed_hi'] for x in series)
        low=max(x['changed_lo'] for x in series)
        peak=max(x['changed'] for x in series)
        where=','.join(str(x['T']) for x in series if x['changed']==peak)
        assert len({x['late'] for x in series})==1
        out.append(dict(n=n,local=u/1000,h=h,late=series[0]['late'],peak_count=peak,
                        peak_T=where,peak_lo=low,peak_hi=high,status=classify(low,high)))
    return out

if __name__=='__main__':
    data = records()
    with (HERE/'results.csv').open('w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    print(len(data),'paired rows',len(data)*N//len(HS),'distinct simulated blocks')
    for r in worst(data):
        print(r['n'],r['local'],r['h'],r['late'],r['peak_count'],r['peak_T'],
              f"[{100*r['peak_lo']:.5f}%, {100*r['peak_hi']:.5f}%]",r['status'])
