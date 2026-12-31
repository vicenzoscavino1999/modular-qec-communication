"""Paired resampling in file order, one preregistered window on the 26 test series."""
import csv,json,sys,os,argparse
from concurrent.futures import ProcessPoolExecutor
from measure import HERE,np,TEST,selection,LOCK,data_path
from protocol import HS
from datetime import datetime
N=50_000
FAMILY=2*len(TEST)
B=200_000
SEED=616403000
METRICS=['change','reference','window','delta','lost','rescued']

def bootstrap(events,seed,size,reps):
    # Rows of events contain paired measurements. One weight vector per replicate
    # for every metric; integer counts in each block, scaled after resampling.
    k=N//size
    assert len(events)==N==k*size
    counts=events.astype(np.int32).reshape(k,size,-1).sum(axis=1)
    weights=np.full(k,1/k)
    rng=np.random.default_rng([seed,size])
    draws=np.empty((reps,counts.shape[1]),np.int32)
    for a in range(0,reps,5000):
        n=min(5000,reps-a)
        draws[a:a+n]=rng.multinomial(k,weights,size=n) @ counts
    probs=[.025,.975,.01/(2*FAMILY),1-.01/(2*FAMILY)]
    return (np.quantile(draws,probs,axis=0,method='inverted_cdf')/N, np.ptp(counts,axis=0))

def series(key):
    b,T=key
    choice=selection()
    with np.load(data_path(b,T),allow_pickle=False) as z:
        m=json.loads(str(z['meta']))
        assert m['selection_sha']==LOCK and m['basis']==b and m['T']==T and m['shots']==N
        if T!=10:
            index=json.loads((HERE/'reserved_hashes.json').read_text())
            assert len(m['files'])==5 and all(index[k]==v for k,v in m['files'].items())
        assert datetime.fromisoformat(m['started_utc'])>datetime.fromisoformat(choice['utc'])
        assert [x['h'] for x in m['bits']]==(list(HS) if T==10 else [choice['h']])
        y,ref,out,pack=[z[k] for k in ('truth','reference','decision','changed_packet')]
    assert ref.shape==y.shape==(N,) and out.shape==pack.shape==(len(m['bits']),N)
    assert all(np.max(x)<=1 for x in (y,ref,out,pack))
    wrong=ref!=y
    events=[];records=[]
    seed=SEED+2*T+int(b=='Z')
    for i,bits in enumerate(m['bits']):
        h=bits['h']
        assert bits['early']+bits['late']==bits['total']==m['contacts']+1
        err=out[i]!=y
        change=out[i]!=ref
        lost=err&~wrong
        rescued=wrong&~err
        assert np.array_equal(change,lost|rescued) and np.all(pack[i][change])
        array=np.column_stack((change,wrong,err,err.astype(int)-wrong,lost,rescued))
        events.append(array)
        record=dict(basis=b,T=T,role='anchor' if T==10 else 'reserved',N=N,**bits,
                    ports_extra=m['extra'],changed_packets=int(pack[i].sum()),repairs_ref=m['repair'],
                    repairs=m['repair_window'][i],seed=seed)
        for name,k in zip(METRICS,array.sum(axis=0),strict=True):
            record[name]=int(k)
            record[name+'_rate']=k/N
        assert record['delta']==record['lost']-record['rescued']==record['window']-record['reference']
        records.append(record)
    joint=np.column_stack(events)
    ci,spread=bootstrap(joint,seed,1000,B)
    for i,row in enumerate(records):
        for j,name in enumerate(METRICS):
            lo,hi,a,bound=ci[:,i*len(METRICS)+j]
            row[name+'_lo95']=lo
            row[name+'_hi95']=hi
            if name=='change':
                row['change_lower_simul']=a if T!=10 else ''
                row['change_upper_simul']=bound if T!=10 else ''
                row['status']='descriptive' if T==10 else (
                    'undetermined' if spread[i*len(METRICS)]==0 else
                    'supported' if bound<=choice['tolerance'] else
                    'contradicted' if a>choice['tolerance'] else 'undetermined')
    for s in (500,2000):
        alt,_=bootstrap(joint[:,::len(METRICS)],seed,s,50_000)
        for r,q in zip(records,alt.T,strict=True):
            r[f'change_lo95_block{s}'],r[f'change_hi95_block{s}']=q[:2]
    return records

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    keys=[(b,t) for t in (10,*TEST) for b in 'XZ']
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        data=[r for group in pool.map(series,keys) for r in group]
    with (HERE/'results.csv').open('w',encoding='utf8',newline='') as fd:
        writer=csv.DictWriter(fd,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    test=[r for r in data if r['role']=='reserved']
    assert len(test)==FAMILY and sum(r['N'] for r in test)==1_300_000
    print('basis T d k lower upper reference new lost rescued bits status')
    for r in test:
        print(*[r[k] for k in ['basis','T','change_rate','change','change_lower_simul','change_upper_simul',
              'reference','window','lost','rescued','late','status']])
    result='contradicted' if any(r['status']=='contradicted' for r in test) else (
        'supported' if all(r['status']=='supported' for r in test) else 'undetermined')
    print(result,flush=True)
if __name__=='__main__':main()
