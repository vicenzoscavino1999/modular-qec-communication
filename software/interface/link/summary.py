"""Compute elapsed times and paired intervals directly from the recorded traces."""
from pathlib import Path
import sys,csv,json,io,argparse
from bench import D,CONF,TYPES,EARLY,LATE,sha,DATA,N,WARM,np,old,commands,verify_times,expected,order
if not __debug__:raise RuntimeError('Enable assertions')
def summary(case,cpu,tr,refhits,seed):
    k,u,period,prog,use,rep=case
    verify_times(case,tr)
    a,b=tr
    ix=order(case,seed)
    assert np.array_equal(a[:,11],refhits[ix]&bool(use)&(k==0))
    assert np.array_equal(b[:,11],refhits[ix]&bool(use)&(k in (1,2)))
    e=(b[:,8]-a[:,0])*.001
    bits=int(EARLY[k]+LATE[k])
    size=sum(4+(int(v)+7)//8 for v in [EARLY[k],LATE[k]] if v)
    load=8*size/u
    usecpu=(tr[:,:,8]-tr[:,:,1]-tr[:,:,9]-tr[:,:,10])*.001
    # In continuous operation include the between-record loop overhead as well.
    if period:usecpu[:,1:]+=(tr[:,1:,1]-tr[:,:-1,8])*.001
    ca,cb=usecpu.mean(axis=1)
    maxload=max(ca,cb,load)
    assert (e>=0).all()
    active=period>0
    seen=bool((e[-1200:]<31).any())
    q=np.quantile(e,[.5,.95,.99,.999],method='inverted_cdf')
    item=dict(route=TYPES[k],mbps=u,period_us=period,arrival='progressive' if prog else 'together',table=use,rep=rep+1,
              cpu_A=cpu[0],cpu_B=cpu[1],blocks=N,bits=bits,bytes=size,tx_us=load,
              A_us=ca,B_us=cb,max_load_us=maxload,CPU_A_primary_us=(a[:,3]-a[:,2]).mean()*.001,
              A_wait_release_us=a[:,9].mean()*.001,B_wait_link_us=b[:,10].mean()*.001,
              p50_us=q[0],p95_us=q[1],p99_us=q[2],p999_us=q[3],max_us=e.max(),
              on_time_count=int((e<=31).sum()),on_time_percent=100*(e<=31).mean(),
              last_us=e[-1],last1200_min_us=e[-1200:].min(),first1200_p50_us=np.median(e[:1200]),
              last1200_p50_us=np.median(e[-1200:]),over_1ms=int((e>1000).sum()),
              span_us=(b[-1,8]-a[0,0])*.001,completed_per_s=(N*1e9/(b[-1,8]-a[0,0])) if active else '',
              recovery=int(seen) if active else '',criterion=int(seen and maxload<31) if active else '')
    return {k:(round(float(v),5) if isinstance(v,(np.floating,float)) else v) for k,v in item.items()}

def stamp(rows):
    f=io.StringIO(newline='')
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader();w.writerows(rows)
    return f.getvalue().encode('utf-8')
def measurement(path):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(str(z['meta']))
        assert meta['source']=='heldout' and meta['seed']==CONF['seed']+1
        for name,h in meta['hash'].items():assert sha(D/name)==h,name
        assert DATA['heldout']==sha(D/'heldout.npz')
        cases=[tuple(map(int,x)) for x in z['cases']]
        assert commands('final')==cases
        if 'delta_ns' in z:
            # Differenced only for storage. Recover every recorded time and hit flag.
            tr=np.cumsum(z['delta_ns'],axis=-2)
            import hashlib
            assert hashlib.sha256(memoryview(tr)).hexdigest()=='675cf89eceb11e76a5490ec77d5cdee48d07db9d603c77a44201a40b863c4a1e'
        else:
            tr=z['trace']
        assert tr.shape==(2,len(cases),2,N,12)
        for i,run in enumerate(z['runs']):
            assert np.array_equal(run,np.random.default_rng([meta['seed'],i,223]).permutation(len(cases)))
        assert meta['cpus'][0]==meta['cpus'][1][::-1]
    return meta,cases,tr

def contrasts(meta,cases,x):
    # Only isolated trials. Keep the same draw of adjacent groups for both methods.
    from analyze import qq,boot,quantiles
    R=4000
    g=100
    rng=np.random.default_rng(CONF["seed"]+314)
    wt=np.zeros((R,g),np.int32)
    np.add.at(wt,(np.arange(R)[:,None],rng.integers(0,g,(R,g))),1)
    rows=[]
    for side,cpu in enumerate(meta['cpus']):
        for u in [10,1000]:
            for rep in range(2):
                si=(0,u,0,1,1,rep)
                def times(case):
                    tr=x[side,cases.index(case)]
                    return tr[1,:,8]-tr[0,:,0]
                y=times(si)
                yb=boot(y,wt)
                refs=[(k,u,0,1,1,rep) for k in (1,2,3)]
                if u==1000:refs.append((0,u,0,1,0,rep))
                for alt in refs:
                    assert np.array_equal(order(si,meta['seed']),order(alt,meta['seed']))
                    z=times(alt)
                    dz=qq(z)-qq(y)
                    row=dict(mbps=u,cpu_A=cpu[0],cpu_B=cpu[1],rep=rep+1,reference=TYPES[alt[0]] if alt[4] else 'compact_no_table')
                    quantiles(row,dz,boot(z,wt)-yb)
                    rows.append(row)
    return rows

def main(stem,write):
    meta,cases,tr=measurement(D/(stem+'.npz'))
    _,_,weights=expected('heldout')
    hits=weights[WARM:]<=2
    rows=[]
    for direction,cpu in enumerate(meta['cpus']):
        for i,c in enumerate(cases):
            rows.append(summary(c,cpu,tr[direction,i],hits,meta['seed']))
    assert len(rows)==104
    out=D/(stem+'.csv')
    if write:out.write_bytes(stamp(rows))
    else:assert out.read_bytes()==stamp(rows)
    dif=contrasts(meta,cases,tr)
    alt=D/(stem+'_paired.csv')
    if write:alt.write_bytes(stamp(dif))
    else:assert alt.read_bytes()==stamp(dif)
    for i,c in enumerate(cases):
        k,u,period,prog,table,rep=c
        if not period:continue
        total=next(row['bytes'] for row in rows if row['route']==TYPES[k])
        # Every transmitted bit is released at or after the first final readout here.
        wire=(8*total*1000+u-1)//u
        floor=np.maximum(0,wire-period*1000)*np.arange(N)+wire
        for v in tr[:,i]:
            a,b=v
            assert np.all(a[:,6]>=a[:,0]) and (k==3 or np.all(a[:,4]>=a[:,0]))
            assert np.all(b[:,8]-a[:,0]>=floor)
    print('PASS',len(rows)*N,'timed observations. Ranges across the two assignments and replicates.')
    for key in dict.fromkeys((r['mbps'],r['period_us'],r['arrival'],r['table'],r['route']) for r in rows):
        sel=[r for r in rows if (r['mbps'],r['period_us'],r['arrival'],r['table'],r['route'])==key]
        fields=('A_us','B_us','p50_us','p99_us','on_time_percent','last_us','last1200_min_us')
        print(*key,' | '.join('%s %.2f..%.2f'%(item,min(r[item] for r in sel),max(r[item] for r in sel)) for item in fields),sum(int(r['criterion']) for r in sel if r['criterion']!=''),'passes /',len(sel))
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--stem',default='trace')
    cli.add_argument('--write',action='store_true')
    args=cli.parse_args()
    assert Path(args.stem).name==args.stem and args.stem not in ('.','..')
    main(args.stem,args.write)
