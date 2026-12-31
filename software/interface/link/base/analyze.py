"""Recompute times, resource budgets, paired intervals and FIFO sensitivity from the trace."""
from pathlib import Path
import sys, csv, json, hashlib, argparse
from latency import D,CFG,sha,np,plan,M,H,WS,G,K,A_NAMES,B_NAMES,duration
if not __debug__:raise RuntimeError("Do not use -O")
P=CFG['replicates']
assert P==4000
def qq(x):
    return np.quantile(x,[.5,.99],method='inverted_cdf')
def boot_sampler(groups):
    # Each draw keeps every condition of every record in the acquired group.
    rng=np.random.default_rng(CFG['bootstrap_seed'])
    draws=rng.integers(0,groups,(P,groups))
    weights=np.zeros_like(draws,dtype=np.int32)
    np.add.at(weights,(np.arange(P)[:,None],draws),1)
    return weights
def boot(y,w):
    # Exact weighted empirical ranks. No assumptions on the tails, no interpolation of shots.
    groups=w.shape[1]
    n=len(y)
    order=np.argsort(y)
    vals=y[order]
    hist=np.zeros((n,groups),np.int32)
    hist[np.arange(n),order//K]=1
    np.cumsum(hist,axis=0,dtype=np.int32,out=hist)
    answer=[]
    for rank in [(n+1)//2,(99*n+99)//100]:
        lo=np.zeros(P,np.int32)
        hi=np.full(P,n-1,np.int32)
        for _ in range(n.bit_length()):
            mid=(lo+hi)//2
            left=np.einsum('ij,ij->i',hist[mid],w)>=rank
            hi=np.where(left,mid,hi)
            lo=np.where(left,lo,mid+1)
        assert np.array_equal(lo,hi)
        answer.append(vals[hi])
    res=np.array(answer)
    for i in (0,1,P-1):
        assert np.array_equal(qq(np.repeat(y.reshape(-1,K),w[i],axis=0)),res[:,i])
    return res
def quantiles(out,y,replic):
    for rank,val,draws in zip((50,99),y,replic,strict=True):
        lo,hi=np.quantile(draws,[.025,.975])
        out['p'+str(rank)]=round(float(val)/1e3,5)
        out['low'+str(rank)]=round(float(lo)/1e3,5)
        out['high'+str(rank)]=round(float(hi)/1e3,5)

def table(rows):
    import io
    fo=io.StringIO(newline='')
    writer=csv.DictWriter(fo,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return fo.getvalue().encode('utf8')

def stream(d,kind,elapsed,label):
    # Charged only. Two CPUs, FIFO channel. Unlimited buffering. Submission of the
    # last packet frees A. B does not start the next block until decision.
    a,b=('late','pre') if kind==3 else ('pre','late')
    if kind==2:a=b='late'
    tx1,tx2=d[a+'_tx'],d[b+'_tx']
    if kind==2:tx1=tx1*0
    q1=d[a+'_due']-d[a+'_tx']-d[a+'_wait']
    q2=d[b+'_due']-d[b+'_tx']-d[b+'_wait']
    v1=d[a+'_read']
    v2=d[b+'_read']-np.maximum(v1,d[a+'_due'])
    if kind==2:v2=v2*0
    v3=elapsed-np.maximum(d[b+'_read'],d[b+'_due'])
    assert min(v1.min(),v2.min(),v3.min(),q1.min(),(q2-q1).min())>=0
    e1=q1+tx1
    e2=np.maximum(q2,e1)+tx2
    check=np.maximum(np.maximum(v1,e1)+v2,e2)+v3
    assert np.array_equal(e2,d[b+'_due']) and np.array_equal(check,elapsed)
    loads=np.array([q2.mean(),(tx1+tx2).mean(),(v1+v2+v3).mean()])/1e3
    out=[]
    for gap in (31,100):
        period=gap*1000
        aa=ll=bb=0
        z=np.empty_like(elapsed)
        for i,(f,g,u,v,r,s,t) in enumerate(zip(q1,q2,tx1,tx2,v1,v2,v3,strict=True)):
            arrival=i*period
            start=max(aa,arrival)
            aa=start+g
            done=max(ll,start+f)+u
            ll=max(done,aa)+v
            ready=max(max(bb,arrival)+r,done)+s
            bb=max(ready,ll)+t
            z[i]=bb-arrival
        assert (z>=elapsed).all()
        q=qq(z)*.001
        out.append(dict(**label,spacing_us=gap,
            load_A_us=round(float(loads[0]),4),load_channel_us=round(float(loads[1]),4),
            load_B_us=round(float(loads[2]),4),max_load_us=round(float(loads.max()),4),
            max_load_resource=['sender','link','receiver'][loads.argmax()],
            overloaded=int(loads.max()>gap),p50=round(q[0],4),p99=round(q[1],4),
            last_us=round(float(z[-1])/1e3,4)))
    return out

def analysis(folder,save):
    path=folder/'times.npz'
    with np.load(path,allow_pickle=False) as dat:
        meta=json.loads(str(dat['meta']))
        x=dat['traces']
        ids=dat['ids']
    assert not meta['quick'] and meta['columns']==A_NAMES+B_NAMES
    for key,h in meta['sha'].items():assert sha(D/key)==h,key
    assert x.shape==(2,len(M),G,K,8,len(meta['columns']))
    assert np.all(x[0,:,:,:,[3,7],:]==0)
    expected=plan()
    for g,mode,j,sample,orders in expected:
        if g<0:continue
        assert np.array_equal(np.array(sample),ids[g*K:(g+1)*K])
        order=np.asarray(orders)
        n=order.shape[1]
        for i in range(n):
            assert np.all(np.bincount(order[:,i],minlength=n)==K//n)
        cases=np.where((mode==0)&(order>=3),order+1,order)
        z=x[mode,j,g]
        t=z[np.arange(K)[:,None],cases,0]
        end=z[np.arange(K)[:,None],cases,len(A_NAMES)]
        assert (t[:,1:]>end[:,:-1]).all() and (t[1:,0]>end[:-1,-1]).all()
    assert len(np.unique(ids))==G*K and not np.any(ids%3072<72)
    assert (np.bincount(ids//3072)==3000).all()
    x=x.reshape(2,len(M),G*K,8,-1)
    sampler=boot_sampler(G)
    summary=[]; contrasts=[]; fifo=[]; N=0
    for mode in range(2):
        for j,rate in enumerate(M):
            qd={}; bootq={}
            for col in range(8):
                w=WS[col//4]
                k=col%4
                if not mode and k==3: continue
                name=CFG['cases'][k]
                label=dict(mode=CFG['modes'][mode],Mbps=rate,W=w,method=name)
                d=dict(zip(meta['columns'],x[mode,j,:,col].T,strict=True))
                e=d['end']-d['t0']
                assert (e>0).all() and (e>=np.maximum(d['late_due'],d['pre_due'])).all()
                assert (d['lower']>0).all() and (d['join']>0).all()
                assert (d['late_read']>=d['lower']).all() and (d['late_read']+d['late_get']>=d['late_due']).all()
                assert (d['pre_read']+d['pre_get']>=d['pre_due']).all()
                assert (d['sender_slip']>=0).all() and (d['receiver_slip']>=0).all()
                if k!=2:
                    assert (d['pre_due']<0).all() if not mode else (d['pre_due']>0).all()
                    assert (d['prep_lead']>0).all() if not mode else (d['prep_lead']==0).all()
                pre=0 if k==2 else (186 if k==0 else (257 if w==7 else 285))
                post=193 if k==2 else (7 if k==0 else (96 if w==7 else 126))
                bp,bl=(pre+7)//8,(post+7)//8
                assert (d['pre_tx']==duration(bp,rate)).all()
                assert (d['late_tx']==duration(bl,rate)).all()
                row=dict(**label,blocks=len(e),early_bits=pre,late_bits=post,early_bytes=bp,late_bytes=bl,
                         header_per_msg=H,all_bytes=bp+bl+(2 if bp else 1)*H)
                qd[col]=qq(e)
                bootq[col]=boot(e,sampler)
                quantiles(row,qd[col],bootq[col])
                for m in ('prep_lead','pre_cpu','pre_pack','pre_put','pre_tx','pre_wait','pre_get','pre_unpack',
                          'late_cpu','late_pack','late_put','late_wait','late_tx','late_get','late_unpack',
                          'lower','join','sender_slip','receiver_slip'):
                    for p,a in zip((50,99),qq(d[m])):
                        row[m+'_p'+str(p)]=float(a)/1e3
                if mode:fifo+=stream(d,k,e,label)
                summary.append(row)
                N+=len(e)
            pairs=[(0,1),(0,2),(4,5),(4,6),(4,0),(5,1),(6,2)]
            if mode:pairs.extend([(0,3),(4,7),(1,3),(5,7)])
            for c,r in pairs:
                row=dict(mode=CFG['modes'][mode],Mbps=rate,W=WS[c//4],method=CFG['cases'][c%4],
                         W_ref=WS[r//4],reference=CFG['cases'][r%4])
                quantiles(row,qd[c]-qd[r],bootq[c]-bootq[r])
                contrasts.append(row)
        print('Verified',CFG['modes'][mode],N,'cumulative trials',flush=True)
    assert N==G*K*(6+8)*len(M) and len(summary)==98 and len(contrasts)==126 and len(fifo)==112
    for name,values in [('latency_us',summary),('differences_us',contrasts),('fifo_us',fifo)]:
        data=table(values)
        if save:(folder/(name+'.csv')).write_bytes(data)
        else:assert data==(folder/(name+'.csv')).read_bytes(),name
    print('PASS: design, pacing, FIFO replay, 4,000 group resamples and result tables.',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',default='timing')
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    assert args.folder not in ('.','..') and Path(args.folder).name==args.folder
    analysis(D/args.folder,args.write)
