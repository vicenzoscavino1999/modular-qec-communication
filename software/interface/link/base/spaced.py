"""Order control. 119 different trial positions between visits to the same record.
Two CPU assignments, identical implementation to primary when lead is 0 or 'ready'."""
import latency as lt
from latency import np,now,D,G,K,sha,json,CFG,mp,argparse
from sensitivity import GateA,GateB
from analyze import qq,boot_sampler,boot,quantiles,table
tests=[(u,0) for u in (1,10,25,100,150,250,1000)]+[(1000,k) for k in (5,10,20,40)]+[(u,-1) for u in (1,10,1000)]
def schedule():
    rng=np.random.default_rng(CFG['seed']+13)
    for g,mo,jj,ids,_ in lt.plan():
        if mo or jj:continue
        for j in rng.permutation(len(tests)):
            if g<0:
                series=list(enumerate(ids[:(len(ids)//4)*4]))
            else:
                series=list(enumerate(ids))
            size=len(series)
            first=int(rng.integers(0,2))
            trials=[]
            for i in range(size):
                c=(i+first+int(i>=size//2))%2
                for k in (c,1-c):
                    row,sample=series[(i+k*(size//2))%size]
                    trials.append((row,sample,k))
            for i in range(0,2*size,size):
                assert len(set(sample for _,sample,_ in trials[i:i+size]))==size
            assert all(trials[t][1]==trials[t+size][1] and trials[t][2]!=trials[t+size][2] for t in range(size))
            yield g,int(j),trials

def work(side,shared,sync,folder,cpu):
    lt.init_ipc(cpu,shared)
    s=lt.load_inputs(side)
    cases=[]
    for rate,lead in tests:
        row=[]
        for k in range(2):
            m=(lt.Method if side or lead<=0 else GateA)(s,9,k,rate,side)
            if lead>0:
                if side:m.bot=GateB(m.bot,lead*1000)
                else:m.lead=lead*1000
            row.append(m)
        cases.append(row)
    ref=lt.reference()[9]
    sched=list(schedule())
    tag=0
    log=np.zeros((len(tests),G,K,2),np.int64)
    lt.ready_peer(sync)
    for g,j,trials in sched:
        for row,i,k in trials:
            a,ap=(s['b'][i],s['bp'][i]) if side else (s['a'][i],s['ap'][i])
            c=cases[j][k]
            tag+=1
            mode=int(tests[j][1]>=0)
            if side==0:
                tr,old,late=lt.trialA(c,mode,tag,a,ap)
            else:
                tr,pkt,res,old,late=lt.trialB(c,mode,tag,a,ap)
                assert res==ref['win'][i] and np.array_equal(pkt,ref['pkt'][i])
            assert old==ref['extended' if k else 'pre'][i].tobytes()
            assert late==ref['raw' if k else 'suffix'][i].tobytes()
            if g>=0:log[j,g,row,k]=tr[0]
    np.save(folder/f'check{side}.npy',log,allow_pickle=False)
    print('PASS order check',side,cpu,tag,flush=True)
def measure(folder,cpus):
    file=folder/'spaced.npz'
    assert not file.exists()
    result=[]
    ctx=mp.get_context('spawn')
    for order in [cpus,cpus[::-1]]:
        shared=(ctx.RawArray('Q',64),ctx.RawArray('B',128))
        sync=ctx.Barrier(2)
        p=[ctx.Process(target=work,args=(i,shared,sync,folder,order[i])) for i in (0,1)]
        for proc in p:proc.start()
        try:
            for proc in p:
                proc.join()
                if proc.exitcode!=0:raise RuntimeError('worker error')
        finally:
            for proc in p:
                if proc.is_alive():proc.terminate()
        start,end=[np.load(folder/f'check{i}.npy',allow_pickle=False) for i in (0,1)]
        d=end-start
        for j,(_,lead) in enumerate(tests):d[j]-=max(lead,0)*1000
        assert (d>0).all()
        result.append(d)
        for i in (0,1):(folder/f'check{i}.npy').unlink()
    np.savez_compressed(file,delay_ns=np.stack(result),cpus=cpus,tests=tests,code=sha(__file_path),
        core=sha(D/'latency.py'),gates=sha(D/'sensitivity.py'),data=sha(D/'inputs.npz'))

def report(folder,save):
    with np.load(folder/'spaced.npz',allow_pickle=False) as z:
        assert str(z['code'])==sha(__file_path) and str(z['data'])==sha(D/'inputs.npz')
        assert str(z['core'])==sha(D/'latency.py') and str(z['gates'])==sha(D/'sensitivity.py')
        assert np.array_equal(z['tests'],tests)
        data=z['delay_ns']
        print('Spaced trials',data.size,'CPU IDs',z['cpus'],'and swapped')
    assert data.shape==(2,len(tests),G,K,2)
    first=np.empty_like(data[0,:,:,:,0],dtype=np.int8)
    for g,j,trials in schedule():
        if g>=0:
            assert len(trials)==2*K
            for t,(row,i,k) in enumerate(trials[:K]):
                assert trials[t+K]==(row,i,1-k)
                first[j,g,row]=k
            assert np.sum(first[j,g])==K//2
    wt=boot_sampler(G)
    rows=[]
    for h,tag in enumerate(('original','swapped')):
        for j,(rate,lead) in enumerate(tests):
            a,b=data[h,j].reshape(-1,2).T
            out=dict(order=tag,Mbps=rate,lead_us=lead,compact50=qq(a)[0]/1e3,raw50=qq(b)[0]/1e3,
                     compact99=qq(a)[1]/1e3,raw99=qq(b)[1]/1e3)
            quantiles(out,qq(a)-qq(b),boot(a,wt)-boot(b,wt))
            for v in (0,1):
                cond=first[j].ravel()==v
                out[('compact_first','raw_first')[v]]=float(qq(a[cond])[0]-qq(b[cond])[0])/1e3
            print(*out.values())
            rows.append(out)
    path=folder/'spaced.csv'
    if save:path.write_bytes(table(rows))
    else:assert table(rows)==path.read_bytes()
__file_path=lt.Path(__file__)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--measure',action='store_true')
    cli.add_argument('--folder',default='timing')
    cli.add_argument('--cpu',nargs=2,type=int,default=CFG['cpu'])
    a=cli.parse_args()
    assert a.folder not in ('.','..') and lt.Path(a.folder).name==a.folder and a.cpu[0]!=a.cpu[1]
    if a.measure:measure(D/a.folder,a.cpu)
    report(D/a.folder,a.measure)
