"""Secondary A2 test after observing a sign change. Swap CPUs and gate the final detectors."""
from pathlib import Path
import latency as lt
from latency import np,now,D,G,K,sha,json,CFG,mp,argparse
from analyze import qq,boot_sampler,boot,quantiles,table
tests=[(u,0) for u in (10,25,100,125,150,200,300,500,1000)]+[(1000,k) for k in (5,10,15,20,25,30,40)]+[(u,-1) for u in (10,1000)]
# Release of the final detectors at start + lead. In finite-lead trials B runs
# the bottom match first and then processes the prefix. A starts immediately.
class GateB:
    def __init__(self,base,lead):
        self.base,self.lead=base,lead
    def decode_batch(self,x):
        lt.spin(lt.ctrl[16]+self.lead)
        return self.base.decode_batch(x)
class GateA(lt.Method):
    def finishA(self,a,ap,pre):
        lt.spin(lt.ctrl[16]+self.lead)
        return lt.Method.finishA(self,a,ap,pre)

def schedule():
    rng=np.random.default_rng(CFG['seed']+12)
    rows=[(g,r) for g,mo,j,r,_ in lt.plan() if mo==0 and j==0]
    for g,ids in rows:
        for j in rng.permutation(len(tests)):
            flip=rng.permutation(np.arange(len(ids))%2)
            yield g,int(j),ids,flip.tolist()

def work(side,shared,sync,folder,cpu):
    lt.init_ipc(cpu,shared)
    s=lt.load_inputs(side)
    cases=[]
    for rate,lead in tests:
        row=[]
        for k in range(2):
            m=(lt.Method if side or lead<0 else GateA)(s,9,k,rate,side)
            if lead>=0:
                if side:m.bot=GateB(m.bot,lead*1000)
                else:m.lead=lead*1000
            row.append(m)
        cases.append(row)
    ref=lt.reference()[9]
    sched=list(schedule())
    tag=0
    log=np.zeros((len(tests),G,K,2),np.int64)
    lt.ready_peer(sync)
    for g,j,ids,flip in sched:
        for t,(i,order) in enumerate(zip(ids,flip)):
            a,ap=(s['b'][i],s['bp'][i]) if side else (s['a'][i],s['ap'][i])
            for k in (order,1-order):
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
                if g>=0:log[j,g,t,k]=tr[0]
    np.save(folder/f'pilot{side}.npy',log,allow_pickle=False)
    print('PASS sensitivity',side,tag,flush=True)

def measure(folder,cpus):
    file=folder/'sensitivity.npz'
    assert not file.exists()
    ctx=mp.get_context('spawn')
    shared=(ctx.RawArray('Q',64),ctx.RawArray('B',128))
    sync=ctx.Barrier(2)
    p=[ctx.Process(target=work,args=(i,shared,sync,folder,cpus[i])) for i in (0,1)]
    for proc in p:proc.start()
    try:
        for proc in p:
            proc.join()
            if proc.exitcode!=0:raise RuntimeError('worker error')
    finally:
        for proc in p:
            if proc.is_alive():proc.terminate()
    start,end=[np.load(folder/f'pilot{i}.npy',allow_pickle=False) for i in (0,1)]
    d=end-start
    for j,(_,lead) in enumerate(tests):d[j]-=max(lead,0)*1000
    assert (d>0).all()
    np.savez_compressed(file,delay_ns=d,cpus=cpus,tests=tests,code=sha(Path(__file__)),
        core=sha(D/'latency.py'),data=sha(D/'inputs.npz'))
    for i in (0,1):(folder/f'pilot{i}.npy').unlink()
def report(folder,save):
    with np.load(folder/'sensitivity.npz',allow_pickle=False) as z:
        assert str(z['code'])==sha(Path(__file__)) and str(z['data'])==sha(D/'inputs.npz')
        assert str(z['core'])==sha(D/'latency.py')
        assert np.array_equal(z['tests'],tests)
        data=z['delay_ns']
        print('Additional trials',data.size,'CPU IDs',z['cpus'])
    assert data.shape==(len(tests),G,K,2)
    flips=np.empty_like(data[:,:,:,0],dtype=np.int8)
    for g,j,ids,flip in schedule():
        if g>=0:
            assert sum(flip)==K//2
            flips[j,g]=flip
    wt=boot_sampler(G)
    rows=[]
    for j,(rate,lead) in enumerate(tests):
        a,b=data[j].reshape(-1,2).T
        out=dict(Mbps=rate,lead_us=lead,compact50=qq(a)[0]/1e3,raw50=qq(b)[0]/1e3,
                 compact99=qq(a)[1]/1e3,raw99=qq(b)[1]/1e3)
        quantiles(out,qq(a)-qq(b),boot(a,wt)-boot(b,wt))
        for v in (0,1):
            cond=flips[j].ravel()==v
            out[('compact_first','raw_first')[v]]=float(qq(a[cond])[0]-qq(b[cond])[0])/1e3
        print(*out.values())
        rows.append(out)
    path=folder/'sensitivity.csv'
    if save:path.write_bytes(table(rows))
    else:assert table(rows)==path.read_bytes()
if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--measure',action='store_true')
    cli.add_argument('--folder',default='timing')
    cli.add_argument('--cpu',nargs=2,type=int,default=CFG['cpu'][::-1])
    a=cli.parse_args()
    assert a.folder not in ('.','..') and Path(a.folder).name==a.folder and a.cpu[0]!=a.cpu[1]
    if a.measure:measure(D/a.folder,a.cpu)
    report(D/a.folder,a.measure)
