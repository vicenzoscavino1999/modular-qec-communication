"""Paired single-record timing. Two x64 CPUs. One in-order emulated link on local shared memory."""
from pathlib import Path
import sys,os
for n in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[n]='1'
import time, gc, argparse, json, hashlib, platform, multiprocessing as mp
from time import perf_counter_ns as now
import psutil, pymatching
from scipy.sparse import csc_matrix
import numpy as np

if not __debug__:raise RuntimeError('Run with assertions')
D=Path(__file__).resolve().parent
CFG=json.loads((D/'design.json').read_text())
M=CFG['rates_Mbps']
WS=CFG['Ws']
H=CFG['header_bytes']
G=CFG['groups']
K=CFG['group_size']
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
assert H==4 and G*K==12000 and K%24==0

def plan(quick=False):
    # Design is common to both processes. No data-dependent scheduling or identifiers.
    rng=np.random.default_rng(CFG['seed'])
    members=np.arange(12288,dtype=np.int32).reshape(4,-1)
    warm=rng.permutation(members[:,:72].ravel())
    ids=rng.permutation(members[:,72:].ravel()).reshape(G,K)
    assert not np.intersect1d(warm,ids).size and len(np.unique(ids))==12000
    comb=[(mode,j) for mode in range(2) for j in range(len(M))]
    orders={}
    for n in (6,8):
        a=[0]+[(i+1)//2 if i%2 else -(i//2) for i in range(1,n)]
        order=(np.arange(n)[:,None]+np.array(a)[None,:])%n
        assert len(set(zip(order[:,:-1].ravel(),order[:,1:].ravel())))==n*(n-1)
        orders[n]=order
    sched=[]
    for g in range(-1,1 if quick else G):
        block=warm[:K] if quick and g>=0 else (warm if g<0 else ids[g])
        for ii in rng.permutation(len(comb)):
            mode,j=comb[ii]
            n=6+2*mode
            if g<0:
                # All 288 warm-up records exactly once, independent of the timed sample.
                ix=np.array_split(block,len(comb))[ii]
                ixrow=rng.integers(0,n,len(ix))
            else:
                ix=block
                ixrow=np.stack([rng.permutation(n) for _ in range(K//n)]).ravel()
            sched.append((g,mode,j,ix.tolist(),orders[n][ixrow].tolist()))
    return sched

def graph(src,name):
    def mat(k):
        i=src[name+'_i'+k];p=src[name+'_p'+k];n=int(src[name+'_n'+k])
        return csc_matrix((np.ones(len(i),np.uint8),i,p),shape=(n,len(p)-1))
    return pymatching.Matching.from_check_matrix(mat('H'),weights=1,faults_matrix=mat('F'),merge_strategy='keep-original')

def wire(x):
    return np.packbits(x,bitorder='little').tobytes()

def unwire(x,bits):
    return np.unpackbits(np.frombuffer(x,np.uint8),bitorder='little',count=bits)

def wait(flag,idx,tag):
    # x86-64, naturally aligned single-writer flags. Polls abort if the peer fails.
    if flag[idx]!=tag:
        timeout=now()+5000000000
        while flag[idx]!=tag:
            if now()>timeout:raise TimeoutError(('peer',idx,tag,flag[idx]))

def spin(deadline):
    while now()<deadline:pass

def init_ipc(cpu,shared):
    if platform.machine().lower() not in ('amd64','x86_64'):raise RuntimeError('Requires x64')
    if cpu is not None:psutil.Process().cpu_affinity([cpu])
    global ctrl,slot,seq
    ctrl,shared_frames=shared
    slot=memoryview(shared_frames).cast('B')
    seq=slot.cast('I')
    assert slot.nbytes==128 and len(seq)==32
    assert ctrl._type_.__name__ in ('c_ulonglong','c_ulong','c_uint64')
    gc.collect()
    gc.disable()

# Each 64-byte slot has a four-byte sequence header and a fixed-length packed payload.
# Timing gates and trial alignment live in sideband control memory, never in payloads.
# One writer per flag. The two slots are reused only after the receiver completes.
def put(index,tag,data,duration,busy):
    i=index*64
    slot[i+4:i+4+len(data)]=data
    enq=now()
    due=max(enq,busy)+duration
    ctrl[32+index]=due
    seq[16*index]=tag
    return enq,due

def get(index,tag,length):
    i=index*64
    if seq[index*16]!=tag:wait(seq,index*16,tag)
    due=ctrl[32+index]
    spin(due)
    return bytes(slot[i+4:i+4+length])

def duration(nbytes,rate):
    return ((nbytes+H)*8000+rate-1)//rate if nbytes and rate else 0

class Method:
    def __init__(self,s,w,kind,rate,side):
        p=str(w)
        self.w=w
        self.side=side
        self.single=kind==2
        self.raw=kind in (1,3)
        self.reverse=kind==3
        self.z=(w-1)*480
        self.D=(w-1)*15+6
        self.dest=s[p+'_dest']
        self.past=s['past']
        self.final=s['post']
        self.prebits=0 if self.single else (187+len(self.dest) if self.raw else 186)
        self.latebits=193 if self.single else (self.D if self.raw else 7)
        self.np=(self.prebits+7)//8
        self.nl=(self.latebits+7)//8
        self.tp=duration(self.np,rate)
        self.tl=duration(self.nl,rate)
        assert self.np in (0,24,33,36) and self.nl in (1,12,16,25)
        self.tail=s[p+'tail']
        if side==0:
            self.top=s[p+'top']
            self.pre=s[p+'pre']
            self.old=s[p+'_old']
            self.end=s[p+'_final']
        else:
            self.bot=s[p+'bot']
            self.seam=s[p+'seam']

    def prefix(self,a,ap):
        # Inputs gathered from ancilla planes only.
        pref=self.pre.decode_batch(a[self.old][None,:])[0]
        pref[:186]^=ap[self.past]
        return pref

    def last(self,pre,values):
        v=values.copy()
        v[self.dest]^=pre[186:-1]
        ans=self.tail.decode_batch(v[None,:-6])[0]
        ans[:6]^=v[-6:]
        ans[-1]^=pre[-1]
        return ans

    def finishA(self,a,ap,pre):
        if self.single:
            u=self.top.decode_batch(a[None,:self.z])[0]
            out=np.empty(193,np.uint8)
            out[:192]=ap^u[:192]
            out[192]=u[-1]
            return out
        v=np.empty(self.D,np.uint8)
        v[:-6]=a[self.end]
        v[-6:]=ap[self.final]
        return v if self.raw else self.last(pre,v)

    def finishB(self,pre,post,down,bp):
        if self.single:
            pkt=post
        else:
            suffix=self.last(pre,post) if self.raw else post
            pkt=np.empty(193,np.uint8)
            pkt[self.past]=pre[:186]
            pkt[self.final]=suffix[:6]
            pkt[-1]=suffix[-1]
        result=self.seam.decode_batch((pkt[:192]^bp^down[:192])[None,:])[0,0]^down[-1]^pkt[192]
        return pkt,result

def load_inputs(side):
    s={}
    with np.load(D/'inputs.npz',allow_pickle=False) as d:
        for key in (['a','ap'] if side==0 else ['b','bp'])+['past','post']:
            s[key]=d[key]
        for w in WS:
            p=str(w)
            for k in (['_old','_final','_dest'] if side==0 else ['_dest']):
                s[p+k]=d[p+k]
            for name in (['top','pre','tail'] if side==0 else ['bot','tail','seam']):
                s[p+name]=graph(d,p+name)
    return s

def reference():
    # Reference values for out-of-clock tests only. Neither decoder is given them.
    with np.load(D/'inputs.npz',allow_pickle=False) as d:
        return {w:{field:d[str(w)+'_'+field] for field in ('pre','extended','suffix','raw','full','pkt','ref','win')} for w in WS}

def cases(s,side):
    return [[Method(s,w,k,rate,side) for w in WS for k in range(4)] for rate in M]

def ready_peer(sync):
    sync.wait(timeout=90)

# All stored times are durations in ns, except t0 and end. The trace includes
# CPU overlap, FIFO contention and waiting for the independent receiver decode.
A_NAMES='t0 pre_cpu pre_pack pre_put pre_wait pre_tx late_cpu late_pack late_put late_wait late_tx late_due sender_slip pre_due'.split()
B_NAMES='end lower pre_get pre_unpack late_get late_unpack join receiver_slip prep_lead pre_read late_read'.split()
def trialA(c,mode,tag,a,ap):
    wait(ctrl,0,tag)
    p=None; old=None
    pc=pp=pw=pq=0
    busy=0
    if not mode and not c.single:
        e=now()
        p=c.prefix(a,ap)
        t=now()
        old=wire(p[:c.prebits])
        t1=now()
        enq,busy=put(0,tag,old,c.tp,0)
        pc,pp,pw=t-e,t1-t,enq-t1
        ctrl[39]=e
        ctrl[40]=tag
        wait(ctrl,8,tag)
    t0=now()+5000
    ctrl[16]=t0
    ctrl[17]=tag
    spin(t0)
    begin=now()
    if mode and not c.single and not c.reverse:
        e=begin
        p=c.prefix(a,ap)
        t=now()
        old=wire(p[:c.prebits])
        t1=now()
        enq,busy=put(0,tag,old,c.tp,0)
        pc,pp,pw=t-e,t1-t,enq-t1
    f=now()
    body=c.finishA(a,ap,p)
    q=now()
    fresh=wire(body)
    q1=now()
    enq,deadline=put(1,tag,fresh,c.tl,busy)
    lc,lp,lw,lq=q-f,q1-q,enq-q1,max(0,busy-enq)
    if c.reverse:
        e=now()
        p=c.prefix(a,ap)
        t=now()
        old=wire(p[:c.prebits])
        t1=now()
        enq,busy=put(0,tag,old,c.tp,deadline)
        pc,pp,pw,pq=t-e,t1-t,enq-t1,max(0,deadline-enq)
    # Reuse no slot until B is finished. Checks for A are also after the decision.
    wait(ctrl,24,tag)
    return (t0,pc,pp,pw,pq,c.tp,lc,lp,lw,lq,c.tl,deadline-t0,begin-t0,0 if c.single else busy-t0),old,fresh

def trialB(c,mode,tag,b,bp):
    pre=None; old=None
    pg=pu=lead=old_read=0
    ctrl[0]=tag
    if not mode and not c.single:
        x=now()
        old_read=x
        old=get(0,tag,c.np)
        y=now()
        pre=unwire(old,c.prebits)
        z=now()
        pg,pu=y-x,z-y
        wait(ctrl,40,tag)
        lead=z-ctrl[39]
        ctrl[8]=tag
    wait(ctrl,17,tag)
    t0=ctrl[16]
    spin(t0)
    begin=now()
    down=c.bot.decode_batch(b[None,:c.z])[0]
    t=now()
    if mode and not c.single and not c.reverse:
        x=t
        old_read=x
        old=get(0,tag,c.np)
        y=now()
        pre=unwire(old,c.prebits)
        z=now()
        pg,pu=y-x,z-y
    x=now()
    new_read=x
    fresh=get(1,tag,c.nl)
    y=now()
    post=unwire(fresh,c.latebits)
    z=now()
    lg,lu=y-x,z-y
    if c.reverse:
        x=z
        old_read=x
        old=get(0,tag,c.np)
        y=now()
        pre=unwire(old,c.prebits)
        z=now()
        pg,pu=y-x,z-y
    pkt,result=c.finishB(pre,post,down,bp)
    end=now()
    ctrl[24]=tag
    return (end,t-begin,pg,pu,lg,lu,end-z,begin-t0,lead,0 if c.single else old_read-t0,new_read-t0),pkt,result,old,fresh

def run(side,shared,sync,dirname,quick,cpu):
    init_ipc(cpu,shared)
    s=load_inputs(side)
    methods=cases(s,side)
    expected=reference()
    schedule=plan(quick)
    n=1 if quick else G
    names=B_NAMES if side else A_NAMES
    rec=np.zeros((2,len(M),n,K,8,len(names)),np.int64)
    count=0
    ready_peer(sync)
    start=now()
    for batch,(g,mode,j,ix,orders) in enumerate(schedule):
        for row,(k,order) in enumerate(zip(ix,orders)):
            x,shares=(s['b'][k],s['bp'][k]) if side else (s['a'][k],s['ap'][k])
            for idx in order:
                # Eight columns always allocated. Skip rawFirst in the ready condition.
                col=idx if mode or idx<3 else idx+1
                c=methods[j][col]
                count+=1
                if side==0:
                    trace,old,fresh=trialA(c,mode,count,x,shares)
                else:
                    trace,pkt,result,old,fresh=trialB(c,mode,count,x,shares)
                truth=expected[c.w]
                if c.single:
                    assert old is None and fresh==truth['full'][k].tobytes()
                else:
                    assert old==truth['extended' if c.raw else 'pre'][k].tobytes()
                    assert fresh==truth['raw' if c.raw else 'suffix'][k].tobytes()
                if side:
                    assert result==truth['ref' if c.single else 'win'][k]
                    if not c.single:assert np.array_equal(pkt,truth['pkt'][k])
                if g>=0:rec[mode,j,g,row,col]=trace
        if side==1 and g>=0 and (g+1)%10==0 and (batch+1)%(2*len(M))==0:
            print('Paired timings',g+1,round((now()-start)/1e9,1),flush=True)
    print('PASS',('A','B')[side],count,'including warm-up',round((now()-start)/1e9,2),'s',flush=True)
    np.save(dirname/('B.npy' if side else 'A.npy'),rec,allow_pickle=False)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='timing')
    parser.add_argument('--quick',action='store_true')
    parser.add_argument('--cpu',nargs=2,type=int,default=CFG['cpu'])
    a=parser.parse_args()
    assert Path(a.out).name==a.out and a.out not in ('.','..') and a.cpu[0]!=a.cpu[1]
    name=D/a.out
    name.mkdir(exist_ok=False)
    ctx=mp.get_context('spawn')
    shared=ctx.RawArray('Q',64),ctx.RawArray('B',128)
    sync=ctx.Barrier(2)
    procs=[ctx.Process(target=run,args=(side,shared,sync,name,a.quick,a.cpu[side])) for side in (0,1)]
    for p in procs:p.start()
    try:
        for p in procs:
            p.join()
            if p.exitcode!=0:raise RuntimeError(('worker failed',p.exitcode))
    finally:
        for p in procs:
            if p.is_alive():p.terminate()
    A=np.load(name/'A.npy',allow_pickle=False)
    B=np.load(name/'B.npy',allow_pickle=False)
    x=np.concatenate([A,B],axis=-1)
    meta=dict(cpu=a.cpu,platform=platform.platform(),processor=os.getenv('PROCESSOR_IDENTIFIER',''),
              py=platform.python_version(),numpy=np.__version__,psutil=psutil.__version__,
              clock=str(time.get_clock_info('perf_counter')),pymatching=pymatching.__version__,
              columns=A_NAMES+B_NAMES,quick=a.quick,
              sha={f:sha(D/f) for f in ('latency.py','design.json','prepare.py','inputs.npz')})
    ids=np.concatenate([np.array(ix,dtype=np.int32) for g,mode,j,ix,_ in plan(a.quick) if g>=0 and mode==0 and j==0])
    np.savez_compressed(name/'times.npz',traces=x,meta=np.asarray(json.dumps(meta,sort_keys=True)),ids=ids)
    used=x[...,0]!=0
    assert used.sum()==(1 if a.quick else G)*K*14*len(M)
    print('Saved',int(used.sum()),'trials',name,'max us',np.max(x[...,len(A_NAMES)]-x[...,0])/1e3,flush=True)
    for f in ('A.npy','B.npy'):
        (name/f).unlink()
if __name__=='__main__':main()
