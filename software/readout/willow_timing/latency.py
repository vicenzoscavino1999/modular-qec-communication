"""Paired, synchronous, single-shot CPU benchmark for the same h=6 window."""
from pathlib import Path
from time import perf_counter_ns as now
from datetime import datetime, timezone
import argparse, json, sys, platform, time, hashlib
if not __debug__:
    raise RuntimeError("Run without -O")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'willow_plane'))
import transfer as tr
from transfer import ex, np, fr, sha
import psutil
from willow import stim, pm
assert sha(Path(tr.__file__))=='bc67dfc2bda982dac3c468cfef6ab8da1e46e3465527d68c8dd2e08d60399a10'

SEED = 61612506
METHODS = ['A','B12','A_ready','B12_ready']
# Each variant occupies each position once and follows every other variant once.
LATIN = np.array([[(i+j)%4 for j in (0,1,3,2)] for i in range(4)],np.uint8)
G = 50
K = 40
WARM = 64

def encode(values, length):
    return fr.Wire(np.packbits(values,axis=1,bitorder='little'),length)

def decode(w):
    return np.unpackbits(w.data,axis=1,count=w.nbits,bitorder='little')

class Ready:
    """Paired control. Fold the boundary contribution before data readout in both cases."""
    def __init__(self,w,l):
        self.w,self.l = w,l
        self.sizes = np.cumsum(l.lengths)[:-1]
        self.pref = len(l.pre)
        self.width = len(l.post)+1

    def prepare(self,past,mask,remote):
        l = self.l
        x,_ = self.w.before.run(past)
        p = x[:,l.pre].copy()
        p[:,:len(l.ma)] ^= mask[:,l.ma]
        c = x[:,l.post]
        u = past[:,l.pa].copy()
        u[:,l.slots] ^= x[:,l.N:]
        v = mask[:,l.pm]^c[:,l.shared]
        side = c[:,l.extra]
        frame = x[:,l.N-1:l.N]
        if remote:
            wire = encode(np.column_stack((p,u,v,side,frame)), l.early)
            p,u,v,side,frame = np.split(decode(wire),self.sizes,axis=1)
        else:
            wire = encode(p,self.pref)
            p = decode(wire)
        # Only the prefix is held by B in the old scheme. The state stays with
        # the owner of the suffix solve, A for old and B for new.
        z = np.zeros((1,l.nz),np.uint8)
        z[:,l.known] = u
        offset = np.zeros((1,self.width),np.uint8)
        offset[:,l.shared] = v
        offset[:,l.extra] = side
        offset[:,-1:] = frame
        return wire,p,(z,offset)

    def solve(self,state,y):
        z,offset = state
        z[:,self.l.final] = y[:,:9]
        offset[:,self.l.shared_final] = y[:,9:]
        tail,_ = self.w.after.run(z)
        return tail^offset

    def join(self,prefix,tail):
        l = self.l
        words = np.empty((1,l.N),np.uint8)
        words[:,l.pre] = prefix
        words[:,l.post] = tail[:,:-1]
        words[:,-1:] = tail[:,-1:]
        return encode(words, l.N)

class Trial:
    def __init__(self,f,b,T):
        self.f = f
        self.w = w = tr.Window(f,T,6)
        self.l = l = tr.Layout(w,b,T)
        self.tx = tr.Sender(w,l)
        self.rx = tr.Receiver(l,w.late)
        self.opt = Ready(w,l)
        self.cases = (self.old,self.new,self.a_ready,self.b_ready)

    def old(self,a,m,bob,half):
        w,f = self.w,self.f
        t0 = now()
        state = w.freeze(a[:,w.old],m[:,w.seam_pre])
        t1 = now()
        msg = w.finish(state,a[:,w.new],m[:,w.seam_post])
        t2 = now()
        result = f.receive(msg,bob,half,gap=False)
        t3 = now()
        return (t1-t0,t2-t1,t3-t2,-1),msg,result,None,None

    def new(self,a,m,bob,half):
        l,f,tx,rx = self.l,self.f,self.tx,self.rx
        t0 = now()
        pre = tx.early(a[:,l.old],m[:,l.past_mask])
        t1 = now()
        late = tx.late(a[:,l.read_a],m[:,l.read_m])
        msg = rx.recover(pre,late)
        t2 = now()
        result = f.receive(msg,bob,half,gap=False)
        t3 = now()
        return (t1-t0,t2-t1,t3-t2,-1),msg,result,pre,late

    def a_ready(self,a,m,bob,half):
        l,f,opt = self.l,self.f,self.opt
        t0 = now()
        pre,prefix,state = opt.prepare(a[:,l.old],m[:,l.past_mask],False)
        t1 = now()
        final = np.column_stack((a[:,l.read_a],m[:,l.read_m]))
        late = encode(opt.solve(state,final),opt.width)
        ts = now()
        msg = opt.join(prefix,decode(late))
        t2 = now()
        result = f.receive(msg,bob,half,gap=False)
        t3 = now()
        return (t1-t0,t2-t1,t3-t2,ts-t1),msg,result,pre,late

    def b_ready(self,a,m,bob,half):
        l,f,opt = self.l,self.f,self.opt
        t0 = now()
        pre,prefix,state = opt.prepare(a[:,l.old],m[:,l.past_mask],True)
        t1 = now()
        final = np.column_stack((a[:,l.read_a],m[:,l.read_m]))
        late = encode(final,12)
        ts = now()
        msg = opt.join(prefix,opt.solve(state,decode(late)))
        t2 = now()
        result = f.receive(msg,bob,half,gap=False)
        t3 = now()
        return (t1-t0,t2-t1,t3-t2,ts-t1),msg,result,pre,late

    def paired(self,inputs,order,expected):
        out = [None]*4
        for k in order:
            out[k] = self.cases[k](*inputs)
        # Checks are outside the four clocks, including equality of the two wires.
        orig = out[0][1]
        for _,w,(p,_,bad),_,_ in out:
            assert w.nbits==orig.nbits and w.data.tobytes()==orig.data.tobytes()
            assert int(p[0])==int(expected) and not bad[0]
        for j,n in ((3,self.l.early),(4,12)):
            v,w = out[1][j],out[3][j]
            assert v.nbits==w.nbits==n and v.data.tobytes()==w.data.tobytes()
        early,late = out[2][-2:]
        assert (early.nbits,late.nbits)==(self.w.bits['early'],self.w.bits['late'])
        old = decode(orig)
        assert np.array_equal(decode(early),old[:,self.l.pre])
        assert np.array_equal(decode(late),old[:,np.r_[self.l.post,self.l.N-1]])
        return [row[0] for row in out]

def design(b,T):
    rng = np.random.default_rng([SEED,T,int(b=='Z')])
    blocks = rng.permutation(G)
    ids = np.concatenate([1000*g+rng.choice(1000,K,replace=False) for g in blocks])
    warm = rng.choice(np.setdiff1d(np.arange(G*1000),ids),WARM,replace=False)
    orders = np.vstack([rng.permutation(4) for _ in range(len(ids)//4)]).ravel()
    return warm,ids,orders

def full_order():
    pairs = [(b,T) for b in 'XZ' for T in tr.ROUNDS]
    np.random.default_rng(SEED).shuffle(pairs)
    return pairs

def get_inputs(b,T,f,ids):
    # Restore all random Bell shares in their original 500-shot batches.
    with np.load(ex.data_path(b,T),allow_pickle=False) as f0:
        info=json.loads(str(f0['meta']))
        assert info['files']==ex.checks(b,T) and info['selection_sha']==ex.LOCK
    with np.load(ex.name(b,T),allow_pickle=False) as f6:
        q=json.loads(str(f6['meta']))
        assert q['old_sha']==sha(ex.data_path(b,T)) and q['selection_sha']==tr.SELECTION
        assert q['mask_seed']==info['mask_seed'] and q['bits'][1]['h']==6
        expected = f6['decision'][1,ids]
    det,y=ex.read(b,T,f)
    rng=np.random.default_rng(info['mask_seed'])
    masks = np.empty((len(ids),len(f.seam_ids)),np.uint8)
    for j in range(0,len(y),tr.BATCH):
        m=rng.integers(0,2,(tr.BATCH,len(f.seam_ids)),dtype=np.uint8)
        ix=(ids>=j)&(ids<j+tr.BATCH)
        masks[ix]=m[ids[ix]-j]
    s=np.unpackbits(det[ids],axis=1,count=f.N,bitorder='little')
    data=(np.ascontiguousarray(s[:,f.alice_ids]),masks,np.ascontiguousarray(s[:,f.bob_ids]),
          np.ascontiguousarray(s[:,f.seam_ids]^masks))
    return data,expected

def run(b,T,short):
    start=time.perf_counter()
    _,f=tr.model(b,T)
    tr.check_time(b,T,f)
    w=Trial(f,b,T)
    warm,ids,orders=design(b,T)
    if short:
        ids=ids[:80]
        orders=orders[:80]
    x,expected=get_inputs(b,T,f,np.r_[warm,ids])
    times=np.empty((len(ids),4,4),np.int64)
    for i in range(-WARM,len(ids)):
        j=WARM+i
        values=tuple(field[j:j+1] for field in x)
        order=LATIN[orders[i] if i>=0 else i%4].tolist()
        z=w.paired(values,order,expected[j])
        if i>=0:
            times[i]=z
    assert (times[:,:,:3]>=0).all()
    post=times[:,:,1:3].sum(axis=2)
    print(b,T,'medians post (us)',np.median(post,axis=0)/1000,
          'paired',np.median(post[:,1::2]-post[:,::2],axis=0)/1000,
          'elapsed',round(time.perf_counter()-start,2),flush=True)
    return times, ids, orders, expected[WARM:]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cpu',type=int,default=4,help='logical CPU for this process only (-1 unpinned)')
    ap.add_argument('--quick',action='store_true',help='80 trials, T=13 and T=250, X/Z, no files')
    ap.add_argument('--out',default='timings.npz',help='new .npz filename')
    args=ap.parse_args()
    path=HERE/args.out
    if Path(args.out).name!=args.out or path.suffix!='.npz' or (path.exists() and not args.quick):
        raise ValueError('Choose an unused .npz name under the benchmark folder')
    ex.frozen()
    assert sha(ex.HERE/'selection.json')==tr.SELECTION
    start=time.perf_counter()
    process=psutil.Process()
    if args.cpu>=0:
        process.cpu_affinity([args.cpu])
        assert process.cpu_affinity()==[args.cpu]
    cpu=platform.processor()
    if sys.platform=='win32':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    info=dict(utc=datetime.now(timezone.utc).isoformat(),cpu=cpu,affinity=process.cpu_affinity(),
              platform=platform.platform(),clock=str(time.get_clock_info('perf_counter')),
              python=sys.version.split()[0],numpy=np.__version__,stim=stim.__version__,
              pymatching=pm.__version__,psutil=psutil.__version__,seed=SEED,warm=WARM,
              methods=METHODS,phases=['early','window_and_join','receive','sender_subset_if_ready'],
              units='ns',timing_sha256=sha(Path(__file__)),protocol_sha256=sha(Path(tr.__file__)))
    print(info,flush=True)
    pairs=[k for k in full_order() if not args.quick or k[1] in (13,250)]
    results=[run(b,T,args.quick) for b,T in pairs]
    print('All packets and decisions match. Elapsed (s)',round(time.perf_counter()-start,2),flush=True)
    if not args.quick:
        times,ids,orders,expected=map(np.stack,zip(*results))
        with path.open('xb') as fp:
            np.savez_compressed(fp,meta=json.dumps(info),pairs=json.dumps(pairs),times=times,
                                ids=ids,orders=orders,expected=expected)

if __name__=='__main__':
    main()
