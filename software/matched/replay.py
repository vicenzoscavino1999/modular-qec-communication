"""Recreate the Willow and Stim arrays from the supplied decoders."""
from pathlib import Path
import os, sys, json, time, argparse
from concurrent.futures import ProcessPoolExecutor
HERE=Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Enable Python assertions.")
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("hardware",nargs="?",type=Path,default=HERE.parent/"hardware",help="Path to the bundled device programs")
p.add_argument("--source-base",type=Path,help="optional alternative parent of sources/willow")
p.add_argument("--workers",type=int,default=4,choices=range(1,9))
args=p.parse_args()
HW=args.hardware.resolve()
RAW=(args.source_base or HW).resolve()
sys.dont_write_bytecode=True
os.environ.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
sys.path.insert(0,str(HW))
import sources
sources.ROOT=HERE
import alternatives as E
E.ROOT=RAW
import numpy as np
REF = json.loads((HERE.parent/'data/results_soft_boundary.json').read_bytes())['cells']
CELLS = {'willow':('d7_at_q6_7/Z/r10',11,50000), 'stim':('stim_p005',12,200000)}

class WithMargin(E.Alternative):
    """Encode the margin before loading any labels."""
    def send(self, a, h):
        hard, packets = super().send(a,h)
        f = self.f
        z, w = f.sender.run(a)
        assert np.array_equal(E.unpack(hard)[:,-1],z[:,-1])
        v = a ^ f.sender.base
        opposite = z[:,-1] ^ f.sender.tags[-1] ^ 1
        flag = opposite ^ ((v @ self.sec.gauge) & 1)
        both = np.column_stack((v,np.bitwise_xor.reduce(v,axis=1)^flag,flag))
        alt, cost = self.graph.decode_batch(both,return_weights=True)
        assert E.F.SCALE==1000 and np.all((alt[:,-1]^f.sender.tags[-1])==opposite)
        m = np.maximum(0,np.rint(cost-w)).astype(np.int64)
        # Quantize on [0,16] nats. Only the word crosses the interface.
        k = self.k
        q = np.minimum((m*(1<<k))//16000,(1<<k)-1)
        self.wire = E.pack(np.column_stack((E.unpack(hard),E.serial(q,k))),hard.nbits+k)
        assert self.wire.nbits==packets['S2-sparse'].nbits
        word = E.unpack(self.wire)
        assert np.array_equal(word[:,:hard.nbits],E.unpack(hard))
        assert np.array_equal(E.deserial(word[:,hard.nbits:]),q)
        for j in (1,2,4):
            orig = E.deserial(E.unpack(packets['Conf'+str(j)])[:,-j:])
            assert np.array_equal(orig,np.minimum((m/1000*(2**j)/self.cap).astype(int),(1<<j)-1))
        penalty = E.deserial(E.unpack(packets['S2-sparse'])[:,-4:])
        assert np.array_equal(penalty,np.minimum(15,(m+500)//1000))
        self.penalty = penalty.astype(np.uint8)
        return hard, packets

def init_cell(key,k):
    global enc,graph,model
    E.worker_init(key)
    graph, model = E.graph, E.stage
    enc = WithMargin(graph,E.cap_for(key))
    enc.k = k

def decode(x):
    s,h = x
    info={}
    out = E.protocols(graph,model,enc,s,h,info)
    rec = {}
    for name,(z,g,bits) in out.items():
        rec['p_'+name] = z.astype(np.uint8)
        rec['g_'+name] = g
    rec['qa'] = E.deserial(E.unpack(enc.wire)[:,graph.nbits:]).astype(np.uint16)
    rec['penalty'] = enc.penalty
    return rec, {k:v[2] for k,v in out.items()},info

def run(name,key,k,n):
    start = time.perf_counter()
    ref = REF[key]
    s,get_y,f,g,seed,meta = E.inputs(key)
    source = dict(ref['source'])
    if name == 'stim':
        # The source paths changed. Check both generators and the exact circuit and DEM below.
        assert source['family_source_sha256']=='4a8e0519b24b20c4dd72dbd379308e1b64c460f9b2ed9803665af2fa51305008'
        assert meta['family_source_sha256']=='913711e105634056fdffdd4709825f0507c91eadf8be4bb6902625949ca418ba'
        source['family_source_sha256']=meta['family_source_sha256']
    assert len(s)==n and ref['n']==n and source==meta, (name, meta, source)
    assert E.digest(np.packbits(s,axis=1,bitorder='little'))==ref['detectors_sha256']
    gen = E.rng(seed,1)
    def chunks():
        for i in range(0,n,500):
            v=s[i:i+500]
            yield v,gen.integers(0,2,(len(v),len(f.seam_ids)),dtype=np.uint8)
    print(name,'detectors and input hashes match',n,flush=True)
    pieces=[]; changes={'zero':0,'one':0,'fallback':0}
    init_cell(key,k)
    v,h=next(chunks())
    first = decode((v[:20],h[:20]))[0]
    second = decode((v[:20],h[:20]^1))[0]
    assert all(np.array_equal(first[j],second[j]) for j in first)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=init_cell,initargs=(key,k)) as pool:
        for step,(part,bits,info) in enumerate(pool.map(decode,chunks(),chunksize=2),1):
            assert bits=={m:ref['methods'][m]['bits'] for m in E.METHODS}
            for j in changes: changes[j]+=info[j]
            pieces.append(part)
            if step%80==0: print(name,step*500,round(time.perf_counter()-start,1),'s',flush=True)
    assert changes==ref['contact_changes']
    data={j:np.concatenate([d[j] for d in pieces]) for j in first}
    assert all(np.array_equal(first[j],data[j][:20]) for j in first)
    y=get_y();tie=E.rng(seed,6).permutation(n)
    assert E.digest(y)==ref['labels_sha256']
    for m in E.METHODS:
        z=data['p_'+m];g=data['g_'+m]
        original=ref['methods'][m]
        assert E.digest(z)==original['pred_sha256']
        order=np.lexsort((tie,-g))
        for a in ['90','100']:
            sel=order[:n*int(a)//100]
            assert (z[sel]!=y[sel]).sum()==original[a]['errors']
            assert len(sel)==original[a]['accepted']
    assert all(np.array_equal(data['p_Hard'],data['p_Conf'+str(j)]) for j in (1,2,4))
    data.update(y=y,tie=tie,bits=np.asarray(k),seed=np.asarray(seed))
    with np.load(HERE/(name+'.npz'),allow_pickle=False) as z:
        assert set(data)==set(z.files)
        for field,array in data.items():
            np.testing.assert_array_equal(z[field],array)
    print("PASS",name,len(data),"arrays including predictions, margins and tie order",
          round(time.perf_counter()-start,1),"s",flush=True)

if __name__=='__main__':
    for name,values in CELLS.items():
        run(name,*values)
