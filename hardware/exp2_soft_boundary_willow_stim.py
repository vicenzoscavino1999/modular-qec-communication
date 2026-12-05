"""Label-blind two-candidate sector list and local confidence on public hardware and Stim."""
import os,sys,time,json,hashlib
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
sys.dont_write_bytecode=True
import numpy as np, pymatching,stim
from concurrent.futures import ProcessPoolExecutor
from sources import ROOT,PUBLIC,PUBLIC_SHA,CELLS,PRIOR,fetch,sha,dump,public_record
assert all(sha(PUBLIC/k)==v for k,v in PUBLIC_SHA.items())
sys.path.insert(0,str(PUBLIC))
os.environ['PAPER3_WORK']=str(ROOT/'working')
from src.core import frontier_2p1d as F
from src.stage4_circuit_2p1d import verificar_g3_19d as old
WILLOW_REF=public_record('hardware_willow')
SEED=11842026
STIM={'stim':3,'stim_p005':5}
METHODS=('Global','Hard','Conf1','Conf2','Conf4','S2-sparse','S2-full')
def rng(i,stream):
    return np.random.default_rng([WILLOW_REF['seed'],i,stream])
def cap_for(key):
    return 12. if key in STIM else 8.
def unpack(w):
    return np.unpackbits(w.data,count=w.nbits,axis=1,bitorder='little')
def pack(arr,b):
    assert arr.shape[1]==b and np.all(arr<=1)
    return F.Wire(np.packbits(arr,axis=1,bitorder='little'),b)
def serial(v,k):
    return ((v[:,None]>>np.arange(k))&1).astype(np.uint8)
def deserial(mat):
    return mat@(1<<np.arange(mat.shape[1]))
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
class Alternative:
    """One optimal contact vector per local frame. The second is the best opposite-frame word."""
    def __init__(self,f,cap):
        self.cap=cap
        self.f=f;n=len(f.alice_ids);self.n=n
        self.sec=F.Sector(n,[(a,logical,p) for a,_,logical,p in f._owned])
        assert not self.sec.generic and self.sec.flippable
        self.graph=pymatching.Matching()
        for uv,tags,w in f.sender.edges:
            logical=tags>>(f.nbits-1)
            if len(uv)==1:
                x=uv[0];y=n+(logical^int(self.sec.gauge[x]))
            else:x,y=uv
            self.graph.add_edge(x,y,weight=w,fault_ids=set(F.indices(tags)),merge_strategy='smallest-weight')
        self.graph.ensure_num_fault_ids(f.nbits)
    def send(self,a,h):
        f=self.f;z,w=f.sender.run(a);v=a^f.sender.base
        other=z[:,-1]^f.sender.tags[-1]^1
        flag=other^((v@self.sec.gauge)&1)
        both=np.column_stack((v,np.bitwise_xor.reduce(v,axis=1)^flag,flag))
        alt,cost=self.graph.decode_batch(both,return_weights=True)
        alt^=f.sender.tags
        assert np.all(alt[:,-1]!=z[:,-1]) and np.all(cost+0.5001>=w)
        margin=np.maximum(0,np.rint(cost-w))/F.SCALE
        z[:,:h.shape[1]]^=h;alt[:,:h.shape[1]]^=h
        hard=pack(z,f.nbits)
        packets={}
        # Public ceiling; the highest code denotes infinite confidence.
        for k in (1,2,4):
            code=np.minimum((margin*(2**k)/self.cap).astype(int),2**k-1)
            packets['Conf'+str(k)]=pack(np.column_stack((z,serial(code,k))),f.nbits+k)
        # Publicly fixed 1-nat nearest quantization clipped at 15 nats.
        penalty=np.clip(np.floor(margin+.5),0,15).astype(int)
        packets['S2-full']=pack(np.column_stack((z,alt[:,:-1],serial(penalty,4))),2*f.nbits+3)
        different=z[:,:-1]!=alt[:,:-1]
        ports=different.shape[1];width=ports.bit_length()
        assert ports+2<=1<<width
        count=different.sum(axis=1)
        index=np.where(count==1,different.argmax(axis=1),np.where(count==0,ports+1,ports))
        packets['S2-sparse']=pack(np.column_stack((z,serial(index,width),serial(penalty,4))),f.nbits+width+4)
        return hard,packets
def bob_sectors(f,word,b,h):
    view=np.column_stack((h,b));view[:,f._local_ports]^=word[:,:-1]
    ok=f.receiver.feasible(view);result=np.empty((len(b),2))
    for mask,repair in ((ok,False),(~ok,True)):
        if not mask.any():continue
        model=f._repair_model() if repair else f.receiver
        v=view[mask]
        if repair:v=np.column_stack((v,np.zeros((len(v),len(f.alice_ids)),np.uint8)))
        zz,g=model.solve(v);_,weight=model.free.run(v)
        win=zz^word[mask,-1];w=weight/F.SCALE
        result[mask,0]=np.where(win==0,w,w+g);result[mask,1]=np.where(win==1,w,w+g)
    return result
def boxplus_code(code,k,cap,g):
    score=g.copy();finite=code!=(1<<k)-1
    qa=(code[finite]+.5)*cap/(1<<k);gb=g[finite]
    score[finite]=np.minimum(qa,gb)+np.log1p(np.exp(-qa-gb))-np.log1p(np.exp(-np.abs(qa-gb)))
    return score

def sparse_words(packet,nbits):
    ports=nbits-1;width=ports.bit_length()
    assert packet.nbits==nbits+width+4
    w=unpack(packet);first=w[:,:nbits];second=first.copy();second[:,-1]^=1
    code=deserial(w[:,nbits:-4]);penalty=deserial(w[:,-4:])
    assert np.all(code<=ports+1)
    rows=np.flatnonzero(code<ports);second[rows,code[rows]]^=1
    return first,second,code,penalty

def sector_choice(first,second,penalty,hard):
    costs=np.minimum(first,second+penalty[:,None])
    pred=np.where(costs[:,0]==costs[:,1],hard,costs[:,1]<costs[:,0]).astype(np.uint8)
    return pred,np.abs(costs[:,1]-costs[:,0])

def protocols(f,model,encoder,s,h,diagnostics=None):
    a=s[:,f.alice_ids];b=s[:,f.bob_ids];j=h^s[:,f.seam_ids]
    raw=pack(np.column_stack((a,h)),len(f.alice_ids)+len(f.seam_ids))
    rx=unpack(raw);view=np.zeros_like(s);na=len(f.alice_ids)
    view[:,f.alice_ids]=rx[:,:na];view[:,f.seam_ids]=rx[:,na:]^j;view[:,f.bob_ids]=b
    out={'Global':(*model.solve(view),raw.nbits)}
    hard,pkts=encoder.send(a,h);z,g,_=f.receive(hard,b,j);out['Hard']=(z,g,hard.nbits)
    for k in (1,2,4):
        key='Conf'+str(k);p=pkts[key];w=unpack(p);assert np.array_equal(w[:,:f.nbits],unpack(hard))
        score=boxplus_code(deserial(w[:,f.nbits:]),k,encoder.cap,g)
        out[key]=(z,score,p.nbits)
    sparse=pkts['S2-sparse'];first,second,code,penalty=sparse_words(sparse,f.nbits)
    full=pkts['S2-full'];w=unpack(full);other=np.column_stack((w[:,f.nbits:-4],w[:,f.nbits-1]^1))
    ports=f.nbits-1;active=code!=ports
    assert np.array_equal(first,w[:,:f.nbits]) and np.array_equal(penalty,deserial(w[:,-4:]))
    differing=(first[:,:-1]!=other[:,:-1]).sum(axis=1)
    assert np.array_equal(differing>1,~active) and np.array_equal(differing==0,code==ports+1)
    assert np.array_equal(second[active],other[active])
    c1=bob_sectors(f,first,b,j)
    # Sparse uses only the candidate decoded from its wire. Full reuses identical matching calls.
    alt_cost=np.empty_like(c1);sp=z.copy();sg=g.copy()
    if active.any():
        alt_cost[active]=bob_sectors(f,second[active],b[active],j[active])
        sp[active],sg[active]=sector_choice(c1[active],alt_cost[active],penalty[active],z[active])
    out['S2-sparse']=(sp,sg,sparse.nbits)
    if (~active).any():
        alt_cost[~active]=bob_sectors(f,other[~active],b[~active],j[~active])
    pred,gap=sector_choice(c1,alt_cost,penalty,z)
    out['S2-full']=(pred,gap,full.nbits)
    if diagnostics is not None:
        diagnostics.update(zero=int((differing==0).sum()),one=int((differing==1).sum()),fallback=int((~active).sum()))
    assert all(np.all(np.isfinite(v[1])|np.isposinf(v[1])) for v in out.values())
    return out
def inputs(key):
    if key in STIM:
        p=STIM[key];c,dm,g,fs,*_=old.setup(11,11,p,1)
        seed=SEED if p==3 else SEED+1
        sampler=c.compile_detector_sampler(seed=seed)
        # Fixed chunking is part of the reproducibility contract.
        s=[];y=[]
        for i in range(200):
            batch,obs=sampler.sample(1000,separate_observables=True)
            s.append(batch.astype(np.uint8));y.append(obs[:,0].astype(np.uint8))
        return np.concatenate(s),lambda:np.concatenate(y),fs['bell'],g,(88 if p==3 else 89),dict(p=p/1000,circuit=digest(str(c).encode()),dem=digest(str(dm).encode()),seed=seed,stim=stim.__version__,family_source_sha256=sha(old.__file__))
    folder=ROOT/'sources/willow'/key;m=json.loads((folder/'metadata.json').read_text())
    dem=stim.DetectorErrorModel.from_file(folder/PRIOR)
    coords=[];sites=set(map(tuple,m['meas_qubit_coords']))
    for cs in dem.get_detector_coordinates().values():
        v=np.reshape(cs,(-1,3));anc={(x,y) for x,y,t in v if (x,y) in sites}
        assert len(anc)==1
        x,y=anc.pop();coords.append((x+y,x-y,max(v[:,2])))
    f=F.Frontier(dem,coordinates=coords);g=F.Sector(f.N,F.components(dem))
    s=stim.read_shot_data_file(path=folder/'detection_events.b8',format='b8',num_detectors=f.N).astype(np.uint8)
    return s,lambda:np.fromfile(folder/'obs_flips_actual.b8',np.uint8),f,g,WILLOW_REF['cells'][key]['seed_key'],dict(metadata=sha(folder/'metadata.json'),prior=sha(folder/PRIOR))
def worker_init(key):
    global graph,stage,encoder
    if key in STIM:
        _,_,stage,fs,*_=old.setup(11,11,STIM[key],1);graph=fs['bell']
    else:
        _,_,graph,stage,_,_=inputs(key)
    encoder=Alternative(graph,cap_for(key))

def worker_calc(pair):
    info={};rows=protocols(graph,stage,encoder,*pair,info)
    return rows,info

def run_cell(key):
    s,labels,f,g,i,meta=inputs(key);enc=Alternative(f,cap_for(key))
    s_hash=digest(np.packbits(s,axis=1,bitorder='little'));gen=rng(i,1)
    pred={k:[] for k in METHODS};score={k:[] for k in METHODS};counts=dict(zero=0,one=0,fallback=0)
    start=time.perf_counter()
    def batches():
        for ix in range(0,len(s),500):
            v=s[ix:ix+500];yield v,gen.integers(0,2,(len(v),len(f.seam_ids)),dtype=np.uint8)
    with ProcessPoolExecutor(max_workers=6,initializer=worker_init,initargs=(key,)) as pool:
        for out,info in pool.map(worker_calc,batches(),chunksize=2):
            for k,(z,gap,bits) in out.items():pred[k].append(z);score[k].append(gap)
            for k,v in info.items():counts[k]+=v
    h=rng(i,1).integers(0,2,(500,len(f.seam_ids)),dtype=np.uint8)[:20]
    alt=protocols(f,g,enc,s[:20],h^1)
    for k in METHODS:
        assert np.array_equal(alt[k][0],pred[k][0][:20]) and np.array_equal(alt[k][1],score[k][0][:20])
    assert sum(counts.values())==len(s)
    tie=rng(i,6).permutation(len(s));blockid=np.arange(len(s))//1000
    y=labels()
    pred={k:np.concatenate(v) for k,v in pred.items()};score={k:np.concatenate(v) for k,v in score.items()}
    from stats_hw import summarize
    stats=summarize(pred,score,y,tie,blockid,seed=i,comparisons=[(k,'Hard') for k in METHODS if k!='Hard']+[('S2-sparse','S2-full'),('S2-sparse','Global'),('S2-full','Global')])
    for k in METHODS:
        stats['methods'][k].update(bits=out[k][2],compression=out['Global'][2]/out[k][2])
    stats.update(contact_changes=counts,confidence_cap=enc.cap,n=len(s),seconds=time.perf_counter()-start,source=meta,detectors_sha256=s_hash,labels_sha256=digest(y),mask_test=20)
    if key not in STIM:
        prior=WILLOW_REF['cells'][key]
        for k,old in [('Global','global'),('Hard','bell')]:
            assert digest(pred[k])==prior['label_blind_prediction_sha256'][old]
            for a in ('90','100'):assert stats['methods'][k][a]['errors']==prior['methods'][old]['alpha'][a]['errors']
    return stats
def main():
    fetch('willow')
    folder=ROOT/'working';folder.mkdir(exist_ok=True)
    rows={}
    for key in [*CELLS,*STIM]:
        cache=folder/('soft_'+key.replace('/','_')+'.json')
        sig=digest((sha(__file__)+sha(ROOT/'stats_hw.py')+sha(ROOT/'sources.py')+sha(F.__file__)+sha(old.__file__)).encode())
        if cache.exists() and json.loads(cache.read_text())['config']==sig:row=json.loads(cache.read_text())['row']
        else:
            row=run_cell(key);dump(cache,dict(config=sig,row=row))
        rows[key]=row;print(key,'complete',row['n'],flush=True)
    obj=dict(source_manifest_sha256=sha(ROOT/'sources/willow/manifest.json'),frozen_decoder_sha256=sha(F.__file__),method='MWPM hard + complementary-frame candidate, quantized penalty; label-free local XOR confidence',cells=rows)
    dump(ROOT/'results_soft_boundary.json',obj)
    from stats_hw import summary,report_notes
    summary(rows,ROOT/'summary_soft_boundary.txt')
    report_notes(obj,ROOT/'summary_soft_boundary.txt',False)
if __name__=='__main__':main()

