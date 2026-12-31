"""Run the three pre-specified lossless encoders on the same window records."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import replay
from replay import np, pt, HERE, spec, sha
import coding as cd

METHODS = ('coordinates','combinatorial','arithmetic')
BRANCH = 'd1a99fa62306a4c1986005b6f148db9f4c951bc7c4f62a8407549e04c5f22659'

def projection_rank():
    # Rows of A's last plane. A final readout at each selected data site
    # contributes its column. The extra index in maskA represents a fixed zero.
    with np.load(HERE/'development.npz',allow_pickle=False) as f:
        mask=f['maskA'][np.r_[0:90,120:126]]
        width=f['af'].shape[1]
    pivots={}
    for row in mask:
        v=0
        for i in row:
            if i < width:
                v ^= 1<<int(i)
        while v:
            k=v.bit_length()-1
            if k not in pivots:
                pivots[k]=v
                break
            v ^= pivots[k]
    assert len(pivots)==96
    return len(pivots)

def set_up(libpath):
    lib=cd.load(libpath)
    freq=cd.fit(lib,replay.archived('training','a'))
    # This byte string alone specifies the model. No training record at B.
    table=freq.astype('<u2').tobytes()
    assert hashlib.sha256(table).hexdigest()==BRANCH
    pred=cd.predictors()
    probes=np.zeros((6,3072),np.uint8)
    probes[1]=1
    probes[2,::2]=1
    probes[3,[0,2879,2880,3071]]=1
    probes[4,2879:]=1
    probes[5,100:220]=1
    for got, size in roundtrips(lib,pred,freq,probes,True):
        assert np.array_equal(got,probes)
    return table

def roundtrips(lib,pred,table,a,check):
    yield cd.positions_roundtrip(a,False)
    yield cd.positions_roundtrip(a,True)
    yield cd.entropy_roundtrip(lib,pred,table,a,check)

def group(task):
    number, directory, libpath, model = task
    lib=cd.load(libpath)
    pred=cd.predictors()
    freq=np.frombuffer(model,dtype='<u2').astype(np.uint16).reshape(27,729)
    assert hashlib.sha256(model).hexdigest()==BRANCH
    meta,single,truth=replay.reference(number)
    path=Path(directory)/f'pair{number+1}.npy'
    paired=np.load(path,allow_pickle=False,mmap_mode='r')
    assert paired.shape==(100000,2,384)
    dec=replay.Memory().decs[7]
    start=spec['exploration'][0]
    stats=np.empty((len(single)-start,6),dtype=np.uint16)
    digest=hashlib.sha256()
    for lo in range(start,len(single),1024):
        hi=min(lo+1024,len(single))
        a,b=[np.unpackbits(paired[lo:hi,j],axis=1,bitorder='little') for j in (0,1)]
        part=stats[lo-start:hi-start]
        part[:,0]=a[:,:2880].sum(axis=1)
        part[:,1]=a[:,2880:].sum(axis=1)
        part[:,2]=(a[:,2880:]^b[:,2880:]).sum(axis=1)
        up,down=pt.solve(dec,a,b,2880)
        dec0,wire=pt.close(up,down,a[:,2880:],b[:,2880:],dec[2],192)
        assert np.array_equal(dec0,single[lo:hi])
        digest.update(wire.tobytes())
        for j,(recv,size) in enumerate(roundtrips(lib,pred,freq,a,lo<spec['confirmation'][0])):
            assert np.array_equal(recv,a), (number,lo,METHODS[j])
            # B runs the original upper matching on decoded inputs only.
            other=dec[0].decode_batch(np.ascontiguousarray(recv[:,:2880]))
            decision,packet=pt.close(other,down,recv[:,2880:],b[:,2880:],dec[2],192)
            assert np.array_equal(packet,wire) and np.array_equal(decision,single[lo:hi])
            assert size.max()<=65535
            part[:,3+j]=size
        if (hi-start)%24576==0 or hi==len(single):
            print('Exact reconstruction and original decisions, group',number+1,'blocks',hi-start,flush=True)
    assert np.array_equal(stats[:,3],204+12*stats[:,0])
    assert np.array_equal(stats[:,4],204+np.take(cd.BITS,stats[:,0]))
    return stats,dict(group=number+1,seed=meta['seed'],Aplus_observations=meta['observations'],
                      strip_inputs_sha256=sha(path),direct_packets_after_training_sha256=digest.hexdigest())

def describe(values):
    w=np.sort(values.ravel().astype(np.int64))
    return dict(sum=int(w.sum()),mean=float(w.mean()),median=float(np.median(w)),
                p95=int(w[math.ceil(.95*len(w))-1]),p99=int(w[math.ceil(.99*len(w))-1]),
                min=int(w[0]),max=int(w[-1]),group_means=values.mean(axis=1).tolist())

def summary(stats, name):
    lo,hi=spec[name]
    z=stats[:,lo-spec['exploration'][0]:hi-spec['exploration'][0]]
    assert z.shape==(4,hi-lo,6)
    n=len(z)*(hi-lo)
    out=dict(blocks=n,lossless_packets_checked=3*n,mismatched_records=0,mismatched_packets=0,
             mismatched_decisions=0,interior_weight=describe(z[:,:,0]),
             A_share_fraction=float(z[:,:,1].mean()/192),seam_fraction_after_xor=float(z[:,:,2].mean()/192))
    for j,key in enumerate(METHODS):
        v=z[:,:,3+j].astype(np.int64)
        out[key]=dict(payload=describe(v),frame=describe(32+8*((v+7)//8)),
                      above_193=int((v>193).sum()),fraction_above_193=float((v>193).mean()),
                      mean_over_193=float(v.mean()/193),saving_fraction=float(1-193/v.mean()))
    return out

def compare(directory,workers,libpath):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        model=pool.submit(set_up,libpath).result()
        results=list(pool.map(group, [(i,directory,libpath,model) for i in range(4)]))
    stats=np.stack([s for s,_ in results])
    report=dict(design_sha256=sha(replay.DESIGN), model_sha256=BRANCH,
                versions=dict(stim=pt.stim.__version__,numpy=np.__version__,pymatching=pt.pymatching.__version__,
                              scipy=pt.scipy.__version__,python=sys.version.split()[0]),
                groups=[d for _,d in results],last_plane_rank=projection_rank(),raw_rank=31*96+96,
                code_files={s:sha(HERE/s) for s in ['arithmetic.cpp','coding.py','replay.py','compare.py']},
                training_blocks=12288, shared_table_bits=8*len(model),reference_payload=193,reference_frame=232,
                exploration=summary(stats,'exploration'),confirmation=summary(stats,'confirmation'))
    pilot=report['exploration']
    assert pilot['coordinates']['payload']['mean']==804.9306640625
    assert pilot['combinatorial']['payload']['mean']==563.3939615885416
    cc=report['confirmation']
    cc['arithmetic']['mean_with_table_once']=cc['arithmetic']['payload']['mean']+8*len(model)/cc['blocks']
    p=.001
    report['one_way_full_reconstruction_floor_bits']=186+2880*(-p*math.log2(p)-(1-p)*math.log2(1-p))
    return report

def finish(report):
    path=HERE/'results.json'
    if path.exists():
        prior=json.loads(path.read_text(encoding='utf8'))
        assert report==prior,'Output differs. Preserving recorded results.'
    else:
        path.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n',encoding='utf8')
    for k in METHODS:
        print(k,report['confirmation'][k]['payload'])
    print('PASS',path)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',choices=[1,2,3,4],type=int,default=2)
    args=ap.parse_args()
    with TemporaryDirectory(dir=HERE) as directory:
        dll=cd.build(directory)
        replay.generate_all(directory,args.workers)
        finish(compare(directory,args.workers,dll))
