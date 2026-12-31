"""Rebuild the four trajectories per set and their weighted global decisions."""
import hashlib, sys, json
from pathlib import Path
from collections import defaultdict
import physical as src
from physical import np, pymatching
D=Path(__file__).resolve().parent
seeds=json.loads((D/'seeds.json').read_bytes())
def run(which):
    rates=[r+k for item in seeds.values() for r in item['seeds'] for k in (0,1)]
    assert len(set(rates))==len(rates)==96
    c,order,obs,row,rep=src.physical()
    graphs=src.read_graph(c,order,src.matrix())
    conv=c.compile_m2d_converter()
    global_dec=pymatching.Matching.from_detector_error_model(c.detector_error_model())
    assert global_dec.num_edges==171121 and global_dec.num_fault_ids==1
    coords={p:i for i,p in enumerate(order)}
    ids=[[coords[x,y,t] for x in range(1,31) for y in ys for t in range(32)]
         for ys in [range(16,31),range(15)]]
    for part in which:
        keep=defaultdict(list)
        sm=hashlib.sha256();sd=hashlib.sha256()
        group=seeds[part]['seeds'];burn=seeds[part]['skip']
        for seed in group:
            sampler=c.compile_sampler(seed=seed);hidden_gen=np.random.default_rng(seed+1)
            for j in range(3+burn):
                rec=src.unpack(sampler.sample(1024,bit_packed=True),c.num_measurements)
                hidden=hidden_gen.integers(0,2,1024,dtype=np.uint8)
                if j<burn:continue
                batch=j-burn
                y=np.bitwise_xor.reduce(rec[:,obs],axis=1)
                rec[:,row]^=hidden[:,None]
                raw=src.pack(rec)
                sy,truth=conv.convert(measurements=raw,separate_observables=True)
                assert np.array_equal(y,truth[:,0]^hidden)
                eligible=slice(0 if batch else 72,None)
                sm.update(raw[eligible].tobytes());sd.update(src.pack(sy[eligible]).tobytes())
                keep['truth'].append(y)
                keep['global'].append(global_dec.decode_batch(sy)[:,0])
                for side,(zi,fi,mask) in enumerate(rep):
                    k='ab'[side]
                    z=rec[:,zi];f=rec[:,fi]
                    keep[k+'z'].append(np.packbits(z,bitorder='little',axis=2))
                    keep[k+'f'].append(src.pack(f))
                    final=np.bitwise_xor.reduce(np.pad(f,((0,0),(0,1)))[:,mask[:450]],axis=2)
                    interior=np.concatenate((z[:,:,:450],final[:,None,:]),axis=1)
                    interior[:,1:]=interior[:,1:]^interior[:,:-1]
                    local=interior.transpose(0,2,1).copy().reshape(1024,14400)
                    assert np.array_equal(local,sy[:,ids[side]])
                    price=graphs[side][0].decode_batch(local,return_weights=True)[1]
                    assert np.array_equal(price,price.astype(np.int32))
                    keep[k+'cost'].append(price.astype(np.int32))
            print('input group',part,seed,flush=True)
        out=D/(part+".npz")
        arrays={k:np.concatenate(v) for k,v in keep.items()}
        arrays.update(sysha=sd.hexdigest(),rawsha=sm.hexdigest(),seeds=group)
        assert sm.hexdigest()==seeds[part]['samples_sha256'] and sd.hexdigest()==seeds[part]['detectors_sha256']
        idx=np.arange(12288).reshape(4,3072)[:,72:].ravel()
        with np.load(D/('decisions_'+part+'.npz')) as f:
            assert np.array_equal(arrays['truth'][idx],f['truth'])
            assert np.array_equal(arrays['global'][idx],f['global_dem'])
            for j,k in enumerate('ab'):assert np.array_equal(arrays[k+'cost'][idx],f['cost'][j])
        np.savez_compressed(out,**arrays)
        print("PASS physical replay",part,flush=True)
if __name__=='__main__':
    if not __debug__:raise RuntimeError("Use Python without -O")
    run(sys.argv[1:] or seeds)
