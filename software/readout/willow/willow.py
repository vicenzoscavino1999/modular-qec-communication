"""Virtual Willow cut, d=7. Reference, published model and data input."""
from pathlib import Path
import json, sys, os, hashlib, argparse
from collections import Counter
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError('Run without -O.')
import numpy as np
import stim, pymatching as pm
import frontier_2p1d as fr
HERE=Path(__file__).resolve().parent
INPUT=HERE/'inputs'/'d7_at_q6_7'
PRIOR='decoding_results/correlated_matching_decoder_with_rl_optimized_prior/error_model.dem'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(Path(fr.__file__))=='c24a1c43417cf5ecb524086600ef529d44a4e7c0ddcc893452e57943b15daad9'
assert pm.__version__=='2.4.0' and stim.__version__=='1.16.0'
def path_for(b,T):return INPUT/b/f'r{T:02d}'
def model(b,T):
    root=path_for(b,T)
    meta=json.loads((root/'metadata.json').read_text())
    assert (meta['basis'],meta['rounds'],meta['distance'],meta['shots'])==(b,T,7,50_000)
    dem=stim.DetectorErrorModel.from_file(root/PRIOR)
    circ=stim.Circuit.from_file(root/'circuit_ideal.stim')
    C=dem.get_detector_coordinates()
    assert C==circ.get_detector_coordinates() and dem.num_observables==circ.num_observables==1
    meas=set(map(tuple,meta['meas_qubit_coords']))
    coords=[]
    for j in range(dem.num_detectors):
        points=np.array(C[j],float).reshape(-1,3)
        (x,y),={(x,y) for x,y,t in points if (x,y) in meas}
        coords.append((x+y,x-y,int(max(points[:,2]))))
    assert len(set(coords))==len(C) and {t for x,y,t in coords}==set(range(T+1))
    return dem,fr.Frontier(dem,coordinates=coords,rho=1.,mode='bell')
def read(b,T,f):
    root=path_for(b,T)
    det=np.memmap(root/'detection_events.b8',mode='r',dtype=np.uint8).reshape(50_000,-1)
    obs=np.fromfile(root/'obs_flips_actual.b8',dtype=np.uint8)
    assert det.shape[1]==(f.N+7)//8 and obs.shape==(50_000,) and np.max(obs)<=1
    return det,obs
def view(f,s,rng):
    mask=rng.integers(0,2,(len(s),len(f.seam_ids)),dtype=np.uint8)
    return np.ascontiguousarray(s[:,f.alice_ids]),mask,np.ascontiguousarray(s[:,f.bob_ids]),s[:,f.seam_ids]^mask
def reference():
    dem,f=model('Z',10)
    det,obs=read('Z',10,f)
    out=[]; repairs=0
    rng=np.random.default_rng([32020261,6,1])
    for start in range(0,len(obs),500):
        s=np.unpackbits(det[start:start+500],axis=1,count=f.N,bitorder='little')
        a,h,b,j=view(f,s,rng)
        pred,_,bad=f.receive(f.send(a,h),b,j,gap=False)
        out.append(pred)
        repairs+=int(bad.sum())
    pred=np.concatenate(out)
    failures=int(np.sum(pred!=obs))
    report=dict(basis='Z',distance=7,rounds=10,accepted=len(obs),total=len(obs),errors=failures,
                rate=failures/len(obs),bits=f.nbits,decision_sha=hashlib.sha256(pred.tobytes()).hexdigest(),
                repair=repairs,model_sha=sha(path_for('Z',10)/PRIOR))
    print(report,flush=True)
    assert (failures,len(obs))==(3882,50000)
    return report
if __name__=='__main__':
    reference()
