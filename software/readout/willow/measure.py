"""Decode the physical records once each, with the preregistered simulated choice."""
import sys,os,json,time,argparse,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
from protocol import (Window,HS,model,view,read,sha,TEST,check_time,codehash,HERE,
                      np,stamp,evaluate,BATCH,DESIGN)
from willow import INPUT,path_for,PRIOR
from fetch import HEADER, OBS
LOCK='f73e0c969d0ccfcb0177625f090ab690a95d9e13e40851483417870de531f57e'
def selection():
    path=HERE/'selection.json'
    assert sha(path)==LOCK
    obj=json.loads(path.read_text())
    assert obj['code']==codehash() and tuple(obj['test_rounds'])==TEST
    assert obj['design']==DESIGN and obj['h']==4
    return obj

def data_path(b,T):
    return HERE/'data'/f'{b}_{T:03}.npz'

def checks(b,T):
    files={}
    for key in (['reference','anchor'] if T==10 else ['reserved']):
        manifest=HERE/(key+'_hashes.json')
        if key=='reserved' and not manifest.exists():
            # Allow early batches during a range download. Check size and CRC here.
            # The full SHA-256 manifest is mandatory for the final analysis.
            import zlib
            index=json.loads((HERE/'inputs'/'directory.json').read_text())
            for name in HEADER+OBS:
                path=path_for(b,T)/name
                rel=path.relative_to(INPUT.parent).as_posix()
                entry=index[rel]
                buf=path.read_bytes()
                assert len(buf)==entry[2] and zlib.crc32(buf)==entry[4]
                files[rel]=hashlib.sha256(buf).hexdigest()
        else:
            files.update(json.loads(manifest.read_text()))
    paths=[path_for(b,T)/q for q in HEADER+OBS]
    data={str(p.relative_to(INPUT.parent).as_posix()):sha(p) for p in paths}
    assert all(data[i]==files[i] for i in data)
    return data

def one(b,T):
    lock=selection()
    hashes=checks(b,T)
    start=stamp()
    timer=time.perf_counter()
    dm,f=model(b,T)
    check_time(b,T,f)
    det,y=read(b,T,f)
    candidates=HS if T==10 else (lock['h'],)
    windows=[Window(f,T,h) for h in candidates]
    mask_seed=616402000+2*T+int(b=='Z')
    rng=np.random.default_rng(mask_seed)
    out=np.empty((len(windows),3,len(y)),np.uint8)
    ref=np.empty_like(y); repair=np.empty_like(y)
    for j in range(0,len(y),BATCH):
        ix=slice(j,j+BATCH)
        s=np.unpackbits(det[ix],axis=1,count=f.N,bitorder='little')
        assert np.array_equal(np.packbits(s,axis=1,bitorder='little'),det[ix])
        ref[ix],repair[ix],out[:,:,ix]=evaluate(f,windows,s,rng,j==0 or j+BATCH==len(y))
    assert np.all((out[:,0]==ref)|out[:,1].astype(bool))
    if b=='Z' and T==10:
        assert hashlib.sha256(ref.tobytes()).hexdigest()==lock['reference']['decision_sha']
        assert (ref!=y).sum()==3882
    meta=dict(basis=b,T=T,shots=len(y),started_utc=start,mask_seed=mask_seed,selection_sha=LOCK,files=hashes,
              bits=[w.bits for w in windows],axis=f.axis,cut=f.cut,contacts=len(f.port_ids),
              seam=len(f.seam_ids),extra=len(f.port_ids)-len(f.seam_ids),detectors=f.N,
              repair=int(repair.sum()),repair_window=out[:,2].sum(axis=1).tolist())
    np.savez_compressed(data_path(b,T),meta=json.dumps(meta),truth=y,reference=ref,
                        decision=out[:,0],changed_packet=out[:,1])
    print(b,T,'ref',int((ref!=y).sum()),'changed',(out[:,0]!=ref).sum(axis=1).tolist(),
          'errors',(out[:,0]!=y).sum(axis=1).tolist(),'sec',round(time.perf_counter()-timer,1),flush=True)
    return meta

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=5)
    parser.add_argument('--rounds',nargs='+',type=int,choices=[10,*TEST],default=[10,*TEST])
    args=parser.parse_args()
    (HERE/'data').mkdir(exist_ok=True)
    selection()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results=[ex.submit(one,b,T) for T in sorted(set(args.rounds),reverse=True) for b in 'XZ']
        for result in as_completed(results):result.result()
    print('Completed',len(results),'series.',flush=True)
