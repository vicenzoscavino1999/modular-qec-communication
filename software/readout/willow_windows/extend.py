"""Paired local extension of 1D, using the original decoder and measurements."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse, hashlib, json, sys, time
if not __debug__: raise RuntimeError("Run without -O")
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
from source_identity import design_source
OLD=HERE.parent/'willow'
sys.path.insert(0,str(OLD))
from protocol import Window,HS,model,check_time,view,evaluate,sha,TEST,BATCH,MC,np,stamp
from measure import selection,checks,data_path,read,LOCK
from scipy.stats import beta
DESIGN='95090168910e745ded6d4925f41531b0c08d3c8bb9692e27339fd849fe6e5263'
assert sha(HERE/'DESIGN.md')==DESIGN
assert sha(OLD/'measure.py')=='6dc77fa6a434cd010bd674213a35f941bdb557a459a5450cc437cc7baf545f75'
CANDIDATES=(5,6)
TOL=.001
def simulate(b):
    original=next(row for row in selection()['results'] if row['basis']==b)
    seed=original['seed']
    dm,f=model(b,10)
    check_time(b,10,f)
    windows=[Window(f,10,h) for h in (4,5,6)]
    sampler=dm.compile_sampler(seed=seed)
    rng=np.random.default_rng(original['mask_seed'])
    test=np.random.default_rng(seed+20)
    predictions=np.empty((3,MC),np.uint8)
    ref=np.empty(MC,np.uint8);truth=np.empty_like(ref)
    for j in range(0,MC,BATCH):
        s,o,_=sampler.sample(BATCH)
        s=s.astype(np.uint8)
        if not j:
            a,m,_,_=view(f,s[:64],test)
            dense=test.integers(0,2,a.shape,dtype=np.uint8)
            for w in windows:
                w.check(np.vstack((a,dense)),np.vstack((m,m^1)))
        ix=slice(j,j+BATCH)
        ref[ix],_,out=evaluate(f,windows,s,rng,j==0 or j+BATCH==MC)
        predictions[:,ix]=out[:,0]
        truth[ix]=o[:,0]
    assert (ref!=truth).sum()==original['errors_ref']
    changed=(predictions!=ref).sum(axis=1).tolist()
    errors=(predictions!=truth).sum(axis=1).tolist()
    assert changed[0]==original['changed'][3] and errors[0]==original['errors'][3]
    k=original['changed'][:3]+changed
    upper=[float(beta.isf(.01/(2*12),x+1,MC-x)) for x in k]
    return dict(basis=b,N=MC,seed=seed,mask_seed=original['mask_seed'],dem=original['dem'],
                h=list(range(1,7)),changed=k,upper=upper,errors=original['errors'][:3]+errors,
                errors_reference=original['errors_ref'],bits=[w.bits for w in windows])
def select():
    with ProcessPoolExecutor(max_workers=2) as pool:
        sims=list(pool.map(simulate,'XZ'))
    passes=[h for h in CANDIDATES if max(r['upper'][h-1] for r in sims)<=TOL]
    lock=dict(utc=stamp(),design=DESIGN,original_1D=LOCK,script=design_source(Path(__file__)),
              tolerance=TOL,candidates=list(CANDIDATES),eligible=passes,selected=min(passes,default=None),
              test_rounds=list(TEST),simulation=sims)
    path=HERE/'selection.json'
    if path.exists():
        old=json.loads(path.read_text(encoding='utf8'))
        assert all(old[key]==v for key,v in lock.items() if key!='utc')
    else:
        assert not list((HERE/'data').glob('*.npz'))
        with path.open('x',encoding='utf8') as fd:fd.write(json.dumps(lock,indent=2)+'\n')
    for r in sims:
        print('model',r['basis'],r['changed'],r['upper'][3:],r['bits'][-2:],flush=True)
    print('eligible',passes,'selected',lock['selected'],sha(path),flush=True)
def frozen():
    selection()
    path=HERE/'selection.json'
    z=json.loads(path.read_text(encoding='utf8'))
    assert z['design']==DESIGN and z['original_1D']==LOCK and z['script']==design_source(Path(__file__))
    assert z['test_rounds']==list(TEST) and z['candidates']==list(CANDIDATES) and z['tolerance']==TOL
    return z
def name(b,T):return HERE/'data'/f'{b}_{T:03d}.npz'
def physical(b,T):
    start=stamp()
    t0=time.perf_counter()
    frozen()
    # Require the same input hashes and masks, including the synthetic Bell shares.
    oldp=data_path(b,T)
    with np.load(oldp,allow_pickle=False) as src:
        meta=json.loads(str(src['meta']))
        assert meta['files']==checks(b,T) and meta['selection_sha']==LOCK
        assert meta['basis']==b and meta['T']==T
        j=next(i for i,v in enumerate(meta['bits']) if v['h']==4)
        prior=src['decision'][j]
        baseline=src['reference']
        old_truth=src['truth']
    dm,f=model(b,T)
    check_time(b,T,f)
    det,y=read(b,T,f)
    assert np.array_equal(old_truth,y)
    windows=[Window(f,T,h) for h in CANDIDATES]
    rng=np.random.default_rng(meta['mask_seed'])
    pred=np.empty((2,3,len(y)),np.uint8)
    ref=np.empty_like(y);rep=np.empty_like(y)
    for j in range(0,len(y),BATCH):
        ix=slice(j,j+BATCH)
        s=np.unpackbits(det[ix],axis=1,count=f.N,bitorder='little')
        assert np.array_equal(np.packbits(s,axis=1,bitorder='little'),det[ix])
        ref[ix],rep[ix],pred[:,:,ix]=evaluate(f,windows,s,rng,j==0 or j+BATCH==len(y))
    assert np.array_equal(ref,baseline) and int(rep.sum())==meta['repair']
    assert np.all((pred[:,0]==ref)|pred[:,1].astype(bool))
    info=dict(basis=b,T=T,started=start,old_sha=sha(oldp),selection_sha=sha(HERE/'selection.json'),
              mask_seed=meta['mask_seed'],bits=[w.bits for w in windows],repairs=pred[:,2].sum(axis=1).tolist())
    np.savez_compressed(name(b,T),meta=json.dumps(info),decision=pred[:,0],changed_packet=pred[:,1])
    print(b,T,'changed',int((prior!=ref).sum()),(pred[:,0]!=ref).sum(axis=1).tolist(),
          'failed',(pred[:,0]!=y).sum(axis=1).tolist(),'s',round(time.perf_counter()-t0,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('simulate','measure'))
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--rounds',nargs='+',choices=(10,*TEST),type=int,default=(10,*TEST))
    args=parser.parse_args()
    (HERE/'data').mkdir(exist_ok=True)
    if args.stage=='simulate':
        select()
    else:
        frozen()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs=[pool.submit(physical,b,T) for T in sorted(set(args.rounds),reverse=True) for b in 'XZ']
            for r in as_completed(jobs):r.result()
        print('Finished',len(jobs),'paired series.')
