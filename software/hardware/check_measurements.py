"""Recompute all tables from matched shots, verify source and on-wire contracts."""
import os,sys,json,hashlib,time,inspect
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.dont_write_bytecode=True
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np,scipy,ldpc,pymatching,stim
from sources import ROOT,PUBLIC,PUBLIC_SHA,CELLS,sha,dump,public_record
import atom_loss as atoms
import alternatives as soft
from stats_hw import summarize,summary,report_notes
F=soft.F
PINNED={
    ROOT/'sources/bluvstein/manifest.json':'92ac20470624771878ae7650d1c879625cc69d4778a81cc304932341c6a4688d',
    ROOT/'sources/willow/manifest.json':'d5d75dd03b78ff1e3097578f20f4b226ef641ec9bf68c469adf2eea050d0a14c',
    **{PUBLIC/k:v for k,v in PUBLIC_SHA.items()}}
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def check_inputs():
    assert sys.version_info[:2]==(3,12)
    for file,expect in PINNED.items():assert sha(file)==expect,file
    for exp,num in [('willow',15),('bluvstein',20)]:
        base=ROOT/'sources'/exp;m=load(base/'manifest.json')
        assert m['license']['id']=='cc-by-4.0' and len(m['files'])==num
        for file,q in m['files'].items():
            assert (base/file).stat().st_size==q['bytes'] and sha(base/file)==q['sha256']
            if exp=='willow':assert soft.WILLOW_REF['input_files']['/'.join(file.split('/')[:3])]['/'.join(file.split('/')[3:])]['sha256']==q['sha256']
    # Decoding entry points have no ground-truth parameter and perform no data-file reads.
    assert list(inspect.signature(soft.protocols).parameters)==['f','model','encoder','s','h','diagnostics']
    assert list(inspect.signature(atoms.protocols).parameters)==['m','c','conv','H','Y','dm','edges','xyz','loc','d','basis','seed']
    # Y here is the circuit's fixed measurement-response column, not a vector of shot outcomes.
    for fun in (soft.protocols,soft.Alternative.send,atoms.protocols,atoms.sender,atoms.receiver,atoms.bp_osd):
        for banned in ('observable_flips','obs_flips_actual','np.load(','open(','predictions_lossto0'):
            assert banned not in inspect.getsource(fun)
def bootstrap_check():
    n=57;blocks=np.repeat(np.arange(4),[13,15,17,12]);seed=20
    rng=np.random.default_rng(101);y=rng.integers(2,size=n,dtype=np.uint8);z=rng.integers(2,size=n,dtype=np.uint8)
    sc=rng.integers(4,size=n);tie=rng.permutation(n);st=[0,0,1,1]
    _,draw=summarize({'a':z},{'a':sc},y,tie,blocks,seed,[],st,return_draws=True)
    w=np.empty((2000,4),int);rng=np.random.default_rng([32020261,seed,7])
    for j in (0,2):w[:,j:j+2]=rng.multinomial(2,[.5,.5],size=2000)
    for i in range(0,2000,7):
        idx=np.repeat(np.arange(n),w[i,blocks]);res=np.lexsort((tie[idx],-sc[idx]));k=(9*len(idx)+9)//10
        for a,ii in [('100',idx),('90',idx[res[:k]])]:assert (z[ii]!=y[ii]).mean()==draw['a'][a][i]
def blue_file(path):
    pred,y,meta=atoms.run_file(path)
    save=np.load(ROOT/'working'/(path.stem+'_predictions.npz'),allow_pickle=False)
    assert np.array_equal(y,save['y'])
    for key,(z,g) in pred.items():assert np.array_equal(z,save['z'+key]) and np.array_equal(g,save['s'+key])
    # New independent synthetic mask on the first 17 shots.
    d=int(path.name[1]);basis=path.name[3];corner=path.stem[-2:] if d==3 else None
    X=atoms.circuit_data(d,basis,corner)
    with np.load(path) as data:m=data['measurement_events'][:17]
    alt,bits,_=atoms.protocols(m,*X,d,basis,7383)
    assert bits==meta['bits']
    for key,(z,g) in alt.items():
        assert np.array_equal(z,pred[key][0][:len(z)]) and np.array_equal(g,pred[key][1][:len(z)])
    return path.name,meta
def check_methods(row,stats):
    assert row['paired']==stats['paired'] and row['block_sizes']==stats['block_sizes']
    for method,fields in stats['methods'].items():
        for k,v in fields.items():assert row['methods'][method][k]==v,(method,k)
def verify_blue(res):
    paths=sorted(atoms.DATA.glob('d*_?_*memory*.npz'))
    assert len(paths)==10
    with ProcessPoolExecutor(max_workers=4) as ex: metas=dict(ex.map(blue_file,paths))
    boots={}
    for d in (3,5):
        for b in 'XZ':
            cell=f'd{d}{b}';row=res['cells'][cell];groups=[];ys=[];bl=[];strata=[]
            for j,path in enumerate(p for p in paths if p.name.startswith(f'd{d}_{b}')):
                meta=metas[path.name];published=res['files'][path.name]
                for k in ('matches','n','observable_sha256','clean_invariance_shots','bits','ancilla_loss','data_loss','shots_with_loss','circuit_sha256','dem_sha256','geometry'):
                    assert meta[k]==published[k]
                assert meta['matches']==meta['n'] and meta['bp']['decode_calls']==meta['n']
                assert meta['bp']['syndrome_checks']==4*(d*d-1) and meta['bp']['osd_order']==4
                assert meta['geometry']['axis']==('x' if b=='X' else 'y')
                if d==5:assert [meta['geometry'][k] for k in ('A','S','B','bits')]==[29,19,48,24]
                for k in ('bp_converged','mean_bp_iterations','max_iter','decode_calls'):assert meta['bp'][k]==published['bp'][k]
                data=np.load(ROOT/'working'/(path.stem+'_predictions.npz'))
                ys.append(data['y']);groups.append({k:(data['z'+k],data['s'+k]) for k in meta['bits']})
                bl.extend((np.arange(len(ys[-1]))//1000+len(strata)).tolist());strata.extend([j]*((len(ys[-1])+999)//1000))
                assert row['seam']['contacts']+1+row['seam']['flags']==meta['bits']['Frontier flagged']
            y=np.concatenate(ys);seed=10*d+ord(b)
            pred={k:np.concatenate([g[k][0] for g in groups]) for k in groups[0]}
            gap={k:np.concatenate([g[k][1] for g in groups]) for k in groups[0]}
            comp=[tuple(p.split(' minus ')) for p in row['paired']]
            stats,boots[cell]=summarize(pred,gap,y,np.random.default_rng(seed).permutation(len(y)),bl,seed,comp,strata,T=4,return_draws=True)
            check_methods(row,stats)
            assert row['n']=={(3,'X'):10137,(3,'Z'):10091,(5,'X'):9021,(5,'Z'):5834}[d,b]
            group=[v for k,v in metas.items() if k.startswith(f'd{d}_{b}')]
            for name,field,den in [('ancilla','ancilla_loss',4*(d*d-1)),('data','data_loss',d*d),('any','shots_with_loss',1)]:
                count=sum(v[field] for v in group);total=den*len(y)
                assert row['loss'][name]==dict(count=count,total=total,rate=count/total)
            for key,q in row['methods'].items():
                assert all(v['bits'][key]==q['bits'] for v in group)
                for ref,tag in [('Global bare','global_bare_over_wire'),('Global flagged','global_flagged_over_wire')]:
                    assert q[tag]==(None if not q['bits'] else row['methods'][ref]['bits']/q['bits'])
    for base,methods in res['suppression'].items():
        for method,alphas in methods.items():
            for a,r in alphas.items():
                vals=[res['cells'][f'd{d}{base}']['methods'][method][a]['epsilon'] for d in (3,5)]
                assert r==vals[0]/vals[1]
                arr=[boots[f'd{d}{base}'][method][a] for d in (3,5)]
                val=np.expm1(np.log1p(-2*arr[0])/4)/np.expm1(np.log1p(-2*arr[1])/4)
                assert res['suppression_ci95'][base][method][a]==np.quantile(val,[.025,.975]).tolist()
    return {k:v['matches'] for k,v in metas.items()}
def worker_init(key):
    global graph,model,encoder
    if key in soft.STIM:
        _,_,model,fs,*_=soft.old.setup(11,11,soft.STIM[key],1);graph=fs['bell']
    else:_,_,graph,model,_,_=soft.inputs(key)
    encoder=soft.Alternative(graph,soft.cap_for(key))

def worker_calc(pair):
    info={}
    rows=soft.protocols(graph,model,encoder,*pair,diagnostics=info)
    return rows,info

def wire_test():
    # Test both infinities, saturated finite Bob gaps, every single contact, and both sentinels.
    for k in (1,2,4):
        g=np.array([0.,.25,18.,np.inf])
        assert np.array_equal(soft.boxplus_code(np.full(4,(1<<k)-1),k,8.,g),g)
        assert np.isfinite(soft.boxplus_code(np.zeros(4,int),k,12.,g)).all()
    for ports in (69,99,175):
        ids=np.arange(ports+2);n=len(ids);w=ports.bit_length()
        hard=np.zeros((n,ports+1),np.uint8);hard[::2,::2]=1
        cost=ids%16
        wire=soft.pack(np.column_stack((hard,soft.serial(ids,w),soft.serial(cost,4))),ports+1+w+4)
        first,alt,code,pen=soft.sparse_words(wire,ports+1)
        assert np.array_equal(code,ids) and np.array_equal(pen,cost) and np.array_equal(first,hard)
        assert (alt[:,-1]!=hard[:,-1]).all()
        assert np.array_equal(alt[:,:-1]^hard[:,:-1],np.eye(ports+2,ports,dtype=np.uint8))

def decoder_only_check(f,model,s,h,cap):
    # Independent sparse receiver: reads only its packet and the two Bob arrays.
    encoder=soft.Alternative(f,cap);_,wires=encoder.send(s[:,f.alice_ids],h)
    word=soft.unpack(wires['S2-sparse']);n=f.nbits;P=n-1
    b=s[:,f.bob_ids];share=s[:,f.seam_ids]^h;hard=soft.pack(word[:,:n],n)
    pred,score,_=f.receive(hard,b,share);index=soft.deserial(word[:,n:-4]);allowed=index!=P
    if allowed.any():
        first=word[allowed,:n];second=first.copy();second[:,-1]^=1
        for r,ix in enumerate(index[allowed]):
            if ix<P:second[r,ix]^=1
            else:assert ix==P+1
        c1=soft.bob_sectors(f,first,b[allowed],share[allowed]);c2=soft.bob_sectors(f,second,b[allowed],share[allowed])
        pen=soft.deserial(word[allowed,-4:]);pred[allowed],score[allowed]=soft.sector_choice(c1,c2,pen,pred[allowed])
    z,g,_=soft.protocols(f,model,encoder,s,h)['S2-sparse']
    assert np.array_equal(z,pred) and np.array_equal(g,score)
def verify_soft(res):
    import networkx as nx
    out={};corner={}
    for key in [*CELLS,*soft.STIM]:
        row=res['cells'][key];s,truth,f,g,i,details=soft.inputs(key)
        # Disorder-free sector change on A's published matching graph before accessing shot labels.
        terminals=(len(f.alice_ids),len(f.alice_ids)+1)
        local=soft.Alternative(f,soft.cap_for(key)).sec.con.to_networkx()
        shortest=nx.shortest_path(local,*terminals,weight='weight')
        corner[key]=dict(min_edges=nx.shortest_path_length(local,*terminals),
                         min_cost_edges=len(shortest)-1,min_cost_nats=nx.path_weight(local,shortest,'weight')/F.SCALE)
        assert corner[key]['min_edges']==corner[key]['min_cost_edges']==2
        gen=soft.rng(i,1)
        counts=dict(zero=0,one=0,fallback=0)
        assert row['confidence_cap']==soft.cap_for(key)
        decoder_only_check(f,g,s[:128],np.zeros((128,len(f.seam_ids)),np.uint8),row['confidence_cap'])
        raw=row['methods'];sparse_bits={CELLS[0]:111,CELLS[1]:81,CELLS[2]:81,'stim':188,'stim_p005':188}[key]
        assert raw['S2-sparse']['bits']==sparse_bits and raw['S2-full']['bits']==2*f.nbits+3
        if key in soft.STIM:
            ref=next(q for q in public_record('circuit_2p1d')['points'] if q['T']==q['d']==11 and q['mult']==1 and q['p_code']==soft.STIM[key])
            assert details['circuit']==ref['model']['circuit_hash'] and details['dem']==ref['model']['dem_hash']
            assert details==row['source'] and len(s)==200000
        def batches():
            for l in range(0,len(s),500):
                chunk=s[l:l+500];yield chunk,gen.integers(0,2,(len(chunk),len(f.seam_ids)),dtype=np.uint8)
        p={k:[] for k in soft.METHODS};sc={k:[] for k in p}
        with ProcessPoolExecutor(max_workers=4,initializer=worker_init,initargs=(key,)) as ex:
            for batch,info in ex.map(worker_calc,batches(),chunksize=2):
                for k,v in info.items():counts[k]+=v
                for k,(z,score,bits) in batch.items():
                    assert bits==row['methods'][k]['bits']
                    p[k].append(z);sc[k].append(score)
        assert counts==row['contact_changes'] and sum(counts.values())==len(s)
        p={k:np.concatenate(v) for k,v in p.items()};sc={k:np.concatenate(v) for k,v in sc.items()};y=truth()
        assert row['labels_sha256']==soft.digest(y) and row['detectors_sha256']==soft.digest(np.packbits(s,axis=1,bitorder='little'))
        comp=[tuple(k.split(' minus ')) for k in row['paired']]
        stats=summarize(p,sc,y,soft.rng(i,6).permutation(len(s)),np.arange(len(s))//1000,i,comp)
        check_methods(row,stats)
        for k in ['Conf1','Conf2','Conf4']:assert np.array_equal(p[k],p['Hard'])
        if key not in soft.STIM:
            old=soft.WILLOW_REF['cells'][key]
            for k,orig in [('Global','global'),('Hard','bell')]:
                assert soft.digest(p[k])==old['label_blind_prediction_sha256'][orig]
                for a in ('100','90'):
                    assert row['methods'][k][a]['errors']==old['methods'][orig]['alpha'][a]['errors']
        out[key]=len(s);print('Verified soft',key,len(s),flush=True)
    row=res['cells'][CELLS[0]]['methods']
    assert [(row[k]['bits'],row[k]['100']['errors'],row[k]['90']['errors']) for k in ('Global','Hard')]==[(240,1336,252),(100,3882,2048)]
    return out,corner
def compare_tables(blue, softres):
    expected=load(PUBLIC/'data/results_bluvstein.json')
    for key in ('cells','suppression','suppression_ci95','source_manifest_sha256','frozen_decoder_sha256'):
        assert blue[key]==expected[key],key
    expected=load(PUBLIC/'data/results_soft_boundary.json')
    assert softres['cells'].keys()==expected['cells'].keys()
    for name,cell in softres['cells'].items():
        ref=expected['cells'][name]
        if name in soft.STIM:
            # Both records pin the same generated circuit, detector model and seeds.
            assert ref['source']['family_source_sha256']=='4a8e0519b24b20c4dd72dbd379308e1b64c460f9b2ed9803665af2fa51305008'
            ref['source']['family_source_sha256']=PUBLIC_SHA['models/rotated/circuit.py']
        assert cell.keys()==ref.keys()
        for key,value in cell.items():
            if key!='seconds':
                assert value==ref[key],(name,key)
    print('PASS Willow, Stim and neutral-atom counts, paired intervals and suppression', flush=True)

def main():
    start=time.perf_counter();check_inputs();bootstrap_check();wire_test()
    blue=load(ROOT/'results_bluvstein.json')
    nb=verify_blue(blue);print('Verified observables & neutral decoding:',sum(nb.values()),flush=True)
    softres=load(ROOT/'results_soft_boundary.json')
    assert set(softres['cells'])==set(CELLS)|set(soft.STIM)
    ns,corner=verify_soft(softres)
    compare_tables(blue,softres)
    # Check that both text summaries follow from the same counts.
    for fname,r,b in [('summary_bluvstein.txt',blue,True),('summary_soft_boundary.txt',softres,False)]:
        tmp=ROOT/'working'/('verify_'+fname);summary(r['cells'],tmp);report_notes(r,tmp,b)
        assert tmp.read_text(encoding='utf8')==(ROOT/fname).read_text(encoding='utf8'),fname
        tmp.unlink()
    names=['sources.py','stats_hw.py','atom_loss.py','alternatives.py','check_measurements.py','results_bluvstein.json','results_soft_boundary.json','summary_bluvstein.txt','summary_soft_boundary.txt']
    result=dict(status='passed',exit_code=0,neutral_matches=nb,neutral_total=sum(nb.values()),concordance=1.0,soft_full_replay=ns,clean_local_frame_change=corner,
        Willow_d7_errors_100_90=dict(Global=[1336,252],Hard=[3882,2048]),verified_source_members=35,verified_public_dependencies=len(PUBLIC_SHA),sparse_wire_and_fallback_check=True,confidence_saturation_check=True,symmetric_d5_geometry=[29,19,48,24],paired_bootstrap_reps=2000,
        clean_neutral_shots=sum(v['clean_invariance_shots'] for v in blue['files'].values()),versions=dict(python=sys.version,numpy=np.__version__,stim=stim.__version__,pymatching=pymatching.__version__,scipy=scipy.__version__,ldpc=ldpc.__version__),
        files={x:sha(ROOT/x) for x in names},seconds=time.perf_counter()-start)
    dump(ROOT/'measurements.json',result)
    print('PASS | 35083/35083 | 150000 Willow + 400000 Stim | paired full replay',flush=True)
if __name__=='__main__':main()

