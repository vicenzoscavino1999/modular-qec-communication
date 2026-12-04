"""G3-20b. Biparticiones virtuales de registros públicos de chips superconductores
monolíticos reales. Máscaras Bell clásicas sintéticas en Kunlun, propietario único
en IBM. No se ensayan dos QPUs físicas enlazadas.
"""

import sys

sys.dont_write_bytecode=True

import hashlib,itertools,json,math,os,pickle,time

from pathlib import Path

import numpy as np

from scipy.io import loadmat

from src.common import work, load
from src.stage5_hardware.sources import cache_dir
HERE = work()

CACHE=HERE/'.g320b'

ROOT=cache_dir()

DATA=ROOT/'datos'



COMMIT='09cc674091116ee898f8c8bbb2c9c57817e36f1c'

NOTICE=__doc__.strip()

CELLS={'k4Z1':63758,'k4X1':62429,'k4Z2':47148,'k6Z1':77397,'k6X1':84525}

MAN_HASH='c3e2a04506afba55df271bf5badc63c68924f377eb3df65596a7a6d260faeaed'

SEED=3202612

OUT=HERE/'resultados_g3_20b_kunlun_ibm.json'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def dump(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(d,indent=1,ensure_ascii=False,allow_nan=False),encoding='utf8');tmp.replace(p)

class Numeric(pickle.Unpickler):
    def find_class(self,m,n):
        if (m,n) not in {('numpy.core.multiarray','_reconstruct'),('numpy','ndarray'),('numpy','dtype'),
                          ('numpy.core.multiarray','scalar'),('scipy.sparse._coo','coo_matrix')}:
            raise ValueError((m,n))
        return super().find_class(m,n)

def loadnumeric(path):
    with path.open('rb') as f:return Numeric(f).load()

def paths(key):
    k=int(key[1]);b=key[2];t=int(key[3]);code='18_4_4' if k==4 else '18_6_3';p=DATA/code
    return (p/f'Set_decoder_para_{code}.pkl',p/'Experimental_data'/f'remove_leakage_ldpc_test_result_logical_{b}_cycle_num={t}',
            p/'Experimental_results'/f'Logical_{b}_num_cycles_{t}.mat')

def integrity():
    mf=Path(__file__).with_name('input_checksums.json');assert sha(mf)==MAN_HASH
    man=json.loads(mf.read_text(encoding='utf8'));out={}
    for p in sorted({x for key in CELLS for x in paths(key)}):
        rel=p.relative_to(DATA).as_posix();v=man[rel]
        assert sha(p)==v['sha256'] and p.stat().st_size==v['bytes']
        out[rel]=v
    return out

def packed(rows):
    return np.asarray(rows,np.int64)@(1<<np.arange(rows.shape[1],dtype=np.int64))

def design():
    """Common 9+9 cut for both bases of each chip. Complement symmetry fixes qubit 0 in A."""
    ans={}
    for k in (4,6):
        par=loadnumeric(paths(f'k{k}Z1')[0])
        basis={b:par['h'+b.lower()].astype(np.uint8) for b in 'ZX'}
        mats=np.vstack(list(basis.values()));masks=packed(mats).tolist()
        best=100;count=0;choose=None
        for rest in itertools.combinations(range(1,18),8):
            ix=(0,)+rest;a=sum(1<<i for i in ix)
            cut=sum(bool(mask&a) and bool(mask&~a) for mask in masks)
            if cut<best:best=cut;count=1;choose=ix
            elif cut==best:count+=1
        for key in CELLS:
            if int(key[1])!=k:continue
            b=key[2];t=int(key[3]);h=basis[b];l=par['l'+b.lower()].astype(np.uint8)
            assert not ((par['hx']@par['hz'].T)%2).any()
            assert not ((l@basis['X' if b=='Z' else 'Z'].T)%2).any()
            assert np.array_equal((par['lx']@par['lz'].T)%2,np.eye(k,dtype=np.uint8)) or gf_rank((par['lx']@par['lz'].T)%2)==k
            a=set(choose);innerA=[];innerB=[];seam=[]
            for j,row in enumerate(h):
                q=set(np.flatnonzero(row).tolist())
                (innerA if q<=a else innerB if q.isdisjoint(a) else seam).append(j)
            layers=lambda ids:[i*len(h)+j for i in range(t+1) for j in ids]
            # Send seam shares first, in increasing layer and row, then all A-interior events.
            A,S,B=layers(innerA),layers(seam),layers(innerB)
            ans[key]=dict(qubits_A=list(choose),qubits_B=sorted(set(range(18))-a),cut_both_bases=best,
                          minimizing_cuts_mod_swap=count,checks_A=innerA,checks_S=seam,checks_B=innerB,
                          row_A=A,row_S=S,row_B=B,wire_bell=S+A,wire_owner=A,owner_seam='B',b_seam=len(S),
                          h=h.tolist(),l=l.tolist(),T=t,k=k)
    return ans

def gf_rank(a):
    a=np.array(a,dtype=np.uint8,copy=True);i=0
    for j in range(a.shape[1]):
        p=np.flatnonzero(a[i:,j])
        if len(p):
            v=i+p[0];a[[v,i]]=a[[i,v]];mask=a[:,j].astype(bool);mask[i]=False;a[mask]^=a[i];i+=1
    return i

def reconstruct(key):
    model,raw,ref=paths(key);par=loadnumeric(model);data=loadnumeric(raw);mat=loadmat(ref,simplify_cells=True)
    k,b,t=int(key[1]),key[2],int(key[3]);h=par['h'+b.lower()].astype(np.uint8);l=par['l'+b.lower()].astype(np.uint8)
    names=[f'q_{s}{i}' for s in 'LR' for i in range(9)]
    ids={(4,'Z'):[0,1,2,5,6,7,8],(4,'X'):[0,1,3,4,5,6,7],(6,'Z'):[0,1,2,6,7,8],(6,'X'):[0,1,3,4,6,7]}[k,b]
    ev=mat['dict_cycle_'+b.lower()+'_devents'];ys=[];ss=[];off=0;groups=[]
    def binary(a):
        a=np.asarray(a);assert np.all((a==0)|(a==1));return a.astype(np.uint8)
    assert data['cycle_num']==mat['num_cycles']==t
    for i,init in enumerate(data['random_initial_state']):
        assert sorted(init,key=lambda s:s[2:])==names
        x=binary([init[n] for n in names]);end=binary(np.column_stack([data['final_cycle_states'][n][i] for n in names]))
        yy=((end^x)@l.T)&1;assert np.array_equal(yy,((end@l.T)&1)^((l@x)&1))
        ys.append(packed(yy));groups.append(len(end));prev=(h@x)&1;last=None;parts=[]
        for j in range(1,t+1):
            tag=f'cycle_{j}';m=binary(np.column_stack([data['states'][tag][f'q_{b}{z}'][i] for z in ids]))
            parity=m if j==1 else m^last;parts.append(parity^prev);prev=parity;last=m
            assert np.array_equal(parts[-1],ev[tag][off:off+len(end)])
        parts.append(((end@h.T)&1)^prev);assert np.array_equal(parts[-1],ev['final'][off:off+len(end)])
        ss.append(np.column_stack(parts));off+=len(end)
    assert off==CELLS[key]==len(ev['final'])
    return par,np.vstack(ss),np.concatenate(ys),mat,groups

def bp_words(key,uniq):
    import importlib.metadata as md
    sys.path.insert(0,str(ROOT/'ldpc_autores'))
    from ldpc import bposd_decoder
    import ldpc
    assert (ROOT/'ldpc_autores') in Path(ldpc.__file__).resolve().parents and md.version('ldpc')=='0.1.53'
    par=loadnumeric(paths(key)[0]);k,b,t=int(key[1]),key[2],int(key[3])
    H=par[f'H{b}_{t}'];D=par[f'Hdec{b}_{t}'];p=par[f'channel_probs{b}_{t}']
    assert (H.tocsr()[:-k]!=D).nnz==0
    dec=bposd_decoder(D,channel_probs=p,max_iter=10000,bp_method='ms',ms_scaling_factor=0,osd_method='osd_cs',osd_order=7)
    res=[]
    for r in uniq:
        dec.decode(r);v=np.asarray(H@dec.osdw_decoding).ravel()%2
        assert np.array_equal(v[:-k],r);res.append(int(v[-k:]@(1<<np.arange(k))))
    return np.asarray(res,np.uint8)

def baseline(key,quick=False,workers=1):
    from concurrent.futures import ProcessPoolExecutor
    par,S,y,mat,_=reconstruct(key);k=int(key[1]);n=len(y)
    if quick:S=S[:32];y=y[:32]
    uniq,inv=np.unique(S,axis=0,return_inverse=True)
    if workers>1 and not quick:
        with ProcessPoolExecutor(workers) as pool:
            parts=[pool.submit(bp_words,key,x) for x in np.array_split(uniq,workers*3)]
            res=np.concatenate([p.result() for p in parts])
    else:res=bp_words(key,uniq)
    z=res[inv.reshape(-1)];dif=z^y
    result=dict(rows=len(y),distinct=len(res),errors=int((dif!=0).sum()),per_logical=[int(((dif>>j)&1).sum()) for j in range(k)],
                published_errors=round(float(mat['logical_error_probability'])*n),
                published_per_logical=np.rint(np.array(mat['logical_error_probability_per_qubit']).ravel()*n).astype(int).tolist(),
                version='0.1.53',prediction_sha256=hashlib.sha256(z.astype('u1').tobytes()).hexdigest())
    if not quick:
        CACHE.mkdir(exist_ok=True);np.save(CACHE/(key+'_bp.npy'),z.astype(np.uint8))
        dump(CACHE/(key+'_bp.json'),result)
    return result

def distribution(columns,probs,width):
    """Positive sum-product on GF(2)^width. Each pair is read before either member is overwritten."""
    arr=np.ones(1);active=0
    for mask,p in sorted(zip(columns,probs),key=lambda z:int(z[0]).bit_length()):
        u=int(mask)
        if not u:continue
        assert 0<=p<=1
        bit=u.bit_length()-1
        if bit+1>active:
            new=np.zeros(1<<(bit+1));new[:len(arr)]=arr;arr=new;active=bit+1
        half=1<<bit;low=u^half
        for i in range(0,half,65536):
            j=np.arange(i,min(i+65536,half),dtype=np.int32)
            upper=half+(j^low);a=arr[i:i+len(j)].copy();b=arr[upper]
            arr[i:i+len(j)]=(1-p)*a+p*b
            arr[upper]=(1-p)*b+p*a
    if len(arr)!=1<<width:
        new=np.zeros(1<<width);new[:len(arr)]=arr;arr=new
    assert arr.min()>=0 and abs(arr.sum()-1)<2e-13
    return arr

def litmus():
    from fractions import Fraction
    cols=[1,3,2,6,7,3];ps=[Fraction(i,16) for i in [2,1,6,3,5,4]]
    f=[Fraction(0)]*8
    for pat in itertools.product((0,1),repeat=6):
        z=0;prob=Fraction(1)
        for bit,u,p in zip(pat,cols,ps):
            if bit:z^=u;prob*=p
            else:prob*=1-p
        f[z]+=prob
    assert np.array_equal(distribution(cols,[float(p) for p in ps],3),[float(x) for x in f])

def kunlun(key,cfg,quick=False):
    from src.core.statistics import Blocks,analyze,compare
    pars,s,y,mat,groups=reconstruct(key);k=cfg['k'];T=cfg['T'];b=key[2];n=len(y)
    original=pars[f'H{b}_{T}'].toarray().astype(np.uint8)
    probs=np.array(pars[f'channel_probs{b}_{T}']);assert np.isin(original,[0,1]).all() and np.isfinite(probs).all()
    base=cfg['row_B'];seam=cfg['row_S'];wire=cfg['wire_bell'];order=base+wire
    assert sorted(order)==list(range(s.shape[1]))
    H=original[list(range(s.shape[1],s.shape[1]+k))+order]
    cols=packed(H.T);invalid=np.flatnonzero((probs<0)|(probs>1));assert np.all(cols[invalid]==0)
    count=len(wire);fullbits=k+len(order)
    valid=probs[cols!=0]
    log_floor=float(np.log1p(-valid).sum()+fullbits*min(0.,np.log(valid/(1-valid)).min())+np.log(np.minimum(valid,1-valid)).min())
    assert log_floor>np.log(np.finfo(float).tiny)
    ops=4*len(valid)+fullbits+2;unit=2.**-53
    gamma=ops*unit/(1-ops*unit);assert 2*gamma/(1+gamma)<1.e-12
    # Synthetic Bell shares produced without reference to the labels. B reconstructs only the prefix sent.
    seed=SEED+list(CELLS).index(key)
    mask=np.random.default_rng(seed).integers(2,size=(n,len(seam)),dtype=np.uint8)
    b_share=s[:,seam]^mask
    if quick:
        idx=np.linspace(0,n-1,128,dtype=int);s=s[idx];y=y[idx];mask=mask[idx];b_share=b_share[idx];n=len(idx)
    w=np.column_stack((mask,s[:,cfg['row_A']]))
    obs=s[:,base].copy()
    # The two masked shares disappear on transmission even after a common independent change of mask.
    fresh=np.random.default_rng(seed+99).integers(2,size=mask.shape,dtype=np.uint8)
    assert np.array_equal((b_share^fresh)^(mask^fresh),s[:,seam])
    for i,row in enumerate(wire):
        decoded=w[:,i]^b_share[:,i] if i<len(seam) else w[:,i]
        assert np.array_equal(s[:,row],decoded)
        obs=np.column_stack((obs,decoded))
    ids=packed(obs);rows={};stats={};audit={}
    if quick:
        q=min(6,len(order));subcols=cols&((1<<(k+q))-1)
        mass=distribution(subcols,probs,k+q).reshape(-1,1<<k)
        assert (mass.sum(axis=1)>0).all()
        pred=mass.argmax(axis=1)[ids&((1<<q)-1)].astype('u1')
        return dict(smoke=n,projection_rows=q,decision_label_sha256=hashlib.sha256(pred.tobytes()+y.astype('u1').tobytes()).hexdigest(),
                    null_invalid=invalid.tolist())
    mass=distribution(cols,probs,fullbits).reshape(-1,1<<k)
    # Independent small projected DP checks row permutation and marginal consistency.
    short=min(5,len(order));small=distribution(cols&((1<<(short+k))-1),probs,short+k).reshape(-1,1<<k)
    np.testing.assert_allclose(mass.reshape(-1,1<<short,1<<k).sum(axis=0),small,rtol=2e-12,atol=1e-18)
    blocks=Blocks(groups,seed+40);tie=np.random.default_rng(seed+50).permutation(n);shot=np.arange(n)
    sample=np.linspace(0,n-1,144,dtype=int)
    owner_timings={};bp_control=None;bayes_reference=None
    for bits in range(count,-1,-1):
        keep=len(base)+bits;idx=ids&((1<<keep)-1)
        # One class-MAP vector minimizes block error; evaluate its Hamming error as well.
        pred=mass.argmax(axis=1).astype(np.uint8)
        top=mass[np.arange(len(mass)),pred];den=mass.sum(axis=1)
        second=np.partition(mass,-2,axis=1)[:,-2]
        assert den.min()>0
        # The selective score is the gap between the two largest conditional class masses.
        confidence=(top-second)/den
        audit[str(bits)]=dict(close_or_tied=int(np.sum(top-second<=top*1e-12)),
             observed_close_or_tied=int(np.sum((top-second<=top*1e-12)[idx])),
             prior_average_MAP_risk=float(1-top.sum()),decision_rule='class MAP, lowest word for exact ties; score=top posterior minus runner-up')
        assert audit[str(bits)]['close_or_tied']==0
        decision=pred[idx]
        st,dr=analyze(decision^y,confidence[idx],tie,shot,blocks,k)
        if bits==count:
            # Separate loss-defined reference. For >2 classes the top-two gap and posterior correctness differ.
            posterior=top/den
            opt,_=analyze(decision^y,2*posterior[idx]-1,tie,shot,blocks,k)
            sort=np.argsort(-posterior);m=den[sort];pre=np.r_[0.,np.cumsum(m)[:-1]]
            accepted=np.minimum(m,np.maximum(0.,.9-pre))
            bayes_reference=dict(hardware=opt,prior_r100=float(1-top.sum()),
                prior_r90=float(np.sum(accepted*(1-posterior[sort]))/.9),
                reason='Exact block-loss ordering by posterior correctness, transported through the full wire; primary curves use top-two gap.')
        if bits==count and (CACHE/(key+'_bp.npy')).exists():
            bp_pred=np.load(CACHE/(key+'_bp.npy'))
            assert len(bp_pred)==n
            bp_err=bp_pred^y
            # BP+OSD is a hard-decision comparator; only its full-coverage result is published.
            vec=np.column_stack((bp_err!=0,(bp_err[:,None]>>np.arange(k))&1))
            dd=np.column_stack([blocks.total(v,shot)/n for v in vec.T])
            delta=dd-dr[100]
            bp_control=dict(block_ci95=np.quantile(dd[:,0],[.025,.975]).tolist(),
                logical_ci95=np.quantile(dd[:,1:],[.025,.975],axis=0).T.tolist(),
                mean_logical_ci95=np.quantile(dd[:,1:].mean(axis=1),[.025,.975]).tolist(),
                bp_minus_class_map_100=float((bp_err!=0).mean()-st['100']['risk']),
                bp_minus_class_map_ci95=np.quantile(delta[:,0],[.025,.975]).tolist())
        if bits>=len(seam):
            j=bits-len(seam);ot=[]
            for z in sample:
                ts0=time.perf_counter_ns()
                packet=np.packbits(s[z,cfg['row_A'][:j]],bitorder='little')
                rx=np.unpackbits(packet,count=j,bitorder='little')
                oid=int(np.r_[s[z,base+seam],rx]@(1<<np.arange(len(base)+bits)))
                zz=pred[oid];mm=confidence[oid];ot.append((time.perf_counter_ns()-ts0)/1000)
                assert oid==idx[z] and zz==decision[z] and mm==confidence[idx[z]]
            owner_timings[j]=(float(np.median(ot[16:])),float(np.percentile(ot[16:],95)))

        # Timed single-shot actual sender/receiver. Includes wire packing and posterior lookup.
        ts=[]
        for z in sample:
            t0=time.perf_counter_ns()
            packet=np.packbits(w[z,:bits],bitorder='little')
            rx=np.unpackbits(packet,count=bits,bitorder='little')
            ns=min(bits,len(seam));rx[:ns]^=b_share[z,:ns]
            oid=int(np.r_[s[z,base],rx]@(1<<np.arange(keep)))
            zz=pred[oid];margin=confidence[oid];ts.append((time.perf_counter_ns()-t0)/1000)
            assert zz==decision[z] and margin==confidence[idx[z]]
        stinfo=dict(bits=bits,alpha=st,postselection=compare((st,dr),(st,dr),100,90),median_us=float(np.median(ts[16:])),
                    p95_us=float(np.percentile(ts[16:],95)),timed_shots=128)
        rows[str(bits)]=stinfo;stats[bits]=(st,dr)
        if bits:
            h=len(mass)//2;mass=mass[:h]+mass[h:]
    def contrasts(samples):
        return {f'{a}-{b}':{str(c):compare(samples[a],samples[b],c,c) for c in (100,90)}
                for a,b in itertools.combinations(sorted(samples),2)}
    contrast=contrasts(stats);own={}
    for j in range(len(cfg['row_A'])+1):
        bits=j+len(seam);item=rows[str(bits)]
        own[str(j)]=dict(bell_equivalent_bits=bits,alpha=item['alpha'],postselection=item['postselection'],
                         median_us=owner_timings[j][0],p95_us=owner_timings[j][1],timed_shots=128)
    return dict(design=cfg,N=n,acquisition_group_sizes=groups,prior=dict(shape=list(original.shape),channel_probs=probs.tolist(),
        float64_relative_error_bound=gamma,log_lower_bound_positive_intermediate=log_floor,
        cols_detector_logical_zero=np.flatnonzero(cols==0).tolist(),invalid_on_null_columns=invalid.tolist(),rank=gf_rank(H),
        arithmetic='finite sum-product in float64 with nonnegative terms; each null factor sums to one algebraically'),
        marginal_audit=audit,bell=rows,owner=own,paired_bell=contrast,
        paired_owner={f'{i}-{j}':contrast[f'{len(seam)+i}-{len(seam)+j}'] for i,j in itertools.combinations(range(len(own)),2)},
        model_marginals_verified=True,full_bandwidth_bayes_reference=bayes_reference,all_syndrome_rows_equal_mat=n,bp_uncertainty=bp_control,baseline=json.loads((CACHE/(key+'_bp.json')).read_text()) if (CACHE/(key+'_bp.json')).exists() else None)

def publish(kun,ibm,ibm_files):
    import platform,scipy,pymatching,stim
    from src.stage5_hardware.informe_g3_20b import figure
    for key,row in kun.items():
        assert row['N']==CELLS[key]==row['baseline']['rows'] and row['bp_uncertainty'] is not None
        assert len(row['bell'])==len(row['design']['wire_bell'])+1
        assert all(not m['close_or_tied'] for m in row['marginal_audit'].values())
    result=dict(experiment='G3-20b',instrument=NOTICE,kunlun_commit=COMMIT,sources=dict(kunlun=integrity(),ibm=ibm_files,
        local_input_manifest_sha256=MAN_HASH,zenodo_record='https://zenodo.org/api/records/20768087',
        authors_ibm_loader_commit='bbabf3158735d1a91f51a5573a34889446dcb0f7'),
        bootstrap=dict(reps=2000,block=1000,type='paired circular moving blocks, fixed stratum sizes, re-ranked exact quota',
            kunlun_strata='published initial-state groups',ibm_strata='each preparation circuit within each snapshot, parallel chains resampled jointly',
            quota='ceil(0.9*n) per Kunlun cell / pooled chains within IBM snapshot; independent public pseudo-random tie rank'),
        seed=SEED,environment=dict(python=sys.version,stim=stim.__version__,pymatching=pymatching.__version__,numpy=np.__version__,
            scipy=scipy.__version__,platform=platform.platform()),
        source_sha256={'runner':sha(Path(__file__))},kunlun=kun,ibm=ibm)
    from src.stage5_hardware.cadena_ibm_g3_20b import evaluate
    result['smoke']={'ibm':evaluate(quick=True),'kunlun':{k:kunlun(k,v['design'],True) for k,v in kun.items()}}
    dump(OUT,result);figure(result)

def main(quick=False,workers=5):
    from src.core.statistics import unit
    from src.stage5_hardware.cadena_ibm_g3_20b import inputs,test_chain,evaluate
    integrity();priors=design();litmus();unit();test_chain()
    files=inputs()
    kdata={}
    for key,cfg in priors.items():
        bp=baseline(key,quick=quick,workers=workers)
        kdata[key]=kunlun(key,cfg,quick)
        print(key,'OK',bp['rows'],'BP+OSD shots',flush=True)
    ibm=evaluate(quick)
    if quick:
        gold=load('hardware_kunlun_ibm')
        if gold:
            assert all(gold['sources']['ibm'][k]['sha256']==v['sha256'] for k,v in files.items())
            assert gold['smoke']=={'kunlun':kdata,'ibm':ibm}
            for key in CELLS:
                assert gold['kunlun'][key]['design']==priors[key]
                assert gold['kunlun'][key]['N']==CELLS[key]

        print('OK 5 Kunlun and 41 IBM snapshot smokes',flush=True)
    else:publish(kdata,ibm,files)
