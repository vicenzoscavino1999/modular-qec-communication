"""G3-20a. Bipartición virtual de registros públicos de un procesador superconductor
monolítico real Google Willow, Zenodo 13273331. Máscaras Bell clásicas sintéticas.
Los datos no proceden de dos QPUs enlazadas físicamente por fibra.
"""

import hashlib

import importlib.util

import sys

from pathlib import Path

from src.common import work, load
from src.stage5_hardware.sources import cache_dir
HERE = work()

from src.common import frozen as locked_decoder, sha
from src.core import frontier_2p1d as frozen
FROZEN = locked_decoder()
import json

import os

import platform

import time

import zlib

import numpy as np

import pymatching

import scipy

import stim

ROOT=cache_dir()

DATA = ROOT/'datos'/'google_105Q_surface_code_d3_d5_d7'

MANIFEST = Path(__file__).with_name('input_checksums.json')

MANIFEST_SHA = 'c3e2a04506afba55df271bf5badc63c68924f377eb3df65596a7a6d260faeaed'



PRIOR = Path('decoding_results/correlated_matching_decoder_with_rl_optimized_prior')

CELLS = [f'{patch}/{basis}/r{T:02}' for patch,T,bases in [
    ('d3_at_q4_5',10,'ZX'),('d5_at_q4_7',10,'ZX'),('d7_at_q6_7',1,'ZX'),('d7_at_q6_7',10,'Z')] for basis in bases]

KEYS = ('global','bell','owner','half','one','zero')

NOTICE = ('Biparticiones modulares virtuales de registros públicos de un procesador superconductor monolítico real '
          '(Google Willow, Zenodo 13273331). Las máscaras Bell clásicas son sintéticas y se aplican a detectores medidos '
          'en hardware. El experimento original empleó un único procesador. No hubo dos QPUs conectadas por fibra.')

SEED, BLOCK, REPS = 32020261, 1000, 2000

OUTPUT = HERE/'resultados_g3_20a_willow.json'

def rng(i,stream):
    return np.random.default_rng([SEED,i,stream])

def integrity():
    assert stim.__version__=='1.16.0' and pymatching.__version__=='2.4.0'
    assert sha(MANIFEST)==MANIFEST_SHA
    man=json.loads(MANIFEST.read_text(encoding='utf8'))
    found={p.parent.relative_to(DATA).as_posix() for p in DATA.glob('*/*/*/metadata.json')}
    assert found==set(CELLS)
    out={}
    for key in CELLS:
        out[key]={}
        for name in ('metadata.json','circuit_ideal.stim','detection_events.b8','obs_flips_actual.b8',
                     PRIOR/'error_model.dem',PRIOR/'obs_flips_predicted.b8'):
            p=DATA/key/name;b=p.read_bytes();ref=man[p.relative_to(DATA.parent).as_posix()]
            h=hashlib.sha256(b).hexdigest();crc=f'{zlib.crc32(b):08x}'
            assert (len(b),h,crc)==(ref['bytes'],ref['sha256'],ref['crc32']),p
            out[key][Path(name).as_posix()]=dict(bytes=len(b),sha256=h,crc32=crc)
    return out

def audit(key):
    folder=DATA/key;meta=json.loads((folder/'metadata.json').read_text(encoding='utf8'))
    patch,basis,rounds=key.split('/');n=meta['shots'];T=meta['rounds']
    assert (n,basis,int(rounds[1:]),int(patch.split('_')[0][1:]))==(50000,meta['basis'],T,meta['distance'])
    dm=stim.DetectorErrorModel.from_file(folder/PRIOR/'error_model.dem')
    circ=stim.Circuit.from_file(folder/'circuit_ideal.stim')
    C=dm.get_detector_coordinates();nd=dm.num_detectors
    assert circ.num_detectors==nd and circ.num_observables==dm.num_observables==1
    assert set(C)==set(range(nd)) and C==circ.get_detector_coordinates()
    meas=set(map(tuple,meta['meas_qubit_coords']));coords=[]
    for j in range(nd):
        triples=np.array(C[j],float).reshape(-1,3)
        assert len(triples) and np.isfinite(triples).all()
        anc={(x,y) for x,y,t in triples if (x,y) in meas}
        assert len(anc)==1
        x,y=anc.pop();coords.append((x+y,x-y,float(max(triples[:,2]))))
    assert len(set(coords))==nd and {t for _,_,t in coords}==set(range(T+1))
    ev=folder/'detection_events.b8';assert ev.stat().st_size==n*((nd+7)//8)
    s=stim.read_shot_data_file(path=ev,format='b8',num_detectors=nd).astype(np.uint8)
    packed=np.fromfile(ev,dtype=np.uint8).reshape(n,-1)
    assert s.shape==(n,nd) and np.array_equal(np.packbits(s,axis=1,bitorder='little'),packed)
    def obs(path):
        raw=np.fromfile(path,dtype=np.uint8)
        decoded=stim.read_shot_data_file(path=path,format='b8',num_observables=1)
        assert raw.shape==(n,) and decoded.shape==(n,1) and np.array_equal(decoded[:,0],raw)
        return raw
    y=obs(folder/'obs_flips_actual.b8');published=obs(folder/PRIOR/'obs_flips_predicted.b8')
    edges=frozen.components(dm);global_model=frozen.Sector(nd,edges)
    pred=global_model.solve(s,gap=False)[0];wrong=pred!=y;pub_wrong=published!=y
    terminals=[uv[0] for uv,f,_ in edges if f and len(uv)==1]
    raw=np.array([C[i][:3] for i in terminals]);canonical=np.array([coords[i] for i in terminals])
    a=dict(metadata=meta,detectors=nd,observable='L0',shape_detectors=list(s.shape),shape_observables=[n,1],
           matching_detector_coordinates_by_ID=True,unique_check_ancilla_per_detector=True,graph_components=len(edges),
           time_range=[0,T],raw_terminal_spans=np.ptp(raw[:,:2],axis=0).tolist(),
           patch_terminal_spans=np.ptp(canonical[:,:2],axis=0).tolist(),
           global_errors=int(wrong.sum()),google_errors=int(pub_wrong.sum()),disagreements=int((pred!=published).sum()),
           only_global_wrong=int((wrong&~pub_wrong).sum()),only_google_wrong=int((~wrong&pub_wrong).sum()),
           both_wrong=int((wrong&pub_wrong).sum()),delta_risk_vs_google=float(wrong.mean()-pub_wrong.mean()))
    return a,dm,coords,global_model,s,y,pred

def layouts(dm,coords):
    return {k:frozen.Frontier(dm,coordinates=coords,rho=r,mode=m)
            for k,r,m in [('bell',1.,'bell'),('owner',1.,'single_owner'),('half',.5,'bell')]}

def layout(f):
    return dict(axis=f.axis,physical_normal='Xchip+Ychip' if f.axis=='x' else 'Xchip-Ychip',
                cut=f.cut,band_side=f.band_side,L=f.L,A=len(f.alice_ids),S=len(f.seam_ids),B=len(f.bob_ids),
                extra_ports=len(f.port_ids)-len(f.seam_ids),wire_bits=f.nbits,
                alice_ids=f.alice_ids.tolist(),seam_ids=f.seam_ids.tolist(),bob_ids=f.bob_ids.tolist(),port_ids=f.port_ids.tolist())

def local_views(s,fs,mask):
    v={}
    full=fs['bell']
    for k,f in fs.items():
        h=mask[:,np.searchsorted(full.seam_ids,f.seam_ids)]
        assert np.array_equal(full.seam_ids[np.searchsorted(full.seam_ids,f.seam_ids)],f.seam_ids)
        v[k]=tuple(np.ascontiguousarray(x) for x in (s[:,f.alice_ids],h,s[:,f.bob_ids],h^s[:,f.seam_ids]))
    return v

def decide(k,g,fs,v,gap):
    f=fs.get(k,fs['bell']);a,h,b,j=v.get(k,v['bell'])
    if k=='global':
        wire=np.packbits(np.column_stack((a,h)),axis=1,bitorder='little')
        rx=np.unpackbits(wire,axis=1,count=a.shape[1]+h.shape[1],bitorder='little')
        view=np.empty((len(a),f.N),np.uint8);view[:,f.alice_ids]=rx[:,:a.shape[1]]
        view[:,f.seam_ids]=rx[:,a.shape[1]:]^j;view[:,f.bob_ids]=b
        z,score=g.solve(view,gap)
    elif k in fs:
        wire=f.send(a,h)
        assert wire.nbits==len(f.port_ids)+1==f.nbits
        return f.receive(wire,b,j,gap=gap)
    elif k=='one':
        bit=f.local_vote(a,h);z=bit^f.bob_vote(b,j)
        score=f.bob_scores(b)[1] if gap else None
    elif k=='zero':
        if gap:z,score=f.bob_scores(b)
        else:z=f.local_b.run(b)[0][:,0];score=None
    else:raise KeyError(k)
    return z,score,np.zeros(len(a),bool)

def oracle(dm,f):
    # Single-mechanism catalogue from the published DEM, never used for fitting.
    events=set()
    for e in dm.flattened():
        if e.type!='error':continue
        nodes=set();logical=0
        for t in e.targets_copy():
            if t.is_relative_detector_id():nodes.symmetric_difference_update([t.val])
            elif t.is_logical_observable_id() and t.val==0:logical^=1
        events.add((tuple(sorted(nodes)),logical))
    events=sorted(events)
    s=np.zeros((len(events),dm.num_detectors),np.uint8);y=np.empty(len(events),np.uint8)
    for i,(indices,value) in enumerate(events):s[i,list(indices)]=1;y[i]=value
    a=s[:,f.alice_ids];b=s[:,f.bob_ids];ss=s[:,f.seam_ids]
    wire=f.send(a,np.zeros_like(ss));z,_,_=f.receive(wire,b,ss,gap=False)
    # For masks with identical Bob share (e.g. zero) compare the actual wire and local Bob bits.
    wire=f.send(a,ss)
    signatures=np.column_stack((wire.data,b));seen={};mixed=set();example=None
    for i,row in enumerate(signatures):
        token=row.tobytes()
        if token in seen and y[seen[token]]!=y[i]:
            mixed.add(token)
            if example is None:example=[events[seen[token]],events[i]]
        else:seen[token]=i
    return dict(distinct_signatures_and_labels=len(events),wrong_with_frozen_rule=int((z!=y).sum()),
                ambiguous_receiver_records=len(mixed),first_opposite_label_pair=example)

def decode(s,fs,g,seed_id,check_n):
    n=len(s);errfree={k:[] for k in KEYS};scores={k:[] for k in KEYS};repair={k:[] for k in KEYS}
    gen=rng(seed_id,1);mask_check=0
    for start in range(0,n,500):
        batch=s[start:start+500]
        h=gen.integers(0,2,(len(batch),len(fs['bell'].seam_ids)),dtype=np.uint8)
        v=local_views(batch,fs,h)
        for k in KEYS:
            pred,gap,bad=decide(k,g,fs,v,True);errfree[k].append(pred);scores[k].append(gap);repair[k].append(bad)
        if start==0:
            count=min(check_n,len(batch));h2=h[:count]^rng(seed_id,2).integers(0,2,h[:count].shape,dtype=np.uint8)
            alt=local_views(batch[:count],fs,h2)
            for k in KEYS:
                z,sc,bad=decide(k,g,fs,alt,True)
                assert np.array_equal(z,errfree[k][0][:count]) and np.array_equal(sc,scores[k][0][:count])
                assert np.array_equal(bad,repair[k][0][:count])
                assert np.array_equal(z,decide(k,g,fs,alt,False)[0])
            mask_check=count
    return tuple({k:np.concatenate(v) for k,v in group.items()} for group in (errfree,scores,repair))+(mask_check,)

def benchmark(s,fs,g,cell):
    count=192;warm=16
    ix=rng(cell,3).choice(len(s),count+warm,replace=False);batch=s[ix]
    h=rng(cell,4).integers(0,2,(len(batch),len(fs['bell'].seam_ids)),dtype=np.uint8)
    v=local_views(batch,fs,h);dt={(k,a):[] for k in KEYS for a in (100,90)}
    gen=rng(cell,5)
    for i in range(len(batch)):
        one={k:tuple(x[i:i+1] for x in view) for k,view in v.items()}
        for key in gen.permutation(len(dt)):
            k,a=list(dt)[key]
            start=time.perf_counter_ns();decide(k,g,fs,one,a==90);stop=time.perf_counter_ns()
            if i>=warm:dt[k,a].append((stop-start)/1000)
    return {k:{str(a):dict(shots=count,median_us=float(np.median(dt[k,a])),p95_us=float(np.percentile(dt[k,a],95)))
               for a in (100,90)} for k in KEYS}

def ci(samples):
    return np.quantile(samples,[.025,.975],method='linear').tolist()

def epsilon(value,T):
    if T==1:return float(value)
    if value>.5:return None
    if value==.5:return .5
    return float(-.5*np.expm1(np.log1p(-2*value)/T))

def bootstrap(error,score,tie,weights,block):
    """Rerank the exact public 90% quota for every paired block resample."""
    n=len(error);b=len(weights[0]);nr=len(weights);accept=9*n//10
    assert n==block*b and np.all(weights.sum(axis=1)==b) and n%10==0
    assert not np.isnan(score).any()
    order=np.lexsort((tie,-score));rankblock=order//block
    count=np.zeros((n+1,b),np.int32);wrong=np.zeros_like(count)
    ix=np.arange(1,n+1);count[ix,rankblock]=1;wrong[ix,rankblock]=error[order]
    np.cumsum(count,axis=0,out=count);np.cumsum(wrong,axis=0,out=wrong)
    def weighted(prefix,index):return np.einsum('ij,ij->i',prefix[index],weights)
    lo=np.zeros(nr,dtype=int);hi=np.full(nr,n)
    while np.any(hi-lo>1):
        mid=(lo+hi)//2
        enough=weighted(count,mid)>=accept
        hi=np.where(enough,mid,hi);lo=np.where(enough,lo,mid)
    # The last shot can have more than one copy when its block was resampled.
    err90=weighted(wrong,lo)+(accept-weighted(count,lo))*error[order[hi-1]]
    vals={'100':weights@wrong[-1]/n,'90':err90/accept}
    keep=order[:accept];cut=score[keep[-1]]
    return vals,keep,dict(gap_cutoff='inf' if np.isinf(cut) else float(cut),
                           all_at_cutoff=int(np.sum(score==cut)),accepted_at_cutoff=int(np.sum(score[keep]==cut)))

def test_bootstrap():
    gen=np.random.default_rng(320);n=1000;B=10
    err=gen.integers(0,2,n);score=gen.integers(0,5,n).astype(float);score[::3]=np.inf
    tie=gen.permutation(n)
    w=gen.multinomial(10,np.full(B,1/B),size=36);w[0]=np.ones(B)
    vals,_,_=bootstrap(err,score,tie,w,100)
    for j,multi in enumerate(w):
        ix=np.repeat(np.arange(n),multi[np.arange(n)//100]);rank=np.lexsort((tie[ix],-score[ix]))
        assert vals['100'][j]==np.mean(err[ix]) and vals['90'][j]==np.mean(err[ix[rank[:900]]])

def paired(name,a,b,risks,draws,alpha_a,alpha_b):
    x=risks[a][alpha_a]['risk']-risks[b][alpha_b]['risk']
    v=draws[a][alpha_a]-draws[b][alpha_b]
    return dict(name=name,left=[a,alpha_a],right=[b,alpha_b],difference=x,ci95=ci(v))

def analyze(seed_id,aud,models,outcome):
    pred,scores,repair,mask_check=outcome
    dm,xyz,g,s,y,global_reference=models;fs=aud['fs'];T=aud['pre']['metadata']['rounds']
    assert np.array_equal(pred['global'],global_reference)
    ties=rng(seed_id,6).permutation(len(s))
    blocks=len(s)//BLOCK;w=rng(seed_id,7).multinomial(blocks,np.full(blocks,1/blocks),size=REPS).astype(np.int32)
    timings=benchmark(s,fs,g,seed_id)
    rows={};draws={};risks={}
    for k in KEYS:
        e=pred[k]!=y;ds,ok,sel=bootstrap(e,scores[k],ties,w,BLOCK)
        draws[k]=ds;rr={}
        for label,accepted in [('100',np.arange(len(y))),('90',ok)]:
            errors=int(e[accepted].sum());n=len(accepted);v=errors/n;bounds=ci(ds[label])
            rr[label]=dict(shots=n,errors=errors,risk=v,ci95=bounds,epsilon_equivalent=epsilon(v,T),
                           epsilon_ci95=[epsilon(x,T) for x in bounds],repaired=int(repair[k][accepted].sum()),
                           latency=timings[k][label])
        f=fs.get(k,fs['bell']);full=fs['bell'];raw=len(full.alice_ids)+len(full.seam_ids)
        bits=raw if k=='global' else (f.nbits if k in fs else int(k=='one'))
        # The comparison to the named Global uses the Bell raw volume in every cell.
        # Record also the owner-specific raw volume when that geometry changes it.
        ownraw=len(f.alice_ids) if k=='owner' else raw
        ratio=raw/bits if bits else None
        rows[k]=dict(bits=bits,global_reference_bits=raw,own_raw_reference_bits=ownraw,compression=ratio,
                     compression_ci95=[ratio,ratio] if ratio is not None else None,
                     repaired=int(repair[k].sum()),selection=sel,alpha=rr,
                     file_order_error_counts_per_1000=np.sum(e.reshape(-1,BLOCK),axis=1).tolist(),
                     accepted90_per_1000=np.bincount(ok//BLOCK,minlength=blocks).tolist())
        risks[k]=rr
    diffs=[paired('postselection',k,k,risks,draws,'100','90') for k in KEYS]
    diffs.extend(paired('bell_minus_'+k,'bell',k,risks,draws,a,a) for k in ('global','one','zero') for a in ('100','90'))
    return dict(audit=aud['pre'],geometry={k:layout(f) for k,f in fs.items()},methods=rows,
                paired_differences=diffs,mask_invariance_shots=mask_check,
                isolated_mechanisms=oracle(dm,fs['bell']),seed_key=seed_id,
                shared_block_weights_sha256=hashlib.sha256(w.astype('<i4').tobytes()).hexdigest(),
                label_blind_prediction_sha256={k:hashlib.sha256(pred[k].tobytes()).hexdigest() for k in KEYS})

def run(quick=False):
    inputs=integrity();test_bootstrap()
    # Complete the input and global/published audit for every cell before constructing any modular solver.
    audited={k:audit(k) for k in CELLS}
    results={}
    for i,key in enumerate(CELLS):
        a,dm,coords,g,s,y,global_pred=audited.pop(key);fs=layouts(dm,coords)
        z=decode(s[:500] if quick else s,fs,g,i,256)
        assert np.array_equal(z[0]['global'],global_pred[:len(z[0]['global'])])
        subhash=hashlib.sha256()
        for k in KEYS:
            for j,dtype in ((0,'u1'),(1,'<f8'),(2,'u1')):
                subhash.update(z[j][k][:500].astype(dtype).tobytes())
        if quick:
            old=load('hardware_willow')
            assert old['cells'][key]['first500_prediction_gap_repaired_sha256']==subhash.hexdigest()
            print(key,a['detectors'],'detectors;',fs['bell'].nbits,'Bell bits; 500 paired shots; 256 masks OK',flush=True)
        else:
            models=(dm,coords,g,s,y,global_pred)
            results[key]=analyze(i,dict(pre=a,fs=fs),models,z)
            results[key]['first500_prediction_gap_repaired_sha256']=subhash.hexdigest()
            print(key,'OK',results[key]['methods']['bell']['alpha']['90']['errors'],flush=True)
    if quick:return
    result=dict(experiment='G3-20a',instrument=NOTICE,source='https://zenodo.org/records/13273331',
                input_manifest_sha256=MANIFEST_SHA,frozen_module='src/core/frontier_2p1d.py',frozen_sha256=sha(FROZEN),
                code_sha256={'runner':sha(Path(__file__))},
                input_files=inputs,unique_hardware_shots=350000,seed=SEED,bootstrap_replicates=REPS,
                block_length=BLOCK,number_of_blocks_per_cell=50,selection='Exact within-cell top 90%, re-ranked in each paired bootstrap. Ties use an independent public permutation.',
                chronology='Adjacent rows in published file order; individual acquisition timestamps unavailable. Longer drift and between-run variation are not estimated.',
                geometry_rule='Unique stabilizer ancilla per detector from published coordinate triples. x=Xchip+Ychip, y=Xchip-Ychip, t=latest constituent time; cut_axis, cut_coord and band_side automatic in frozen module.',
                error_metric='One observed final L0 per block. Equivalent per-round epsilon=(1-(1-2R)^(1/T))/2; upper endpoints above 0.5 for T>1 are undefined.',
                provenance='Published correlated matching RL prior reused verbatim. The frozen decoder optimizes its marginal graphlike metric. No fitting on the seven cells.',
                runtime=dict(python=sys.version,executable="python",numpy=np.__version__,scipy=scipy.__version__,
                             stim=stim.__version__,pymatching=pymatching.__version__,system=platform.platform()),
                cells=results)
    temporary=OUTPUT.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,indent=1,allow_nan=False,ensure_ascii=False),encoding='utf8')
    temporary.replace(OUTPUT)
    figure(result)

def label(key):
    patch,basis,rounds=key.split('/')
    return f"{patch.split('_')[0]} {basis} T{int(rounds[1:])}"

def percent(v):
    return 'n/d' if v is None else f'{100*v:.3f}'



def figure(result):
    os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.qa'/'mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator,FixedFormatter
    colors=dict(global_='#232323',bell='#0072B2',owner='#CC79A7',half='#009E73',one='#D55E00',zero='#757575')
    colors['global']=colors.pop('global_')
    names=dict(zip(KEYS,['Global','Bell / full','Single owner','Bell / half','1 bit','0 bits']))
    markers=dict(zip(KEYS,['s','o','D','^','v','P']))
    rows=list(result['cells'].values())
    ticks=['3 Z\n10','3 X\n10','5 Z\n10','5 X\n10','7 Z\n1','7 X\n1','7 Z\n10']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.spines.right':False,'axes.spines.top':False,'axes.titlelocation':'left'})
    fig=plt.figure(figsize=(16,10.3))
    fig.text(.065,.953,'Decoding public Willow hardware records across a virtual seam',fontsize=22,weight='bold')
    fig.text(.066,.912,'One monolithic superconducting processor  ·  Synthetic classical Bell masks on measured seam detectors  ·  No physical inter-QPU link  ·  Google Quantum AI, Zenodo 13273331',fontsize=11)
    handles=[Line2D([],[],marker=markers[k],color=colors[k],ls='none',label=names[k],markersize=6) for k in KEYS]
    fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.866),frameon=False,ncol=6,columnspacing=2.7)
    def xgrid(ax):
        ax.set_xlim(-.49,6.49);ax.set_xticks(range(7),ticks,fontsize=9);ax.tick_params(axis='x',length=0,pad=5)
        for x in [1.5,3.5,5.5]:ax.axvline(x,lw=.8,color='#D0D0D0',zorder=0)
        ax.grid(axis='y',lw=.65,color='#E5E5E5');ax.set_axisbelow(True)
    for a,left,letter in [('100',.066,'a'),('90',.558,'b')]:
        ax=fig.add_axes([left,.494,.406,.276]);xgrid(ax)
        ax.set_title(f'{letter}    Logical risk at {a}% coverage',fontsize=15,weight='bold',pad=13)
        ax.set_ylabel('Block error (%)')
        ax.set_yscale('symlog',linthresh=.01,linscale=.62)
        yt=[0,.01,.1,1,10,40];ax.yaxis.set_major_locator(FixedLocator(yt));ax.yaxis.set_major_formatter(FixedFormatter(['0','0.01','0.1','1','10','40']))
        ax.set_ylim(-.002,46)
        for j,k in enumerate(KEYS):
            x=np.arange(7)+(j-2.5)*.108
            for pos,r in zip(x,rows):
                s=r['methods'][k]['alpha'][a];lo,hi=100*np.array(s['ci95'])
                ax.vlines(pos,lo,hi,color=colors[k],lw=1.15);ax.hlines([lo,hi],pos-.024,pos+.024,color=colors[k],lw=.9)
                ax.plot(pos,100*s['risk'],marker=markers[k],mec=colors[k],mfc=colors[k] if s['errors'] else 'white',ms=5,ls='none')
    fig.text(.066,.423,'Columns show distance and basis above round count. Whiskers are paired 95% block-bootstrap intervals. Open symbols at zero denote zero observed failures.',fontsize=10)
    fig.text(.066,.347,'c    Classical bits per shot',fontsize=15,weight='bold')
    fig.text(.545,.347,'d    Serial decoding latency',fontsize=15,weight='bold')
    ax=fig.add_axes([.117,.109,.359,.188]);ax.set_xlim(-.5,6.5);ax.set_ylim(5.5,-.5)
    ax.set_xticks(range(7),ticks,fontsize=8.8);ax.xaxis.tick_top();ax.tick_params(axis='both',length=0)
    ax.set_yticks(range(6),[names[k] for k in KEYS],fontsize=9)
    for sp in ax.spines.values():sp.set_visible(False)
    for i,k in enumerate(KEYS):
        ax.get_yticklabels()[i].set_color(colors[k])
        if i%2==0:ax.axhspan(i-.5,i+.5,color='#F0F3F5')
        for j,r in enumerate(rows):
            val=r['methods'][k]['bits'];ax.text(j,i,str(val),ha='center',va='center',fontsize=10,weight='bold' if k=='bell' else 'normal')
    for x in (1.5,3.5,5.5):ax.axvline(x,color='white',lw=2)
    fig.text(.066,.064,'Full Bell compression (Global bits / Bell bits): 1.00× at d=3, 1.71× at d=5, 2.40× at d=7.',fontsize=9)
    for h,(a,left) in enumerate([('100',.554),('90',.778)]):
        ax=fig.add_axes([left,.115,.19,.188]);xgrid(ax)
        ax.set_yscale('log')
        high=max(r['methods'][k]['alpha'][a]['latency']['p95_us'] for r in rows for k in KEYS)
        ax.set_ylim(2,max(500,high*1.1))
        vals=[5,20,100,400];ax.yaxis.set_major_locator(FixedLocator(vals));ax.yaxis.set_major_formatter(FixedFormatter([str(n) for n in vals]))
        ax.set_title(a+'% coverage',fontsize=11,pad=8);ax.tick_params(axis='x',labelsize=7.5)
        if h==0:ax.set_ylabel('µs per shot')
        for i,k in enumerate(KEYS):
            for j,r in enumerate(rows):
                t=r['methods'][k]['alpha'][a]['latency'];x=j+(i-2.5)*.113
                ax.vlines(x,t['median_us'],t['p95_us'],color=colors[k],lw=1)
                ax.plot(x,t['median_us'],marker=markers[k],color=colors[k],ms=3.4,ls='none')
    fig.text(.545,.064,'Points show medians; stems reach p95. Includes gap calculation at 90% coverage.',fontsize=9)
    for ext in ['pdf','svg']:fig.savefig(HERE/('fig5a_willow_virtual_bipartition.'+ext),facecolor='white')
    plt.close(fig)
