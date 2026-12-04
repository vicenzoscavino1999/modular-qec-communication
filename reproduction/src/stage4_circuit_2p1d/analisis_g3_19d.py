"""Paired circuit risks, finite-size crossings and serial end-to-end timing."""

from __future__ import annotations

import hashlib,json,math,os,platform,sys,time

from pathlib import Path

import numpy as np

import scipy,pymatching,stim

from src.stage4_circuit_2p1d.verificar_g3_19d import HERE,WORK,SEED,N,SIZES,NOISE,SHARD,CHUNK,setup,specs,tag,names

from src.stage4_circuit_2p1d.puente_2p1d_exacto import verify as bridge

os.environ['MPLCONFIGDIR']=str(WORK/'mpl')

import matplotlib

import matplotlib.pyplot as plt

def wilson(k,n):
    z=1.959963984540054;v=k/n;t=z*z/n
    c=(v+t/2)/(1+t);r=z*math.sqrt(v*(1-v)/n+t/(4*n))/(1+t)
    return [max(0,c-r) if k else 0.,min(1,c+r) if k<n else 1.]

def per_cycle(r,T):
    if r>.5:return None
    if r==.5:return .5
    return -.5*math.expm1(math.log1p(-2*r)/T)

def selected(gap,priority):
    keep=9*len(gap)//10
    idx=np.lexsort((priority,-gap))[:keep];ok=np.zeros(len(gap),bool);ok[idx]=True
    return ok,float(gap[idx[-1]])

def latency(config,count=96):
    d,T,p,m=config;c,dm,g,fs,_,_=setup(*config)
    seed=int(np.random.SeedSequence([SEED,5,*config]).generate_state(1,dtype=np.uint64)[0])
    s,_=c.compile_detector_sampler(seed=seed).sample(count+8,separate_observables=True)
    s=np.ascontiguousarray(s,dtype=np.uint8)
    rg=np.random.default_rng([SEED,6,*config]);args={}
    for k,f in fs.items():
        h=rg.integers(0,2,(len(s),len(f.seam_ids)),dtype=np.uint8)
        args[k]=tuple(np.ascontiguousarray(x) for x in (s[:,f.alice_ids],h,s[:,f.bob_ids],s[:,f.seam_ids]^h))
    times={}
    # Raw Global wire uses exactly Alice's upper detector bits and Bell shares.
    full=fs['bell']
    for key in names(m):
        times[key]={}
        for alpha in ('100','90'):
            gap=alpha=='90'
            v=[]
            for j in range(len(s)):
                k=key if key in fs else 'bell';f=fs[k]
                A,H,B,J=(x[j:j+1] for x in args[k])
                start=time.perf_counter_ns()
                if key=='global':
                    raw=np.packbits(np.column_stack((A,H)),axis=1,bitorder='little')
                    nA=A.shape[1];u=np.unpackbits(raw,axis=1,count=nA+H.shape[1],bitorder='little')
                    view=np.empty((1,dm.num_detectors),np.uint8)
                    view[:,full.alice_ids]=u[:,:nA];view[:,full.seam_ids]=u[:,nA:]^J;view[:,full.bob_ids]=B
                    g.solve(view,gap)
                elif key in fs:
                    f.receive(f.send(A,H),B,J,gap=gap)
                elif key=='one':
                    bit=f.local_vote(A,H)
                    if gap:b,_=f.bob_scores(B);ans=bit^b^(J[:,0] if J.shape[1] else 0)
                    else:ans=bit^f.bob_vote(B,J)
                elif gap:f.bob_scores(B)
                else:f.local_b.run(B)
                dt=(time.perf_counter_ns()-start)/1000
                if j>=8:v.append(dt)
            times[key][alpha]=dict(shots=count,median_us=float(np.median(v)),p95_us=float(np.percentile(v,95)))
    return times

def aggregate(config,times):
    d,T,p,m=config;label=tag(*config);ks=names(m)
    with np.load(WORK/(label+'.npz')) as f:err=f['errors'];gap=f['gaps'];meta=json.loads(str(f['meta']))
    with np.load(WORK/(label+'_local.npz')) as f:local=f['gap']
    gap[:,ks.index('one')]=local;gap[:,ks.index('zero')]=local
    assert err.shape==gap.shape==(N,len(ks)) and not np.isnan(gap).any()
    priority=np.random.default_rng([SEED,3,*config]).permutation(N)
    rows={};joint=meta['layouts']['bell']['alice']+meta['layouts']['bell']['physical_seam']
    masks={}
    for j,key in enumerate(ks):
        keep,cut=selected(gap[:,j],priority)
        masks[key]=keep
        b=joint if key=='global' else meta['layouts'][key]['bits'] if key in meta['layouts'] else int(key=='one')
        orig=(meta['layouts']['owner']['alice'] if key=='owner' else joint)
        row=dict(bits=b,raw_reference_bits=orig,compression=orig/b if b else None,alpha={},
                 cutoff90='infinity' if math.isinf(cut) else cut,at_cutoff=int((gap[:,j]==cut).sum()),
                 accepted_at_cutoff=int(((gap[:,j]==cut)&keep).sum()),selection='local B-only reference gap' if key in ('one','zero') else 'sector gap')
        for a,ok in [('100',np.ones(N,bool)),('90',keep)]:
            n=int(ok.sum());k=int(err[ok,j].sum());r=k/n;ci=wilson(k,n)
            common=ok if a=='100' else ok&masks['global']
            row['alpha'][a]=dict(shots=n,errors=k,risk=r,wilson95=ci,epsilon_equivalent=per_cycle(r,T),
                epsilon_wilson95=[per_cycle(x,T) for x in ci],latency=times[key][a],
                paired_common=int(common.sum()),only_this_wrong=int(((err[:,j]>0)&(err[:,0]==0)&common).sum()),
                only_global_wrong=int(((err[:,j]==0)&(err[:,0]>0)&common).sum()))
        rows[key]=row
    return dict(d=d,T=T,schedule='distance' if T==d else 'fixed10',p=p/1000,p_code=p,mult=m,p_link=p*m/1000,
                shots=N,seed_prefix=[SEED,1,d,T,p,m],tie_seed=[SEED,3,d,T,p,m],model=meta,methods=rows,
                paired_prefix_sha256=hashlib.sha256(err[:CHUNK].tobytes()+gap[:CHUNK].tobytes()).hexdigest(),
                paired_hash=hashlib.sha256(err.tobytes()+gap.tobytes()).hexdigest())

def crossings(points):
    idx={(r['d'],r['schedule'],r['p_code'],r['mult']):r for r in points};out={}
    for sch in ('distance','fixed10'):
        out[sch]={}
        for m in (1,2,5):
            out[sch][str(m)]={}
            for key in names(m):
                out[sch][str(m)][key]={}
                for alpha in ('100','90'):
                    pairs={}
                    for lo,hi in ((7,11),(5,9),(9,11)):
                        values=[]
                        for p in NOISE:
                            a,b=[idx[d,sch,p,m]['methods'][key]['alpha'][alpha] for d in (lo,hi)]
                            values.append((p/1000,b['risk']-a['risk'],b['wilson95'][0]-a['wilson95'][1],
                                           b['wilson95'][1]-a['wilson95'][0]))
                        cand=[]
                        for j,(l,r) in enumerate(zip(values,values[1:])):
                            if l[1]<0<=r[1]:
                                x=l[0]+(r[0]-l[0])*(-l[1])/(r[1]-l[1])
                                pre=[v[0] for v in values[:j+1] if v[3]<0 and x-v[0]<=.0041]
                                aft=[v[0] for v in values[j+1:] if v[2]>0 and v[0]-x<=.0041]
                                cand.append(dict(p=x,bracket=[l[0],r[0]],support=[max(pre),min(aft)] if pre and aft else None))
                        good=[x for x in cand if x['support']]
                        pairs[f'{lo}-{hi}']=dict(primary=good[0] if len(good)==1 else None,candidates=cand,
                                                 differences=values)
                    out[sch][str(m)][key][alpha]=pairs
    return out

COL={'global':'#111111','bell':'#0072B2','half':'#009E73','one':'#D55E00','zero':'#777777','owner':'#CC79A7'}

LAB={'global':'Global','bell':'Full Bell','half':'Half band','one':'1 bit','zero':'0 bits','owner':'Single owner'}

def figure(pts):
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
              'pdf.fonttype':42,'svg.fonttype':'none','xtick.labelsize':8,'ytick.labelsize':8})
    fig=plt.figure(figsize=(14,10))
    lookup={(r['d'],r['schedule'],r['p_code'],r['mult']):r for r in pts};p=5
    def head(x,y,letter,title):
        fig.text(x,y,letter,fontsize=15,fontweight='bold');fig.text(x+.027,y,title,fontsize=13,fontweight='bold')
    def grid(a):a.grid(axis='y',alpha=.22,lw=.6);a.set_axisbelow(True)
    head(.055,.96,'a','Logical risk across the seam')
    handles=[Line2D([],[],color=COL[k],label=LAB[k]) for k in COL]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.99,.988),ncol=6,frameon=False,fontsize=8.5)
    gs=fig.add_gridspec(1,3,left=.073,right=.979,top=.895,bottom=.687,wspace=.22)
    for j,m in enumerate((1,2,5)):
        a=fig.add_subplot(gs[0,j]);grid(a)
        for k in names(m):
            for sch,ls in [('distance','-'),('fixed10','--')]:
                vals=[lookup[d,sch,p,m]['methods'][k]['alpha']['100'] for d in SIZES]
                y=[v['risk'] or v['wilson95'][1] for v in vals]
                a.plot(SIZES,y,ls,color=COL[k],marker='.' if sch=='distance' else None,lw=1.2)
                a.fill_between(SIZES,[max(1e-6,v['wilson95'][0]) for v in vals],[v['wilson95'][1] for v in vals],color=COL[k],alpha=.07,lw=0)
        a.set(yscale='log',xticks=SIZES,xlabel='Distance d',title=f'Link error / bulk error = {m}',ylim=(.0003,.65))
        if not j:a.set_ylabel('Block error, 100% coverage')
    fig.text(.073,.63,'Bulk p = 0.5%. Solid curves: T = d. Dashed curves: T = 10. Shading: pointwise 95% Wilson intervals.',fontsize=8.5)
    head(.055,.57,'b','Local postselection at 90% coverage')
    head(.547,.57,'c','One-way bits per block')
    gs=fig.add_gridspec(1,2,left=.073,right=.979,top=.53,bottom=.347,wspace=.26)
    a=fig.add_subplot(gs[0,0]);grid(a)
    for k in ('global','bell','half'):
        for m,ls in [(1,'-'),(2,'--'),(5,':')]:
            vals=[lookup[d,'distance',p,m]['methods'][k]['alpha'] for d in SIZES]
            factors=[x['100']['risk']/x['90']['risk'] if x['90']['risk'] else np.nan for x in vals]
            a.plot(SIZES,factors,ls,color=COL[k],marker='.',lw=1.3)
            for d,x in zip(SIZES,vals):
                if x['90']['errors']==0:
                    lower=x['100']['risk']/x['90']['wilson95'][1]
                    a.scatter([d],[lower],marker='^',facecolor='white',edgecolor=COL[k],s=45,zorder=4)
    a.set(xticks=SIZES,yscale='log',xlabel='Distance d',ylabel='Risk at 100% / risk at 90%')
    a=fig.add_subplot(gs[0,1]);grid(a)
    for k in ('global','bell','half','owner'):
        for sch,ls in [('distance','-'),('fixed10','--')]:
            a.plot(SIZES,[lookup[d,sch,p,1]['methods'][k]['bits'] for d in SIZES],ls,
                   color=COL[k],marker='.' if k!='owner' else 'x',lw=1.3)
    a.set(xticks=SIZES,yscale='log',xlabel='Distance d',ylabel='Transmitted bits')
    fig.text(.073,.285,'b   T = d. Link multipliers 1, 2 and 5 use solid, dashed and dotted lines. A sends the same message at both coverages.',fontsize=8.4)
    values=lookup[11,'distance',5,1]['methods']
    fig.text(.563,.262,f"c   At d=T=11, Global / full = {values['bell']['compression']:.2f}×. Global / half = {values['half']['compression']:.2f}×.",fontsize=8.4)
    fig.text(.073,.262,'Open triangle: zero selected errors. The denominator uses its 95% Wilson upper limit.',fontsize=8.4)
    head(.055,.232,'d','Serial decoding latency')
    gs=fig.add_gridspec(1,2,left=.073,right=.979,top=.191,bottom=.063,wspace=.26)
    for j,alpha in enumerate(('100','90')):
        a=fig.add_subplot(gs[0,j]);grid(a)
        for k in ('global','bell','half'):
            rr=[lookup[d,'distance',p,1]['methods'][k]['alpha'][alpha]['latency'] for d in SIZES]
            med=np.array([r['median_us'] for r in rr]);upper=np.array([r['p95_us'] for r in rr])
            a.plot(SIZES,med,color=COL[k],marker='.',lw=1.3)
            a.fill_between(SIZES,med,upper,color=COL[k],alpha=.13,lw=0)
        a.set(xticks=SIZES,yscale='log',xlabel='Distance d',ylabel='µs per shot',title=f'{alpha}% coverage · median to p95')
    for ext in ('pdf','svg'):fig.savefig(HERE/f'fig4_2p1d_stim_modular.{ext}',facecolor='white')
    plt.close(fig)

def finish(check):
    out=[];WORK.mkdir(exist_ok=True)
    for i,cfg in enumerate(specs(),1):
        cache=WORK/('lat_'+tag(*cfg)+'.json')
        if cache.is_file():times=json.loads(cache.read_text())
        else:
            times=latency(cfg)
            cache.with_suffix('.writing').write_text(json.dumps(times));cache.with_suffix('.writing').replace(cache)
        out.append(aggregate(cfg,times))
        if i%20==0:print('latency / aggregation',i,'/',len(specs()),flush=True)
    result=dict(experiment='G3-19d',unique_shots=sum(p['shots'] for p in out),points=out,crossings=crossings(out),
        block0=bridge(),unit_tests=check,source_sha256={'analysis':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        environment=dict(python=sys.version,numpy=np.__version__,stim=stim.__version__,pymatching=pymatching.__version__,
        scipy=scipy.__version__,matplotlib=matplotlib.__version__,platform=platform.platform(),processor=platform.processor()),
        seed=SEED,shard_size=SHARD,chunk=CHUNK,
        design='Paired within each cell; 95% pointwise Wilson; exact batch coverage; equivalent iid-round parity rate.',
        matrix='Physical circuit samples. Decoder uses rounded marginal graphlike weights, with full correlations retained only in generation.')
    assert len(out)==180 and result['unique_shots']==9_000_000
    (HERE/'resultados_g3_19d.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf-8')
    figure(out);print('OK G3-19d: 180 cells, 9,000,000 blocks',flush=True)
