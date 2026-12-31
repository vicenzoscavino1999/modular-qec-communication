"""Statistical analysis, single-shot wire timings and vector figures for flagged erasures."""

import hashlib

import json

import math

import os

import platform

import sys

import time

import numpy as np

from scipy.optimize import least_squares

from scipy.special import xlogy

import scipy

from models.core.erasures_3L2 import HERE,WORK,SEED,draw,rng,lengths,global_bits

from models.planar.erasure_simulation import SIZES,GRID,METHODS,SHARD,BATCH,shots,engines

os.environ['MPLCONFIGDIR']=str(WORK/'mpl')

import matplotlib

import matplotlib.pyplot as plt

def wilson(k,N):
    z=1.959963984540054; r=k/N;den=1+z*z/N
    c=(r+z*z/(2*N))/den
    h=z*math.sqrt(r*(1-r)/N+z*z/(4*N*N))/den
    return [max(0.,c-h) if k else 0.,min(1.,c+h) if k<N else 1.]

def risk(q,alpha,base):
    return base+(.5-base)*max(0.,(q-(1-alpha))/alpha)

def accepted(amb,keys):
    N=len(amb);keep=9*N//10
    # Rank by risk first, independent public tie key second.
    order=np.argsort(keys+N*amb.astype(np.int64))
    selected=np.zeros(N,bool);selected[order[:keep]]=True
    return selected

def latency(n,t,count=256):
    models=engines(n);full=models[-1];m=n//2
    F,V,A,_=draw(n,t,count+8,rng(5,n,t));values={}
    decoded=[model.batch(F,V,A) for model in models]
    def summary(series):
        return dict(median_us=float(np.median(series)),p95_us=float(np.percentile(series,95)))
    for j,key in enumerate(METHODS):
        sent=[];received=[];both=[]
        for i,(f,v,a) in enumerate(zip(F,V,A)):
            af,ac,bf,bc,bh=f[:m],v[:m],f[m:],v[m+1:],v[m]
            if key=='zero':
                start=time.perf_counter_ns();answer=full.local(bf,bc);end=time.perf_counter_ns();split=start
                truth=decoded[-1][i,1]
            elif key=='global':
                start=time.perf_counter_ns();msg=full.global_wire(af,ac,a);split=time.perf_counter_ns()
                answer=full.receive_global(bf,bc,bh,msg);end=time.perf_counter_ns()
                truth=decoded[-1][i,0]
            else:
                model=models[j-1]
                start=time.perf_counter_ns();msg=model.send(af,ac,a);split=time.perf_counter_ns()
                answer=model.receive(bf,bc,bh,msg);end=time.perf_counter_ns()
                truth=decoded[j-1][i,0]
                assert len(msg)==3*model.L+2
            assert answer==truth
            if i>=8:
                both.append((end-start)/1000);sent.append((split-start)/1000);received.append((end-split)/1000)
        values[key]=dict(samples=count,total=summary(both),sender=summary(sent),receiver=summary(received))
    return values

def collect():
    points=[]
    for n in SIZES:
        for t in GRID:
            N=shots(t); rows=[];sums=np.zeros(3,np.int64);mins=np.full(3,255);maxes=np.zeros(3,np.int64)
            for j in range(math.ceil(N/SHARD)):
                with np.load(WORK/f'n{n}_t{t}_{j}.npz') as f:
                    rows.append(f['rows']);sums+=f['length_sum'];mins=np.minimum(mins,f['length_min']);maxes=np.maximum(maxes,f['length_max'])
            raw=np.vstack(rows);assert raw.shape==(N,2)
            amb,wrong=[((raw[:,c,None]>>np.arange(5))&1).astype(bool) for c in range(2)]
            assert not np.any(wrong[:,:4]&~amb[:,:4])
            assert np.array_equal(raw[:,0]&1,(raw[:,0]>>3)&1) and np.array_equal(wrong[:,0],wrong[:,3])
            keys=rng(3,n,t).permutation(N);times=latency(n,t)
            caps=np.array([3*L+2 for L in lengths(n)])
            assert np.all(mins==caps) and np.all(maxes==caps) and np.all(sums==N*caps)
            ds=dict(n=n,t=t/1000,t_code=t,shots=N,seed_physics_prefix=[SEED,2,n,t],
                    seed_ties=[SEED,3,n,t],seed_latency=[SEED,5,n,t],
                    paired_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),methods={})
            joint_keep=accepted(amb[:,0],keys)
            for j,key in enumerate(METHODS):
                A=amb[:,j];W=wrong[:,j];q=int(A.sum());qci=wilson(q,N)
                u=(1-(1-t/1000)**(n//2))/2 if key=='zero' else 0.
                if key=='global':bits=global_bits(n)
                elif key=='zero':bits=0
                else:bits=int(maxes[j-1])
                rec=dict(bits=dict(min=bits,max=bits,mean=float(bits),sum=bits*N,
                                   per_shot_checked=key.startswith('rho')),ambiguities=q,
                         uncertain_fraction=q/N,uncertain_wilson95=qci,resolved_local_risk=u,
                         latency=times[key],alpha={})
                for a in (100,90):
                    keep=np.ones(N,bool) if a==100 else accepted(A,keys)
                    den=int(keep.sum());ka=int(np.sum(keep&A));kw=int(np.sum(keep&W))
                    assert ka==max(0,q-(N-den))
                    common=keep if a==100 else (keep&joint_keep)
                    rec['alpha'][str(a)]=dict(accepted=den,ambiguous_accepted=ka,
                          realized_errors=kw,realized_risk=kw/den,realized_wilson95=wilson(kw,den),
                          posterior_risk=u+(.5-u)*ka/den,
                          posterior_risk_interval95=[risk(x,a/100,u) for x in qci],
                          common_vs_global=int(common.sum()),only_this_wrong=int((common&W&~wrong[:,0]).sum()),
                          only_global_wrong=int((common&~W&wrong[:,0]).sum()))
                ds['methods'][key]=rec
            points.append(ds)
    return points

def crossings(lookup):
    result={}
    for key in METHODS[:4]:
        result[key]={}
        for alpha in ('100','90'):
            result[key][alpha]={}
            for lo,hi in ((25,41),(41,65)):
                grid=[]
                for t in GRID:
                    if not 450<=t<=550:continue
                    small,large=[lookup[n,t]['methods'][key]['alpha'][alpha] for n in (lo,hi)]
                    lm,hm=small['posterior_risk_interval95'];lp,hp=large['posterior_risk_interval95']
                    grid.append((t/1000,large['posterior_risk']-small['posterior_risk'],lp-hm,hp-lm))
                candidates=[]
                for j,(l,r) in enumerate(zip(grid,grid[1:])):
                    if l[1]<0<=r[1]:
                        x=l[0]+(r[0]-l[0])*(-l[1])/(r[1]-l[1])
                        before=[v[0] for v in grid[:j+1] if v[3]<0 and x-v[0]<=.0250001]
                        after=[v[0] for v in grid[j+1:] if v[2]>0 and v[0]-x<=.0250001]
                        candidates.append(dict(t=x,bracket=[l[0],r[0]],support=[max(before),min(after)] if before and after else None))
                good=[c for c in candidates if c['support']]
                result[key][alpha][f'{lo}-{hi}']=dict(primary=good[0] if len(good)==1 else None,
                    status='resuelto' if len(good)==1 else 'múltiples' if good else 'sin resolver',
                    candidates=candidates,differences=grid)
    return result

def fit_exponent(lookup,key,t,sizes):
    x=np.array(sizes,float);q=np.array([lookup[n,t]['methods'][key]['ambiguities'] for n in sizes],float)
    N=np.array([shots(t)]*len(x),float)
    if np.count_nonzero(q)<2:return dict(status='insuficientes tamaños con cruces',sizes=list(sizes))
    span=np.ptp(x);scaled=(x-x.min())/span;X=np.column_stack((1-scaled,scaled))
    def score(params):
        pr=np.exp(X@params);return X.T@((N*pr-q)/(1-pr))
    def H(params):
        pr=np.exp(X@params);return X.T@(((N-q)*pr/(1-pr)**2)[:,None]*X)
    init=np.linalg.lstsq(X,np.log((q+.5)/(N+1)),rcond=None)[0]
    opt=least_squares(score,np.clip(init,-70,-.005),jac=H,bounds=(-180,-1e-7),
        ftol=1e-14,xtol=1e-14,gtol=1e-12,max_nfev=1500,x_scale='jac')
    g=score(opt.x);h=H(opt.x)
    dec=math.sqrt(float(g@np.linalg.solve(h,g)))
    if dec>1e-4 or not opt.success:
        # With short strips the log-linear model can hit q(n_min)=1.
        return dict(status='ajuste interior no identificado',sizes=list(sizes))
    d=np.array([1.,-1.])/span;pr=np.exp(X@opt.x)
    E=float(d@opt.x); se=math.sqrt(float(d@np.linalg.solve(h,d)))
    dev=float(2*np.sum(xlogy(q,q/(N*pr))+xlogy(N-q,(N-q)/(N*(1-pr)))))
    return dict(status='ok',E=E,model_wald95=[E-1.96*se,E+1.96*se],deviance=dev,df=len(x)-2,
                sizes=list(sizes),fit_on='crossing likelihood q=2R, full coverage')

def plateau(lookup):
    out={}
    for n in SIZES:
        out[str(n)]={}
        for key in METHODS[:4]:
            seen=[];upper=[];lower=[]
            for t in GRID:
                m=lookup[n,t]['methods'][key];ci=m['uncertain_wilson95']
                if m['ambiguities']<=shots(t)//10:seen.append(t/1000)
                if ci[1]<.1:upper.append(t/1000)
                if ci[0]>.1:lower.append(t/1000)
            out[str(n)][key]=dict(last_observed_zero=max(seen,default=None),last_upper_q_below_10pct=max(upper,default=None),
                                  first_lower_q_above_10pct=min(lower,default=None))
    return out

def figure(lookup):
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.right':False,
            'axes.spines.top':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.titlepad':7,
            'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8})
    fig=plt.figure(figsize=(13.8,10.6))
    panels=('global','rho50','rho25')
    names={'global':'Global = full strip (ρ = 1)','rho50':'Half strip (ρ = 0.50)','rho25':'Quarter strip (ρ = 0.25)'}
    colours=['#E69F00','#56B4E9','#009E73','#D55E00','#0072B2']
    modecol={'global':'#222222','rho100':'#0072B2','rho50':'#009E73','rho25':'#D55E00','zero':'#777777'}
    style={'global':('o','-'),'rho100':('s','--'),'rho50':('D','-'),'rho25':('^','-'),'zero':('x',':')}
    def axisgrid(ax):
        ax.grid(axis='y',alpha=.23,linewidth=.6);ax.set_axisbelow(True)
    def heading(y,letter,title):
        fig.text(.063,y,letter,fontsize=15,fontweight='bold')
        fig.text(.092,y,title,fontsize=14,fontweight='bold')
    heading(.963,'a','Flagged erasures at full coverage')
    legend=[Line2D([],[],color=c,label=f'n = {n}') for c,n in zip(colours,SIZES)]
    fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.985,.989),frameon=False,ncol=5,handlelength=1.8,columnspacing=1.4)
    for alpha,top,bottom in [('100',.905,.726),('90',.608,.422)]:
        if alpha=='90':heading(.661,'b','Selective logical risk at 90% coverage')
        gs=fig.add_gridspec(1,3,left=.073,right=.981,top=top,bottom=bottom,wspace=.20)
        for j,key in enumerate(panels):
            ax=fig.add_subplot(gs[0,j]);axisgrid(ax)
            ts=[p for p in GRID if p>=420 and p<=560] if alpha=='100' else GRID
            for n,col in zip(SIZES,colours):
                rows=[lookup[n,p]['methods'][key]['alpha'][alpha] for p in ts]
                xx=np.array(ts)/10; yy=[r['posterior_risk'] for r in rows]
                ax.fill_between(xx,[r['posterior_risk_interval95'][0] for r in rows],
                        [r['posterior_risk_interval95'][1] for r in rows],color=col,alpha=.17,linewidth=0)
                ax.plot(xx,yy,color=col,lw=1.4,marker='.',ms=3)
            ax.axvline(50,color='#444444',lw=.9,ls='--',zorder=0)
            if j==0:
                ax.plot(50,.25 if alpha=='100' else 2/9,marker='o',ms=6.1,mfc='white',mec='black',lw=0)
                ax.set_ylabel('Logical risk')
            else:ax.tick_params(labelleft=False)
            ax.set(title=names[key],xlabel='Data erasure probability (%)',ylim=(-.014,.515),
                   xlim=(42,56) if alpha=='100' else (20,60),xticks=[42,46,50,54,56] if alpha=='100' else [20,30,40,50,60])
    heading(.359,'c','Subcritical suppression and transmitted bits')
    gs=fig.add_gridspec(1,3,left=.073,right=.981,top=.293,bottom=.092,wspace=.25)
    for j,t in enumerate((300,400)):
        ax=fig.add_subplot(gs[0,j]);axisgrid(ax)
        for key in ('global','rho100','rho50','rho25','zero'):
            col=modecol[key];mark,ls=style[key]
            rows=[lookup[n,t]['methods'][key]['alpha']['100'] for n in SIZES]
            y=np.array([r['posterior_risk'] for r in rows]);ci=np.array([r['posterior_risk_interval95'] for r in rows])
            ok=y>0
            ax.plot(SIZES,np.where(ok,y,np.nan),color=col,ls=ls,lw=1.1,marker=mark,
                    ms=6 if key=='global' else 3.7,mfc='none' if key=='global' else col)
            if np.any(ok):ax.errorbar(np.array(SIZES)[ok],y[ok],yerr=[y[ok]-ci[ok,0],ci[ok,1]-y[ok]],fmt='none',ecolor=col,lw=.8)
            if np.any(~ok):ax.scatter(np.array(SIZES)[~ok],ci[~ok,1],marker='v',facecolor='none',edgecolor=col,s=32 if key=='global' else 19)
        ax.set(title=f't = {t/10:.0f}%, full coverage',yscale='log',ylim=(1e-6,.9),xticks=SIZES,xlabel='Patch size n')
        if j==0:ax.set_ylabel('Logical risk')
    ax=fig.add_subplot(gs[0,2]);axisgrid(ax)
    for key in ('global','rho100','rho50','rho25'):
        col=modecol[key];mark,ls=style[key]
        ax.plot(SIZES,[lookup[n,300]['methods'][key]['bits']['max'] for n in SIZES],color=col,marker=mark,ls=ls,ms=4,lw=1.4)
    ax.set(title='One-way payload',yscale='log',xticks=SIZES,xlabel='Patch size n',ylabel='Transmitted bits')
    labels=('Global','Full strip','Half strip','Quarter strip','0 bits')
    legend=[Line2D([],[],color=modecol[key],marker=style[key][0],ls=style[key][1],label=lab,ms=4)
            for key,lab in zip(('global','rho100','rho50','rho25','zero'),labels)]
    fig.legend(handles=legend,loc='upper right',bbox_to_anchor=(.985,.383),frameon=False,ncol=5,handlelength=1.6,columnspacing=1,fontsize=8)
    fig.text(.073,.033,'Risk from the exact conditional posterior. Bands and bars transform pointwise 95% Wilson intervals for ambiguity. Open triangles give upper limits after zero crossings.',fontsize=8.3)
    for ext in ('pdf','svg'):fig.savefig(HERE/f'fig2_erasures_3L2_scale.{ext}',facecolor='white')
    plt.close(fig)

def finish(valid):
    # Reproduce a complete first paired batch of every condition from its seed.
    from models.planar.erasure_simulation import run_batch
    replay=0
    for n in SIZES:
        for t in GRID:
            raw,_=run_batch(n,t,BATCH,rng(2,n,t,0))
            with np.load(WORK/f'n{n}_t{t}_0.npz') as part:
                assert np.array_equal(raw,part['rows'][:BATCH])
            replay+=len(raw)
    valid={**valid,'seed_replay_shots':replay}
    pts=collect();lookup={(d['n'],d['t_code']):d for d in pts}
    fs={str(t):{k:dict(all=fit_exponent(lookup,k,t,SIZES),from25=fit_exponent(lookup,k,t,SIZES[2:])) for k in METHODS[:4]} for t in (300,400)}
    data=dict(experiment='flagged erasures',unique_shots=sum(d['shots'] for d in pts),points=pts,
          root_seed=SEED,PRNG='PCG64; independent SeedSequence prefixes for physical shards, public rank and serial timing',
          grid_per_mille=list(GRID),shard_size=SHARD,batch_size=BATCH,methods=list(METHODS),validation=valid,
          model='iid flagged erasures, fair conditional X, ideal Bell shares; rho denotes width fraction',
          postselection='exact offline 90% quota by confidence, public ties; MAP coin shared across protocols',
          uncertainty='marginal Wilson95 on crossing frequency and realized errors; monotone-transformed Wilson for posterior risk',
          latency='serial, 8 warmups + 256 paired shots; packed wire, no transport or offline quota sorting',
          fits=fs,crossings=crossings(lookup),plateaus=plateau(lookup),
          environment=dict(python=sys.version,executable="python",numpy=np.__version__,scipy=scipy.__version__,
                           matplotlib=matplotlib.__version__,platform=platform.platform(),cpu=platform.processor()),
          source_sha256={'analysis': hashlib.sha256(open(__file__,'rb').read()).hexdigest()})
    assert len(pts)==115 and data['unique_shots']==4150000
    figure(lookup)
    from models.common import save
    save('erasures_3L2.json', data)
