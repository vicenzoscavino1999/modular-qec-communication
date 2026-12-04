"""Paired counts, likelihood fits, finite-size crossings, timings and figure."""

from __future__ import annotations

import json

import math

import os

import platform

import sys

import time

from pathlib import Path

import numpy as np

from scipy.optimize import least_squares

from scipy.special import xlogy

import scipy

import matplotlib

import matplotlib.pyplot as plt

import pymatching

from src.core.planar_2d import HERE,SEED,draw,rng,widths,flat

from src.stage2_planar_erasures.verificar_g3_19a import SIZES,GRID,CROSS,SHARD,CHUNK,specs,labels,engines,best_column

LEVELS=(100,90)

RATES=['r0.25','r0.5','r0.75','r1.0']

AREA=['global',*RATES,'log2','log3','one','zero']

B_METHODS=['global','r0.25','r0.5','r1.0']

COL={'global':'#111111','r0.25':'#E69F00','r0.5':'#009E73','r0.75':'#56B4E9',
     'r1.0':'#0072B2','log2':'#D55E00','log3':'#CC79A7','one':'#766222','zero':'#777777'}

DISPLAY={'global':'Global','r0.25':'ρ = 0.25','r0.5':'ρ = 0.50','r0.75':'ρ = 0.75',
         'r1.0':'ρ = 1.00','log2':'2 ln n','log3':'3 ln n','one':'1 bit','zero':'0 bit'}

def wilson(k,N):
    z=1.959963984540054
    r=k/N
    denom=1+z*z/N
    center=(r+z*z/(2*N))/denom
    half=z*math.sqrt(r*(1-r)/N+z*z/(4*N*N))/denom
    return [max(0.,center-half) if k else 0.,min(1.,center+half) if k<N else 1.]

def timing(n,p,area,count=112):
    g,ms=engines(n,area)
    ws=widths(n,area)
    s,a,_=draw(n,p/10000,count+4,rng(5,n,p))
    col=best_column(n,p)[0] if area else 0
    result={}
    def timed(func):
        durations=[]
        for j in range(count+4):
            z=s[j:j+1]; bell=a[j:j+1]
            t=time.perf_counter_ns(); func(z,bell); dt=(time.perf_counter_ns()-t)*.001
            if j>=4:durations.append(dt)
        return dict(shots=count,median_us=float(np.median(durations)),
                    p95_us=float(np.percentile(durations,95)))
    for key,model in [('global',g),*ms.items()]:
        modes={}
        for alpha in LEVELS:
            gap=alpha==90
            if key=='global':
                modes[str(alpha)]=timed(lambda z,b: g.decode(z,gap))
            else:
                modes[str(alpha)]=timed(lambda z,b: model.decode(z,b,gap))
        if key=='global':result[key]=modes
        else:
            for name,L in ws.items():
                if key==L:result[name]=modes
    if area:
        m=ms[n]
        one=timed(lambda z,b:m.one_bit(z,b,col))
        zero=timed(lambda z,b:m.B.decode_batch(flat(z[:,m.mid+1:,:])))
        for name,record in [('one',one),('zero',zero)]: result[name]={str(i):record for i in LEVELS}
    return result

def selected(gap,N,tiebreak):
    keep=9*N//10
    threshold=int(np.partition(gap,N-keep)[N-keep])
    acc=gap>threshold
    ties=np.flatnonzero(gap==threshold)
    need=keep-int(acc.sum())
    if need:
        acc[ties[np.argpartition(tiebreak[ties],need-1)[:need]]]=True
    assert int(acc.sum())==keep
    return acc,threshold,need,len(ties)

def collect(cache):
    points=[]
    for n,p,N,area in specs():
        import hashlib
        parts=[]
        for i in range(math.ceil(N/SHARD)):
            with np.load(cache/f'{n}_{p}_{i}.npz') as d:
                parts.append((d['errors'],d['gaps']))
        errors=np.concatenate([t[0] for t in parts]);gaps=np.concatenate([t[1] for t in parts])
        ids=labels(n,area); ws=widths(n,area)
        assert errors.shape==gaps.shape==(N,len(ids)) and np.all(errors<=1)
        for j,name in enumerate(ids):
            if name in ws: assert np.all(gaps[:,j]<=ws[name])
        for L in set(ws.values()):
            same=[ids.index(key) for key in ws if ws[key]==L]
            for j in same[1:]:
                assert np.array_equal(errors[:,j],errors[:,same[0]])
                assert np.array_equal(gaps[:,j],gaps[:,same[0]])
        keys=rng(3,n,p).permutation(N)
        lat=timing(n,p,area)
        point=dict(n=n,p=p/10000,p_code=p,shots=N,in_1A=area,in_1B=n in CROSS,
                   seed_prefix=[SEED,2,n,p],shards=math.ceil(N/SHARD),
                   tie_seed=[SEED,3,n,p],methods={},paired_sha256=hashlib.sha256(errors.tobytes()+gaps.tobytes()).hexdigest())
        if area:
            col,calerr=best_column(n,p)
            point['calibration']=dict(shots=4096,seed=[SEED,1,n,p],best_column_zero_based=col,
                                      calibration_errors=calerr,
                                      calibration_wilson95=[wilson(k,4096) for k in calerr])
        gl_accept=None
        for j,key in enumerate(ids):
            bits=ws.get(key,{'global':(n//2+1)*(n-1),'one':1,'zero':0}.get(key))
            err=errors[:,j].astype(bool)
            acc,t,need,nties=selected(gaps[:,j],N,keys)
            if j==0:gl_accept=acc
            rows={}
            for alpha,ak in ((100,np.ones(N,dtype=bool)),(90,acc)):
                k=int(np.count_nonzero(err&ak)); den=int(ak.sum())
                overlap=ak if alpha==100 else ak&gl_accept
                ge=errors[:,0].astype(bool)
                rows[str(alpha)]=dict(shots=den,errors=k,risk=k/den,wilson95=wilson(k,den),
                      coverage=den/N,latency=lat[key][str(alpha)],
                      paired_vs_global_on_common_accept=dict(shots=int(overlap.sum()),
                      only_this_wrong=int(np.count_nonzero(err&~ge&overlap)),
                      only_global_wrong=int(np.count_nonzero(ge&~err&overlap))))
            hist=np.bincount(gaps[:,j]); fail=np.bincount(gaps[:,j],weights=err,minlength=len(hist))
            point['methods'][key]=dict(bits=bits,alpha=rows,
                    gap_counts=hist.tolist(),gap_errors=fail.astype(int).tolist(),
                    cutoff90=t,accepted_at_cutoff=need,shots_at_cutoff=nties)
        points.append(point)
    return points

def fit(rows):
    ns=np.array([v[0] for v in rows],float)
    k=np.array([v[1]['errors'] for v in rows],float); N=np.array([v[1]['shots'] for v in rows],float)
    if np.count_nonzero(k)<2:
        return dict(status='insuficientes tamaños con fallos',sizes=ns.astype(int).tolist())
    span=np.ptp(ns); t=(ns-ns.min())/span
    X=np.column_stack((1-t,t))
    # Solve the likelihood score directly. The strict convexity of negative
    # log likelihood makes its interior stationary point the unique MLE.
    def score(params):
        pr=np.exp(X@params)
        return X.T@((N*pr-k)/(1-pr))
    def hessian(params):
        pr=np.exp(X@params)
        return X.T@(((N-k)*pr/(1-pr)**2)[:,None]*X)
    init=np.linalg.lstsq(X,np.log((k+.5)/(N+1)),rcond=None)[0]
    res=least_squares(score,np.clip(init,-69,-.01),jac=hessian,bounds=(-200,-.000001),
                      x_scale='jac',gtol=1e-12,ftol=1e-14,xtol=1e-14,max_nfev=1000)
    grad=score(res.x)
    decrement=math.sqrt(float(grad@np.linalg.solve(hessian(res.x),grad)))
    if not res.success or decrement>1e-4:
        raise RuntimeError(f'Unresolved likelihood optimum: {res.message}, decrement={decrement}')
    logp=X@res.x; pr=np.exp(logp)
    H=X.T@((N*pr/(1-pr))[:,None]*X)
    direction=np.array([1.,-1.])/span
    se=float(np.sqrt(direction@np.linalg.inv(H)@direction))
    E=float(direction@res.x)
    dev=float(2*np.sum(xlogy(k,k/(N*pr))+xlogy(N-k,(N-k)/(N*(1-pr)))))
    return dict(status='ok',E=E,model_wald95=[E-1.96*se,E+1.96*se],deviance=dev,
                df=len(ns)-2,sizes=ns.astype(int).tolist(),errors=int(k.sum()),
                score_newton_decrement=decrement,boundary=bool(np.min(res.x)<=-199.99))

def fits(points):
    out={}
    for p in (300,500):
        out[str(p)]={}
        for key in AREA:
            out[str(p)][key]={}
            for a in LEVELS:
                rows=[(d['n'],d['methods'][key]['alpha'][str(a)]) for d in points if d['in_1A'] and d['p_code']==p]
                out[str(p)][key][str(a)]=dict(primary=fit(rows),from13=fit([t for t in rows if t[0]>=13]))
    return out

def thresholds(points):
    lookup={(d['n'],d['p_code']):d for d in points}
    out={}
    for key in B_METHODS:
        out[key]={}
        for alpha in LEVELS:
            pairs={}
            for ns,nl in ((17,33),(9,33),(25,33),(9,17)):
                vals=[]
                for p in GRID:
                    a,b=[lookup[n,p]['methods'][key]['alpha'][str(alpha)] for n in (ns,nl)]
                    lo=b['wilson95'][0]-a['wilson95'][1]
                    hi=b['wilson95'][1]-a['wilson95'][0]
                    vals.append((p/10000,b['risk']-a['risk'],lo,hi))
                candidates=[]
                for i,(left,right) in enumerate(zip(vals,vals[1:])):
                    p0,y0,_,_=left; p1,y1,_,_=right
                    if y0<0<=y1:
                        x=p0+(p1-p0)*(-y0)/(y1-y0)
                        before=[p for p,y,l,h in vals[:i+1] if h<0 and x-p<=.025]
                        after=[p for p,y,l,h in vals[i+1:] if l>0 and p-x<=.025]
                        candidates.append(dict(p=x,bracket=[p0,p1],
                            support=[max(before),min(after)] if before and after else None))
                good=[x for x in candidates if x['support']]
                pairs[f'{ns}-{nl}']=dict(candidates=candidates,
                           primary=good[0] if good else None,differences=vals,
                           status='resuelto en la malla' if len(good)==1 else 'varios cruces compatibles' if good else 'sin cruce resuelto')
            out[key][str(alpha)]=pairs
    return out

def figure(points,pf,cross):
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
                         'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.labelsize':9,'xtick.labelsize':8,'ytick.labelsize':8})
    fig=plt.figure(figsize=(15.1,10.7))
    lookup={(r['n'],r['p_code']):r for r in points}
    xmarks=[5,13,25,33,49]
    def grid(a):
        a.grid(axis='y',alpha=.21,linewidth=.6);a.set_axisbelow(True)
    def heading(y,label,txt):
        fig.text(.055,y,label,fontsize=13,weight='bold',va='baseline')
        fig.text(.084,y,txt,fontsize=13,weight='semibold',va='baseline')
    heading(.969,'a','Logical risk and classical communication')
    gs=fig.add_gridspec(1,4,left=.064,right=.98,bottom=.68,top=.885,wspace=.21)
    styles={'global':('o','-'),'r0.25':('v','-'),'r0.5':('s','-'),'r0.75':('P','-'),'r1.0':('D','-'),
            'log2':('^','--'),'log3':('d','--'),'one':('x',':'),'zero':('+',':')}
    handles=[Line2D([],[],color=COL[k],marker=styles[k][0],ls=styles[k][1],lw=1.25,ms=4,label=DISPLAY[k]) for k in AREA]
    fig.legend(handles=handles,loc='upper left',bbox_to_anchor=(.053,.960),ncol=9,frameon=False,
               columnspacing=1.65,handlelength=2.4)
    for j,(p,alpha) in enumerate([(300,100),(300,90),(500,100),(500,90)]):
        a=fig.add_subplot(gs[0,j]);grid(a)
        for k in AREA:
            rows=[lookup[n,p]['methods'][k]['alpha'][str(alpha)] for n in SIZES]
            y=np.array([r['risk'] or r['wilson95'][1] for r in rows])
            ok=np.array([r['errors']>0 for r in rows])
            marker,ls=styles[k]
            # Zero-error upper limits do not participate in lines between estimates.
            a.plot(SIZES,np.where(ok,y,np.nan),ls=ls,marker=marker,color=COL[k],ms=3.5,lw=1.0)
            if np.any(ok):
                lows=np.array([r['wilson95'][0] for r in rows]); highs=np.array([r['wilson95'][1] for r in rows])
                a.errorbar(np.array(SIZES)[ok],y[ok],yerr=[y[ok]-lows[ok],highs[ok]-y[ok]],
                           ls='none',lw=.65,color=COL[k],alpha=.75)
            if np.any(~ok):
                a.scatter(np.array(SIZES)[~ok],y[~ok],marker='v',facecolors='none',edgecolors=COL[k],s=23)
        a.set(yscale='log',ylim=(1e-6,.92),xlim=(2,52),xticks=xmarks,xlabel='Patch width n',
              title=f'p = {p/100:.0f}%  ·  coverage {alpha}%')
        if j==0:a.set_ylabel('Conditional logical risk')
        else:a.tick_params(labelleft=False)
    fig.text(.064,.636,'Vertical bars: pointwise 95% Wilson intervals. Open triangles: upper limits after zero observed failures.',fontsize=8.2,color='#444444')
    heading(.589,'b','Finite-size crossings of the decoding risk')
    gs2=fig.add_gridspec(1,4,left=.064,right=.98,bottom=.36,top=.535,wspace=.21)
    colors=['#E69F00','#009E73','#0072B2','#A45282']
    for j,k in enumerate(B_METHODS):
        a=fig.add_subplot(gs2[0,j]);grid(a)
        for n,color in zip(CROSS,colors):
            for alpha,ls in [(100,'-'),(90,'--')]:
                rows=[lookup[n,p]['methods'][k]['alpha'][str(alpha)] for p in GRID]
                a.plot(np.array(GRID)/100,[r['risk'] for r in rows],ls=ls,color=color,lw=1.2)
                a.fill_between(np.array(GRID)/100,[r['wilson95'][0] for r in rows],
                               [r['wilson95'][1] for r in rows],color=color,alpha=.09,linewidth=0)
        for alpha,marker in [(100,'v'),(90,'^')]:
            resolved=cross[k][str(alpha)]['17-33']
            if resolved['status']=='resuelto en la malla':
                y=.515 if alpha==100 else .482
                a.scatter(100*resolved['primary']['p'],y,marker=marker,facecolor='white',
                          edgecolor='#333333',s=26,linewidth=.9,zorder=5)
        a.set(xlim=(2,12),ylim=(-.012,.54),xticks=[2,4,6,8,10,12],xlabel='X error probability (%)',title=DISPLAY[k])
        if j==0:a.set_ylabel('Conditional logical risk')
        else:a.tick_params(labelleft=False)
    leg=[Line2D([],[],color=c,label=f'n = {n}') for c,n in zip(colors,CROSS)]
    leg.extend([Line2D([],[],color='#333333',ls=ls,label=f'{a}% coverage') for a,ls in [(100,'-'),(90,'--')]])
    fig.legend(handles=leg,loc='upper right',bbox_to_anchor=(.983,.618),ncol=6,frameon=False,
               handlelength=1.9,columnspacing=1.1,fontsize=8.2)
    fig.text(.064,.310,'Top markers show a resolved n = 17/33 crossing: down, 100% coverage; up, 90%. Shading shows pointwise 95% Wilson intervals.',fontsize=8.2,color='#444444')
    heading(.284,'c','Pfaffian boundary message at fixed strip width')
    gs3=fig.add_gridspec(1,2,left=.064,right=.98,bottom=.061,top=.24,wspace=.20)
    ax1=fig.add_subplot(gs3[0,0]);ax2=fig.add_subplot(gs3[0,1])
    for L,color in zip((3,4,5,6),colors):
        for p,ls,mark in [(.03,'-','o'),(.05,'--','s')]:
            rows=[r for r in pf if r['L']==L and r['p']==p]
            for a,key in [(ax1,'bits'),(ax2,'max_relative_error')]:
                a.plot([r['height'] for r in rows],[r[key] for r in rows],ls=ls,color=color,marker=mark,ms=3.8,lw=1.4)
    for a in (ax1,ax2):
        grid(a);a.set(xlabel='Patch height',xticks=[6,10,16,24,32,40])
    ax1.set_ylabel('Fixed packet length (bits)');ax1.set_ylim(0,1480)
    ax2.set_ylabel('Worst relative error');ax2.set_yscale('log')
    ax2.axhline(.125,lw=.8,color='#444444',ls=':');ax2.text(39,.145,'δ = 1/8',ha='right',fontsize=8)
    leg=[Line2D([],[],color=c,label=f'L = {L}') for c,L in zip(colors,(3,4,5,6))]
    leg.extend([Line2D([],[],color='#333333',ls=l,marker=m,label=f'p = {p}%') for p,l,m in [(3,'-','o'),(5,'--','s')]])
    fig.legend(handles=leg,loc='upper right',bbox_to_anchor=(.983,.301),ncol=6,frameon=False,handlelength=1.9,columnspacing=1.1,fontsize=8.2)
    for ext in ('pdf','svg'):
        fig.savefig(HERE/f'fig1_area_law_2d_scale.{ext}',facecolor='white')
    plt.close(fig)

def finish(cache,check15,check17):
    import hashlib
    from src.stage2_planar_erasures import pfaffian_altura as pfa
    before=time.perf_counter()
    points=collect(cache)
    pf_file=cache/'pf.json'
    if pf_file.exists():
        pf=json.loads(pf_file.read_text(encoding='utf8'))
        assert pf['validation']==check17
    else:
        pf={'validation':check17,'panel':pfa.panel()}
        pf_file.write_text(json.dumps(pf),encoding='utf8')
    assert len(pf['panel'])==48 and sum(x['samples'] for x in pf['panel'])==9600
    fits_out=fits(points);cross=thresholds(points)
    data={'experiment':'G3-19a','seed':SEED,'decoder':'Sparse Blossom (pymatching.decode_batch)',
          'environment':dict(executable="python",python=platform.python_version(),numpy=np.__version__,
                    scipy=scipy.__version__,pymatching=pymatching.__version__,matplotlib=matplotlib.__version__,
                    platform=platform.platform(),cpu=platform.processor(),logical_cpus=os.cpu_count()),
          'simulation':dict(p_meaning='iid X component per data edge; independent Z sector',
                     shots_schedule='fixed by (n,p), not stopped by observed failures',shard=SHARD,uniform='numpy float32 physical uniforms, uint8 independent uniform Bell masks',
                     batch=CHUNK,prng='numpy PCG64, SeedSequence prefix plus shard index',
                     priorities='common independent tie permutation per (n,p)',
                     coverage='exact test-set quota by public tie permutation; protocols share physical test shots; Wilson intervals conditional and descriptive',
                     zero='local lower left-frame vote',one='calibrated local signed column with one transmitted bit',
                     gap='Hamming minimum cost difference; two exact homology sectors',
                     latency='serial single-shot after warmup, excludes data generation, network and cohort sorting',
                     fit='binomial log-link endpoints, all n; from13 sensitivity; pointwise Wilson risk intervals',
                     threshold='17 vs 33, first supported negative-to-positive crossing; other pairs for sensitivity'),
          'validation15':check15,'pfaffian':pf,'points':points,'fits':fits_out,'crossings':cross,
          'shots_total_unique':sum(d['shots'] for d in points),
          'source_sha256':{'analysis':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}}
    assert all(r['alpha']['100']['shots']==pt['shots'] and r['alpha']['90']['shots']*10==9*pt['shots']
               for pt in points for r in pt['methods'].values())
    from src.common import save
    figure(points,pf['panel'],cross)
    save('planar_2d.json', data)
