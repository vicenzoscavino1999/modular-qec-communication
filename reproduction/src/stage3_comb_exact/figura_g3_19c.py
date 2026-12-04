"""Tables and publication figure. All drawn finite values come from exact risks."""

import json

import math

import os

from fractions import Fraction as F

from src.stage3_comb_exact.peine_dp_exacto import HERE,WORK,PS,WIDTHS,envelope,basic,evaluate,prefix,prefix_spec,prior

os.environ['MPLCONFIGDIR']=str(WORK/'mpl')

import matplotlib

import matplotlib.pyplot as plt

from matplotlib.lines import Line2D

from matplotlib.patches import Patch

import numpy as np

def choice(row,g,alpha):
    return row['budgets'][row['normalized_grid'][g]]['results'][alpha]

def plot(d):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'xtick.labelsize':8,'ytick.labelsize':8,
        'pdf.fonttype':42,'svg.fonttype':'none'})
    fig=plt.figure(figsize=(13,8.6))
    col={'zero':'#777777','flag':'#D55E00','joint':'#111111',25:'#56B4E9',50:'#009E73',75:'#0072B2',100:'#CC79A7'}
    rows=d['homogeneous']['1/10']['rows'];c=d['homogeneous']['1/10']['constants']
    levels=[float(c[k]) for k in ('D','E0','joint')]
    def heading(x,y,label,title):
        fig.text(x,y,label,fontsize=15,fontweight='bold');fig.text(x+.031,y,title,fontsize=13,fontweight='bold')
    def grid(ax):
        ax.grid(axis='y',lw=.6,alpha=.2);ax.set_axisbelow(True)
    heading(.061,.958,'a','Homogeneous comb at 90% coverage')
    heading(.56,.958,'b','Communication rate and exponent')
    gs=fig.add_gridspec(1,2,left=.079,right=.973,top=.837,bottom=.551,wspace=.23)
    a=fig.add_subplot(gs[0,0]);b=fig.add_subplot(gs[0,1]);grid(a);grid(b)
    handles=[]
    for mode,title,mark in [('zero','0 bits','x'),('flag','Typicality bit','^'),('joint','Joint','o'),
                            (25,'0.25 h','.'),(50,'0.50 h','.'),(75,'0.75 h','.'),(100,'1.00 h','.')]:
        vals=[(rows[w]['modes'][mode]['90'] if isinstance(mode,str) else choice(rows[w],mode,'90'))['minus_log_per_w'] for w in WIDTHS]
        ls='-' if isinstance(mode,str) else '--'
        a.plot(WIDTHS,vals,ls=ls,color=col[mode],marker=mark,ms=3.4,lw=1.25)
        handles.append(Line2D([],[],color=col[mode],marker=mark,ls=ls,label=title,ms=4))
    for y,txt in zip(levels,('D','E₀','2D')):
        a.axhline(y,ls=':',color='#555555',lw=.75,zorder=0)
        a.text(203,y+.022,txt,fontsize=8,ha='right',va='bottom',color='#444444')
    a.set(xlim=(0,205),xticks=[4,32,64,96,128,160,200],ylim=(1.15,3.8),xlabel='Rungs w',ylabel='−ln(risk) / w')
    fig.legend(handles=handles,bbox_to_anchor=(.066,.939),loc='upper left',ncol=4,frameon=False,columnspacing=1.0,fontsize=8.4)
    first=next(w for w in WIDTHS if rows[w]['modes']['joint']['90']['log10_risk']<-100)
    a.text(.025,.045,f'Joint risk < 10⁻¹⁰⁰ from w = {first} on this grid;  R₂₀₀ = 1.13 × 10⁻²⁹³',transform=a.transAxes,fontsize=8)
    h=float(c['H']);xx=np.linspace(.001,1.15,380)
    band=[envelope(PS[0],h*t) for t in xx]
    b.fill_between(xx,[z['lower'] for z in band],[z['upper'] for z in band],color='#56B4E9',alpha=.38)
    b.plot(xx,[z['lower'] for z in band],color='#0072B2',lw=.9)
    b.plot(xx,[z['upper'] for z in band],color='#0072B2',lw=.9)
    b.axvline(1,color='#666666',ls=':',lw=.8)
    hnd=[Patch(color='#56B4E9',alpha=.45,label='Proved bounds on optimum')]
    for w,color in [(16,'#E69F00'),(64,'#009E73'),(200,'#111111')]:
        idx=rows[w]['normalized_grid'];xs=sorted(idx)
        b.step(np.array(xs)/100,[choice(rows[w],x,'90')['minus_log_per_w'] for x in xs],where='post',lw=1.25,color=color)
        hnd.append(Line2D([],[],color=color,label=f'w = {w}'))
    b.scatter([0],[levels[0]],color='#111111',s=23,zorder=5);b.scatter([0],[levels[1]],edgecolor='#0072B2',facecolor='white',s=28,zorder=5)
    b.annotate('D',xy=(0,levels[0]),xytext=(.018,levels[0]+.07),fontsize=8)
    b.annotate('E₀ at 0⁺',xy=(0,levels[1]),xytext=(.05,levels[1]-.14),fontsize=8)
    b.set(xlim=(-.035,1.16),ylim=(1.15,3.8),xticks=[0,.25,.5,.75,1,1.15],xlabel='Available bits per rung / h',ylabel='−ln(risk) / w')
    fig.legend(handles=hnd,bbox_to_anchor=(.557,.939),loc='upper left',ncol=2,frameon=False,columnspacing=1.3,fontsize=8.4)
    fig.text(.076,.481,'a–b   p = 0.10; h = H₂(q). Finite rate curves use the best tested prefix split at each sampled budget. The shaded interval concerns the infinite-width optimum.',fontsize=8.4)
    heading(.061,.418,'c','One exceptionally reliable leaf')
    gs=fig.add_gridspec(1,2,left=.079,right=.973,top=.336,bottom=.11,wspace=.23)
    modes=[('zero','#777777','0 bits'),('one','#D55E00','1 bit'),('joint','#0072B2','Joint')]
    for i,(k,title) in enumerate([('fixed','Fixed background noise  p = 0.10'),('near_fair','Background noise  p = w / (2w + 1)')]):
        ax=fig.add_subplot(gs[0,i]);grid(ax)
        hr=d['heterogeneous'][k];ws=sorted(hr)
        for key,color,_ in modes:
            for alpha,ls in [('90','-'),('100','--')]:
                ax.plot(ws,[hr[w][key][alpha]['minus_log_per_w'] for w in ws],color=color,ls=ls,lw=1.2)
        if k=='near_fair':
            x=hr[200]
            ax.text(.30,.43,'At w = 200 and 90% coverage'+chr(10)+f"1 bit: {x['one']['90']['minus_log_per_w']:.6f}    Joint: {x['joint']['90']['minus_log_per_w']:.6f}",transform=ax.transAxes,fontsize=8)
        ax.set(title=title,xlim=(0,205),xticks=[4,32,64,96,128,160,200],xlabel='Rungs w',ylabel='−ln(risk) / w')
    handles=[Line2D([],[],color=color,label=title) for _,color,title in modes]
    handles.extend(Line2D([],[],color='#333333',ls=ls,label=lab) for ls,lab in [('-','90%'),('--','100%')])
    fig.legend(handles=handles,bbox_to_anchor=(.979,.446),loc='upper right',ncol=5,frameon=False,columnspacing=1.1,fontsize=8.5)
    fig.text(.076,.032,'c   Reliable-leaf odds are 9²ʷ⁺². At full coverage, the one-bit and joint risks coincide exactly in both backgrounds.',fontsize=8.4)
    for ext in ('pdf','svg'):fig.savefig(HERE/f'fig3_comb_exact_dp.{ext}',facecolor='white')
    plt.close(fig)

def publish(d):
    best=[]
    for p,obj in d['homogeneous'].items():
        for w,r in obj['rows'].items():
            for m,pair in r['modes'].items():
                for a,v in pair.items():best.append((F(v['rational']),v,p,w,m,a))
            for b,c in r['budgets'].items():
                for a,v in c['results'].items():best.append((F(v['rational']),v,p,w,'budget '+str(b),a))
    def as_dict(x):
        return dict(log10=x[1]['log10_risk'],risk=x[1]['risk'],scenario=x[2],w=x[3],mode=x[4],coverage=x[5])
    d['minima']={'homogeneous':as_dict(min(best,key=lambda x:(x[0],x[4]!='joint')))}
    for bg,group in d['heterogeneous'].items():
        for w,r in group.items():
            for m in ('zero','one','joint'):
                for a,v in r[m].items():best.append((F(v['rational']),v,bg,w,m,a))
    d['minima']['all']=as_dict(min(best,key=lambda x:(x[0],x[4]!='joint')))
    # Exact finite equality witness, independent of the optimized budget scan.
    w=200;p=PS[0]
    cutoff,thinning=evaluate(basic(w,p,'joint'))[1]
    bits,K,alphabet=prefix_spec(w,p)
    T=p.denominator**(2*w+1)
    core=prior(prefix(w,p)[:2*w+1],p)
    strict=sum(a+b for a,b in core if F(min(a,b),a+b)<cutoff)
    equal=sum(a+b for a,b in core if F(min(a,b),a+b)==cutoff)
    worst_escape_odds=9**(1+2*(w-K-1))
    assert cutoff==F(1,1+worst_escape_odds) and 10*strict<9*T<10*(strict+equal)
    full=evaluate(prior(prefix(w,p),p))[0]['90']
    assert str(full)==d['homogeneous']['1/10']['rows'][200]['modes']['joint']['90']['rational']
    d['finite_equality_witness']=dict(w=w,p='1/10',coverage='9/10',actual_bits=bits,
        K=K,alphabet=alphabet,threshold_risk=str(cutoff),max_escape_odds=str(worst_escape_odds),
        revealed_mass_strict=str(F(strict,T)),revealed_mass_including_ties=str(F(strict+equal,T)),
        exact_joint_risk=str(full),claim='sufficient bit count for this finite instance')
    d['grid_units']='normalized_grid and bounds keys are 100*rho/H, including 115 for 1.15; budget=floor(w*rho)'
    d['rate_family']='exact best risk over all affordable prefix lengths, raw or low-weight enumerative with escape; one literal typicality flag for nonempty suffix; zero also admissible'
    d['heterogeneous_parameters']='A1 odds 9^(2w+2), all other sites incl pivot p=1/10 or p=w/(2w+1); message U1'
    d['environment']['matplotlib']=matplotlib.__version__
    plot(d)
    from src.common import save
    save('comb_exact_dp.json', d)
