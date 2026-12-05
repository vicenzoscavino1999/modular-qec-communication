"""Draw the Nature Physics vector figures from the six public numerical extracts."""
import argparse
import gzip
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get('PAPER3_RELEASE', HERE.parent/'reproduction'))/'data'
COL = ['#222222', '#0072B2', '#D55E00', '#009E73', '#CC79A7', '#757575', '#56B4E9']
MARK = ['o', 's', '^', 'D', 'v', 'P', 'x']
NAMES = {'global':'Global', 'bell':'Full strip', 'half':'Half strip', 'owner':'Single owner',
         'one':'One bit', 'zero':'Silence', 'r1.0':'Full strip', 'r0.5':'Half strip',
         'r0.25':'Quarter strip', 'rho25':'Quarter strip', 'rho50':'Half strip',
         'rho100':'Full strip', 'flag':'Flag', 'vote':'Vote', 'raw1':'Raw bit'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
                     'axes.labelsize':8,'legend.fontsize':6.7,'xtick.labelsize':7,
                     'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.6,'lines.linewidth':1.25,'pdf.fonttype':42})

def read(name):
    with gzip.open(DATA/(name+'.json.gz'),'rt',encoding='utf8') as src:
        return json.load(src)

def panels(titles):
    rows = len(titles)//2
    fig, axes = plt.subplots(rows,2,figsize=(7.05,2.42*rows),layout='constrained')
    for i,(ax,title) in enumerate(zip(axes.flat,titles)):
        ax.set_title(title,loc='left',pad=6)
        ax.text(-.16,1.035,'abcdef'[i],transform=ax.transAxes,fontweight='bold',fontsize=11)
        ax.grid(axis='y',color='#e0e0e0',lw=.5)
        ax.set_axisbelow(True)
    return fig, axes.flatten()

def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

def curve(ax,x,rows,key='risk',ci='wilson95',style=0,label=None,ls='-',log=False):
    y=np.array([r[key] for r in rows])
    lo,hi=np.array([r[ci] for r in rows]).T
    color=COL[style]
    ax.plot(x,np.where(y>0,y,np.nan) if log else y,ls=ls,color=color,
            marker=MARK[style],ms=2.7,label=label)
    ax.fill_between(x,np.maximum(lo,1e-8) if log else lo,hi,color=color,alpha=.13,lw=0,
                    where=y>0 if log else None)
    if log:
        z=y==0
        ax.scatter(np.array(x)[z],hi[z],marker='v',facecolors='none',edgecolors=color,s=20)
        ax.set_yscale('log')

def legend(ax,**opts):
    ax.legend(frameon=False,handlelength=1.6,**opts)

def planar(out):
    pts=read('planar_2d')['points']
    fig,axs=panels(['Full coverage, 5% bit noise','90% coverage, 5% bit noise',
                    'Full strip, full coverage','Half strip, full coverage'])
    for ax,alpha in zip(axs[:2],('100','90')):
        block=sorted((r for r in pts if r['p_code']==500),key=lambda r:r['n'])
        for i,k in enumerate(('global','r1.0','r0.5','r0.25')):
            curve(ax,[r['n'] for r in block],[r['methods'][k]['alpha'][alpha] for r in block],
                  style=i,label=NAMES[k],log=True)
        ax.set(xlabel='Patch side, n',ylabel='Logical risk');legend(ax,ncol=2)
    for ax,k in zip(axs[2:],('r1.0','r0.5')):
        for i,n in enumerate((9,17,25,33)):
            block=sorted((r for r in pts if r['n']==n and r['in_1B']),key=lambda r:r['p'])
            if block:
                curve(ax,[100*r['p'] for r in block],[r['methods'][k]['alpha']['100'] for r in block],
                      style=i,label=f'n = {n}')
        ax.set(xlabel='Bit-flip probability (%)',ylabel='Logical risk');legend(ax)
    save(fig,out,'fig1_area_law_2d_scale')

def erasures(out):
    pts=read('erasures_3L2')['points']
    fig,axs=panels(['Full strip, full coverage','Quarter strip, full coverage',
                    'Quarter strip, 90% coverage','Boundary and raw records'])
    for ax,k,alpha in zip(axs[:3],('global','rho25','rho25'),('100','100','90')):
        for i,n in enumerate((9,15,25,41,65)):
            data=sorted((r for r in pts if r['n']==n),key=lambda r:r['t'])
            curve(ax,[r['t'] for r in data],[r['methods'][k]['alpha'][alpha] for r in data],
                  'posterior_risk','posterior_risk_interval95',i,f'n = {n}')
        ax.axvline(.5,lw=.75,ls=':',color='#555555')
        ax.set(xlim=(.29,.601) if alpha=='90' else (.42,.56),ylim=(-.012,.515),
               xlabel='Erasure probability',ylabel='Logical risk');legend(ax,ncol=2)
    ax=axs[3];rows=sorted((r for r in pts if r['t_code']==300),key=lambda r:r['n'])
    for i,k in enumerate(('global','rho100','rho50','rho25')):
        ax.plot([r['n'] for r in rows],[r['methods'][k]['bits']['max'] for r in rows],
                color=COL[i],marker=MARK[i],ms=3,label=NAMES[k])
    ax.set(xlabel='Patch side, n',ylabel='Bits per block',yscale='log');legend(ax)
    save(fig,out,'fig2_erasures_3L2_scale')

def circuit(out):
    pts=read('circuit_2p1d')['points']
    fig,axs=panels(['Matched link and bulk noise','Link noise five times bulk noise',
                    'Classical payload','Serial decoding at 90% coverage'])
    for j,ax in enumerate(axs):
        mult=5 if j==1 else 1
        rows=sorted((r for r in pts if r['schedule']=='distance' and r['mult']==mult and
                     r['p_code']==5),key=lambda r:r['d'])
        x=[r['d'] for r in rows]
        for i,k in enumerate(('global','bell','half','owner')):
            if k not in rows[0]['methods']:
                continue
            vals=[r['methods'][k] for r in rows]
            if j<2:
                for alpha,ls in [('100','-'),('90','--')]:
                    curve(ax,x,[v['alpha'][alpha] for v in vals],style=i,
                          label=NAMES[k] if alpha=='100' else None,ls=ls,log=True)
            else:
                if j==2: y=[v['bits'] for v in vals]
                else:
                    times=[v['alpha']['90']['latency'] for v in vals]
                    y=[t['median_us'] for t in times]
                    ax.fill_between(x,y,[t['p95_us'] for t in times],color=COL[i],alpha=.10,lw=0)
                ax.plot(x,y,marker=MARK[i],ms=3,color=COL[i],label=NAMES[k])
        ax.set(xticks=x,xlabel='Code distance, d = T',
               ylabel=('Logical risk','Logical risk','Bits per block','Time per shot (µs)')[j],yscale='log')
        if j in (0,2):legend(ax,ncol=2)
    save(fig,out,'fig4_2p1d_stim_modular')

def comb(out):
    data=read('comb_exact_dp');group=data['homogeneous']['1/10'];rows=group['rows']
    fig,axs=panels(['Homogeneous noise, 90% coverage','Finite encoders at 90% coverage',
                    'Reliable leaf, fixed background','Reliable leaf, near-fair background'])
    x=sorted(map(int,rows))
    for i,k in enumerate(('zero','flag','joint')):
        axs[0].plot(x,[rows[str(w)]['modes'][k]['90']['minus_log_per_w'] for w in x],
                    color=COL[i],label=('Silence','Typicality bit','Joint')[i])
    legend(axs[0]);axs[0].set_xlabel('Rungs, w')
    from submission_evidence import extension_data
    _, reverse = extension_data()
    h = float(reverse['h'])
    ax = axs[1]
    by_budget = {r['b']: r for r in reverse['results'] if r['w'] == 200}
    budgets = sorted(by_budget)
    rates = np.array(budgets)/(200*h)
    for i,w in enumerate((16,64,200)):
        row = rows[str(w)]
        bs = sorted(set(row['normalized_grid'].values()))
        if w == 200:
            xs, ys = rates, [float(by_budget[b]['forward']['90']['exponent']) for b in budgets]
        else:
            xs = np.array(bs)/(w*h)
            ys = [row['budgets'][str(b)]['results']['90']['minus_log_per_w'] for b in bs]
        ax.step(xs, ys, where='post', color=COL[i], label=f'Forward, {w}')
    ax.step(rates,[float(by_budget[b]['reverse']['90']['exponent']) for b in budgets],
            where='post',color=COL[3],lw=1.6,label='Two rounds, 200')
    ax.plot(rates[1:],[float(by_budget[b]['upper_one_way_effective']) for b in budgets[1:]],
            ':',color=COL[5],label='One-way ceiling')
    ax.axvline(float(reverse['normalized_reverse_rate']), color='#777777',ls='--',lw=.7)
    ax.set(xlabel='Bits per rung / rung entropy', xlim=(-.025,1.16))
    fig.set_size_inches(7.05,5.5)
    legend(ax,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.24),fontsize=5.8,columnspacing=.8)
    for ax,group in zip(axs[2:],('fixed','near_fair')):
        rr=data['heterogeneous'][group];ws=sorted(map(int,rr))
        for i,k in enumerate(('zero','one','joint')):
            for a,ls in [('100','--'),('90','-')]:
                ax.plot(ws,[rr[str(w)][k][a]['minus_log_per_w'] for w in ws],ls,
                        color=COL[i],label=('Silence','One bit','Joint')[i] if a=='90' else None)
        ax.set_xlabel('Rungs, w');legend(ax,loc='center right',bbox_to_anchor=(1,.33))
    for ax in axs:ax.set_ylabel('−ln(risk) / w')
    save(fig,out,'fig3_comb_exact_dp')

def certified_circuit(out):
    from submission_evidence import extension_data
    from matplotlib.lines import Line2D
    circuit, _ = extension_data()
    fig, (risk, size) = panels(['Logical readout error', 'Classical record per block'])
    fig.set_size_inches(7.05,3.15)
    methods = ('Certified Strip','Global unit','Global DEM')
    n = np.array([3,5,7,9,11])
    for i, method in enumerate(methods):
        for j, link in enumerate(('depolarizing','XI')):
            rows = sorted((r for r in circuit['results'] if r['decoder']==method and
                           r['scenario']==link),key=lambda r:r['n'])
            x = n + (i-1)*.14 + (j-.5)*.055
            y = np.array([r['risk'] for r in rows])
            lo, hi = np.array([r['wilson95'] for r in rows]).T
            ok = y>0
            risk.plot(x,np.where(ok,y,np.nan),'-' if j==0 else '--',color=COL[i],lw=1)
            risk.errorbar(x[ok],y[ok],yerr=[y[ok]-lo[ok],hi[ok]-y[ok]],ls='none',
                          marker=MARK[i],color=COL[i],ms=3,capsize=1.6,lw=.75)
            risk.plot(x[~ok],hi[~ok],ls='none',marker='v',mfc='none',mec=COL[i],ms=5)
    handles = [Line2D([],[],ls='none',color=COL[i],marker=MARK[i],ms=3.2,label=m)
               for i,m in enumerate(methods)]
    handles += [Line2D([],[],color='#505050',ls=ls,label=label) for ls,label in
                [('-','Depolarizing'),('--','Control X')]]
    risk.legend(handles=handles,loc='upper left',bbox_to_anchor=(-.04,-.26),ncol=3,
                handlelength=1.1,columnspacing=.9,frameon=False,fontsize=6.5)
    risk.set(yscale='log',xlabel='Patch side, n = T',ylabel='Logical risk',xticks=n)
    cells = sorted((r for r in circuit['results'] if r['decoder']==methods[0] and
                    r['scenario']=='depolarizing'),key=lambda r:r['n'])
    for key,i,label in [('raw_alice_bits',0,'Raw record of A'),('packet_bits',1,'Strip packet')]:
        size.plot(n,[r[key] for r in cells],color=COL[i],marker=MARK[i],ms=3.2,label=label)
    for r in cells:
        size.annotate(f"{r['compression']:.2f}×",(r['n'],r['packet_bits']),
                      xytext=(0,-8),textcoords='offset points',ha='center',va='top',
                      color=COL[1],fontsize=6.7)
    size.set(yscale='log',ylim=(4,1250),xticks=n,xlim=(2.4,11.6),
             xlabel='Patch side, n = T',ylabel='Transmitted bits')
    legend(size,loc='upper left')
    save(fig,out,'extended_certified_circuit')

def willow_settings(data):
    result=[]
    for cell,row in data['cells'].items():
        device,basis,rounds=cell.split('/')
        d=int(device.split('_')[0][1:])
        result.append((d,basis,int(rounds[1:]),row))
    return sorted(result,key=lambda p:(p[0],p[2],p[1]!='Z'))

def dots(ax,x,values,i,label=None,marker=None):
    y=100*np.array([v['risk'] for v in values])
    lo,hi=100*np.array([v['ci95'] for v in values]).T
    ax.vlines(x,lo,hi,lw=1,color=COL[i])
    ax.plot(x,y,ls='none',ms=4,marker=marker or MARK[i],color=COL[i],label=label)
    ax.set_ylabel('Observed error (%)')

def hardware(out):
    cells=willow_settings(read('hardware_willow'));other=read('hardware_kunlun_ibm')
    ibm=other['ibm']['total']
    from submission_evidence import records
    atoms,soft,_=records()
    fig,axs=panels(['Willow, Z memory','Neutral atoms, X and Z memories',
                    'Kunlun, one Z cycle','IBM, Z repetition chains'])
    def series(ax,x,rows,i,label,ls='-'):
        y=np.array([100*r['risk'] for r in rows])
        lo,hi=100*np.array([r['ci95'] for r in rows]).T
        ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],color=COL[i],
                    marker=MARK[i],ms=3.5,ls=ls,capsize=2,label=label)
    zrows=[row for d,b,t,row in cells if b=='Z' and t==10]
    for i,(k,label) in enumerate([('global','Global'),('bell','Hard'),('half','Half'),
                                   ('one','1 bit'),('zero','0 bits')]):
        series(axs[0],[3,5,7],[r['methods'][k]['alpha']['90'] for r in zrows],i,label)
    series(axs[0],[5,7],[soft['cells'][k]['methods']['S2-sparse']['90'] for k in
                          ('d5_at_q4_7/Z/r10','d7_at_q6_7/Z/r10')],6,'S2-sparse')
    axs[0].set(xticks=[3,5,7],xlabel='Code distance',ylabel='Block error (%)')
    for i,name in enumerate(['Global bare','Global flagged','Frontier bare','Frontier flagged']):
        for j,base in enumerate('XZ'):
            x=np.array([0,1])+2.5*j+(i-1.5)*.045
            series(axs[1],x,[atoms['cells'][f'd{d}{base}']['methods'][name]['90'] for d in (3,5)],
                   i,name if j==0 else None,'--' if 'bare' in name else '-')
    axs[1].set(xticks=[0,1,2.5,3.5],xticklabels=['3X','5X','3Z','5Z'],xlabel='Distance and basis',ylabel='Block error (%)')
    for i,(key,label) in enumerate([('k4Z1','[[18,4,4]]'),('k6Z1','[[18,6,3]]')]):
        rows=other['kunlun'][key]['bell'];x=sorted(map(int,rows))
        series(axs[2],x,[rows[str(v)]['alpha']['90'] for v in x],i,label)
    axs[2].set(xlabel='Transmitted bits',ylabel='Word error (%)')
    lengths=[3,5,7,9,11]
    for i,k in enumerate(('zero','flag','vote')):
        series(axs[3],np.array(lengths)+.08*(i-1),[other['ibm']['configurations'][f'd{d}_r{d}_Z']['methods'][k]['alpha']['90'] for d in lengths],i,NAMES[k])
    axs[3].set(xticks=lengths,xlabel='Chain distance and rounds',ylabel='Chain error (%)')
    for ax in axs:
        ax.set_ylim(bottom=0)
        ax.margins(y=.12)
        legend(ax,loc='upper center',bbox_to_anchor=(.5,-.29),ncol=3 if ax is axs[0] else 2)
    save(fig,out,'fig5_hardware')

    fig,axs=panels(['Willow, 90% retained','Stim, 90% retained',
                    'Neutral atoms, global controls','Neutral atoms, distance suppression'])
    for i,name in enumerate(('Global','Hard','Conf1','Conf2','Conf4','S2-sparse','S2-full')):
        for ax,keys in ((axs[0],['d5_at_q4_7/X/r10','d5_at_q4_7/Z/r10','d7_at_q6_7/Z/r10']),
                        (axs[1],['stim','stim_p005'])):
            series(ax,np.arange(len(keys))+(i-3)*.06,[soft['cells'][k]['methods'][name]['90'] for k in keys],i,name,'none')
    axs[0].set(xticks=range(3),xticklabels=['5X','5Z','7Z'],xlabel='Distance and basis',ylabel='Block error (%)')
    axs[1].set(xticks=range(2),xticklabels=['0.003','0.005'],xlabel='Physical fault rate',ylabel='Block error (%)')
    for i,name in enumerate(('Global bare','Global flagged','Global BP+OSD flagged')):
        keys=['d3X','d5X','d3Z','d5Z']
        series(axs[2],np.arange(4)+.1*(i-1),[atoms['cells'][k]['methods'][name]['90'] for k in keys],i,name,'none')
    axs[2].set(xticks=range(4),xticklabels=['3X','5X','3Z','5Z'],xlabel='Distance and basis',ylabel='Block error (%)')
    for i,name in enumerate(('Frontier flagged','Half B flags','Vote B flags','Zero B flags')):
        vals=[atoms['suppression'][b][name]['90'] for b in 'XZ']
        lo,hi=np.array([atoms['suppression_ci95'][b][name]['90'] for b in 'XZ']).T
        axs[3].errorbar(np.arange(2)+.08*(i-1.5),vals,yerr=[vals-lo,hi-vals],marker=MARK[i],ls='none',color=COL[i],capsize=2,label=name)
    axs[3].axhline(1,color='.45',lw=.8,ls=':')
    axs[3].set(xticks=[0,1],xticklabels=['X','Z'],xlabel='Logical basis',ylabel='Per-round ratio\n(d=3 / d=5)')
    fig.get_layout_engine().set(wspace=.12)
    for ax in axs:
        legend(ax,loc='upper center',bbox_to_anchor=(.5,-.28),ncol=3 if ax in axs[:2] else 2)
    save(fig,out,'extended_soft_loss')

    ticks=[f'{d}{basis}/{t}' for d,basis,t,_ in cells]
    fig,axs=panels(['Willow, full coverage','Willow, 90% coverage','Transmitted bits','Full Bell compression',
                    'Latency at full coverage','Latency at 90% coverage'])
    for i,k in enumerate(('global','bell','half','owner','one','zero')):
        x=np.arange(7)+(i-2.5)*.105
        vals=[row['methods'][k] for *_,row in cells]
        for ax,a in zip(axs,('100','90')):
            dots(ax,x,[r['alpha'][a] for r in vals],i,NAMES[k])
            ax.set_yscale('symlog',linthresh=.03)
        axs[2].plot(x,[r['bits'] for r in vals],ls='none',marker=MARK[i],ms=3,color=COL[i],label=NAMES[k])
        if k=='bell':
            axs[3].bar(range(7),[r['compression'] for r in vals],color=COL[i],width=.55)
        for ax,a in zip(axs[4:],('100','90')):
            times=[r['alpha'][a]['latency'] for r in vals]
            ax.vlines(x,[v['median_us'] for v in times],[v['p95_us'] for v in times],lw=.8,color=COL[i])
            ax.plot(x,[v['median_us'] for v in times],ls='none',marker=MARK[i],ms=3,color=COL[i])
            ax.set(ylabel='Serial time per shot (µs)',yscale='log')
    for ax in axs:ax.set(xticks=range(7),xticklabels=ticks,xlabel='Distance and basis / rounds')
    axs[2].set_ylabel('Bits per shot');axs[3].set_ylabel('Global bits / Bell bits')
    legend(axs[2],ncol=2);save(fig,out,'fig5a_willow_virtual_bipartition')

    fig,axs=panels(['Kunlun [[18,4,4]]','Kunlun [[18,6,3]]','IBM pooled budget curve','IBM one-bit messages',
                    'Raw-to-message compression','Gain from retaining 90%'])
    for ax,code in zip(axs,(4,6)):
        for tag,r in other['kunlun'].items():
            if r['design']['k']!=code:continue
            i=('Z1','X1','Z2').index(tag[2:]);xs=sorted(map(int,r['bell']))
            for a,ls in [('100','-'),('90','--')]:
                vals=[r['bell'][str(x)]['alpha'][a] for x in xs]
                curve(ax,xs,vals,'risk','ci95',i,tag[2:] if a=='100' else None,ls)
                b=r['design']['b_seam'];ax.plot(b,r['bell'][str(b)]['alpha'][a]['risk'],
                                               marker='o',ms=4,color=COL[i])
        ax.set(xlabel='Bits per shot',ylabel='Logical word risk');legend(ax)
    entries=sorted(ibm['budget_curve'].values(),key=lambda r:r['actual_mean_bits'])
    for i,a in enumerate(('100','90')):
        curve(axs[2],[r['actual_mean_bits'] for r in entries],[r['alpha'][a] for r in entries],
              'risk','ci95',i,a+'% kept')
        dots(axs[3],np.arange(3)+.13*(i-.5),[ibm['methods'][k]['alpha'][a] for k in ('vote','flag','raw1')],i,a+'% kept')
    axs[2].set(xlabel='Mean bits per chain',ylabel='Chain risk')
    axs[3].set(xticks=range(3),xticklabels=['Vote','Flag','Raw bit'],xlabel='One-bit message')
    legend(axs[2]);legend(axs[3])
    willow=next(r for d,b,t,r in cells if (d,b,t)==(7,'Z',10))
    change=next(v for v in willow['paired_differences'] if v['name']=='postselection' and v['left'][0]=='bell')
    summary=[('Willow 7Z',willow['methods']['bell']['compression'],change['difference'],change['ci95'])]
    for key,r in other['kunlun'].items():
        design=r['design'];seam=design['b_seam'];v=r['bell'][str(seam)]['postselection']
        summary.append((key,len(design['wire_bell'])/seam,v['block'],v['ci95']))
    v=ibm['methods']['vote']['postselection']
    summary.append(('IBM vote',entries[-1]['actual_mean_bits'],v['block'],v['ci95']))
    for i,(name,ratio,gain,ci) in enumerate(summary):
        axs[4].plot(ratio,i,'o',color=COL[1],ms=4)
        axs[5].hlines(i,100*ci[0],100*ci[1],color=COL[2])
        axs[5].plot(100*gain,i,'o',color=COL[2],ms=4)
    for ax in axs[4:]:
        ax.set(yticks=range(len(summary)),yticklabels=[r[0] for r in summary])
        ax.invert_yaxis()
    axs[4].set(xlabel='Global bits / transmitted bits',xscale='log')
    major_ticks = [1, 2, 5, 10, 20]
    axs[4].set_xticks(major_ticks, labels=[str(tick) for tick in major_ticks])
    axs[4].xaxis.set_minor_formatter(NullFormatter())
    axs[5].set_xlabel('Risk reduction (percentage points)')
    save(fig,out,'fig5b_kunlun_ibm_virtual_bipartition')

def generate(out):
    out.mkdir(exist_ok=True,parents=True)
    for draw in (planar,erasures,comb,circuit,certified_circuit,hardware):
        draw(out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'figures')
    generate(parser.parse_args().output)
