"""Draw the article figures from the numerical extracts and paired calibration intervals."""
import argparse
import gzip
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE/'data'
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
    if name in ('fig5_hardware','extended_soft_loss','fig5b_kunlun_ibm_virtual_bipartition') and not include_archive:
        plt.close(fig)
        return
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

def curve(ax,x,rows,key='risk',ci='wilson95',style=0,label=None,ls='-',log=False,zero_dx=0):
    y=np.array([r[key] for r in rows])
    lo,hi=np.array([r[ci] for r in rows]).T
    color=COL[style]
    ax.plot(x,np.where(y>0,y,np.nan) if log else y,ls=ls,color=color,
            marker=MARK[style],ms=2.7,label=label)
    ax.fill_between(x,np.maximum(lo,1e-8) if log else lo,hi,color=color,alpha=.13,lw=0,
                    where=y>0 if log else None)
    if log:
        z=y==0
        from matplotlib.transforms import ScaledTranslation
        # Separate coincident upper limits in display points, leaving the data unchanged.
        offset=ScaledTranslation(zero_dx/72,0,ax.figure.dpi_scale_trans)
        ax.scatter(np.asarray(x)[z],hi[z],marker='v',facecolors='none',edgecolors=color,
                   s=19,transform=ax.transData+offset)
        ax.set_yscale('log')

def legend(ax,**opts):
    ax.legend(frameon=False,handlelength=1.6,**opts)

def planar(out):
    pts=read('planar_2d')['points']
    fig,axs=panels(['5% noise, all blocks','5% noise, 90% retained',
                    'Full strip, all blocks','Half strip, all blocks'])
    for ax,alpha in zip(axs[:2],('100','90')):
        block=sorted((r for r in pts if r['p_code']==500),key=lambda r:r['n'])
        for i,k in enumerate(('global','r1.0','r0.5','r0.25')):
            curve(ax,[r['n'] for r in block],[r['methods'][k]['alpha'][alpha] for r in block],
                  style=i,label=NAMES[k],log=True,zero_dx=(-5,5,0,0)[i])
        ax.set(xlabel='Patch side, n',ylabel='Logical risk')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',
               ncol=4,frameon=False,handlelength=1.6)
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
    fig,axs=panels(['Full strip, all blocks','Quarter strip, all blocks',
                    'Quarter strip, 90% retained','Maximum message length'])
    for ax,k,alpha in zip(axs[:3],('global','rho25','rho25'),('100','100','90')):
        for i,n in enumerate((9,15,25,41,65)):
            data=sorted((r for r in pts if r['n']==n),key=lambda r:r['t'])
            curve(ax,[r['t'] for r in data],[r['methods'][k]['alpha'][alpha] for r in data],
                  'posterior_risk','posterior_risk_interval95',i,f'n = {n}')
        ax.axvline(.5,lw=.75,ls=':',color='#555555')
        ax.set(xlim=(.29,.601) if alpha=='90' else (.42,.56),ylim=(-.012,.515),
               xlabel='Erasure probability',ylabel='Logical risk')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',
               ncol=5,frameon=False,handlelength=1.6,title='Patch size in panels a–c',title_fontsize=7.4)
    ax=axs[3];rows=sorted((r for r in pts if r['t_code']==300),key=lambda r:r['n'])
    for i,k in enumerate(('global','rho100','rho50','rho25')):
        ax.plot([r['n'] for r in rows],[r['methods'][k]['bits']['max'] for r in rows],
                color=COL[i],marker=MARK[i],ms=3,label=NAMES[k])
    ax.set(xlabel='Patch side, n',ylabel='Bits per block',yscale='log')
    legend(ax,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.26),columnspacing=1.25)
    save(fig,out,'fig2_erasures_3L2_scale')

def circuit(out):
    pts=read('circuit_2p1d')['points']
    fig,axs=panels(['0.5% link noise','2.5% link noise',
                    'Message length','Decoding time, 90% retained'])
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
                          label=('Single owner (a, c, d)' if k=='owner' else NAMES[k]) if alpha=='100' else None,
                          ls=ls,log=True)
            else:
                if j==2: y=[v['bits'] for v in vals]
                else:
                    times=[v['alpha']['90']['latency'] for v in vals]
                    y=[t['median_us'] for t in times]
                    ax.fill_between(x,y,[t['p95_us'] for t in times],color=COL[i],alpha=.10,lw=0)
                ax.plot(x,y,marker=MARK[i],ms=3,color=COL[i],label=NAMES[k])
        ax.set(xticks=x,xlabel='Code distance, d = T',
               ylabel=('Logical risk','Logical risk','Bits per block','Time per shot (µs)')[j],yscale='log')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',
               ncol=4,frameon=False,handlelength=1.6)
    save(fig,out,'fig4_2p1d_stim_modular')

def comb(out):
    data=read('comb_exact_dp');group=data['homogeneous']['1/10'];rows=group['rows']
    fig,axs=panels(['Uniform noise, 90% retained','Communication at 90% retention',
                    'Reliable leaf, fixed background','Reliable leaf, near-fair background'])
    x=sorted(map(int,rows))
    for i,k in enumerate(('zero','flag','joint')):
        axs[0].plot(x,[rows[str(w)]['modes'][k]['90']['minus_log_per_w'] for w in x],
                    color=COL[i],label=('Silence','Typicality bit','Joint')[i])
    legend(axs[0]);axs[0].set_xlabel('Rungs, w')
    from plot_inputs import extension_data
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
        ax.step(xs, ys, where='post', color=COL[i], label=f'One way, {w}')
    ax.step(rates,[float(by_budget[b]['reverse']['90']['exponent']) for b in budgets],
            where='post',color=COL[3],lw=1.6,label='Two rounds, 200')
    ax.plot(rates[1:],[float(by_budget[b]['upper_one_way_effective']) for b in budgets[1:]],
            ':',color=COL[5],label='One-way ceiling')
    ax.axvline(float(reverse['normalized_reverse_rate']), color='#777777',ls='--',lw=.7)
    ax.set(xlabel='Bits per rung / rung entropy', xlim=(-.025,1.16))
    fig.set_size_inches(7.05,5.5)
    legend(ax,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.24),fontsize=6.35,columnspacing=.78,handletextpad=.36)
    for ax,group in zip(axs[2:],('fixed','near_fair')):
        rr=data['heterogeneous'][group];ws=sorted(map(int,rr))
        for i,k in enumerate(('zero','one','joint')):
            for a,ls in [('100','-'),('90','--')]:
                ax.plot(ws,[rr[str(w)][k][a]['minus_log_per_w'] for w in ws],ls,
                        color=COL[i],label=('Silence','One bit','Joint')[i] if a=='100' else None,
                        zorder=4 if i==1 else 2,lw=.95 if i==1 else 1.45,
                        marker='s' if i==1 else None,markevery=24,ms=2.4)
        ax.set_xlabel('Rungs, w')
    legend(axs[2],loc='center right',bbox_to_anchor=(1,.33))
    for ax in axs:ax.set_ylabel('−ln(risk) / w')
    save(fig,out,'fig3_comb_exact_dp')


def compression_bars(ax, raw, bits):
    """Mean length for fitted arithmetic coding, fixed lengths for the two other reports."""
    d=json.loads((HERE/'interface/compression/results.json').read_bytes())['confirmation']
    assert d['blocks']==375424 and d['lossless_packets_checked']==3*d['blocks']
    avg=d['arithmetic']['payload']['sum']/d['blocks']
    assert round(avg,2)==485.75 and round(100*(1-bits/avg),2)==60.27
    assert all(avg<d[key]['payload']['mean'] for key in ['coordinates','combinatorial'])
    ax.grid(False)
    for y,x,title,colour in [(2,raw,'Raw inputs, fixed',COL[1]),(1,avg,'Lossless, mean','#00755E'),
                             (0,bits,'Contacts, fixed',COL[2])]:
        ax.barh(y,x,height=.25,color=colour)
        ax.text(32,y+.20,title,ha='left',va='bottom',fontsize=7.5)
        label=f'{x:,.2f}' if y==1 else f'{x:,}'
        ax.text(x+85,y,label,ha='left',va='center',color=colour,fontsize=7.55)
    ax.set(yticks=[],xlim=(0,4110),ylim=(-.41,2.77),xticks=[0,1000,2000,3000],
           xticklabels=['0','1,000','2,000','3,000'],xlabel='Payload (bits)')
    ax.tick_params(axis='x',labelsize=6.7)


def resource_panel(ax, study):
    """Smallest tested packet, then fewest detector inputs, at a common risk target."""
    ax.set(xlim=(0,100), ylim=(0,100))
    ax.set_axis_off()
    def label(x,y,s,ha='left',size=7.6,weight='normal'):
        ax.text(x,y,s,ha=ha,va='center',fontsize=size,fontweight=weight,color='#191919')
    label(.15,92,'f',size=11,weight='bold')
    label(6,92,'Resources at 1% risk, n = 31',size=9)
    label(99,92,'Bar lengths relative to equal width at each duration','right',7.5)
    for x,title in [(4,'Rounds'),(15.2,'Width rule'),(26.8,r'($W$, $L$)'),(40,'Bits sent'),
                    (59,'Queries per module'),(79,r'Time ($\mu$s)'),(95,'Error (%)')]:
        label(x,73,title,'center',7.6,'bold')
    for y in (64,34,4):
        ax.axhline(y,color='#a8a8a8',lw=.55)
    for t,y in [(3,49),(31,19)]:
        rows = study[31,t]
        selected=[]
        for equal in (True,False):
            feasible = [r for (l,w),r in rows.items() if (l==w)==equal and r['cp_hi']<=.01]
            selected.append(min(feasible,key=lambda r:(r['bits'],r['Q_per_side'])))
        base=selected[0]
        assert all(r['cp_lo']>.01 for (l,w),r in rows.items() if (l==w and r['bits']<base['bits']) or r['bits']<selected[1]['bits'])
        assert [(r['L'],r['W']) for r in selected] == {3:[(5,5),(3,5)],31:[(7,7),(6,8)]}[t]
        label(4,y,str(t),'center',8.3,'bold')
        for j,(r,method,color) in enumerate(zip(selected,['Equal width','Wider local strip'],[COL[2],COL[3]])):
            pos = y + (6.6 if j==0 else -6.6)
            label(9.1,pos,method,size=7.2)
            label(26.8,pos,f"({r['W']}, {r['L']})",'center')
            for x,key in [(31.6,'bits'),(50.6,'Q_per_side'),(70.6,'median_us')]:
                ax.barh(pos,10*r[key]/base[key],height=6.1,left=x,color=color,lw=0)
                val = f"{r[key]:#.2g}".rstrip(".") if key=='median_us' else f"{r[key]:,}"
                label(x+16.8,pos,val,'right')
            label(95,pos,f"{100*r['risk']:.2g}",'center')

def certified_circuit(out):
    from plot_inputs import extension_data
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy
    circuit, _ = extension_data()
    fig=plt.figure(figsize=(7.05,8.09))
    pair=fig.add_gridspec(1,2,left=.083,right=.978,bottom=.781,top=.957,wspace=.275)
    three=fig.add_gridspec(1,3,left=.083,right=.978,bottom=.457,top=.636,wspace=.39)
    risk,size=[fig.add_subplot(cell) for cell in pair]
    sweep,cost,budget=[fig.add_subplot(cell) for cell in three]
    axes=(risk,size,sweep,cost,budget)
    titles=['Logical errors, n = T','Message size',
            'Same decision, n = T = 31','Nine bits, n = 31','Suppression, n = T = 31']
    for ax,letter,title in zip(axes,'abcde',titles):
        ax.set_title(title,loc='left',pad=8,fontsize=8.3 if ax in axes[2:] else 9)
        ax.annotate(letter,(0,1),xycoords='axes fraction',xytext=(-33,8),textcoords='offset points',
                    fontweight='bold',fontsize=11,annotation_clip=False)
        ax.grid(axis='y',color='#e0e0e0',lw=.5)
        ax.set_axisbelow(True)
    methods = ('Certified Strip','Global unit','Global DEM')
    n = np.array([3,5,7,9,11])
    styles = (2,1,0)  # Full strip, global with unit weights, global with model weights
    for i, method in enumerate(methods):
        style=styles[i]
        for j, link in enumerate(('depolarizing','XI')):
            rows = sorted((r for r in circuit['results'] if r['decoder']==method and
                           r['scenario']==link),key=lambda r:r['n'])
            x = n + (i-1)*.27 + (j-.5)*.15
            y = np.array([r['risk'] for r in rows])
            lo, hi = np.array([r['wilson95'] for r in rows]).T
            ok = y>0
            risk.plot(x,np.where(ok,y,np.nan),'-' if j==0 else '--',color=COL[style],lw=1)
            risk.errorbar(x[ok],y[ok],yerr=[y[ok]-lo[ok],hi[ok]-y[ok]],ls='none',
                          marker=MARK[style],color=COL[style],ms=3,capsize=1.3,lw=.75)
            for distance,limit in zip(n[~ok],hi[~ok]):
                # Horizontal offsets in points keep zero-count limits clear of control-X bars.
                offset = {('Global DEM',9):-8, ('Global unit',11):-6, ('Global DEM',11):11}
                trans = offset_copy(risk.transData,fig=fig,x=offset[method,distance],units='points')
                risk.plot(distance,limit,ls='none',marker='v',mfc='none',mec=COL[style],
                          ms=4.15,transform=trans)
    handles = [Line2D([],[],ls='none',color=COL[i],marker=MARK[i],ms=3.8,label=m)
               for i,m in zip(styles,('Full strip','Global (unit)','Global (model)'))]
    risk.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.294),ncol=3,
                handlelength=.85,columnspacing=.95,handletextpad=.35,frameon=False,fontsize=6.8)
    risk.add_artist(risk.get_legend())
    risk.legend(handles=[Line2D([],[],color='#42484D',ls=ls,lw=1.1,label=label)
                         for ls,label in [('-','Depolarizing'),('--','Control X')]],
                loc='lower left',ncol=1,frameon=False,borderpad=.3,fontsize=6.6)
    risk.set(yscale='log',xlim=(2.13,12.11),xlabel='Code distance, n = T',ylabel='Logical risk',xticks=n)
    cells = sorted((r for r in circuit['results'] if r['decoder']==methods[0] and
                    r['scenario']=='depolarizing'),key=lambda r:r['n'])
    for key,i,label in [('raw_alice_bits',1,'Raw record'),('packet_bits',2,'Boundary message')]:
        size.plot(n,[r[key] for r in cells],color=COL[i],marker=MARK[i],ms=3.2,label=label)
    for r in (cells[0],cells[-1]):
        size.annotate(f"{r['compression']:.2f}×",(r['n'],r['packet_bits']),
                      xytext=(0,-8),textcoords='offset points',ha='center',va='top',
                      color=COL[2],fontsize=7.2)
    size.set(yscale='log',ylim=(3.05,1250),xticks=n,xlim=(2.4,11.6),
             xlabel='Code distance, n = T',ylabel='Bits per block')
    legend(size,loc='upper center',bbox_to_anchor=(.5,-.294),ncol=2,columnspacing=1.1,fontsize=6.8)
    from plot_inputs import studies
    first, _, second, widths = studies()
    # The worked example in Fig. 1 counts inputs per side and actual transmitted bits.
    example = second[9,3][3,5]
    assert example['Q_per_side'] == ((9-1)//2*(5-1)+(3-1))*(3+1) == 72
    assert example['bits'] == (3-1)*(3+1)+1 == 9
    mini,small=plt.subplots(figsize=(2.43,1.71))
    mini.subplots_adjust(left=.19,right=.965,bottom=.248,top=.982)
    small.grid(axis='y',color='#e0e0e0',lw=.45)
    small.set_axisbelow(True)
    x = [n for n,t in first if t == 3]
    assert x == [5,7,9,11,15,21,31]
    assert [(second[d,3][3,d]['Q_per_side'], first[d,3][1]['bits'])
            for d in (5,31)] == [(40,9),(1808,9)]
    for key, col, marker in [('old','#344653','^'),('new',COL[1],'s')]:
        vals = [first[n,3][1] for n in x]
        y,lo,hi = [100*np.array([a[key+'_'+k] for a in vals]) for k in
                   ('risk','wilson95_low','wilson95_high')]
        small.errorbar(x,y,yerr=[y-lo,hi-y],color=col,marker=marker,
                       ms=3.4,capsize=1.65,elinewidth=.75,lw=1.15)
    small.set(xlabel='Code distance, n',ylabel='Logical error (%)',xticks=[5,9,15,21,31],
              xlim=(3.8,32.3),ylim=(0,4.28),yticks=range(5))
    small.set_xlabel('Code distance, n',labelpad=1.6)
    small.set_ylabel('Logical error (%)',labelpad=1.8)
    small.tick_params(pad=2)
    small.axhline(1,color='#696969',lw=.8,ls=(0,(4,3)),zorder=1.65)
    small.text(6.05,3.38,'Three columns',color='#344653',ha='left',va='center',fontsize=7.75)
    small.text(30.8,1.51,'Full width',color=COL[1],ha='right',va='center',fontsize=7.75)
    assert np.isclose(y.min(),.74) and np.isclose(y.max(),.866)
    save(mini,out,'constant_message')
    # Same strip, graph representatives and tie rule in both implementations.
    raw=(15+1)*6*32
    contact=6*32+1
    row=second[31,31][7,7]
    assert raw==row['Q_per_side']==3072 and contact==row['bits']==193
    compression_bars(sweep,raw,contact)
    cost.axhline(1,color='#626262',lw=.8,ls=(0,(4,3)))
    for w in (3,4,5,6,7,8,9,31):
        r=second[31,3][3,w]
        ms=r['median_us']
        y,lo,hi=[100*r[v] for v in ('risk','cp_lo','cp_hi')]
        i={3:2,5:3,31:1}.get(w,5)
        cost.errorbar(ms,y,yerr=[[y-lo],[hi-y]],color=COL[i],marker=MARK[i],
                      ms=3.8 if i!=5 else 2.6,elinewidth=.8,capsize=1.6)
        labels={3:(2.48,3.72),5:(3.45,2.36),31:(10.20,2.38)}
        if w in labels:
            cost.annotate(f'W = {w}', (ms,hi if w!=3 else y),xytext=labels[w],
                          ha='center',va='center',fontsize=7.1,
                          arrowprops=dict(arrowstyle='-',lw=.55,color='#505050',shrinkB=2))
    cost.set(xscale='log',xlim=(.91,19),ylim=(0,4.3),yticks=range(5),
             xlabel=r'Time per block ($\mu$s)',ylabel='Logical error (%)')
    cost.set_xticks([1,2,4,8,16],['1','2','4','8','16'])
    cost.xaxis.set_minor_formatter(NullFormatter())
    # The 161-bit comparison in the Article comes from these two prespecified curves.
    assert [(second[31,31][6,w]['bits'],second[31,31][6,w]['errors']) for w in (6,11)]==[(161,1054),(161,340)]
    assert second[31,31][6,6]['cp_lo'] > .01 > second[31,31][6,11]['cp_hi']
    # The same eight tested messages for both decoders. A decreasing
    # transform reverses the lower and upper simultaneous risk limits.
    budget.set(xlim=(.62,8.6),ylim=(0,9.6),xticks=[1,2,4,6,8],yticks=range(0,10,2),
               xlabel=r'Bits per round, $b/T$',ylabel=r'$-\ln R$')
    budget.axhline(np.log(100),color='#626262',lw=.8,ls=(0,(4,3)))
    budget.text(8.43,np.log(100)-.32,'1% risk',ha='right',va='top',fontsize=6.5,color='#505050')
    for rule,label,style in [('F','Equal width',2),('+','Wider local strip',3)]:
        rows=widths.rule(second[31,31],rule)
        assert [r['L'] for r in rows]==list(range(2,10))
        assert all(r['N']==50000 and r['W']==r['L']+(5 if rule=='+' else 0) and
                   r['bits']==(r['L']-1)*32+1 and 0<r['cp_lo']<=r['risk']<=r['cp_hi']<1
                   for r in rows)
        assert all(a['errors']>b['errors'] for a,b in zip(rows,rows[1:]))
        x=np.array([r['bits'] for r in rows])/31
        lo,y,hi=-np.log([[r[k] for r in rows] for k in ('cp_hi','risk','cp_lo')])
        assert lo.min()>0 and hi.max()<budget.get_ylim()[1]
        if rule=='+':
            assert (rows[0]['errors'],rows[-1]['errors'])==(13699,21)
        budget.errorbar(x,y,yerr=[y-lo,hi-y],color=COL[style],marker=MARK[style],
                        ms=3.2,capsize=1.65,elinewidth=.8,label=label)
    # Six reported columns put the two curves on opposite sides of the target.
    x161 = second[31,31][6,6]["bits"]/31
    budget.plot([x161,x161],[2.25,-np.log(second[31,31][6,11]["risk"])],
                color='#666666',lw=.75,ls=':',zorder=1)
    budget.text(x161,1.4,'161 bits',ha='center',va='center',fontsize=6.6,color='#414141')
    budget.legend(loc='upper left',frameon=False,handlelength=.95,handletextpad=.35,borderpad=0,fontsize=6.7)
    resource_panel(fig.add_axes([.012,.222,.976,.17]),second)
    from plot_inputs import long_study
    rows,grid,_,_=long_study()
    # The out-of-sample risks and the packet series share the same n and W rule.
    g=fig.add_axes([.081,.055,.409,.112])
    h=fig.add_axes([.567,.055,.414,.112])
    for left,tag,title in [(.013,'g','Longer storage'),(.503,'h','Bits per round at 1% risk')]:
        fig.text(left,.199,tag,fontweight='bold',fontsize=11)
        fig.text(left+.066,.199,title,fontsize=8.5)
    g.set(xlim=(-.04,3.12),ylim=(-.47,1.57),xticks=[0,.5,1,1.5,2,2.5,3],xlabel='Logical error (%)')
    g.set_yticks([1,0],['96','128'])
    g.set_ylabel('Rounds',labelpad=1.2)
    g.set_xticklabels(['0','0.5','1','1.5','2','2.5','3'])
    g.set_axisbelow(True)
    g.grid(axis='x',lw=.45,color='#dedede')
    g.axvline(1,lw=.85,color='#535353',ls=(0,(4,3)))
    for l,color,mk in [(6,'#79599F','o'),(7,COL[1],'s'),(8,'#007C5C','D')]:
        for t,y in ((96,1),(128,0)):
            r=rows[t,l]
            x,lo,hi=[r[key]*100 for key in ('risk','lower','upper')]
            assert (hi<1 if l>=grid[t]['passing'] else lo>1)
            g.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=color,marker=mk,ms=3.9,
                       capsize=2,elinewidth=.9,label=f'L = {l}' if t==96 else None)
            dx={8:-6,7:8,6:0}[l]
            g.annotate(f"{r['bits']} bits",(x,y),xytext=(dx,5.8),textcoords='offset points',
                       fontsize=6.6,ha='center',color=color,
                       fontweight='bold' if l==grid[t]['passing'] else 'normal',
                       bbox=dict(boxstyle='square,pad=.06',fc='white',ec='none'))
    g.legend(loc='lower center',bbox_to_anchor=(.5,1.005),ncol=3,frameon=False,
             handletextpad=.33,columnspacing=1.6,borderpad=0,fontsize=7)
    # Read both the first qualifying packet and any shorter unresolved packet.
    # Equal spacing of sampled T is also used in Supplementary Fig. 1b,c.
    import csv
    with (HERE/'memory/duration/results.csv').open(encoding="utf8",newline="") as f:
        early=[r for r in csv.DictReader(f) if r['rule']=='W+']
    times=[1,3,4,6,8,12,16,24,31,96,128]
    packets=[]
    for t in times:
        limits=[(int(r['bits']),float(r['sim_lo']),float(r['sim_hi'])) for r in early if int(r['T'])==t]
        if t in grid:
            limits=[(r['bits'],r['lower'],r['upper']) for (u,_),r in rows.items() if u==t]
        assert sorted(b for b,_,_ in limits)==[(l-1)*(t+1)+1 for l in range(2,10)]
        packets.append((min(b for b,lo,hi in limits if lo<=.01),min(b for b,lo,hi in limits if hi<=.01)))
    assert [b for _,b in packets]==[5,9,16,29,37,53,69,126,161,583,904]
    assert {t:a for t,(a,b) in zip(times,packets) if a<b}=={4:11,6:22,24:101}
    h.set(xlim=(-.55,10.65),ylim=(0,8.25),yticks=[0,2,4,6,8],xlabel=r'Storage rounds, $T$')
    h.set_xticks(range(len(times)),[str(t) for t in times],fontsize=6.65)
    h.set_axisbelow(True)
    h.axvspan(8.5,10.65,color='#e7f2f6',lw=0,zorder=-2)
    h.grid(axis='y',lw=.45,color='#dedede')
    for label,color,marker,off in [(r'$b/T$','#007C5C','D',-.145),
                                    (r'$b/[T\ln(T+1)]$','#79599F','o',.145)]:
        for j,(t,(lo,hi)) in enumerate(zip(times,packets)):
            scale=t if off<0 else t*np.log1p(t)
            x=j+off
            h.plot(x,hi/scale,ls='none',color=color,marker=marker,ms=4.3,mec='white',mew=.4,
                   label=label if j==0 else None)
            if lo<hi:
                h.plot([x,x],[lo/scale,hi/scale],color=color,lw=.75,zorder=1)
                h.plot(x,lo/scale,ls='none',color=color,mfc='white',mew=.8,ms=3.25,marker=marker)
    h.legend(loc='lower center',bbox_to_anchor=(.5,.975),ncol=2,frameon=False,
             handlelength=1,handletextpad=.35,columnspacing=1.3,borderpad=0,fontsize=7.2)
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

def loss_changes():
    # The archived QuEra comparison uses paired changes without the raw acquisitions.
    source = DATA / 'quera_loss_contrasts.json'
    stats = json.loads(source.read_text(encoding='utf8'))
    assert stats['distance']==5 and stats['coverage']==.9
    values = np.array([[stats['rows'][basis][contrast]
                        for contrast in ('local_minus_bare','flags_minus_local')]
                       for basis in 'XZ'])
    np.testing.assert_allclose(values.round(2),
        [[[-2.24,-2.88,-1.63],[.11,-.11,.23]],[[-2.19,-3.,-1.28],[.06,-.24,.33]]])
    return values

def hardware(out):
    cells=willow_settings(read('hardware_willow'));other=read('hardware_kunlun_ibm')
    ibm=other['ibm']['total']
    from plot_inputs import PACKET_LABELS, records
    atoms,soft=records()
    fig,axs=panels(['Willow, ten rounds','Harvard/QuEra, distance 5',
                    'Willow, distance 7','Stim, distance 11'])
    def series(ax,x,rows,i,label,ls='-'):
        y=np.array([100*r['risk'] for r in rows])
        lo,hi=100*np.array([r['ci95'] for r in rows]).T
        ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],color=COL[i],
                    marker=MARK[i],ms=3.5,ls=ls,capsize=2,label=label)
    zrows=[row for d,b,t,row in cells if b=='Z' and t==10]
    for k,label,i in [('zero','Silence',5),('one','One bit',1),('global','Global',0),('bell','Contacts',2)]:
        series(axs[0],[3,5,7],[r['methods'][k]['alpha']['90'] for r in zrows],i,label)
    series(axs[0],[5,7],[soft['cells'][k]['methods']['S2-sparse']['90'] for k in
                          ('d5_at_q4_7/Z/r10','d7_at_q6_7/Z/r10')],3,'One alternative')
    axs[0].set(xticks=[3,5,7],xlabel='Code distance',ylabel='Block error (%)')
    changes=loss_changes()
    ax=axs[1]
    ax.axhline(0,color='#444C54',lw=.7,ls=(0,(4,2)))
    for idx,(basis,i) in enumerate([('X',1),('Z',2)]):
        y,lo,hi=changes[idx].T
        ax.errorbar(np.arange(2)+(.09 if idx else -.09),y,yerr=[y-lo,hi-y],
                    marker=MARK[i],ls='none',lw=1.2,capsize=3.1,color=COL[i],ms=4.3,label=basis+' memory')
    ax.set(xlim=(-.45,1.45),ylim=(-3.35,.75),xticks=[0,1],yticks=[-3,-2,-1,0],
           xticklabels=['Use losses locally\n24 bits','Also send flags\n48 bits'],
           ylabel='Change in error (pp)')
    for i,ax in enumerate(axs[:2]):
        if i==0:
            ax.margins(y=.12)
            ax.set_ylim(bottom=0)
        legend(ax,loc='upper center',bbox_to_anchor=(.5,-.29),ncol=(3,2)[i],
               handletextpad=.45,columnspacing=1.1)
    # Paired contrasts in the held-out blocks. Negative differences reduce error.
    tests=json.loads((HERE/'matched/intervals.json').read_text(encoding='utf8'))
    for ax,key,bits,ylim,ticks in (
        (axs[2],'willow',(100,111),(-1.84,.35),[-1.5,-1,-.5,0]),
        (axs[3],'stim',(176,188),(-.083,.031),[-.06,-.04,-.02,0,.02])):
        rows=tests['cells'][key]['primary_and_controls']
        ax.axhline(0,color='#444C54',lw=.7,ls=(0,(4,2)))
        for x,method,col in [(0,'CalAB minus Hard',1),(1,'S2-sparse minus CalAB',3)]:
            row=rows[method]
            y=100*row['difference']
            lo,hi=100*np.asarray(row['ci95'])
            ax.errorbar(x,y,yerr=[[y-lo],[hi-y]],marker=MARK[col],ms=5,ls='none',
                        color=COL[col],lw=1.3,capsize=3)
            ax.annotate(f'{y:+.3f}'.replace('-','−'),(x,y),xytext=(10, -8 if x == 0 else 0),
                        textcoords='offset points',va='center',fontsize=7.4)
        ax.set(xlim=(-.4,1.65),ylim=ylim,yticks=ticks,xticks=[0,1],
               xticklabels=[f'Add calibrated score\n{bits[0]} to {bits[1]} bits',
                            f'Replace score with\none alternative, {bits[1]} bits'],
               ylabel='Change in error (pp)')
    fig.get_layout_engine().set(hspace=.064)
    save(fig,out,'fig5_hardware')

    fig,axs=panels(['Willow, 90% retained','Stim, 90% retained',
                    'Neutral atoms, global decoding','Neutral atoms, distance scaling'])
    styles=(0,2,1,5,4,3,6)
    for i,(name,label) in enumerate(PACKET_LABELS.items()):
        for ax,keys in ((axs[0],['d5_at_q4_7/X/r10','d5_at_q4_7/Z/r10','d7_at_q6_7/Z/r10']),
                        (axs[1],['stim','stim_p005'])):
            series(ax,np.arange(len(keys))+(i-3)*.075,[soft['cells'][k]['methods'][name]['90'] for k in keys],styles[i],label,'none')
    axs[0].set(xticks=range(3),xticklabels=['5X','5Z','7Z'],xlabel='Distance and basis',ylabel='Block error (%)')
    axs[1].set(xticks=range(2),xticklabels=['0.3','0.5'],xlabel='Physical fault rate (%)',ylabel='Block error (%)')
    for i,name in enumerate(('Global bare','Global flagged','Global BP+OSD flagged')):
        keys=['d3X','d5X','d3Z','d5Z']
        series(axs[2],np.arange(4)+.1*(i-1),[atoms['cells'][k]['methods'][name]['90'] for k in keys],
               i,('Ignore loss','Use loss','BP+OSD with loss')[i],'none')
    axs[2].set(xticks=range(4),xticklabels=['3X','5X','3Z','5Z'],xlabel='Distance and basis',ylabel='Block error (%)')
    for i,name in enumerate(('Frontier flagged','Half B flags','Vote B flags','Zero B flags')):
        vals=[atoms['suppression'][b][name]['90'] for b in 'XZ']
        lo,hi=np.array([atoms['suppression_ci95'][b][name]['90'] for b in 'XZ']).T
        axs[3].errorbar(np.arange(2)+.08*(i-1.5),vals,yerr=[vals-lo,hi-vals],marker=MARK[i],ls='none',color=COL[i],capsize=2,
                        label=('Full strip','Half strip','Vote','Silence')[i])
    axs[3].axhline(1,color='.45',lw=.8,ls=':')
    axs[3].set(xticks=[0,1],xticklabels=['X','Z'],xlabel='Logical basis',ylabel='Per-round ratio\n(d=3 / d=5)')
    fig.get_layout_engine().set(wspace=.12)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',
               ncol=4,frameon=False,handlelength=1.2,handletextpad=.5,columnspacing=1.6)
    for ax in axs[2:]:
        legend(ax,loc='upper center',bbox_to_anchor=(.5,-.27),ncol=2,columnspacing=1.1,handletextpad=.4)
    save(fig,out,'extended_soft_loss')

    ticks=[f'{d}{basis}/{t}' for d,basis,t,_ in cells]
    fig,axs=panels(['Error, all blocks','Error, 90% retained','Message length','Full-strip compression',
                    'Time, all blocks','Time, 90% retained'])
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
    for ax in axs:
        ax.set(xticks=range(7),xticklabels=ticks)
    for ax in axs[:2]:
        ax.set(ylim=(-.005,50))
        ax.set_yticks([0,.03,.1,1,10,30],labels=['0','0.03','0.1','1','10','30'])
        ax.yaxis.set_minor_formatter(NullFormatter())
    for ax,values in zip(axs[4:],[[20,40,80,160],[60,100,200,400]]):
        ax.set(xlabel='Distance and basis / rounds',ylabel='Time per shot (µs)')
        ax.set_yticks(values,labels=list(map(str,values)))
        ax.yaxis.set_minor_formatter(NullFormatter())
    axs[2].set_ylabel('Bits per shot');axs[3].set_ylabel('Global bits / full-strip bits')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='outside upper center',ncol=6,frameon=False,
               handlelength=1.1,handletextpad=.32,columnspacing=1.4)
    save(fig,out,'fig5a_willow_virtual_bipartition')

    fig,axs=panels(['Kunlun [[18,4,4]]','Kunlun [[18,6,3]]','IBM, pooled chains','IBM, one-bit messages',
                    'Compression','Error reduction at 90% retention'])
    def as_percent(row):
        return {'risk':100*row['risk'],'ci95':100*np.asarray(row['ci95'])}
    for ax,code in zip(axs,(4,6)):
        for tag,r in other['kunlun'].items():
            if r['design']['k']!=code:continue
            i=('Z1','X1','Z2').index(tag[2:]);xs=sorted(map(int,r['bell']))
            for a,ls in [('100','-'),('90','--')]:
                vals=[r['bell'][str(x)]['alpha'][a] for x in xs]
                curve(ax,xs,[as_percent(v) for v in vals],'risk','ci95',i,tag[2:] if a=='100' else None,ls)
                b=r['design']['b_seam'];ax.plot(b,100*r['bell'][str(b)]['alpha'][a]['risk'],
                                               marker='o',ms=6.2,mfc='none',mec=COL[i],mew=.8)
        ax.set(xlabel='Bits per shot',ylabel='Word error (%)',xticks=range(0,19,3) if code==4 else range(0,11,2))
        legend(ax,loc='upper right')
    entries=sorted(ibm['budget_curve'].values(),key=lambda r:r['actual_mean_bits'])
    for i,a in enumerate(('100','90')):
        curve(axs[2],[r['actual_mean_bits'] for r in entries],[as_percent(r['alpha'][a]) for r in entries],
              'risk','ci95',i,a+'% kept')
        dots(axs[3],np.arange(3)+.13*(i-.5),[ibm['methods'][k]['alpha'][a] for k in ('vote','flag','raw1')],i,a+'% kept')
    axs[2].set(xlabel='Mean bits per chain',ylabel='Chain error (%)')
    axs[3].set(xticks=range(3),xticklabels=['Vote','Flag','Raw bit'],xlabel='Message content',ylabel='Chain error (%)')
    legend(axs[2]);legend(axs[3])
    willow=next(r for d,b,t,r in cells if (d,b,t)==(7,'Z',10))
    change=next(v for v in willow['paired_differences'] if v['name']=='postselection' and v['left'][0]=='bell')
    summary=[('Willow 7Z',willow['methods']['bell']['compression'],change['difference'],change['ci95'])]
    for key,r in other['kunlun'].items():
        design=r['design'];seam=design['b_seam'];v=r['bell'][str(seam)]['postselection']
        summary.append((f'k={key[1]}, {key[2:]}',len(design['wire_bell'])/seam,v['block'],v['ci95']))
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
    axs[5].set_xlabel('Reduction (percentage points)')
    save(fig,out,'fig5b_kunlun_ibm_virtual_bipartition')

def timing(out):
    import csv
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter
    def table(name):
        with (HERE/'readout'/'tables'/(name+'.csv')).open(encoding='utf8') as f:
            return list(csv.DictReader(f))
    cir=table('circuit')
    real=[x for x in table('willow') if int(x['T'])>10 and int(x['h']) in (4,5,6)]
    def rows(b,h):
        return sorted((r for r in real if r['basis']==b and int(r['h'])==h),key=lambda u:int(u['T']))
    assert len(real)==78 and all(int(a['N'])==50000 for a in real)
    assert [sum(int(r['changed']) for r in real if int(r['h'])==h) for h in (4,5,6)]==[647,226,111]
    assert [sum(r['status']=='supported' for r in rows(b,h)) for h in (4,5,6) for b in 'XZ']==[13,5,13,13,13,13]
    with (HERE/'willow_series.csv').open(encoding='utf8') as f:
        tab={(x['basis'],x['T'],x['h']):x for x in csv.DictReader(f)}
    for r in real:
        u=tab[r['basis'],r['T'],r['h']]
        assert r['changed']==u['changed'] and r['late']==u['late_bits'] and r['full']==u['total_bits']
        assert np.allclose([float(u[k+'_pct']) for k in ('lo99','hi99')],
                           [100*float(r[k+'_joint']) for k in ('lo99','hi99')])
    navy,orange,green,black='#0072B2','#BD5000','#007961','#203340'
    fig,axs=plt.subplots(2,2,figsize=(7.1,4.98))
    fig.subplots_adjust(left=.096,right=.984,top=.937,bottom=.157,wspace=.325,hspace=.60)
    a,b,c,d=axs.flat
    for ax,letter,title in zip(axs.flat,'abcd',('Willow, distance 7, h = 4','Circuit simulation, T = n',
                                                'Willow, X memory','Willow, Z memory')):
        ax.set_title(title,loc='left',pad=7,fontsize=9.1)
        ax.annotate(letter,(0,1),xycoords='axes fraction',xytext=(-38,7),textcoords='offset points',
                    fontweight='bold',fontsize=11,annotation_clip=False)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#dce1e4',lw=.55)
    t=np.array([int(u['T']) for u in rows('X',4)])
    for ax in (a,c,d):
        ax.set(xlabel='Storage rounds, T',xticks=[13,50,90,130,170,210,250],xlim=(2,262))
    for ax in (a,b):
        ax.set(yscale='log',ylabel='Bits per block')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:,.0f}'))
    a.set(ylim=(18,4600),yticks=[30,100,300,1000,3000])
    vals=np.array([int(z['full']) for z in rows('X',4)])
    assert (vals==10*t).all()
    a.plot(t,vals,'o-',color=black,ms=3.1,lw=1.4)
    a.text(113,2250,'Total   10T',color=black,fontsize=8,ha='center')
    for basis,color,k,loc in [('X',navy,37,57),('Z',orange,34,21.5)]:
        v=[int(u['late']) for u in rows(basis,4)]
        assert set(v)=={k}
        a.plot(t,v,color=color,ls='-' if basis=='X' else '--',lw=1.25)
        a.text(134,loc,f'Late in {basis}   {k}',color=color,ha='center',fontsize=7.8)
    n=np.array([int(q['n']) for q in cir])
    assert n.tolist()==list(range(3,32,2))
    for key,label,color,sym,ls,last in [('total','Total',black,'o','-',961),
              ('raw_late','Late, raw plane',navy,'s','--',480),('late','Late, contacts',orange,'^','-',31)]:
        y=[int(r[key]) for r in cir]
        assert y[-1]==last
        b.plot(n,y,marker=sym,color=color,label=label,ls=ls,ms=3.1,lw=1.15)
        b.text(32,y[-1],f'{last}',color=color,fontsize=7.3,va='center')
    b.set(xlim=(2,36.5),ylim=(2,2000),yticks=[3,10,30,100,300,1000],xticks=[3,7,11,15,19,23,27,31],
          xlabel='Code distance, n')
    b.legend(loc='upper left',borderpad=.1,frameon=False,handlelength=1.5,fontsize=7.3)
    for ax,basis in [(c,'X'),(d,'Z')]:
        ax.set(ylim=(-.005,.165),yticks=[0,.05,.10,.15],ylabel='Changed decisions (%)')
        ax.axhline(.1,ls=(0,(4,3)),lw=.85,color='#46545b')
        for j,(h,col,sym) in enumerate([(4,navy,'o'),(5,orange,'s'),(6,green,'^')]):
            data=rows(basis,h)
            y,lo,hi=[100*np.array([float(r[k]) for r in data]) for k in ('share','lo99_joint','hi99_joint')]
            assert hi.max()<.165
            ax.errorbar(t+(j-1)*4.4,y,yerr=[y-lo,hi-y],fmt=sym,ms=3.1,ls='none',
                        capsize=1.15,elinewidth=.7,mew=.65,color=col,mfc=col if j==0 else 'white',
                        label=f'h = {h}'+(' (preselected)' if h==4 else ' (exploratory)'))
    handles,labels=d.get_legend_handles_labels()
    handles.append(Line2D([],[],color='#46545b',ls='--',lw=.85))
    fig.legend(handles,labels+['0.10% criterion'],loc='lower center',bbox_to_anchor=(.533,.012),
               ncol=4,frameon=False,columnspacing=1.55,fontsize=7.55,handlelength=1.4,handletextpad=.5)
    save(fig,out,'timing_windows')

include_archive = False

def interface_figure(out):
    """One fixed matrix, a CPU replay of the frame decision and a separate quantum output."""
    from interface.fixed.results import decisions,delivery
    times=delivery('optimized',decisions(),False)
    z=json.loads((HERE/'interface/fixed/grid.json').read_bytes())['claimed']
    xz=json.loads((HERE/'interface/fixed/certificate.json').read_bytes())
    assert z==7243022774 and xz['infidelity_per_trillion']['tightened_X_only']==8325723893
    ink,grey,blue,orange,teal='#22303A','#50616E','#0072B2','#BC4E00','#00755E'
    fig=plt.figure(figsize=(7.05,6.1))
    ax=fig.add_axes([0,0,1,1],xlim=(0,508),ylim=(0,439))
    ax.axis('off')
    def txt(x,y,s,c=ink,sz=8,ha='left',w='normal',**kw):
        ax.text(x,y,s,color=c,fontsize=sz,ha=ha,va='center',fontweight=w,**kw)
    def head(letter,y,s):
        txt(3,y,letter,sz=11,w='bold')
        txt(27,y,s,sz=9,w='bold')
    def line(x,y,x1,y1,c='#B6C4C9',lw=.65,**kw):
        ax.plot([x,x1],[y,y1],color=c,lw=lw,solid_capstyle='butt',**kw)
    def rect(x,y,w,h,col):
        ax.add_patch(Rectangle((x,y),w,h,fc=col,ec='none'))
    def arrow(x,y,u,v,c=ink):
        ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=7,lw=.9,color=c,shrinkA=0,shrinkB=0))
    head('a',429,'Pairing contacts at the seam')
    txt(503,429,r'$n=T=31$    ·    15,072 queries per module',grey,8,'right')
    # All 30 columns. Each vertical pair of vertices maps to exactly one bit.
    left,dx=49,7.75
    for j,n,label,fc,c in [(0,9,'Into frame','#FBECDF',orange),(9,12,'Paired in time','#E7F3FA',blue),(21,9,'Omitted','#F0F2F3',grey)]:
        rect(left+j*dx,311,n*dx,90,fc)
        txt(left+(j+n/2)*dx,409,label,c,7.6,'center','bold')
    for j in [9,21]:line(left+j*dx,311,left+j*dx,401,'#FFFFFF',1.5)
    xx=left+(np.arange(9,21)+.5)*dx
    for r in range(16):
        y=397.3-5.5*r
        ax.vlines(xx,y-1.95,y,color=blue,lw=.62)
        for yy in (y-1.95,y):
            ax.scatter(xx,np.full(len(xx),yy),s=2.5,color=blue,lw=0,zorder=3)
        if r in (0,4,8,12,15):
            txt(44,y-1,r'{}–{}'.format(2*r,2*r+1),grey,6.9,'right')
    txt(8,356,'Planes',ink,7.7,'center',rotation=90)
    for j in [1,9,10,21,22,30]:
        shift= -2.2 if j in [9,21] else (2.2 if j in [10,22] else 0)
        txt(left+(j-.5)*dx+shift,304,str(j),grey,7,'center')
    txt(left+15*dx,300,'Seam column',ink,7.6,'center')
    # Teach the pairing with a single expanded example.
    for yy,ss in [(397,r'$a_A(x,2r)$'),(380,r'$a_A(x,2r+1)$')]:
        txt(302,yy,ss,blue,8.9)
        line(364,yy,374,yy,blue,.8)
        line(374,yy,383,388.5,blue,.8)
    ax.add_patch(Circle((389,388.5),6.6,ec=blue,fc='white',lw=.8))
    txt(389,388.5,r'$\oplus$',blue,9.7,'center')
    arrow(396,388.5,411,388.5,blue)
    txt(415,388.5,r'$m_A(x,r)$',blue,9)
    txt(302,360,'12 columns × 16 pairs',ink,8.1)
    txt(302,344,'192 contact parities',blue,8.4,w='bold')
    txt(302,328,r'+ 1 frame contribution $g_A$',orange,8.4,w='bold')
    line(302,318,494,318)
    txt(302,306,'193 bits from A to B',ink,9,w='bold')
    line(3,289,504,289)
    head('b',276,'Classical decisions available within 31 μs')
    txt(503,276,'CPU replay    ·    1 Gbit/s    ·    232 bits on the link',grey,7.6,'right')
    chart=fig.add_axes([53/508,158/439,444/508,87/439])
    idx=np.arange(72)
    for j in range(1,12,2):
        chart.axvspan(6*j-.5,6*j+5.5,fc='#F1F5F7',ec='none')
    for y in (98.75,99.25,99.5,99.75,100):
        chart.axhline(y,lw=.45,c='#CFD9DE')
    chart.axhline(99,c=ink,lw=.86,ls=(0,(3,2)),zorder=1)
    chart.vlines(idx,times[:,1],times[:,0],color='#8B9AA3',lw=.53,zorder=2)
    chart.plot(idx,times[:,0],'o',ms=3.4,mec='white',mew=.36,color=blue,label='When ready (72/72 series)')
    chart.plot(idx,times[:,1],'^',ms=3.15,color=orange,mec=orange,mew=.73,mfc='white',label='In block order (69/72)')
    chart.plot([],[],c=ink,lw=.86,ls=(0,(3,2)),label='99% target')
    chart.set(xlim=(-.5,71.5),ylim=(98.68,100.06),ylabel='On time (%)')
    chart.set_xticks(6*np.arange(12)+2.5,np.arange(1,13))
    chart.set_yticks([98.75,99,99.25,99.50,99.75,100],['98.75','99','99.25','99.50','99.75','100'])
    chart.tick_params(length=2.25,width=.63,pad=2,labelsize=7.1)
    chart.yaxis.set_label_coords(-.089,.5)
    chart.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.025),borderaxespad=0,
                 borderpad=.2,columnspacing=2.6,handletextpad=.6,handlelength=1.9,fontsize=7.55,frameon=False)
    txt(275,134,'Block set (six replays of 12,000 blocks each)',ink,7.9,'center')
    line(3,122,504,122)
    head('c',109,'Classical and quantum outputs')
    txt(503,109,'Analytical guarantees at full coverage',grey,7.8,'right')
    # Two output tasks with independent choices of input and readout.
    for x,s in [(5,'Input'),(113,'Message from A'),(253,'Action at B'),(406,'Guarantee')]:
        txt(x,89,s,grey,7.5,w='bold')
    for y,fc,c,lab,m,action,metric,bound in [
        (62,'#EDF5FA',blue,'Hidden bit',r'$(m_A,\ g_A)$','Measure in Z','Frame error',r'$R_Z<0.725\%$'),
        (22,'#E8F5F1',teal,'Encoded qubit',r'$(m_A,\ g_A\oplus l_A)$','Keep the qubits','Infidelity',r'$1-F_e<0.833\%$')]:
        rect(3,y-17,501,34,fc)
        txt(10,y+5,lab,c,8,'left','bold')
        txt(10,y-6,'A measures in Z',ink,7.4)
        txt(113,y,m,ink,9.4)
        arrow(212,y,239,y,c)
        txt(253,y+5,action,ink,8,'left','bold')
        txt(253,y-6,'Estimate the frame' if y==62 else 'Ideal local recovery',ink,7.6)
        txt(406,y+5,metric,c,7.5)
        txt(406,y-6,bound,c,8.6)
    save(fig,out,'interface_193')

def generate(out, archive=False):
    import subprocess
    import sys
    global include_archive
    include_archive = archive
    out=out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    if archive:
        for draw in (planar,erasures,comb):
            draw(out)
    for draw in (circuit,certified_circuit,hardware,timing,interface_figure):
        draw(out)
    for script,name in [('memory/figures/duration.py','supp_duration.pdf'),
                        ('readout/plot.py','supp_readout.pdf')]:
        subprocess.run([sys.executable,'-B',str(HERE/script),str(out/name)],check=True)
    if archive:
        subprocess.run([sys.executable,'-B',str(HERE/'interface/plot.py'),'--output',str(out)],check=True)
    print("PASS",15 if archive else 8,"numerical plots in",out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'figures')
    parser.add_argument('--archive',action='store_true',help='Also draw the seven additional comparisons in the integral preprint')
    args=parser.parse_args()
    generate(args.output,args.archive)
