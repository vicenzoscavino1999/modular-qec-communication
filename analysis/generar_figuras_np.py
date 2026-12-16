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
                    (59,'Reads per module'),(79,r'Time ($\mu$s)'),(95,'Error (%)')]:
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
    from submission_evidence import extension_data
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
            'Nine bits, T = 3','Nine bits, n = 31','Suppression, n = T = 31']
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
    from duration_evidence import studies
    first, _, second, widths = studies()
    # The worked example in Fig. 1 counts inputs per side and actual transmitted bits.
    example = second[9,3][3,5]
    assert example['Q_per_side'] == ((9-1)//2*(5-1)+(3-1))*(3+1) == 72
    assert example['bits'] == (3-1)*(3+1)+1 == 9
    x = [n for n,t in first if t == 3]
    for key, label, style in [('old','Equal width',2),('new','Full local matching',1)]:
        vals = [first[n,3][1] for n in x]
        y,lo,hi = [100*np.array([a[key+'_'+k] for a in vals]) for k in
                   ('risk','wilson95_low','wilson95_high')]
        sweep.errorbar(x,y,yerr=[y-lo,hi-y],color=COL[style],marker=MARK[style],
                       ms=3.1,capsize=1.7,elinewidth=.75,label=label)
    sweep.set(xlabel='Code distance, n',ylabel='Logical error (%)',xticks=[5,9,15,21,31],ylim=(0,4.3),yticks=range(5))
    sweep.legend(loc='upper left',frameon=False,handlelength=.95,handletextpad=.35,borderpad=.08,fontsize=6.7)
    sweep.axhline(1,color='#626262',lw=.8,ls=(0,(4,3)),zorder=0)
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
    from duration_evidence import long_study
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
    import csv,io,zipfile
    from duration_evidence import SOFTWARE
    with zipfile.ZipFile(SOFTWARE) as z:
        table=csv.DictReader(io.StringIO(z.read('memory/1B_escalado/resultados_1B.csv').decode()))
        early=[r for r in table if r['rule']=='W+']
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
    # The paired changes in Fig. 3b are available without the raw acquisitions.
    source = HERE / 'quera_loss_contrasts.json'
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
    from submission_evidence import PACKET_LABELS, records
    atoms,soft,_=records()
    fig,axs=panels(['Willow, ten rounds','Harvard/QuEra, distance 5',
                    'Kunlun, one cycle','IBM, repetition chains'])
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
    for i,(key,label) in enumerate([('k4Z1','[[18,4,4]]'),('k6Z1','[[18,6,3]]')]):
        rows=other['kunlun'][key]['bell'];x=sorted(map(int,rows))
        series(axs[2],x,[rows[str(v)]['alpha']['90'] for v in x],i,label)
    axs[2].set(xlabel='Transmitted bits',ylabel='Word error (%)',xticks=[0,2,4,6,8,10,12])
    axs[2].annotate('',xy=(10,11),xytext=(8,11),arrowprops=dict(arrowstyle='->',color=COL[1],lw=1))
    axs[2].text(9,5.8,'+2 bits',color=COL[1],ha='center',fontsize=7.1)
    lengths=[3,5,7,9,11]
    for j,(k,i) in enumerate([('zero',5),('flag',1),('vote',2)]):
        series(axs[3],np.array(lengths)+.08*(j-1),[other['ibm']['configurations'][f'd{d}_r{d}_Z']['methods'][k]['alpha']['90'] for d in lengths],i,NAMES[k])
    axs[3].set(xticks=lengths,xlabel='Chain distance and rounds',ylabel='Chain error (%)')
    for j,ax in enumerate(axs):
        if j!=1:
            ax.margins(y=.12)
            ax.set_ylim(bottom=0)
        legend(ax,loc='upper center',bbox_to_anchor=(.5,-.29),ncol=(3,2,2,3)[j],
               handletextpad=.45,columnspacing=1.1)
    fig.get_layout_engine().set(hspace=.058)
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

def generate(out):
    out.mkdir(exist_ok=True,parents=True)
    for draw in (planar,erasures,comb,circuit,certified_circuit,hardware):
        draw(out)
    import subprocess
    import sys
    import tempfile
    import zipfile
    from duration_evidence import SOFTWARE
    with tempfile.TemporaryDirectory(dir=HERE) as work:
        with zipfile.ZipFile(SOFTWARE) as z:
            z.extractall(work)
        subprocess.run([sys.executable, '-B', str(Path(work)/'memory/figures/duration.py'),
                        str((out/'supp_duration.pdf').resolve())],check=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'figures')
    generate(parser.parse_args().output)
