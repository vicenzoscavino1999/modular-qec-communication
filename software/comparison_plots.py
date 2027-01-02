"""Short-block and comparison panels for the article and the preprint."""
import gzip
import json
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


def constant_message(out):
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
