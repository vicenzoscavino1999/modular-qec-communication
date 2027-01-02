"""Generate the numerical figures from the bundled records."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMPRESSION = HERE/'interface/compression/results.json'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.patches import Rectangle, FancyArrowPatch, Circle
import numpy as np

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.titlesize':9,
                     'axes.labelsize':8,'legend.fontsize':6.7,'xtick.labelsize':7,
                     'ytick.labelsize':7,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.linewidth':.6,'lines.linewidth':1.25,'pdf.fonttype':42})

def save(fig,out,name):
    fig.savefig(out/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

# Size text in points at the source width of 508 pt. Both figures are set
# to the same width in the article and Supplementary Information.
INK = '#22303A'
MUTED = '#50616E'
BLUE, ORANGE, TEAL, PURPLE = '#0072B2', '#BF5000', '#00755E', '#79599F'
PALETTE = [INK, BLUE, ORANGE, TEAL, '#CC79A7', '#777F85', '#56B4E9']
MARK = ['o', 's', '^', 'D', 'v', 'P', 'x']
PLOT_STYLE = {'font.family':'DejaVu Sans', 'font.size':9, 'text.color':INK,
              'axes.labelcolor':INK, 'axes.edgecolor':INK, 'axes.labelsize':9,
              'axes.spines.top':False, 'axes.spines.right':False, 'axes.linewidth':.65,
              'xtick.labelsize':8.3, 'ytick.labelsize':8.3,
              'xtick.color':INK, 'ytick.color':INK,
              'xtick.major.size':3, 'ytick.major.size':3,
              'xtick.major.width':.65, 'ytick.major.width':.65,
              'lines.linewidth':1.35, 'legend.fontsize':8, 'pdf.fonttype':42}

def panel(fig, x, y, w, h, tag_x, tag_y, tag, title, grid='y'):
    width, height = fig.get_size_inches()*72
    ax = fig.add_axes((x/width, y/height, w/width, h/height))
    fig.text(tag_x/width, tag_y/height, tag, fontsize=11.6, weight='bold', va='center')
    fig.text((tag_x+18)/width, tag_y/height, title, fontsize=9.7, weight='bold', va='center')
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color='#D3DDE2', lw=.55)
    return ax

def compression_bars(ax, raw, bits):
    """Mean length for fitted arithmetic coding, fixed lengths for the two other reports."""
    d=json.loads(COMPRESSION.read_bytes())['confirmation']
    assert d['blocks']==375424 and d['lossless_packets_checked']==3*d['blocks']
    avg=d['arithmetic']['payload']['sum']/d['blocks']
    assert round(avg,2)==485.75 and round(100*(1-bits/avg),2)==60.27
    assert all(avg<d[key]['payload']['mean'] for key in ['coordinates','combinatorial'])
    for y,x,title,colour in [(2,raw,'Raw inputs, fixed',BLUE),(1,avg,'Lossless, mean',TEAL),
                             (0,bits,'Contacts, fixed',ORANGE)]:
        ax.barh(y,x,height=.28,color=colour)
        ax.text(40,y+.22,title,ha='left',va='bottom',fontsize=8.8)
        label=f'{x:,.2f}' if y==1 else f'{x:,}'
        ax.text(x+90,y,label,ha='left',va='center',color=colour,fontsize=8.6,weight='bold')
    ax.set(yticks=[],xlim=(0,4320),ylim=(-.43,2.77),xticks=[0,1000,2000,3000],
           xticklabels=['0','1,000','2,000','3,000'],xlabel='Payload (bits)')
    ax.tick_params(axis='x',labelsize=7.9)

def comparison_panel(fig, study):
    """Compare two packet lengths on the same blocks at n = T = 31."""
    # At three rounds the preprint reports the two minima in Table XIV.
    early = study[31,3]
    for equal, key in ((True,(5,5)), (False,(3,5))):
        feasible=[r for (l,w),r in early.items() if (w==l)==equal and r['cp_hi']<=.01]
        best=min(feasible,key=lambda r:(r['bits'],r['Q_per_side']))
        assert best==early[key]
        assert all(r['cp_lo']>.01 for (l,w),r in early.items()
                   if (l==w)==equal and r['bits']<best['bits'])
    rows = study[31,31]
    # Index the records by reported width L, then local width W.
    indices = [(6,6),(6,7),(6,8),(6,11),(7,7),(7,8)]
    data = [rows[p] for p in indices]
    assert [(r['bits'],r['errors']) for r in data] == [
        (161,1054),(161,444),(161,359),(161,340),(193,382),(193,185)]
    assert all(r['N']==50000 and r['global_errors']==0 and r['global_hi']<.000257
               and r['Q_per_side']==32*(15*(r['W']-1)+r['L']-1) for r in data)
    assert rows[6,6]['cp_lo']>.01>rows[6,8]['cp_hi']
    assert rows[6,7]['cp_lo']<.01<rows[6,7]['cp_hi']
    assert rows[6,8]['cp_lo']>rows[7,8]['cp_hi']
    assert (rows[6,8]['F_only_wrong'],rows[6,8]['W_only_wrong_vs_F'])==(741,46)
    for equal, widths in ((True,(7,7)), (False,(6,8))):
        ok = [r for (l,w),r in rows.items() if (w==l)==equal and r['cp_hi']<=.01]
        assert min(ok,key=lambda r:(r['bits'],r['Q_per_side']))==rows[widths]
    assert all(r['cp_lo']>.01 for (l,w),r in rows.items()
               if r['bits'] < (193 if l==w else 161))

    ax = fig.add_axes([0,0,1,114/514],xlim=(0,508),ylim=(0,114))
    ax.set_axis_off()
    def label(x,y,s,ha='center',size=8.35,weight='normal',color=INK):
        ax.text(x,y,s,ha=ha,va='center',fontsize=size,fontweight=weight,color=color)
    label(4,104,'f','left',11.6,'bold')
    label(22,104,'Local processing and message length, 31 rounds','left',9.7,'bold')
    label(503,104,'Global matching gave 0 errors in 50,000 blocks','right',8.0,color=MUTED)
    ax.axhspan(78,94,color='#EEF3F6',lw=0)
    for x,s in [(25,'Bits sent'),(81,r'Reported $L$'),(141,r'Local $W$'),(197,'Queries'),
                (253,r'CPU ($\mu$s)'),(312,'Error (%)')]:
        label(x,86,s,size=8.35,weight='bold')
    # Horizontal uncertainty intervals use a common linear scale in per cent.
    left,scale=355,58
    for value,caption in [(0,'0'),(1,'1% target'),(2,'2%')]:
        x=left+value*scale
        label(x,86,caption,size=8.2,color=INK if value==1 else MUTED)
        ax.plot([x,x],[3,78],color='#617783' if value==1 else '#D3DEE2',
                lw=.7,ls=(0,(3,2)) if value==1 else '-')
    for y in [78,29,3]:
        ax.axhline(y,color='#AEBEC6',lw=.7)
    for y,r in zip((71.5,59.5,47.5,35.5,22.5,9.5),data):
        l,w=r['L'],r['W']
        style=2 if l==w else 3
        col=PALETTE[style]
        label(25,y,str(r['bits']),weight='bold')
        label(81,y,str(l))
        label(141,y,str(w))
        label(197,y,f"{r['Q_per_side']:,}")
        label(253,y,f"{r['median_us']:.1f}")
        label(312,y,f"{100*r['risk']:.3f}",color=col,weight='bold')
        low,est,high=[100*r[k] for k in ('cp_lo','risk','cp_hi')]
        assert 0<=low<=est<=high<=2.5
        ax.errorbar(left+scale*est,y,xerr=[[scale*(est-low)],[scale*(high-est)]],
                    fmt=MARK[style],color=col,ms=4.3,elinewidth=1,capsize=2,mew=.9)

@plt.rc_context(PLOT_STYLE)
def certified_circuit(out):
    """Article Fig. 2 and preprint Fig. 4. Compare local width and report length."""
    from plot_inputs import extension_data, studies
    from matplotlib.lines import Line2D
    from matplotlib.transforms import offset_copy
    circuit, _ = extension_data()
    fig=plt.figure(figsize=(508/72,514/72))
    risk=panel(fig,44,356,197,130,4,503,'a','Full strip and global matching')
    size=panel(fig,303,356,194,130,259,503,'b','Message size')
    sweep=panel(fig,18,155,135,109,4,282,'c','Same decision, 31 rounds',grid=None)
    cost=panel(fig,204,155,119,109,174,282,'d','Nine bits, three rounds')
    budget=panel(fig,375,155,122,109,348,282,'e','Suppression, 31 rounds')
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
            risk.plot(x,np.where(ok,y,np.nan),'-' if j==0 else '--',color=PALETTE[style],lw=1)
            risk.errorbar(x[ok],y[ok],yerr=[y[ok]-lo[ok],hi[ok]-y[ok]],ls='none',
                          marker=MARK[style],color=PALETTE[style],ms=3.75,capsize=1.6,lw=.85)
            for distance,limit in zip(n[~ok],hi[~ok]):
                # Horizontal offsets in points keep zero-count limits clear of control-X bars.
                offset = {('Global DEM',9):-8, ('Global unit',11):-6, ('Global DEM',11):11}
                trans = offset_copy(risk.transData,fig=fig,x=offset[method,distance],units='points')
                risk.plot(distance,limit,ls='none',marker='v',mfc='none',mec=PALETTE[style],
                          ms=4.55,transform=trans)
    handles = [Line2D([],[],ls='none',color=PALETTE[i],marker=MARK[i],ms=4.5,label=m)
               for i,m in zip(styles,('Full strip','Global (unit)','Global (model)'))]
    risk.legend(handles=handles,loc='upper center',bbox_to_anchor=(.495,-.255),ncol=3,
                handlelength=.85,columnspacing=.95,handletextpad=.35,frameon=False,fontsize=8.05)
    risk.add_artist(risk.get_legend())
    risk.legend(handles=[Line2D([],[],color='#42484D',ls=ls,lw=1.1,label=label)
                         for ls,label in [('-','Depolarizing'),('--','Control X (XI)')]],
                loc='lower left',ncol=1,frameon=False,borderpad=.3,fontsize=8.05)
    risk.set(yscale='log',xlim=(2.13,12.11),xlabel='Code distance, n = T',ylabel='Error probability',xticks=n)
    cells = sorted((r for r in circuit['results'] if r['decoder']==methods[0] and
                    r['scenario']=='depolarizing'),key=lambda r:r['n'])
    for key,i,label in [('raw_alice_bits',1,'Raw record'),('packet_bits',2,'Boundary message')]:
        size.plot(n,[r[key] for r in cells],color=PALETTE[i],marker=MARK[i],ms=4.05,label=label)
    for r in (cells[0],cells[-1]):
        size.annotate(f"{r['compression']:.2f}×",(r['n'],r['packet_bits']),
                      xytext=(7 if r['n']==3 else -5,-7),textcoords='offset points',ha='center',va='top',
                      color=ORANGE,fontsize=8.65)
    size.set(yscale='log',ylim=(3.05,1250),xticks=n,xlim=(2.4,11.6),
             xlabel='Code distance, n = T',ylabel='Bits per block')
    size.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.255),ncol=2,columnspacing=1.25,fontsize=8.05,handlelength=1.6)
    _, _, second, widths = studies()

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
        cost.errorbar(ms,y,yerr=[[y-lo],[hi-y]],color=PALETTE[i],marker=MARK[i],
                      ms=4.45 if i!=5 else 2.55,elinewidth=.8,capsize=1.6 if i!=5 else 1.15)
        labels={3:(2.66,3.72),5:(3.12,2.32),31:(10.50,2.32)}
        if w in labels:
            cost.annotate(f'W = {w}', (ms,hi if w!=3 else y),xytext=labels[w],
                          ha='center',va='center',fontsize=8.45,
                          arrowprops=dict(arrowstyle='-',lw=.55,color='#505050',shrinkB=2))
    cost.set(xscale='log',xlim=(.91,19),ylim=(0,4.3),yticks=range(5),
             xlabel=r'Time per block ($\mu$s)',ylabel='Logical error (%)')
    cost.set_xticks([1,2,4,8,16],['1','2','4','8','16'])
    cost.xaxis.set_minor_locator(NullLocator())
    # Panel e fixes the extra width at five. Panel f varies local width and report length.
    assert [(second[31,31][6,w]['bits'],second[31,31][6,w]['errors']) for w in (6,11)]==[(161,1054),(161,340)]
    assert second[31,31][6,6]['cp_lo'] > .01 > second[31,31][6,11]['cp_hi']
    # The negative logarithm reverses the bounds of each interval.
    budget.set(xlim=(.62,8.6),ylim=(0,9.6),xticks=[1,2,4,6,8],yticks=range(0,10,2),
               xlabel=r'Bits per round, $b/T$',ylabel=r'$-\ln R$')
    budget.axhline(np.log(100),color='#626262',lw=.8,ls=(0,(4,3)))
    budget.text(8.43,np.log(100)-.98,'1% risk',ha='right',va='top',fontsize=7.85,color='#505050')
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
        budget.errorbar(x,y,yerr=[y-lo,hi-y],color=PALETTE[style],marker=MARK[style],
                        ms=4.05,capsize=1.65,elinewidth=.8,label=label)
    # Six reported columns put the two curves on opposite sides of the target.
    x161 = second[31,31][6,6]["bits"]/31
    budget.plot([x161,x161],[2.25,-np.log(second[31,31][6,11]["risk"])],
                color='#666666',lw=.75,ls=':',zorder=1)
    budget.text(x161,1.4,'161 bits',ha='center',va='center',fontsize=8.05,color='#414141')
    budget.legend(loc='upper left',frameon=True,framealpha=1,edgecolor='none',handlelength=.95,handletextpad=.35,borderpad=0,fontsize=7.85)
    comparison_panel(fig,second)
    save(fig,out,'extended_certified_circuit')


def duration_figure(out):
    """Supplementary Figure 1. Use a single set of checked durations for a–e."""
    with plt.rc_context():
        from memory.figures import duration
        plt.rcParams.update(PLOT_STYLE)
        data, selected = duration.read()
        times = duration.Ts+(96,128)
        wider, equal = duration.W, duration.F
        packets = [selected[t,wider] for t in times]
        assert [b for _,b in packets]==[5,9,16,29,37,53,69,126,161,583,904]
        assert {t:a for t,(a,b) in zip(times,packets) if a<b}=={4:11,6:22,24:101}
        fig=plt.figure(figsize=(508/72,500/72))
        a=panel(fig,47,357,449,115,4,488,'a',r'Logical error at fixed report widths, $W=L+5$')
        b=panel(fig,47,189,192,111,4,316,'b','Message budget at 1% risk')
        c=panel(fig,297,189,199,111,260,316,'c','Report width at 1% risk')
        d=panel(fig,47,34,192,85,4,147,'d','Error at 96 and 128 rounds',grid='x')
        e=panel(fig,297,34,199,85,260,147,'e','Cost per round at 1% risk')
        a.set(xscale='log',yscale='log',xlim=(2.68,150),ylim=(.002,23),
              xlabel=r'Storage rounds, $T$',ylabel='Logical error (%)')
        duration.ticks(a,times[1:],[.003,.01,.03,.1,.3,1,3,10])
        a.axhline(1,color=MUTED,lw=.85,ls=(0,(4,3)))
        for L,col,mark in [(5,ORANGE,'v'),(6,PURPLE,'o'),(7,BLUE,'s')]:
            pts=[data[t,wider,L] for t in times[1:]]
            duration.risks(a,pts,times[1:],col,mark,f'$L={L}$')
        a.legend(loc='upper left',frameon=True,framealpha=1,edgecolor='none',borderpad=.15,
                 handlelength=1.4,ncol=3,columnspacing=1.2)
        b.set(xlim=(-.55,10.65),xlabel=r'Storage rounds, $T$',yscale='log',
              ylim=(3.9,1350),ylabel='Message (bits)')
        duration.ticks(b,range(len(times)),[5,10,20,50,100,200,500,1000])
        for ax in [b,e]:
            ax.axvspan(8.5,10.65,color='#E5F1F6',lw=0,zorder=-2)
            ax.set_xticks(range(len(times)),[str(t) for t in times],fontsize=7.65)
        # Filled points pass the upper limit. Open points have a shorter
        # unresolved budget, from the very same confidence intervals.
        def packet_series(ax,pairs,scale,col,mark,label,offset):
            for j,((lower,upper),denominator) in enumerate(zip(pairs,scale,strict=True)):
                x=j+offset
                ax.plot(x,upper/denominator,ls='none',color=col,ms=4.8,marker=mark,
                        label=label if j==0 else None,mew=.45,mec='white')
                if lower<upper:
                    ax.plot([x,x],[lower/denominator,upper/denominator],color=col,lw=.85,zorder=1)
                    ax.plot(x,lower/denominator,ls='none',color=col,mfc='white',mew=.88,ms=3.55,marker=mark)
        packet_series(b,[selected[t,equal] for t in duration.Ts],np.ones(len(duration.Ts)),
                      ORANGE,'^','Equal width',-.145)
        packet_series(b,packets,np.ones(len(times)),TEAL,'D','Wider local strip',.145)
        b.legend(loc='upper left',frameon=True,framealpha=1,edgecolor='none',borderpad=0,handlelength=.95,handletextpad=.35)
        sample=times[3:]
        c.set(xlim=(-.54,len(sample)-.45),ylim=(3.48,9.55),
              xlabel=r'Storage rounds, $T$',ylabel=r'Reported width, $L$')
        c.axvspan(5.5,len(sample)-.45,color='#E5F1F6',lw=0,zorder=-2)
        c.set_xticks(range(len(sample)),[str(t) for t in sample])
        c.set_yticks(range(4,9))
        for j,t in enumerate(sample):
            linear=min(L for L in range(2,10) if 4*data[t,wider,L]['b']>=17*t)
            logarithmic=3+next(i for i in range(6) if 4**i>=t)
            low,passed=[1+(v-1)//(t+1) for v in selected[t,wider]]
            assert low<=passed and data[t,wider,passed]['hi']<=.01
            if t<=31:
                assert linear==logarithmic==passed
            else:
                assert (linear,logarithmic,passed)==(6,7,7 if t==96 else 8)
            for pos,h,col,mk,name in [(j-.23,linear,BLUE,'s','Linear'),
                                      (j,logarithmic,PURPLE,'^','Logarithmic'),
                                      (j+.23,passed,TEAL,'D','Tested')]:
                c.plot(pos,h,ls='none',color=col,marker=mk,ms=4.5,mew=.35,mec='white',
                       label=name if j==0 else None)
            if low<passed:
                c.plot([j+.23]*2,[low,passed],color=TEAL,lw=.8,zorder=1)
                c.plot(j+.23,low,ls='none',color=TEAL,mfc='white',mew=.8,ms=3.55,marker='D')
        c.legend(loc='upper left',ncol=3,frameon=False,borderpad=.1,
                 handlelength=.8,handletextpad=.28,columnspacing=.95,fontsize=7.65)
        d.set(xlim=(-.04,3.11),ylim=(-.43,1.68),xticks=[0,.5,1,1.5,2,2.5,3],
              xlabel='Logical error (%)',ylabel='Rounds')
        d.set_yticks([1,0],['96','128'])
        d.set_xticklabels(['0','0.5','1','1.5','2','2.5','3'])
        d.axvline(1,lw=.85,color=MUTED,ls=(0,(4,3)))
        for L,color,mk in [(6,PURPLE,'o'),(7,BLUE,'s'),(8,TEAL,'D')]:
            for t,y in ((96,1),(128,0)):
                row=data[t,wider,L]
                x,lo,hi=[row[key]*100 for key in ('r','lo','hi')]
                assert (hi<1 if row['b']>=selected[t,wider][1] else lo>1)
                d.errorbar(x,y,xerr=[[x-lo],[hi-x]],color=color,marker=mk,ms=4.5,
                           capsize=2.2,elinewidth=1,label=f'L = {L}' if t==96 else None)
                dx={8:-7,7:8,6:0}[L]
                d.annotate(f"{row['b']} bits",(x,y),xytext=(dx,7),textcoords='offset points',
                           fontsize=7.95,ha='center',color=color,
                           fontweight='bold' if row['b']==selected[t,wider][1] else 'normal',
                           bbox=dict(boxstyle='square,pad=.11',fc='white',ec='none'))
        d.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False,
                 handletextpad=.3,columnspacing=1.3,borderpad=0,fontsize=8)
        e.set(xlim=(-.55,10.65),ylim=(0,8.25),yticks=[0,2,4,6,8],xlabel=r'Storage rounds, $T$')
        packet_series(e,packets,times,TEAL,'D',r'$b/T$',-.145)
        packet_series(e,packets,np.array(times)*np.log1p(times),PURPLE,'o',r'$b/[T\ln(T+1)]$',.145)
        e.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False,
                 handlelength=1,handletextpad=.35,columnspacing=1.3,borderpad=0,fontsize=8)
        save(fig,out,'supp_duration')


def interface_data():
    """Read the two bounds and the paired CPU replay of the classical output."""
    from interface.fixed.results import decisions, delivery
    fixed = HERE/'interface/fixed'
    times = delivery('optimized', decisions(), False)
    z = json.loads((fixed/'grid.json').read_bytes())['claimed']
    xz = json.loads((fixed/'certificate.json').read_bytes())
    qubit = xz['infidelity_per_trillion']['tightened_X_only']
    assert (z, qubit) == (7243022774, 8325723893) and qubit-z == 1082701119
    assert times.shape == (12*6, 2) and np.all(times[:, 1] <= times[:, 0])
    assert list((times >= 99).sum(axis=0)) == [72, 69]
    assert round(times[:, 0].sum()*120) == 861043
    # Round the bounds upwards to three decimal places in percent.
    bounds = tuple(f'{(v + 9_999_999)//10_000_000 / 1000:.3f}' for v in (z, qubit))
    return times, bounds


@plt.rc_context(PLOT_STYLE)
def interface_figure(out):
    """Shared 193-bit construction, classical CPU timing and two analytical bounds."""
    times, (frame_limit, qubit_limit) = interface_data()
    width, height = 508, 420
    fig = plt.figure(figsize=(width/72, height/72))
    ax = fig.add_axes([0,0,1,1], xlim=(0,width), ylim=(0,height))
    ax.set_axis_off()

    def txt(x,y,s,c=INK,sz=8.4,ha='left',w='normal',**kw):
        ax.text(x,y,s,color=c,fontsize=sz,ha=ha,va='center',fontweight=w,**kw)
    def heading(letter,y,title,note):
        txt(4,y,letter,sz=11.6,w='bold')
        txt(22,y,title,sz=9.9,w='bold')
        txt(503,y,note,MUTED,8.4,'right')
    def line(x,y,x1,y1,c='#B6C4C9',lw=.65):
        ax.plot([x,x1],[y,y1],color=c,lw=lw,solid_capstyle='butt')
    def rect(x,y,w,h,col):
        ax.add_patch(Rectangle((x,y),w,h,fc=col,ec='none'))

    # The 30 seam columns have three roles. In each of the 12 central
    # columns one reported bit compares two successive contact planes.
    heading('a',409,'How A builds the 193-bit message',r'Full-width matching   ·   $n=T=31$')
    left, dx = 47, 7.55
    for j,n,label,fc,c in [(0,9,'For frame bit','#FBECE0',ORANGE),
                           (9,12,'Paired in time','#E6F2FA',BLUE),
                           (21,9,'Omitted','#EEF2F4',MUTED)]:
        center = left+(j+n/2)*dx
        rect(left+j*dx,303,n*dx,82,fc)
        txt(center,393,label,c,8.25,'center','bold')
        txt(center,296,f'{j+1}–{j+n}',INK,8.15,'center')
    for cut in (9,21):
        line(left+cut*dx,303,left+cut*dx,385,'white',1.4)
    txt(left+4.5*dx,350,'Parity of all',ORANGE,8.25,'center')
    txt(left+4.5*dx,338,'288 contacts',ORANGE,8.25,'center','bold')
    xx = left+(np.arange(9,21)+.5)*dx
    for r in range(16):
        y = 382.5-5.125*r
        ax.vlines(xx,y-1.07,y+1.07,color=BLUE,lw=.72)
        for yy in (y-1.07,y+1.07):
            ax.scatter(xx,np.full(12,yy),s=2.65,color=BLUE,lw=0,zorder=3)
        if r in (0,4,8,12,15):
            txt(left-5,y,f'{2*r}–{2*r+1}',INK,7.85,'right')
    txt(9,344,'Detector planes',INK,8.25,'center',rotation=90)
    txt(left+15*dx,284,'Seam columns',INK,8.45,'center')
    for yy,ss in [(384,r'$a_A(x,2r)$'),(364,r'$a_A(x,2r+1)$')]:
        txt(295,yy,ss,BLUE,9.5)
        line(359,yy,369,yy,BLUE,.85)
        line(369,yy,381,374,BLUE,.85)
    ax.add_patch(Circle((388,374),7,ec=BLUE,fc='white',lw=.9))
    txt(388,374,r'$\oplus$',BLUE,10,'center')
    ax.add_patch(FancyArrowPatch((395,374),(412,374),arrowstyle='-|>',mutation_scale=8,
                                lw=.95,color=BLUE,shrinkA=0,shrinkB=0))
    txt(417,374,r'$m_A(x,r)$',BLUE,9.7)
    txt(295,344,'12 columns × 16 time pairs',INK,8.55)
    txt(295,327,r'192 contact parities  $m_A$',BLUE,9.1,w='bold')
    txt(295,312,'+ 1 bit for the chosen task',ORANGE,8.9,w='bold')
    line(295,302,502,302)
    txt(295,290,'193 bits from A to B',INK,9.6,w='bold')
    line(4,273,504,273)

    # Each pair of points uses the same time trace. The vertical axis
    # measures the fraction released within the deadline, regardless of error.
    heading('b',260,'CPU timing of the classical decision','Emulated 1 Gbit/s link   ·   232 bits per packet')
    chart=fig.add_axes([56/width,147/height,444/width,84/height])
    idx=np.arange(72)
    for j in range(1,12,2):
        chart.axvspan(6*j-.5,6*j+5.5,fc='#F0F4F6',ec='none')
    for y in (98.75,99.25,99.5,99.75,100):
        chart.axhline(y,lw=.5,c='#D1DCE1')
    chart.axhline(99,c=INK,lw=.85,ls=(0,(3,2)),zorder=1)
    chart.vlines(idx,times[:,1],times[:,0],color='#8598A4',lw=.56,zorder=2)
    chart.plot(idx,times[:,0],'o',ms=3.85,mec='white',mew=.42,color=BLUE,label='On completion (72/72 series)')
    chart.plot(idx,times[:,1],'^',ms=3.55,color=ORANGE,mec=ORANGE,mew=.78,mfc='white',
               label='In block order (69/72 series)')
    missed = times[:,1] < 99
    chart.plot(idx[missed],times[missed,1],'^',ms=4.6,color=ORANGE,mec=ORANGE,mew=.6,zorder=4)
    chart.plot([],[],c=INK,lw=.85,ls=(0,(3,2)),label='99% target')
    chart.set(xlim=(-.5,71.5),ylim=(98.68,100.06),ylabel=r'Within 31 $\mu$s (%)')
    chart.set_xticks(6*np.arange(12)+2.5,np.arange(1,13))
    chart.set_yticks([98.75,99,99.25,99.50,99.75,100],['98.75','99','99.25','99.50','99.75','100'])
    chart.tick_params(length=2.25,width=.63,pad=2.4,labelsize=8.1)
    chart.yaxis.set_label_coords(-.094,.5)
    chart.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.025),borderaxespad=0,
                 borderpad=.18,columnspacing=2.2,handletextpad=.52,handlelength=1.65,fontsize=8.25,
                 frameon=False)
    txt(278,123,'Block set (six replays of 12,000 blocks each)',INK,8.5,'center')
    line(4,113,504,113)

    # A measures in Z for either task. The extra parity for preserving a
    # qubit changes one bit of the message and can require 16 more queries.
    heading('c',100,'Proved error bounds at full coverage',r'A measures in $Z$ for both tasks')
    for x,s in [(10,'Task and local access'),(166,'Last bit from A'),(263,'Action at B'),(381,'Error bound')]:
        txt(x,82,s,MUTED,8.15,w='bold')
    for y,fc,c,task,access,bit,action,detail,metric,symbol,limit in [
        (60,'#EAF4FB',BLUE,'Infer a logical flip','15,072 queries per module',r'$g_A$',
         r'Measure in $Z$','Estimate the frame','Frame error',r'R_Z',frame_limit),
        (21,'#E7F5F0',TEAL,'Preserve a qubit','Up to 16 extra queries in A',r'$g_A\oplus l_A$',
         'Keep data qubits','Ideal local recovery','Entanglement infidelity',r'1-F_e',qubit_limit)]:
        rect(4,y-17,500,34,fc)
        txt(10,y+6,task,c,9.1,w='bold')
        txt(10,y-6.2,access,INK,8.1)
        txt(200,y,bit,INK,10.6,'center')
        txt(263,y+6,action,INK,8.6,w='bold')
        txt(263,y-6.2,detail,INK,8.1)
        txt(381,y+6,metric,INK,8.25)
        txt(381,y-6.2,rf'$\mathbf{{{symbol}<{limit}\%}}$',c,9.8)
    save(fig,out,'interface_193')


# Format the device, circuit and window panels consistently.
@plt.rc_context()
def comparison_figures(out, archive):
    import comparison_plots as published
    from readout import plot as windows

    def size_legend(legend, size):
        for label in legend.get_texts():
            label.set_fontsize(size)
            label.set_color(INK)

    def render(fig, dest, name):
        if name not in {'fig4_2p1d_stim_modular', 'fig5a_willow_virtual_bipartition',
                        'timing_windows'}:
            if archive:
                save(fig,dest,name)
            else:
                plt.close(fig)
            return
        timing = name == 'timing_windows'
        if not timing:
            fig.set_size_inches(7.05, 2.58 * (len(fig.axes)//2))
        for a in fig.axes:
            a.tick_params(labelsize=7.85 if not timing else 7.6, labelcolor=INK)
            a.set_title(a.get_title(loc='left'), loc='left', fontsize=9.15,
                        color=INK, fontweight='bold', pad=7)
            for axis in (a.xaxis, a.yaxis):
                axis.label.set_fontsize(8.25)
                axis.label.set_color(INK)
            for t in a.texts:
                if t.get_text() in ('a','b','c','d','e','f'):
                    t.set_color(INK)
                else:
                    t.set_fontsize(max(7.75,t.get_fontsize()))
            if a.get_legend():
                size_legend(a.get_legend(),7.7)
        if timing:
            fig.axes[1].legend(loc='upper left', borderpad=.05, handlelength=1.25,
                               handletextpad=.42, labelspacing=.28, fontsize=7.8,
                               labelcolor=INK, frameon=False)
        for legend in fig.legends:
            size_legend(legend,8.15)
        save(fig,dest,name)

    old_save = published.save
    try:
        published.save = render
        published.circuit(out)
        published.hardware(out)
        if archive:
            published.timing(out)
    finally:
        published.save = old_save

    if not archive:
        closing_figures(out)
        return

    # Keep the three numerical tables below their own panels.
    fig=plt.figure(figsize=(524/72,250/72))
    windows.figure(fig)
    for a in fig.axes:
        a.tick_params(labelsize=7.25)
        for axis in (a.xaxis,a.yaxis):
            axis.label.set_fontsize(7.65)
        for t in a.texts:
            t.set_fontsize(7.15)
        if a.get_legend():
            size_legend(a.get_legend(),7.8)
    for t in fig.texts:
        if t.get_text().strip().endswith('(initial)'):
            t.set_text('h = 4 (preselected)')
        t.set_fontsize(max(t.get_fontsize()+.46,7.3))
    save(fig,out,'supp_readout')



@plt.rc_context(PLOT_STYLE)
def closing_figures(out):
    """The final plane in a simulated strip and the prespecified Willow window."""
    import csv
    from matplotlib.ticker import StrMethodFormatter

    def records(name):
        with (HERE/'readout'/name).open(encoding='utf-8-sig') as f:
            return list(csv.DictReader(f))

    cir=records('tables/circuit.csv')
    def column(key):
        return np.array([int(r[key]) for r in cir])

    n=column('n')
    assert n.tolist()==list(range(3,32,2)) and np.all(column('N')==100000)
    assert np.array_equal(column('total'),n*n) and np.array_equal(column('late'),n)
    assert np.array_equal(column('raw_late'),(n*n-1)//2)
    assert column('decision_changes').sum()==116 and column('packet_changes')[-1]==10575
    assert np.all(column('decision_changes')[n>13]==0)
    fig=plt.figure(figsize=(7.12,2.72))
    a=panel(fig,48,38,193,128,3,183,'a','Total and late payloads')
    b=panel(fig,305,38,200,128,264,183,'b','Effect of fixing earlier contacts')
    for ax in (a,b):
        ax.set(xlabel='Code distance, n',xticks=[3,7,11,15,19,23,27,31],xlim=(1.8,36.7))
    a.set(yscale='log',ylabel='Bits per block',ylim=(2,2800),yticks=[3,10,30,100,300,1000])
    a.yaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    a.yaxis.set_minor_locator(NullLocator())
    for key,legend,col,ms,ls in [
            ('total','Total, contacts',INK,'o','-'),('raw_late','Late, raw plane',BLUE,'s','--'),
            ('late','Late, contacts',ORANGE,'^','-')]:
        vals=column(key)
        a.plot(n,vals,ls,marker=ms,color=col,label=legend,ms=3.35,lw=1.1)
        a.text(32,vals[-1],str(vals[-1]),color=col,fontsize=7.65,va='center')
    a.legend(loc='upper left',borderpad=.05,handlelength=1.45,fontsize=7.6,
             handletextpad=.5,labelspacing=.26,frameon=False)
    b.set(xlim=(1.8,33),ylim=(-.14,4.5),ylabel='Changes per 100,000 blocks')
    levels=[0,1,10,100,1000,10000]
    b.set_yticks(np.log10(1+np.array(levels)),[f'{q:,}' for q in levels])
    for key,title,col,symbol in [('packet_changes','Packets',BLUE,'s'),('decision_changes','Decisions',ORANGE,'o')]:
        b.plot(n,np.log10(1+column(key)),marker=symbol,color=col,ms=3.45,lw=1.18,label=title)
    b.legend(loc='center right',bbox_to_anchor=(1,.55),borderpad=.18,frameon=True,
             facecolor='white',edgecolor='none',framealpha=1,
             fontsize=8,handlelength=1.7,handletextpad=.55)
    save(fig,out,'supp_readout')

    data=[r for r in records('willow/results.csv') if int(r['h'])==4 and r['role']=='reserved']
    assert len(data)==26 and sum(int(r['N']) for r in data)==1300000
    assert sum(int(r['change']) for r in data)==647
    fig=plt.figure(figsize=(7.12,2.55))
    for idx,(basis,tag,late,colour) in enumerate([('X','a',37,BLUE),('Z','b',34,ORANGE)]):
        group=sorted((r for r in data if r['basis']==basis),key=lambda row:int(row['T']))
        assert len(group)==13 and all(int(r['late'])==late and int(r['N'])==50000 for r in group)
        t=np.array([int(r['T']) for r in group])
        y,lo,hi=(100*np.array([float(r[k]) for r in group]) for k in
                 ['change_rate','change_lower_simul','change_upper_simul'])
        assert max(hi)<.17 and np.allclose(y,[int(r['change'])/500 for r in group])
        assert sum(hi<=.10)==(13 if basis=='X' else 5)
        ax=panel(fig,47+idx*258,38,199,117,3+idx*258,171,tag,f'{basis} memory, {late} late bits')
        ax.set(xlim=(2,261),ylim=(-.007,.171),xticks=[13,50,90,130,170,210,250],
               yticks=[0,.05,.10,.15],ylabel='Decisions changed (%)',xlabel='Storage rounds, T')
        ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.2f}'))
        ax.axhline(.10,color=MUTED,ls=(0,(4,3)),lw=1)
        ax.errorbar(t,y,yerr=[y-lo,hi-y],fmt='o' if idx==0 else 's',
                    color=colour,capsize=2.55,elinewidth=1,ms=4.1,mew=1,ls='none')
        if not idx:
            ax.text(130,.114,'0.10% criterion',color=MUTED,ha='center',fontsize=8)
    save(fig,out,'timing_windows')


def generate(out, archive=False):
    import comparison_plots as panels
    out = out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    panels.constant_message(out)
    certified_circuit(out)
    duration_figure(out)
    interface_figure(out)
    comparison_figures(out, archive)
    if archive:
        for draw in (panels.planar, panels.erasures, panels.comb):
            draw(out)
        subprocess.run([sys.executable,'-B',str(HERE/'interface/plot.py'),'--output',str(out)],check=True)
    print("PASS",15 if archive else 8,"numerical plots in",out)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=HERE/'figures')
    parser.add_argument('--archive',action='store_true',help='Draw the 15 numerical figures of the integral preprint instead')
    args=parser.parse_args()
    generate(args.output,args.archive)
