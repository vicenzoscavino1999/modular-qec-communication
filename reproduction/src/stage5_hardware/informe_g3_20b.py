from src.common import load
"""Reporting for G3-20b. Published curves and hardware counts come from the same JSON."""

import json,os

from pathlib import Path

import numpy as np

from src.stage5_hardware.g3_20b_kunlun_ibm import HERE,NOTICE,CELLS

def pct(v):return f'{100*v:.3f}'

def bounds(v):return '['+', '.join(map(pct,v))+']'

def risk(v):return pct(v['risk'])+' '+bounds(v['ci95'])

def figure(j, willow=None):
    os.environ.setdefault('MPLCONFIGDIR',str(HERE/'.g320b/mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'pdf.fonttype':42,'svg.fonttype':'none',
                         'axes.spines.right':False,'axes.spines.top':False})
    palette={'Z1':'#0072B2','X1':'#D55E00','Z2':'#009E73'}
    fig=plt.figure(figsize=(15.7,9.6))
    fig.text(.062,.948,'How much does one classical message buy on real hardware?',fontsize=21,weight='bold')
    fig.text(.063,.902,'Virtual partitions of public records from monolithic superconducting chips. Kunlun uses synthetic classical Bell masks. No physical inter-QPU link.',fontsize=11)
    fig.text(.062,.82,'a   Kunlun: failure of the full logical block',fontsize=15,weight='bold')
    fig.text(.625,.82,'b   IBM Fez: failure per repetition chain',fontsize=15,weight='bold')
    handles=[Line2D([],[],color=c,lw=2,label=k[0]+', '+k[1]+' cycle'+('s' if k[1]!='1' else '')) for k,c in palette.items()]
    handles.extend([Line2D([],[],color='#333333',ls=ls,label=lbl) for ls,lbl in [('-','100% kept'),('--','90% kept')]])
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.052,.86),ncol=5,frameon=False,fontsize=9)
    for code,left in [(4,.063),(6,.344)]:
        ax=fig.add_axes([left,.515,.235,.24]);ax.grid(axis='y',alpha=.22)
        for key,r in j['kunlun'].items():
            if r['design']['k']!=code:continue
            c=palette[key[2:]];xs=np.arange(len(r['bell']));bs=r['design']['b_seam']
            for a,ls in [('100','-'),('90','--')]:
                vals=[r['bell'][str(x)]['alpha'][a] for x in xs]
                yy=[100*v['risk'] for v in vals];bb=np.array([v['ci95'] for v in vals]).T*100
                ax.plot(xs,yy,color=c,ls=ls,lw=1.6);ax.fill_between(xs,*bb,color=c,alpha=.19,lw=0)
                ax.plot(bs,yy[bs],marker='o',color=c,ms=4)
        ax.set_title('[[18, 4, 4]]' if code==4 else '[[18, 6, 3]]',fontsize=11)
        ax.set_xlabel('Bits from A per shot');ax.set_ylim(0,80);ax.set_xticks([0,4,8,12,16,18] if code==4 else [0,2,4,6,8,10])
        if code==4:ax.set_ylabel('Logical block error (%)')
    ax=fig.add_axes([.637,.515,.329,.24]);ax.grid(axis='y',alpha=.22)
    total=j['ibm']['total'];cs=total['budget_curve']
    x=[v['actual_mean_bits'] for v in cs.values()]
    for a,c,ls in [('100','#0072B2','-'),('90','#0072B2','--')]:
        vals=[v['alpha'][a] for v in cs.values()];y=[v['risk']*100 for v in vals];ci=np.array([v['ci95'] for v in vals]).T*100
        ax.plot(x,y,color=c,ls=ls,lw=1.6,marker='o',ms=3);ax.fill_between(x,*ci,color=c,alpha=.2,lw=0)
        for key,mk,col in [('flag','D','#CC79A7'),('raw1','v','#D55E00')]:
            v=total['methods'][key]['alpha'][a];yy=v['risk']*100
            ax.vlines(1,100*v['ci95'][0],100*v['ci95'][1],color=col,lw=1)
            ax.plot(1,yy,marker=mk,ms=5,mfc=col if a=='100' else 'white',mec=col)
    ax.set(xlabel='Mean transmitted bits per chain',ylabel='Logical bit error (%)',ylim=(0,6.2));ax.set_title('41 snapshots · 1,099,776 chain outcomes',fontsize=11)
    fig.text(.063,.444,'Dots on Kunlun curves mark the complete seam. Shading shows paired 95% block-bootstrap intervals.',fontsize=9)
    fig.text(.636,.444,'At 1 bit: circle = local vote, diamond = consistency flag, triangle = raw edge.',fontsize=8.6)
    fig.text(.062,.372,'c   Compression and the change in risk when B retains 90%',fontsize=15,weight='bold')
    selected=[];w=willow if willow is not None else json.loads((HERE/'resultados_g3_20a_willow.json').read_bytes()) if (HERE/'resultados_g3_20a_willow.json').exists() else load('hardware_willow')
    cell=w['cells']['d7_at_q6_7/Z/r10'];m=cell['methods']['bell']
    delta=next(v for v in cell['paired_differences'] if v['name']=='postselection' and v['left'][0]=='bell')
    selected.append(('Willow  d7 Z, 10 rounds',m['compression'],delta['difference'],delta['ci95'],'#777777'))
    for k,r in j['kunlun'].items():
        g=r['design'];b=g['b_seam'];v=r['bell'][str(b)]['postselection']
        selected.append((f"Kunlun  [[18,{g['k']},{4 if g['k']==4 else 3}]], {k[2]}{k[3]}",len(g['wire_bell'])/b,v['block'],v['ci95'],palette[k[2:]]))
    v=total['methods']['vote']['postselection']
    selected.append(('IBM Fez  pooled, 1-bit vote',x[-1],v['block'],v['ci95'],'#0072B2'))
    ax=fig.add_axes([.259,.097,.253,.22]);ax2=fig.add_axes([.642,.097,.319,.22])
    for i,(_,ratio,d,ci,color) in enumerate(selected):
        y=len(selected)-1-i
        ax.hlines(y,1,ratio,color=color,alpha=.65,lw=2);ax.plot(ratio,y,marker='o',ms=5,color=color)
        ax.text(ratio*1.045,y,f'{ratio:.2f}×',va='center',fontsize=8)
        ax2.hlines(y,ci[0]*100,ci[1]*100,color=color,lw=2);ax2.plot(d*100,y,marker='o',ms=5,color=color)
    names=[v[0] for v in selected][::-1]
    for a in [ax,ax2]:a.set_ylim(-.6,len(selected)-.4);a.set_yticks(range(len(names)));a.tick_params(axis='y',length=0);a.grid(axis='x',alpha=.2)
    ax.set_yticklabels(names);ax2.set_yticklabels([])
    ax.set_xscale('log');ax.set_xlim(.98,19);ax.set_xticks([1,2,4,8,16],['1','2','4','8','16'])
    ax.set_xlabel('Global bits / transmitted bits');ax2.set_xlabel('Risk at 100% minus risk at 90% (percentage points)')
    fig.text(.063,.028,'Selection uses zero extra bits from A. Each contrast is within its own instrument. IBM compression uses the shot-weighted raw volume per chain.',fontsize=9)
    for ext in ('pdf','svg'):fig.savefig(HERE/('fig5b_kunlun_ibm_virtual_bipartition.'+ext),facecolor='white')
    plt.close(fig)
