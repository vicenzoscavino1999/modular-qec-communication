"""Message timing, virtual Willow cuts and the Clifford circuit."""
from pathlib import Path
import os, sys, csv
sys.dont_write_bytecode=True
OUT=Path(__file__).resolve().parent/'tables'

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
from decimal import Decimal, ROUND_HALF_UP
mpl.rcParams.update({'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'willow_1e',
  'font.family':'DejaVu Sans','mathtext.fontset':'dejavusans','axes.unicode_minus':True})
ink='#122f43';slate='#425b6b';grid='#dbe4e8'
blue='#0072b2';orange='#c05000';green='#00775c';purple='#795095'
PDF={'CreationDate':None,'ModDate':None}

def read(path):
    with (OUT/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def fmt(value,d=1):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-d),rounding=ROUND_HALF_UP))
def figure(fig,origin=(0,0),size=1):
    q=size
    ox,oy=origin
    W,H=fig.get_size_inches()*72
    def text(x,y,s,fs=7,c=ink,weight='normal',ha='left',**kw):
        fig.text((ox+x*q)/W,1-(oy+y*q)/H,s,fontsize=fs*q,weight=weight,
                 color=c,ha=ha,va='center',**kw)
    def rule(x,x2,y):
        fig.add_artist(Line2D([(ox+x*q)/W,(ox+x2*q)/W],[1-(oy+y*q)/H]*2,
                       transform=fig.transFigure,color='#bdcdd5',lw=.62*q))
    def axes(x,x2,letter,title,start):
        ax=fig.add_axes([(ox+x*q)/W,1-(oy+150*q)/H,(x2-x)*q/W,123*q/H])
        text(start,9,letter,10,ink,'bold')
        text(start+14,9,title,8.35,ink,'bold')
        ax.set_axisbelow(True)
        ax.spines[['left','right','top']].set_visible(False)
        ax.spines['bottom'].set_color('#adbec6')
        ax.spines['bottom'].set_linewidth(.68*q)
        ax.tick_params(labelsize=6.65*q,length=0,pad=3*q,colors=slate)
        ax.grid(axis='y',color=grid,lw=.55*q)
        return ax
    def lab(ax,x,y):
        ax.set_xlabel(x,color=ink,fontsize=7.1*q,labelpad=3*q)
        ax.set_ylabel(y,color=ink,fontsize=7.1*q,labelpad=3*q)
    def note(ax,x,y,s,c,**kw):
        ax.text(x,y,s,color=c,fontsize=6.55*q,va='center',bbox=dict(fc='white',ec='none',pad=.3),**kw)
    def table(x,x2,title,cols,rows):
        text(x,185,title,7.2,ink,'bold')
        rule(x,x2,192)
        for j,row in enumerate(rows):
            for i,v in enumerate(row):
                text(cols[i],201+12.7*j,v,6.6 if j==0 else 6.9,slate if j==0 else ink,
                     'bold' if j==0 else 'normal',ha='left' if i==0 else 'right')
    a=axes(33,154,'a','Willow, 10 rounds',4)
    b=axes(207,339,'b','Willow, 13–250 rounds',173)
    c=axes(391,518,'c','Circuit simulation, T = n',357)
    willow={(r['basis'],int(r['T']),int(r['h'])):r for r in read('willow.csv')}
    for basis,marker,colour,dx in [('X','o',blue,-.09),('Z','^',orange,.09)]:
        xx=np.arange(1,7)
        v=np.array([[float(willow[basis,10,h][key])*100 for key in ('share','lo95','hi95')] for h in xx])
        z,lo,hi=np.sqrt(v).T
        a.errorbar(xx+dx,z,yerr=(z-lo,hi-z),c=colour,fmt=marker+'-',lw=1.05*q,
                   elinewidth=.77*q,capsize=1.6*q,ms=3.7*q,mew=.75*q,label=basis)
    a.legend(loc='upper right',frameon=True,facecolor='white',edgecolor='none',framealpha=1.0,ncol=2,fontsize=7*q,labelcolor=ink,
             columnspacing=1.1,handlelength=1.4,handletextpad=.45,borderpad=.15)
    a.axhline(np.sqrt(.1),color=green,ls=(0,(3,2)),lw=.9*q)
    note(a,5.92,np.sqrt(.1)+.082,'0.10% target',green,ha='right')
    a.set_xticks(xx);a.set_xlim(.6,6.45);a.set_ylim(-.035,1.39)
    ys=[0,.10,.40,.9,1.6]
    a.set_yticks(np.sqrt(ys),['0','0.1','0.4','0.9','1.6'])
    lab(a,'Window size, h (planes)','Decisions changed (%)')
    rows=[('Window','X','Z')]
    for h in (4,5,6):
        cells=[f'h = {h}'+('  (initial)' if h==4 else '')]
        for base in 'XZ':
            count=sum(r['status']=='supported' for (j,t,u),r in willow.items() if j==base and u==h and t>10)
            cells.append(str(count)+'/13')
        rows.append(cells)
    table(4,154,'Durations meeting target, T ≥ 13',(4,112,152),rows)

    T=sorted({k[1] for k in willow if k[1]>10})
    def vals(h,base,key):return np.array([float(willow[base,t,h][key]) for t in T])
    b.set_yscale('log')
    b.plot(T,vals(6,'X','via_B_total'),'-',color=green,lw=1.45*q,marker='o',ms=2.4*q)
    b.plot(T,vals(4,'X','full'),color=ink,ls=(0,(3,2)),lw=.93*q)
    note(b,20,2190,'B total, 10T + 79',green)
    note(b,105,460,'A total, 10T',ink)
    for h,col in [(6,purple),(4,blue)]:
        for base in 'XZ':
            b.plot(T,vals(h,base,'late'),color=col,lw=.85*q,ls='-' if base=='X' else (0,(2,1.4)))
    b.plot(T,vals(6,'X','via_B_late'),color=green,lw=1.5*q)
    note(b,25,101,'A late, h = 6     57 / 54',purple)
    note(b,25,22.2,'A late, h = 4     37 / 34',blue)
    note(b,25,7.5,'B late, h = 6     12 / 12',green,weight='bold')
    b.set_yticks([10,30,100,300,1000,3000],['10','30','100','300','1,000','3,000'])
    b.set_xticks([13,70,130,190,250]);b.set_xlim(8,255);b.set_ylim(5.5,4300)
    b.yaxis.set_minor_locator(NullLocator())
    lab(b,'Storage rounds, T','Bits per record')
    clock={r['basis']:r for r in read('../willow_timing/timings.csv') if r['T']=='250' and r['mode']=='prepared'}
    rows=[('After readout','A solves','B solves')]
    for stage,word in [('sender','Ready X / Z'),('post','Decide X'),('post','Decide Z')]:
        bases='XZ' if stage=='sender' else word[-1]
        rows.append((word,*(' / '.join(fmt(clock[k][v+'_'+stage+'_p50_us']) for k in bases) for v in ['old','new'])))
    table(173,339,'CPU medians, T = 250, h = 6 (µs)',(173,287,338),rows)

    cir=read('circuit.csv')
    ns=[int(r['n']) for r in cir]
    def sim(key):return [int(r[key]) for r in cir]
    # Offset the log by one so that observed zeros remain visible.
    assert set(sim('N'))=={100000} and sum(sim('decision_changes'))==116
    for key,col,mark in [('packet_changes',blue,'s'),('decision_changes',orange,'o')]:
        c.plot(ns,np.log10(1+np.array(sim(key))),color=col,lw=1.1*q,marker=mark,ms=2.9*q,mew=.6*q)
    note(c,9.5,2.71,'Message changed',blue)
    note(c,11.0,1.46,'Decision changed',orange)
    c.set_xticks([3,9,15,21,27,31])
    c.set_xlim(2,32)
    c.set_ylim(-.18,4.36)
    c.set_yticks(np.log10(1+np.array([0,10,100,1000,10000])),['0','10','100','1,000','10,000'])
    c.yaxis.set_minor_locator(NullLocator())
    lab(c,'Code distance, n','Blocks out of 100,000')
    r=cir[-1]
    rows=[('Message','Total','Late'),('Single',r['total'],r['total']),
          ('Raw window',f"{int(r['raw_total']):,}",r['raw_late']),('Contacts',r['total'],r['late'])]
    table(357,518,'One final plane, n = 31',(357,473,516),rows)


if __name__=='__main__':
    fig=plt.figure(figsize=(524/72,250/72))
    figure(fig)
    fig.savefig(Path(sys.argv[1]),metadata=PDF)
    plt.close(fig)
