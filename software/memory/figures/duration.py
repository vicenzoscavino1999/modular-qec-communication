"""Reproduce Supplementary Figure 1 from the archived counts."""
from pathlib import Path
from math import isclose
import csv, json, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
SRC=HERE.parent
sys.path.insert(0,str(SRC.parent/'long_duration'))
from analysis import check

Ts=(1,3,4,6,8,12,16,24,31)
extra=(6,8,12,16,24)
W='W+'
F='F'
def read():
    # Verificar los valores dibujados frente a los dos experimentos independientes.
    records={}
    chosen={}
    with (SRC/'duration/results.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            t,L,m=int(r['T']),int(r['L']),r['rule']
            if m in (W,F):
                assert (t,m,L) not in records
                records[t,m,L]=r
    assert len(records)==144
    for path,times,K in [('width_counts.json',(1,3,4,31),924),('duration/counts.json',extra,140)]:
        raw=json.loads((SRC/path).read_text(encoding='utf8'))
        info=raw.get('meta',raw.get('design'))
        assert (info['local'],info['link'],info['coverage'],info['link_channel'])==(.001,.01,1,'depolarizing')
        assert info['cp']==info['paired']==.005
        for t in times:
            cell,=[c for c in raw['cells'] if c['n']==31 and c['T']==t]
            N=cell['N']
            assert N==(100000 if t in extra else 400000 if t==3 else 50000)
            for m in [W,F]:
                grid=[]
                for L in range(2,10):
                    w=L+5 if m==W else L
                    v,=[row['hist'] for row in cell['rows'] if (row['L'],row['W'])==(L,w)]
                    r=records[t,m,L]
                    e=sum(v[4:8])+sum(v[12:])
                    assert sum(v)==N and sum(v[1::2])==0 and 0<=e<N
                    bits=(L-1)*(t+1)+1
                    assert list(map(int,(r['n'],r['N'],r['W'],r['bits'],r['errors'])))==[31,N,w,bits,e]
                    tail=.005/(2*K)
                    lo,hi=(beta.ppf(tail,e,N-e+1) if e else 0.),beta.isf(tail,e+1,N-e)
                    for key,val in [('risk',e/N),('sim_lo',lo),('sim_hi',hi)]:
                        assert isclose(float(r[key]),val,rel_tol=1e-9)
                    records[t,m,L]=dict(b=bits,r=e/N,lo=lo,hi=hi)
                    grid.append(records[t,m,L])
                p=min(a['b'] for a in grid if a['lo']<=.01)
                k=min(a['b'] for a in grid if a['hi']<=.01)
                assert (p,k)==(int(r['possible_bits']),int(r['certified_bits']))
                chosen[t,m]=p,k
    assert [chosen[t,W][1] for t in Ts]==[5,9,16,29,37,53,69,126,161]
    assert {t:p for (t,m),(p,k) in chosen.items() if p!=k and m==W}=={4:11,6:22,24:101}
    for t in extra+(31,):
        # Test descriptivo de la resolución de la cuadrícula. No se ajusta una pendiente.
        cost=chosen[t,W][1]
        assert cost==min(r['b'] for (u,m,L),r in records.items() if (u,m)==(t,W) and 4*r['b']>=17*t)
        assert cost==1+(t+1)*(2+next(i for i in range(5) if 4**i>=t))
    assert [t for t in extra if chosen[t,W][1]<chosen[t,F][0]]==[12,16,24]
    rows,_,grids=check()
    for r in rows:
        if r['method']==W:
            records[r['T'],W,r['L']]=dict(b=r['bits'],r=r['risk'],lo=r['lower'],hi=r['upper'])
    for t,h in grids.items():
        chosen[t,W]=tuple(records[t,W,h[k]]['b'] for k in ('possible','passing'))
    return records,chosen

orange='#D55E00'
teal='#007C5C'
blue='#0072B2'
purple='#79599F'
black='#20282D'
grey='#52626B'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'font.weight':'normal',
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,
    'text.color':black,'axes.labelcolor':black,'axes.edgecolor':black,
    'axes.labelsize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,
    'xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2.4,'ytick.major.size':2.4,
    'lines.linewidth':1.12,'pdf.fonttype':42,'mathtext.fontset':'dejavusans'})
def setup(ax,tag,title):
    ax.set_title(title,loc='left',fontsize=8.8,pad=8)
    ax.annotate(tag,(0,1),xycoords='axes fraction',xytext=(-33,8),textcoords='offset points',
                weight='bold',fontsize=11,annotation_clip=False)
    ax.set_axisbelow(True)
    ax.grid(axis='y',lw=.48,color='#dbe2e5')
def ticks(ax,xs,ys):
    ax.set_xticks(xs,[str(z) for z in xs]);ax.set_yticks(ys,[format(z,',') for z in ys])
    ax.xaxis.set_minor_locator(NullLocator());ax.yaxis.set_minor_locator(NullLocator())
def risks(ax,rows,x,color,marker,name):
    assert all(r['lo']>0 for r in rows)
    y=[100*r['r'] for r in rows]
    err=[[abs(z-100*r[key]) for r,z in zip(rows,y)] for key in ('lo','hi')]
    assert min(a-b for a,b in zip(y,err[0]))>ax.get_ylim()[0] and max(a+b for a,b in zip(y,err[1]))<ax.get_ylim()[1]
    ax.errorbar(x,y,yerr=err,color=color,marker=marker,ms=4.1,mec='white',mew=.45,
                capsize=2,elinewidth=.8,label=name)
def supplement(path):
    grid,chosen=read()
    times=Ts+(96,128)
    fig=plt.figure(figsize=(6.56,5.14))
    layout=fig.add_gridspec(2,2,left=.094,right=.98,bottom=.104,top=.927,wspace=.34,hspace=.56)
    a=fig.add_subplot(layout[0,:])
    b,c=fig.add_subplot(layout[1,0]),fig.add_subplot(layout[1,1])
    setup(a,'a',r'Logical error at fixed widths, $W=L+5$')
    a.set(xscale='log',yscale='log',xlim=(2.68,150),ylim=(.002,23),
          xlabel=r'Storage rounds, $T$',ylabel='Logical error (%)')
    ticks(a,times[1:],[.003,.01,.03,.1,.3,1,3,10])
    a.axhline(1,color=grey,lw=.8,ls=(0,(4,3)))
    for L,col,mark in [(5,orange,'v'),(6,purple,'o'),(7,blue,'s')]:
        rows=[grid[t,W,L] for t in times[1:]]
        risks(a,rows,times[1:],col,mark,f'$L={L}$')
    a.legend(loc='upper left',frameon=True,framealpha=1,edgecolor='none',borderpad=.1,handlelength=1.2,ncol=3,columnspacing=1)
    setup(b,'b','Message budget at 1% risk')
    setup(c,'c','Report width at 1% risk')
    b.set(xlim=(-.55,10.65),xlabel=r'Storage rounds, $T$',yscale='log',ylim=(3.9,1350),ylabel='Message (bits)')
    b.axvspan(8.5,10.65,color='#e7f2f6',lw=0,zorder=-2)
    ticks(b,range(11),[5,10,20,50,100,200,500,1000])
    b.set_xticks(range(len(times)),[str(t) for t in times],fontsize=6.6)
    def budget(ax,m,col,mark,label,offset):
        durations=times if m==W else Ts
        pairs=[chosen[t,m] for t in durations]
        x=[j+offset for j in range(len(durations))]
        ax.plot(x,[k for p,k in pairs],ls='none',color=col,ms=4.05,marker=mark,label=label,mew=.45,mec='white')
        for t,(p,k) in zip(x,pairs):
            if p<k:
                ax.plot([t,t],[p,k],color=col,lw=.9,zorder=1)
                ax.plot(t,p,color=col,mfc='white',mew=.8,ms=3.3,marker=mark)
    budget(b,F,orange,'^','Equal width',-.145)
    budget(b,W,teal,'D','Wider local strip',.145)
    # The same packet grid for both rules. A hollow diamond is unresolved.
    sample=times[3:]
    c.set(xlim=(-.54,len(sample)-.45),ylim=(3.48,9.55),
          xlabel=r'Storage rounds, $T$',ylabel=r'Reported width, $L$')
    c.axvspan(5.5,len(sample)-.45,color='#e7f2f6',lw=0,zorder=-2)
    c.set_xticks(range(len(sample)),[str(t) for t in sample],fontsize=6.6)
    c.set_yticks(range(4,9))
    for j,t in enumerate(sample):
        linear=min(L for L in range(2,10) if 4*grid[t,W,L]['b']>=17*t)
        logarithmic=3+next(i for i in range(6) if 4**i>=t)
        low,passed=[1+(value-1)//(t+1) for value in chosen[t,W]]
        assert low<=passed and grid[t,W,passed]['hi']<=.01
        if t<=31:
            assert linear==logarithmic==passed
        else:
            assert (linear,logarithmic,passed)==(6,7,7 if t==96 else 8)
        for pos,h,col,mk,name in [(j-.23,linear,blue,'s','Linear'),
                                  (j,logarithmic,purple,'^','Logarithmic'),
                                  (j+.23,passed,teal,'D','Tested')]:
            c.plot(pos,h,ls='none',color=col,marker=mk,ms=4.1,mew=.35,mec='white',
                   label=name if j==0 else None)
        if low<passed:
            c.plot([j+.23]*2,[low,passed],color=teal,lw=.75,zorder=1)
            c.plot(j+.23,low,ls='none',color=teal,mfc='white',mew=.8,ms=3.55,marker='D')
    b.legend(loc='upper left',frameon=True,framealpha=1,edgecolor='none',borderpad=0,handlelength=.95,handletextpad=.35)
    c.legend(loc='upper center',ncol=3,frameon=False,borderpad=.18,
             handlelength=.78,handletextpad=.25,columnspacing=.75,fontsize=6.55)
    fig.savefig(path,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    supplement(Path(sys.argv[1]) if len(sys.argv)>1 else HERE/'supp_duration.pdf')
