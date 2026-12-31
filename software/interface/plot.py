"""Random projection, one-plane windows and paired transport measurements."""
from pathlib import Path
import csv
import json
import math
from decimal import Decimal, ROUND_HALF_UP
import os
import argparse

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from scipy.stats import beta
import numpy as np

if not __debug__:
    raise RuntimeError("Use Python without -O")

def read_table(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def read_data():
    cert = json.loads((HERE/"projection"/"result.json").read_bytes())
    assert (cert["n"], cert["T"], cert["frame_bits"], cert["compressed_bits"]) == (31, 31, 1, 192)
    assert cert["units"].startswith("10^-12") and cert["total_upper"] == 6061054867
    assert cert["total_upper"] <= sum(cert["upper"].values()) < 6062 * 10**6
    assert cert["wire_bits"] == cert["frame_bits"] + cert["compressed_bits"]
    from reference.reference_bound import table, TARGET
    direct_width = 29
    assert table(direct_width) < TARGET
    budgets = [(direct_width-1)*(cert["T"]+1)+1, cert["wire_bits"]]
    assert budgets == [897, 193]

    a = json.loads((HERE/"window"/"results"/"summary.json").read_bytes())
    sim = sorted((r for r in a["rows"] if r["L"] == 7), key=lambda r:r["W"])
    assert a["sample"] == 400000 and math.isclose(a["per_tail"], .01/54)
    assert [r["W"] for r in sim] == [7, 8, 9]
    assert [r["window_count"] for r in sim] == [3282, 1534, 1259]
    for r in sim:
        assert r["raw_mismatches"] == 0
        assert (r["early"],r["late"],r["total"]) == (186,7,budgets[1])
        assert r["queries"] == 32*(15*(r["W"]-1)+6)
        k, n = r["window_count"], a["sample"]
        assert r["window_p"] == k/n
        assert abs(beta.ppf(.01/54,k,n-k+1)-r["window_lo"]) < 1e-12
        assert abs(beta.isf(.01/54,k+1,n-k)-r["window_hi"]) < 1e-12
    reduction = 100*(1-sim[-1]["window_count"]/sim[0]["window_count"])
    assert round(reduction,2) == 61.64
    assert (sim[-1]["raw_early"],sim[-1]["raw_late"]) == (285,126)

    # The period and capacity refer to the link, not to timely decoding.
    traces = [r for r in read_table(HERE/"link"/"trace.csv") if r["mbps"]=="10" and
              r["period_us"]=="31" and r["arrival"]=="progressive" and r["table"]=="1"]
    assert len(traces)==24 and sum(int(r["on_time_count"]) for r in traces)==0
    cap=int(traces[0]["period_us"])*int(traces[0]["mbps"])
    wire=[]
    for name, parts in (("compact",(186,7)),("fold",(187,126)),("raw",(285,126))):
        rows=[r for r in traces if r["route"]==name]
        assert len(rows)==6 and all(int(r["blocks"])==12000 for r in rows)
        count=8*sum(4+(p+7)//8 for p in parts)
        assert all(int(r["bits"])==sum(parts) and 8*int(r["bytes"])==count for r in rows)
        wire.append(count)
    assert cap==310 and wire==[264,384,480]
    delays=read_table(HERE/"link"/"trace_paired.csv")
    for route,pair in (("fold",(9.6,18.3)),("single",(-6.8,-2.0))):
        medians=[float(r["p50"]) for r in delays if r["mbps"]=="10" and r["reference"]==route]
        assert len(medians)==4 and (min(medians),max(medians))==pair

    streams=[r for r in read_table(HERE/"link"/"trace.csv") if
             (r["route"],r["mbps"],r["period_us"],r["arrival"],r["table"]) ==
             ("compact","1000","31","progressive","1")]
    assert len(streams)==6 and all(int(r["blocks"])==12000 for r in streams)
    assert sum(int(r["on_time_count"]) for r in streams)==41974
    assert all(float(r["max_load_us"]) < 31 and float(r["last1200_min_us"]) < 31 for r in streams)

    # Keep just the prespecified h=4 window and the 13 held-out durations.
    willow = read_table(ROOT/"willow_series.csv")
    source = {(r["basis"],r["T"]):r for r in read_table(ROOT/"readout"/"tables"/"willow.csv")
              if r["h"]=="4" and int(r["T"])>10}
    sets=[]
    for basis, ok in (("X",13),("Z",5)):
        series=sorted((r for r in willow if r["basis"]==basis and r["h"]=="4" and int(r["T"])>10),
                      key=lambda r:int(r["T"]))
        assert len(series)==13 and sum(r["status"]=="supported" for r in series)==ok
        for r in series:
            ref=source[basis,r["T"]]
            assert r["shots"]==ref["N"]=="50000" and r["changed"]==ref["changed"]
            assert r["window"]=="original" and r["original_family"]=="26"
            assert math.isclose(float(r["changed_pct"]),int(r["changed"])/500)
            for col in ("hi99","lo99"):
                assert abs(float(r[col+"_pct"])-100*float(ref[col+"_joint"]))<1e-10
            assert (float(r["hi99_pct"])<=.10)==(r["status"]=="supported")
        sets.append(series)
    assert sum(int(r["changed"]) for rows in sets for r in rows)==647
    assert [r["T"] for r in sets[0]]==[r["T"] for r in sets[1]]
    return budgets, sim, wire, cap, sets

INK="#203340"
BLUE="#0072B2"
ORANGE="#BB4B00"
TEAL="#007A61"
GREY="#647B8C"
GRID="#DBE2E6"
plt.rcParams.update({
    "font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans", "font.size":8,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.spines.right":False, "axes.spines.top":False, "axes.linewidth":.65,
    "axes.labelsize":8.2,"axes.labelpad":4,"xtick.labelsize":7.4,"ytick.labelsize":7.4,
    "xtick.color":INK, "ytick.color":INK,"xtick.major.width":.6,"ytick.major.width":.6,
    "xtick.major.size":2.7,"ytick.major.size":2.7,"pdf.fonttype":42,"svg.fonttype":"none",
    "svg.hashsalt":"interface-193","axes.unicode_minus":False,
})
def label(ax,x,y,text,color=INK,offset=3):
    return ax.annotate(text,(x,y),xytext=(0,offset),textcoords="offset points",ha="center",
                       va="bottom",color=color,fontsize=8.3,fontweight="bold")
def panel(fig,ax,letter,title):
    box=ax.get_position()
    fig.text(box.x0-.093, box.y1+.042,letter,fontsize=11.5,fontweight="bold",color="#121B22")
    fig.text(box.x0,box.y1+.042,title,fontsize=9.0,weight="normal",color="#121B22")
    ax.grid(axis="y",linewidth=.52,color=GRID)
    ax.set_axisbelow(True)

def draw(out):
    budgets,sim,wire,cap,sets=read_data()
    fig,axs=plt.subplots(2,2,figsize=(7.1,5.12))
    fig.subplots_adjust(top=.914,bottom=.115,left=.106,right=.983,hspace=.574,wspace=.378)
    a,b,c,d=axs.flat
    for ax,letter,title in zip(axs.flat,"abcd",[
        "Certified budgets for error below 1%",
        "Simulated window at 193 bits",
        "Emulated link, 31 µs at 10 Mbit/s",
        "Willow records split in software"]):
        panel(fig,ax,letter,title)
    a.set(xlim=(-.61,1.61),ylim=(0,1080),yticks=[0,300,600,900],ylabel="Sufficient payload (bits)")
    a.bar([0,1],budgets,width=.53,color=[GREY,INK])
    a.set_xticks([0,1],["Direct strip\n29 columns","Projected contacts\n31 columns"])
    a.tick_params(axis='x',length=0,pad=5)
    for i,n in enumerate(budgets):
        label(a,i,n,str(n),color=INK)
    a.text(1,425,"Error <0.6062%",ha="center",va="center",fontsize=7.8,color=INK)

    x=np.array([r["W"] for r in sim])
    p,lo,hi=[np.array([100*r["window_"+s] for r in sim]) for s in ("p","lo","hi")]
    b.set(xlim=(6.55,9.45),ylim=(0,1.045),yticks=[0,.2,.4,.6,.8,1],
          ylabel="Frame error (%)",xlabel="Local columns (queries per module)")
    b.set_xticks(x,[f"{r['W']} ({r['queries']:,})" for r in sim])
    b.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    b.plot(x,p,color=TEAL,lw=1.15,zorder=2)
    b.errorbar(x,p,yerr=[p-lo,hi-p],fmt="o",color=TEAL,capsize=3.2,capthick=.95,
               lw=1.1,ms=4.3,mec="white",mew=.55,zorder=3)
    for i,r in enumerate(sim):
        z=(Decimal(r["window_count"])/Decimal(4000)).quantize(Decimal(".001"),rounding=ROUND_HALF_UP)
        if i==1:
            b.annotate(f"{z}%",(x[i],lo[i]),xytext=(0,-5),textcoords="offset points",
                       va="top",ha="center",color=TEAL,fontsize=8.3,weight="bold")
        else:label(b,x[i],hi[i],f"{z}%",TEAL,3.5)

    c.set(xlim=(-.6,2.6),ylim=(0,555),yticks=[0,100,200,300,400,500],
          ylabel="Transmitted bits per block")
    c.get_ygridlines()[3].set_visible(False)
    c.bar(range(3),wire,width=.57,color=[TEAL,GREY,GREY])
    c.axhline(cap,color=ORANGE,linestyle=(0,(4,2)),lw=1,zorder=4)
    c.text(-.54,cap+15,f"{cap}-bit limit",ha="left",va="bottom",color=ORANGE,fontsize=7.4)
    for i,k in enumerate(wire):
        c.text(i,k-22,str(k),ha="center",va="top",color="white",weight="bold",fontsize=8.3)
    c.set_xticks([0,1,2],["Contacts","Adjusted\nplane","Raw plane\nand state"])
    c.tick_params(axis='x',length=0,pad=5)

    d.set(xlim=(2,262),ylim=(0,.183),xticks=[13,50,90,130,170,210,250],
          yticks=[0,.05,.10,.15],xlabel="Storage rounds",ylabel="Changed decisions (%)")
    d.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    d.axhline(.10,ls=(0,(4,2)),color=INK,lw=.85)
    handles=[]
    for series,name,col,mk,off in zip(sets,["X","Z"],[BLUE,ORANGE],["o","s"],[-3.25,3.25]):
        t=np.array([int(r["T"]) for r in series])
        y,l,h=[np.array([float(r[s+"_pct"]) for r in series]) for s in ("changed","lo99","hi99")]
        assert min(l)>=0 and max(h)<d.get_ylim()[1]
        d.errorbar(t+off,y,yerr=[y-l,h-y],color=col,capsize=1.55,elinewidth=.7,fmt="none",
                   capthick=.7,clip_on=False,zorder=3)
        hnd,=d.plot(t+off,y,ls="none",marker=mk,ms=3.3,mew=.75,mec=col,
                    mfc=col if name=="X" else "white",label=name,zorder=4)
        handles.append(hnd)
    handles.append(Line2D([],[],color=INK,ls=(0,(4,2)),lw=.85,label="0.10% criterion"))
    d.legend(handles=handles,loc="upper center",bbox_to_anchor=(.48,1.035),ncol=3,fontsize=7.15,
             columnspacing=1,handletextpad=.4,handlelength=1.45,frameon=False)
    out.mkdir(exist_ok=True,parents=True)
    fig.savefig(out/"projection_window.pdf",metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)
    print("Verified budgets, 400000 paired trials, link capacity and 26 Willow series.")

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output",type=Path,default=ROOT/"figures")
    args=parser.parse_args()
    if args.check:
        read_data()
        print("PASS random projection and window comparison")
    else:
        draw(args.output)
