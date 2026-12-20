"""Read the four paired studies supplied with this submission and typeset their results."""
import csv
import hashlib
import json
import sys
import tempfile
import zipfile
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOFTWARE = HERE / "Supplementary_Software_1.zip"
SOFTWARE_SHA = "1a27cc77f7700868b15daac22251de02e6acc30c3a1ab433eb43376b08d2b383"

def fmt(n):
    return f"{n:,}"

def row(*cols):
    return " & ".join(map(str,cols)) + r"\\"

@lru_cache(None)
def studies():
    if not __debug__ or hashlib.sha256(SOFTWARE.read_bytes()).hexdigest() != SOFTWARE_SHA:
        raise ValueError("Check the supplementary software digest and run without -O")
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        with zipfile.ZipFile(SOFTWARE) as z:
            z.extractall(td)
        data=Path(td)/"memory"
        sweep=data/"1B_escalado"
        run=json.loads((sweep/"conteos_1B.json").read_text(encoding="utf8"))
        design=run["design"]
        assert [c["T"] for c in run["cells"]]==design["T"]==[6,8,12,16,24]
        assert len(design["LW"])==27 and [c["seed"] for c in run["cells"]]==design["seeds"]
        for c in run["cells"]:
            assert (c["n"],c["N"],c["checks"])==(31,100000,162)
            assert [[r["L"],r["W"]] for r in c["rows"]]==design["LW"]
            assert all(len(r["hist"])==16 and min(r["hist"])>=0 and sum(r["hist"])==c["N"] for r in c["rows"])
        with (sweep/"resultados_1B.csv").open(newline="",encoding="utf8") as f:
            points=[r for r in csv.DictReader(f) if r["series"]=="1B" and r["rule"]=="W+"]
        for t,b in zip(design["T"],[29,37,53,69,126]):
            pts=[r for r in points if int(r["T"])==t]
            assert len(pts)==8 and all(int(r["W"])==int(r["L"])+5 for r in pts)
            assert min(int(r["bits"]) for r in pts if float(r["sim_hi"])<.01)==b
        sys.path.insert(0,str(data))
        try:
            import analyse_T as first
            import analyse_W as second
            from confirm_T import summary
            original,rows,series=first.load()
            follow=json.loads((data/"confirmation.json").read_text())
            repeat=summary(follow["shards"])
            assert repeat==follow["results"]
            multi=json.loads((data/"width_counts.json").read_text())
            width=second.read()
        finally:
            sys.path.pop(0)
        for filename,records in (("paired_results.csv",rows),("width_results.csv",[r for d in width.values() for r in d.values()])):
            with (data/filename).open(newline="",encoding="utf8") as f:
                assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in records]
    assert original["meta"]["rates"]==[.001,.01] and original["meta"]["coverage"]==1
    assert (multi["meta"]["local"],multi["meta"]["link"],multi["meta"]["coverage"])==(.001,.01,1)
    assert (first.M,first.J+first.RPL,second.P,second.K)==(165,398,1281,924)
    assert sum(sum(v) for c in original["results"] for k,v in c["counts"].items() if k=="3")==1_250_000
    assert sum(s["shots"] for s in follow["shards"])==400_000
    assert sum(x["N"] for x in multi["cells"])==1_600_000
    seeds=[x["seed"]+j for x in original["results"]+follow["shards"]+multi["cells"] for j in range(7)]
    seeds.extend(s+j for s in design["seeds"] for j in range(4))
    for group in long_study()[2]['seed'].values():
        seeds.extend(s+j for s in group for j in range(2))
        seeds.extend((group[-1]+4,group[-1]+5))
    assert len(seeds)==len(set(seeds))
    assert list(width)==list(series) and len(series)==25
    assert all(g[1]["L"]==3 and g[1]["comparison"]=="lower" for g in series.values())
    assert all(second.rule(d,"+")[1]["vs_F"]=="lower" for d in width.values())
    assert sum(first.win(g,.01)=="new" for g in series.values())==12
    assert sum(second.saves(d,"+",.01) for d in width.values())==12
    assert [z for z,d in width.items() if second.saves(d,"+",.001)]==[(31,3)]
    assert [(key,x["L"]) for key,d in width.items() for x in second.rule(d,"+") if x["vs_P"]=="higher"]==[((21,21),2),((31,3),2)]
    assert [first.threshold(repeat,m,.01) for m in ("old","new")]==[(5,5,5),(3,3,3)]
    assert first.threshold(repeat,"old",.001)==(7,7,7) and first.threshold(repeat,"new",.001)==(5,6,6)
    assert max(series[n,3][1]["new_risk"] for n in first.NVALS)<.009
    assert [series[n,3][1]["old_errors"] for n in (5,31)]==[855,1899]
    for t,budgets in [(3,(17,9,9,9)),(31,(193,193,161,161))]:
        for method,b in zip(("F","0","+","P"),budgets):
            assert second.minimum(width[31,t],method,.01)==(b,b,b)
    assert [second.minimum(width[31,3],m,.001) for m in ("F","+")]==[(25,25,25),(17,21,21)]
    assert width[31,3][3,4]["cp_lo"]>.01>width[31,3][3,5]["cp_hi"]
    assert width[31,3][3,3]["cp_lo"]>.01 and width[31,31][6,8]["cp_hi"]<.01
    return series,repeat,width,second

@lru_cache(None)
def long_study():
    """Bind the plots and manuscript values to the verified joint histograms."""
    import importlib.util
    if not __debug__ or hashlib.sha256(SOFTWARE.read_bytes()).hexdigest()!=SOFTWARE_SHA:
        raise ValueError("Supplementary archive mismatch or disabled assertions")
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        with zipfile.ZipFile(SOFTWARE) as z:
            for key in z.namelist():
                if key.startswith(("long_duration/","memory/1B_escalado/")):z.extract(key,td)
        root=Path(td)/"long_duration"
        spec=importlib.util.spec_from_file_location("long_risk",root/"analysis.py")
        analysis=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(analysis)
        data,tests,grid=analysis.check()
        design=analysis.d
    assert (design["local"],design["bell"],design["FWER"])==(.001,.01,.01)
    rows={(r['T'],r['L']):r for r in data if r['method']=='W+'}
    assert len(rows)==16 and all(r['errors']==0 and r['upper']<.000046 for r in data if r['method']=='Global')
    for t in (96,128):
        assert all(rows[t,l]['lower']>.01 for l in range(2,grid[t]['passing']))
        assert tests[t]['log10p_adj']<-300
    return rows,grid,design,tests

def duration_fields(total):
    series,rep,gr,w=studies()
    assert total==22_966_000
    a=gr[31,3][3,5]
    b=gr[31,3][3,31]
    late,grid,design,tests=long_study()
    blocks=design['independent_blocks_per_T']*len(grid)
    assert blocks==400_000
    values=dict(totalSim=fmt(total+3_750_000+blocks),lateBlocks=fmt(blocks),sweepBlocks=fmt(500_000),repFront=f"{100*rep[1]['old_risk']:.3f}",
                repFull=f"{100*rep[1]['new_risk']:.3f}")
    long_rows=[r"\begin{tabular}{rrrrrrr}\toprule",
               row("$T$","$L$","$W$","Bits","Reads per module","Errors",r"Risk and interval (\%)"),r"\midrule"]
    for t,key in ((96,"lateA"),(128,"lateB")):
        if t==128:long_rows.append(r"\addlinespace[2pt]")
        values[key+"Bits"]=str(late[t,grid[t]["passing"]]["bits"])
        values[key+"Risk"]=f"{100*late[t,7]['risk']:.2f}"
        values[key+"Fixed"]=fmt(tests[t]['only6'])
        values[key+"Added"]=fmt(tests[t]['only7'])
        for l in (6,7,8):
            r=late[t,l]
            pct=[f"{v*100:.3f}" for v in (r["risk"],r["lower"],r["upper"])]
            ci=f"{pct[0]} [{pct[1]}, {pct[2]}]"
            bits=str(r["bits"])
            if l==grid[t]["passing"]:bits=r"\textbf{"+bits+"}"
            long_rows.append(row(t,l,r["W"],bits,fmt(r["reads_per_module"]),fmt(r["errors"]),ci))
    values["lateTable"]="\n".join(long_rows+[r"\bottomrule\end{tabular}"])
    for k,x in (("width",a),("prefix",b)):
        values[k+"Q"]=fmt(x["Q_per_side"])
        values[k+"Time"]=f"{x['median_us']:.2f}"
        values[k+"Risk"]=f"{100*x['risk']:.3f}"
    # Short estimates in the Article. Table 8 retains the original precision.
    for key,x in (("equalNine",gr[31,3][3,3]), ("wideNine",a), ("wideSeventeen",gr[31,3][5,5]),
                  ("allNine",b), ("equalLong",gr[31,31][6,6]), ("wideLong",gr[31,31][6,11])):
        values[key+"Risk"]=f"{100*x['risk']:.2g}"
    values["wideNineTime"]=f"{a['median_us']:.2g}"
    values["allNineTime"]=f"{b['median_us']:.2g}"
    grid=[r"\begin{tabular}{rrrrrrrrrrrr}\toprule",
          r"\multicolumn{2}{c}{Circuit}&\multicolumn{2}{c}{First study}&\multicolumn{2}{c}{Widths}&\multicolumn{4}{c}{Second study}&\multicolumn{2}{c}{Bits at $1\%$}\\",
          r"\cmidrule(lr){1-2}\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-10}\cmidrule(l){11-12}",
          row("$n$","$T$","$W=L$","$W=n$","$W_0$","$W_+$","$W=L$","$W_0$","$W_+$","$W=n$","$W=L$","$W_+$"),r"\midrule"]
    for (n,t),d in gr.items():
        if n!=5 and t==1:grid.append(r"\addlinespace[2pt]")
        v=series[n,t][1]
        s,r=[w.rule(d,z)[1] for z in ("0","+")]
        f,m=[w.minimum(d,z,.01)[2] for z in ("F","+")]
        if w.saves(d,"+",.01):m=r"\textbf{"+str(m)+"}"
        grid.append(row(n,t,fmt(v["old_errors"]),fmt(v["new_errors"]),s["W"],r["W"],
                        *map(fmt,(s["frontier_errors"],s["errors"],r["errors"],s["prefix_errors"])),f,m))
    values["durationTable"]="\n".join(grid+[r"\bottomrule\end{tabular}"])
    detail=[r"\begin{tabular}{lrrrrrrr}\toprule",
            row("Decoder","$L$","$W$","Bits","Reads","Errors",r"Risk and interval (\%)",r"Time ($\mu$s)"),r"\midrule"]
    for t,options in [(3,[("F",3,3),("Strip",3,4),("$W_0$",3,5),("$W_+$",3,8),("P",3,31),("F",5,5)]),
                      (31,[("F",6,6),("F",7,7),("Strip",6,8),("$W_+$",6,11),("P",6,31)])]:
        detail.append(r"\multicolumn{8}{l}{$n=31$, $T="+str(t)+r"$}\\")
        for name,l,u in options:
            x=gr[31,t][l,u]
            ci=f"{100*x['risk']:.3f} [{100*x['cp_lo']:.3f}, {100*x['cp_hi']:.3f}]"
            time=f"{x['median_us']:.2f} / {x['p95_us']:.2f}"
            label = "Equal width" if u==l else "Full local matching" if u==31 else "Wider local strip"
            if name in ("$W_0$", "$W_+$"):
                label += " ("+name+")"
            detail.append(row(label,l,u,x["bits"],fmt(x["Q_per_side"]),fmt(x["errors"]),ci,time))
        if t==3: detail.append(r"\midrule")
    values["accessTable"]="\n".join(detail+[r"\bottomrule\end{tabular}"])
    return values
