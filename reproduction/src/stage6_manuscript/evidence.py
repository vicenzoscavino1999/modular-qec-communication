import math
from decimal import Decimal
from fractions import Fraction
from src.common import NAMES, load, manifest, sha, frozen as locked_decoder
def sealed(i, member):
    record = manifest()["finite/"+str(i)]
    assert record["source"].endswith("!"+member)
    return load("finite_theory")[str(i)]
def exactly(rows, **conditions):
    selected = [x for x in rows if all(x[k] == v for k, v in conditions.items())]
    if len(selected) != 1:
        raise ValueError(conditions)
    return selected[0]

def fmt(n):
    return format(n, ",").replace(",", r"\,")

def percent(r, digits=3):
    return f"{100*float(r):.{digits}f}"

def sci(s):
    mantissa, exponent = format(Decimal(s), ".2E").split("E")
    return mantissa + r"\times10^{" + str(int(exponent)) + "}"

def table(label, caption, spec, heading, rows, wide=False):
    env = "evidencetable"
    lines = [r"\begin{"+env+r"}\caption{"+caption+r"}\label{tab:"+label+"}",
             r"\begin{ruledtabular}\begin{tabular}{"+spec+"}",
             heading+r"\\ \hline"]
    lines.extend(" & ".join(map(str, row))+r"\\" for row in rows)
    lines.append(r"\end{tabular}\end{ruledtabular}\end{"+env+"}")
    return "\n".join(lines)

def evidence():
    a,b,c,d,h,i = map(load,NAMES)
    vals = {}
    vals["shotsA"],vals["shotsB"],vals["shotsD"] = map(fmt, (
        a["shots_total_unique"], b["unique_shots"], d["unique_shots"]))
    total = sum(sum(t["shots"] for t in s["points"]) for s in [a,b,d])
    assert total == a["shots_total_unique"]+b["unique_shots"]+d["unique_shots"]
    vals["totalSim"],vals["simMillions"] = fmt(total),f"{total/1e6:.1f}"
    ap = exactly(a["points"],n=49,p_code=500)["methods"]
    glob,full,half = [ap[k] for k in ["global","r1.0","r0.5"]]
    def ac(method,alpha):
        return method["alpha"][str(alpha)]
    assert ac(full,100)["errors"] == ac(glob,100)["errors"] == 0
    vals.update(fullfail=ac(full,100)["errors"],planarN=fmt(ac(full,100)["shots"]),
        planComp=f"{glob['bits']/full['bits']:.1f}",upperW=percent(ac(full,100)["wilson95"][1],5),
        halfBits=half["bits"],halfFull=ac(half,100)["errors"],halfSel=ac(half,90)["errors"],
        planarSelN=fmt(ac(half,90)["shots"]),halfGain=f"{ac(half,100)['risk']/ac(half,90)['risk']:.1f}",
        ratios=fmt(sum(v["ratios"] for v in a["pfaffian"]["panel"])))
    for key,method in [("speedFull",full),("speedHalf",half)]:
        vals[key]=f"{ac(glob,90)['latency']['median_us']/ac(method,90)['latency']['median_us']:.1f}"
    roots=[entry["17-33"]["primary"]["p"] for method in a["crossings"].values() for entry in method.values()]
    vals.update(crossLo=percent(min(roots),2),crossHi=percent(max(roots),2))
    eps=[entry["41-65"]["primary"]["t"] for method in b["crossings"].values() for entry in method.values()]
    vals.update(eraseLo=percent(min(eps),2),eraseHi=percent(max(eps),2))
    e = exactly(b["points"],n=65,t_code=400)["methods"]
    raw,ef,eq=[e[k]["bits"]["max"] for k in ["global","rho100","rho25"]]
    vals.update(erGlobal=fmt(raw),erFull=ef,erQuarter=eq,compErFull=f"{raw/ef:.1f}",
        compErQ=f"{raw/eq:.1f}",eraseTail=percent(ac(e["rho25"],90)["posterior_risk"]))
    for pt in b["points"]:
        for key,fraction in [("rho25",.25),("rho50",.5),("rho100",1)]:
            wire=pt["methods"][key]["bits"]
            assert wire["per_shot_checked"] and wire["max"] <= 3*max(2,int(fraction*pt["n"]))+2
        assert pt["methods"]["global"]["ambiguities"]==pt["methods"]["rho100"]["ambiguities"]
        for al in ("100","90"):
            view=ac(pt["methods"]["rho100"],al)
            assert view["only_this_wrong"]==view["only_global_wrong"]==0
    f16=sealed(16,"resultados.json")["finito"]
    f18=sealed(18,"resultados.json")
    frac=lambda s: float(Fraction(s))
    vals.update(encoders=fmt(f16["emisores_un_bit"]),onefinite=percent(frac(f16["riesgo_optimo_un_bit"]),2),
        twofinite=percent(frac(f16["riesgo_protocolo_dos_bits"]),2),
        secondone=percent(frac(f18["validacion_tres"]["piso_selectivo_un_bit"]),2),
        secondthree=percent(frac(f18["espectro"][0]["tasas"][1]["protocolo"]),2))
    assert f16["minimo_bits"]==2 and Fraction(f16["riesgo_protocolo_dos_bits"])<Fraction(1,8)<Fraction(f16["riesgo_optimo_un_bit"])
    hi=f18["ruido_alto"]
    assert Fraction(hi["p"])==Fraction(1449,10000) and Fraction(hi["margen_minimo"])>Fraction(16,100000)
    vals.update(exteriors=fmt(hi["exteriores_marcados"]),patterns=fmt(hi["patrones_internos"]),
                ordinary=fmt(f18["control_grafo"]["subgrafos"]))
    assert sealed(15,"enlaces.json")["posterior_path_checks"]["paths"]>0
    assert sealed(17,"resultados.json")["delta"]=="1/8"
    p=.001
    dkl=lambda u: u*math.log(u/p)+(1-u)*math.log((1-u)/(1-p))
    vals.update(unselect=f"{-math.log(2*math.sqrt(p*(1-p))):.6f}",select=f"{dkl(.7)-math.log(3):.6f}")
    witness=c["finite_equality_witness"]
    vals.update(combW=witness["w"],witnessBits=witness["actual_bits"],indexWeight=witness["K"],
        riskHom=sci(c["minima"]["homogeneous"]["risk"]),riskHet=sci(c["minima"]["all"]["risk"]))
    assert Fraction(witness["revealed_mass_strict"]) < Fraction(9,10) <= Fraction(witness["revealed_mass_including_ties"])
    cp=exactly(d["points"],d=11,T=11,p_code=5,mult=1)["methods"]
    noisy=exactly(d["points"],d=11,T=11,p_code=5,mult=5)["methods"]["bell"]
    for pref,meth in [("circF",cp["bell"]),("circG",cp["global"]),("own",cp["owner"]),("bad",noisy)]:
        vals[pref+("Full" if pref in ("own","bad") else "")]=percent(ac(meth,100)["risk"])
        vals[pref+("Sel" if pref in ("own","bad") else "s")]=percent(ac(meth,90)["risk"])
    cf,cg=cp["bell"],cp["global"]
    vals.update(circBits=cf["bits"],circRaw=cg["bits"],circComp=f"{cf['compression']:.2f}",
        circGain=f"{ac(cf,100)['risk']/ac(cf,90)['risk']:.1f}",
        circSpeed=f"{ac(cg,90)['latency']['median_us']/ac(cf,90)['latency']['median_us']:.1f}")
    cat=[d["unit_tests"]["circuit"][s]["bell"] for s in ["x5","z5"]]
    assert sum(v["errors"] for v in cat)==0 and Fraction(d["block0"]["r0"])==Fraction(1,2**72)
    vals["catalog"]=fmt(sum(v["isolated_patterns"] for v in cat))
    kun=sum(v["N"] for v in i["kunlun"].values())
    deltas=[v["baseline"]["errors"]-v["baseline"]["published_errors"] for v in i["kunlun"].values()]
    assert list(i["kunlun"])==["k4Z1","k4X1","k4Z2","k6Z1","k6X1"]
    vals["kunDiff"]="$"+", ".join(f"{x:+d}" if x else "0" for x in deltas)+"$"
    ib=i["ibm"]["total"]
    vals.update(willow=fmt(h["unique_hardware_shots"]),kun=fmt(kun),ibm=fmt(ib["shots"]),
        physical=fmt(h["unique_hardware_shots"]+kun+ib["shots"]),chains=fmt(ib["chain_samples"]))
    cells=h["cells"]
    for basis in ["Z","X"]:
        iso=cells["d3_at_q4_5/"+basis+"/r10"]["isolated_mechanisms"]
        vals["col"+basis]=iso["ambiguous_receiver_records"]
        vals["miss"+basis]=iso["wrong_with_frozen_rule"]
    assert all(v["isolated_mechanisms"]["wrong_with_frozen_rule"]==0 for k,v in cells.items() if k[:2] in ["d5","d7"])
    assert all(v["methods"]["bell"]["repaired"]==0 for v in cells.values())
    for pr,s in [("wz","Z/r01"),("wx","X/r01"),("wt","Z/r10")]:
        m=cells["d7_at_q6_7/"+s]["methods"]["bell"]
        vals[pr+"F"]=percent(ac(m,100)["risk"])
        vals[pr+"S"]=percent(ac(m,90)["risk"])
    wt=cells["d7_at_q6_7/Z/r10"]["methods"]
    vals.update(wBits=wt["bell"]["bits"],wRaw=wt["global"]["bits"],wComp=f"{wt['bell']['compression']:.2f}",
        wDelta=percent(ac(wt["bell"],100)["risk"]-ac(wt["bell"],90)["risk"],2),
        wGlobalErr=fmt(ac(wt["global"],90)["errors"]),wFrontErr=fmt(ac(wt["bell"],90)["errors"]))
    for k,rb in [("kBefore","8"),("kAfter","10")]:
        vals[k]=percent(ac(i["kunlun"]["k6Z1"]["bell"][rb],90)["risk"],2)
    for pr,me in [("iv","vote"),("if","flag"),("iz","zero"),("ig","global")]:
        vals[pr+"F"]=percent(ac(ib["methods"][me],100)["risk"])
        vals[pr+"S"]=percent(ac(ib["methods"][me],90)["risk"])
    vals["iComp"]=f"{ib['budget_curve']['64']['actual_mean_bits']:.2f}"
    rows=[]
    for name,key in [("Global","global"),("Quarter","r0.25"),("Half","r0.5"),("Full","r1.0")]:
        m=ap[key]
        rows.append([name,m["bits"],fmt(ac(m,100)["errors"]),fmt(ac(m,90)["errors"]),
                     f"{ac(m,90)['latency']['median_us']:.1f}"])
    vals["tablePlan"]=table("plan","Planar square at distance 49 and five-percent noise. Error counts use 150,000 and 135,000 retained blocks. The final column is median serial time at 90\\% coverage in microseconds.","lrrrr",
          r"Decoder & Bits & Errors (all) & Errors (90\%) & Median",rows)
    rows=[]
    for name, m in [("Global",cg),("Full",cf),("Owner",cp["owner"]),("Half",cp["half"]),("Vote",cp["one"]),("B alone",cp["zero"])]:
        rows.append([name,m["bits"],fmt(ac(m,100)["errors"]),fmt(ac(m,90)["errors"]),f"{ac(m,90)['latency']['median_us']:.1f}"])
    vals["tableCircuit"]=table("cirt","Circuit at $d=T=11$, homogeneous $p=0.005$. Counts use 50,000 and 45,000 retained blocks. The final column is median serial time at 90\\% coverage in microseconds.","lrrrr",
          r"Decoder & Bits & Errors (all) & Errors (90\%) & Median",rows)
    rows=[]
    for name,method in [("Willow","global"),("Willow","bell"),("Kunlun","8"),("Kunlun","10"),("IBM","zero"),("IBM","vote"),("IBM","flag"),("IBM","global")]:
        m=wt[method] if name=="Willow" else i["kunlun"]["k6Z1"]["bell"][method] if name=="Kunlun" else ib["methods"][method]
        record=ac(m,90)
        bits=method if name=="Kunlun" else m.get("bits",method)
        rows.append([name,str(bits),fmt(record.get("errors",record.get("block_errors"))),
            fmt(record.get("n",record.get("shots"))),percent(record["risk"]),
            "--".join(percent(x) for x in record["ci95"])])
    vals["tableHardware"]=table("hwdetail","Selected hardware cells at 90\\% retention. Willow is the $d=7$, $T=10$, $Z$ memory. Kunlun is the six-logical $Z$ word. IBM pools chains. Intervals are paired-block resampling percentiles, conditional on the observed campaigns.",
        "llrrrr",r"Platform & Packet (bits or rule) & Errors & Retained & Risk (\%) & 95\% interval (\%)",rows,True)
    frozen=locked_decoder()
    assert sha(frozen)==d["source_sha256"][frozen.name]==h["frozen_sha256"]
    rows=[]
    for k,f in zip(["Planar","Erasure","Comb","Circuit","Willow","Kunlun/IBM","Frozen decoder"],list(NAMES)+[frozen]):
        digest=sha(f) if f==frozen else manifest()["data/"+f+".json.gz"]["sha256"]
        rows.append([k,r"\texttt{"+digest[:32]+r"}\quad\texttt{"+digest[32:]+"}"])
    vals["tableHashes"]=table("hash","SHA-256 of the numerical JSON inputs and the frozen circuit decoder. Read the two groups in each row consecutively.","ll","Artifact & SHA-256",rows,True)
    return vals

def tex_evidence(vals):
    return "% Generated from the archived measurements. Rebuild via verificar_manuscrito.py.\n"+"".join(
        "\\expandafter\\def\\csname ev@"+k+"\\endcsname{"+str(v)+"}\n" for k,v in sorted(vals.items()))
