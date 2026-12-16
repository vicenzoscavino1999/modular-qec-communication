"""Generate submission-only fields from the frozen hardware and simulation results."""
import gzip
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
HW = HERE.parent / "hardware"

# Public labels shared by Extended Data Fig. 5 and Supplementary Tables 4 and 5.
PACKET_LABELS = {"Global": "Global", "Hard": "Contacts", "Conf1": "1-bit score",
                 "Conf2": "2-bit score", "Conf4": "4-bit score",
                 "S2-sparse": "One alternative", "S2-full": "Full alternative"}

def read_json(path):
    return json.loads(path.read_bytes())

def records():
    return tuple(read_json(HW / filename) for filename in
                 ("results_bluvstein.json", "results_soft_boundary.json", "verification_hw_v11.json"))

def num(value):
    return f"{value:,}"


def extension_data():
    circuit = HERE.parent / "circuit" / "results_certified_point.json"
    comb = HERE.parent / "feedback" / "results_comb_reverse_w200.json"
    for path, expected in ((circuit, "5205702065b32a288f0c31aff5ac814c7dc0464fb03464d882a492d5b70c71ae"),
                           (comb, "0caf05a6715c634d7af6f38d57b63e02ebef464062c49eb50078186c96891932")):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
    return read_json(circuit), read_json(comb)


def extension_fields(previous_total, release):
    from decimal import Decimal
    from fractions import Fraction
    circuit, comb = extension_data()
    rows = circuit["results"]
    assert set(circuit["local_rates"].values()) == {.001} and circuit["link_rate"] == .01
    trial = circuit["validation"]
    shards = circuit["production_shards"]
    assert sum(r["shots"] for r in trial) == 5000
    assert all(r["exact_packet_matches"] == r["exact_decision_matches"] == r["shots"] and
               r["same_undecomposed_physical_z_graph"] for r in trial)
    seeds = [r[key] for r in trial + shards for key in ("seed_stim", "seed_hidden")]
    assert len(seeds) == len(set(seeds))
    production = sum(r["shots"] for r in shards)
    assert previous_total == 19_766_000 and production == 3_200_000
    fields = {"certShots": num(production), "totalSim": num(previous_total + production)}
    counts = [r" $n=T$ & Shots/link & \multicolumn{3}{c}{Depolarizing} & \multicolumn{3}{c}{$XI$} & Bits/raw\\",
              r" & & Full strip & Unit & DEM & Full strip & Unit & DEM & \\ \midrule"]
    for n in (3, 5, 7, 9, 11):
        errors = []
        for scenario in ("depolarizing", "XI"):
            cell = [r for r in rows if r["n"] == n and r["scenario"] == scenario]
            batches = [r for r in shards if r["n"] == n and r["scenario"] == scenario]
            shots = sum(r["shots"] for r in batches)
            for i, name in enumerate(("Certified Strip", "Global unit", "Global DEM")):
                row, = [r for r in cell if r["decoder"] == name]
                assert row["shots"] == shots and row["errors"] == sum(r["errors"][i] for r in batches)
                errors.append(num(row["errors"]))
                if i == 0:
                    bits, raw = row["packet_bits"], row["raw_alice_bits"]
                    assert bits == (n-1)*(n+1)+1 and raw == batches[0]["raw"]
                    if n == 11:
                        key = "certDepRisk" if scenario == "depolarizing" else "certXiRisk"
                        fields[key] = f'{100*row["risk"]:.5f}'
        counts.append(" & ".join([str(n), num(shots), *errors, f"{bits}/{raw}"]) + r"\\")
    fields.update(certBits=str(bits), certRaw=str(raw), certCompression=f"{raw/bits:.2f}",
                  certTable=r"\begin{tabular}{rrrrrrrrr}\toprule" + "\n" + "\n".join(counts) +
                            "\n" + r"\bottomrule\end{tabular}")
    assert comb["p"] == "1/10" and comb["q"] == "9/50"
    by_budget = {r["b"]: r for r in comb["results"] if r["w"] == 200}
    assert set(by_budget) == set(range(max(by_budget)+1))
    def risk(r, method, alpha):
        return Fraction(r[method][alpha]["rational"])
    first = min(b for b,r in by_budget.items() if risk(r,"reverse","90") < risk(r,"forward","90"))
    assert first == 112 and risk(by_budget[first],"reverse","100") > risk(by_budget[first],"forward","100")
    assert all(Decimal(r["reverse"]["90"]["exponent"]) < Decimal(str(r["upper_one_way_effective"]))
               for r in by_budget.values())
    fields["reverseBits"] = str(first)
    fields["revRate"] = f'{Decimal(by_budget[first]["x_effective"]):.3f}'
    for key,b,method in (("revExp",112,"reverse"),("fwdExp",112,"forward"),("revNear",117,"reverse")):
        fields[key] = f'{Decimal(by_budget[b][method]["90"]["exponent"]):.4f}'
    with gzip.open(release/"data"/"comb_exact_dp.json.gz", "rt") as src:
        joint = json.load(src)["homogeneous"]["1/10"]["rows"]["200"]["modes"]["joint"]["90"]
    fields["combJointFinite"] = f'{joint["minus_log_per_w"]:.4f}'
    for key, method in (("revRisk","reverse"),("fwdRisk","forward")):
        mantissa, exponent = f'{Decimal(by_budget[first][method]["90"]["decimal"]):.2E}'.split("E")
        fields[key] = mantissa + r"\times10^{" + str(int(exponent)) + "}"
    return fields

def submission_fields(fields, release):
    atoms, soft, report = records()
    assert report["status"] == "passed" and report["exit_code"] == 0
    for name in ("results_bluvstein.json", "results_soft_boundary.json", "summary_bluvstein.txt"):
        assert hashlib.sha256((HW/name).read_bytes()).hexdigest() == report["files"][name]
    manifest = read_json(release / "MANIFEST_SHA256.json")
    for name in ("hardware_willow", "hardware_kunlun_ibm", "planar_2d", "erasures_3L2", "comb_exact_dp", "circuit_2p1d"):
        rel = f"data/{name}.json.gz"
        assert hashlib.sha256((release/rel).read_bytes()).hexdigest() == manifest[rel]["sha256"], name
    def integer(k):
        return int(str(fields[k]).replace(r"\,","").replace(",",""))
    out = {}
    total_atoms = sum(c["n"] for c in atoms["cells"].values())
    assert total_atoms == report["neutral_total"]
    out["atoms"] = num(total_atoms)
    out["physical"] = num(sum(integer(k) for k in ("willow","kun","ibm")) + total_atoms)
    extra = sum(c["n"] for k,c in soft["cells"].items() if k.startswith("stim"))
    out["newStim"] = num(extra)
    out.update(extension_fields(integer("totalSim") + extra, release))
    from duration_evidence import duration_fields
    out.update(duration_fields(int(out["totalSim"].replace(",",""))))
    out["platforms"] = "two"
    out["processors"] = "four"
    out["replicatesNew"] = num(report["paired_bootstrap_reps"])
    def metrics(prefix,cell,bare,flagged,global_name,prec,delta_digits):
        m = cell["methods"]
        out[prefix+"Bits"] = str(m[flagged]["bits"])
        out[prefix+"Raw"] = str(m[global_name]["bits"])
        out[prefix+"Extra"] = str(m[flagged]["bits"]-m[bare]["bits"])
        out[prefix+"Comp"] = f'{m[flagged]["compression"]:.2f}'
        for a,suffix in (("100","F"),("90","S")):
            for name,key in ((bare,"Hard"),(flagged,"Soft"),(global_name,"Global")):
                out[prefix+key+suffix] = f'{100*m[name][a]["risk"]:.{prec}f}'
            delta=cell["paired"][f"{flagged} minus {bare}"][a]
            out[prefix+"Gain"+suffix]=f'{-100*delta["difference"]:.{delta_digits}f}'
            out[prefix+"CI"+suffix]=", ".join(f'{-100*v:.{delta_digits}f}' for v in reversed(delta["ci95"]))
    for key,c in atoms["cells"].items():
        if key.startswith("d5"):
            pref="atom"+key[-1]
            metrics(pref,c,"Frontier bare","Frontier flagged","Global flagged",2,2)
            out[pref+"Loss"]=f'{100*c["loss"]["any"]["rate"]:.1f}'
            out[pref+"Flags"]=str(c["seam"]["flags"])
            out[pref+"Lambda"]=f'{atoms["suppression"][key[-1]]["Frontier flagged"]["90"]:.2f}'
            out[pref+"LambdaCI"]=", ".join(f'{v:.2f}' for v in atoms["suppression_ci95"][key[-1]]["Frontier flagged"]["90"])
    for key,pref in (("d7_at_q6_7/Z/r10","wSeven"),("d5_at_q4_7/Z/r10","wFiveZ"),("d5_at_q4_7/X/r10","wFiveX"),("stim_p005","sFive")):
        c=soft["cells"][key]
        metrics(pref,c,"Hard","S2-sparse","Global",3,4 if pref=="sFive" else 3)
        if pref=="wSeven":
            m=c["methods"]; paired=c["paired"]
            out["fullBits"]=str(m["S2-full"]["bits"])
            out["gainShare"]=f'{100*paired["S2-sparse minus Hard"]["90"]["difference"]/paired["S2-full minus Hard"]["90"]["difference"]:.1f}'
            out["confWill"]=f'{100*m["Conf1"]["90"]["risk"]:.3f}'
            out["indexBits"]=str((m["Hard"]["bits"]).bit_length())
            out["penaltyBits"]=str(m["S2-sparse"]["bits"]-m["Hard"]["bits"]-int(out["indexBits"]))
    for key in ("wSevenHardS","wSevenSoftS","wSevenGainS","kBefore","kAfter","izS","ivS","ifS"):
        out[key+"Brief"] = format(float(out[key] if key in out else fields[key]), "#.2g").rstrip(".")
    out["wSevenCISBrief"] = ", ".join(format(float(v), ".2g") for v in out["wSevenCIS"].split(","))
    historical=read_json(HERE/"orientation_control.json")
    note=(HW/"summary_bluvstein.txt").read_text("utf8")
    counts=re.search(r"Frontier tuvo ([\d.]+)/([\d.]+) errores sin banderas y ([\d.]+)/([\d.]+) con ellas",note)
    assert counts and tuple(int(v.replace(".","")) for v in counts.groups()) == (
        historical["bare_errors"],historical["shots"],historical["flagged_errors"],historical["shots"])
    for field in ("bare","flagged"):
        out["wrong"+field]=f'{100*historical[field+"_errors"]/historical["shots"]:.2f}'
    def interval(r):
        return f'{100*r["risk"]:.2f} [{100*r["ci95"][0]:.2f}, {100*r["ci95"][1]:.2f}]'
    def table(rows,cols):
        return (r"\begin{tabular}{"+cols+r"}\toprule"+"\n"+rows[0]+r"\\ \midrule"+"\n"+
                "\n".join(row+r"\\" for row in rows[1:])+"\n"+r"\bottomrule\end{tabular}")
    for basis in ("X","Z"):
        c3,c5=(atoms["cells"][f"d{d}{basis}"]["methods"] for d in (3,5))
        rows=["Packet & Bits & $R_{100}$ & $R_{90}$ & Bits & $R_{100}$ & $R_{90}$ & $\\Lambda_{90}$"]
        for k in c3:
            val=atoms["suppression"][basis][k]["90"]
            lo,hi=atoms["suppression_ci95"][basis][k]["90"]
            label = {"Frontier bare": "Full strip, bare", "Frontier flagged": "Full strip, flagged"}.get(k, k)
            parts=[label]+[item for r in (c3[k],c5[k]) for item in (str(r["bits"]),f'{100*r["100"]["risk"]:.2f}',f'{100*r["90"]["risk"]:.2f}')]+[f"{val:.2f} [{lo:.2f}, {hi:.2f}]"]
            rows.append(" & ".join(parts))
        out["atomTable"+basis]=table(rows,"lrrrrrrr")
    for k,prefix in (("d7_at_q6_7/Z/r10","softSeven"),("d5_at_q4_7/Z/r10","softFiveZ"),("d5_at_q4_7/X/r10","softFiveX"),("stim","softStimLow"),("stim_p005","softStimHigh")):
        rows=[r"Packet & Bits & $R_{100}$ (\%) & $R_{90}$ (\%)"]
        for name,m in soft["cells"][k]["methods"].items():
            rows.append(" & ".join((PACKET_LABELS[name],str(m["bits"]),interval(m["100"]),interval(m["90"]))))
        out[prefix+"Table"]=table(rows,"lrrr")
    return out

def journal_tables(tex):
    # Typeset counts in the archived fields and original three tables with commas.
    tex = re.sub(r"(?<=\d)\\,(?=\d{3}\b)", ",", tex)
    for name in ("tablePlan", "tableCircuit", "tableHardware"):
        start=tex.index(r"ev@"+name+r"\endcsname")
        stop=tex.index(r"\end{evidencetable}",start)
        part=re.sub(r"(?<=& )(\d)(\d{3})(?=[. ])",r"\1,\2",tex[start:stop])
        if name in ("tablePlan", "tableCircuit"):
            part=part.replace("\nFull &", "\nFull strip &").replace("\nHalf &", "\nHalf strip &").replace("\nQuarter &", "\nQuarter strip &")
        tex=tex[:start]+part+tex[stop:]
    tex=re.sub(r"(\\begin\{ruledtabular\}\\begin\{tabular\}\{[lr]+\})\n",r"\1\\toprule\n",tex)
    return tex.replace(r"\hline",r"\midrule").replace(r"\end{tabular}\end{ruledtabular}",r"\bottomrule\end{tabular}\end{ruledtabular}")
