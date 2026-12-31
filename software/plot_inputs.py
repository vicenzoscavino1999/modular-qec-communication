"""Plot inputs from released summaries and the four paired studies."""
import csv, json, sys
from functools import lru_cache
from pathlib import Path
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
PACKET_LABELS = {"Global": "Global", "Hard": "Contacts", "Conf1": "1-bit score",
                 "Conf2": "2-bit score", "Conf4": "4-bit score",
                 "S2-sparse": "One alternative", "S2-full": "Full alternative"}


def records():
    return tuple(json.loads((DATA / filename).read_bytes()) for filename in
                 ("results_bluvstein.json", "results_soft_boundary.json"))

def extension_data():
    return tuple(json.loads((DATA / filename).read_bytes()) for filename in
                 ("results_certified_point.json","results_comb_reverse_w200.json"))

@lru_cache(None)
def studies():
    data=HERE/"memory"
    sweep=data/"duration"
    run=json.loads((sweep/"counts.json").read_text(encoding="utf8"))
    design=run["design"]
    assert [c["T"] for c in run["cells"]]==design["T"]==[6,8,12,16,24]
    assert len(design["LW"])==27 and [c["seed"] for c in run["cells"]]==design["seeds"]
    for c in run["cells"]:
        assert (c["n"],c["N"],c["checks"])==(31,100000,162)
        assert [[r["L"],r["W"]] for r in c["rows"]]==design["LW"]
        assert all(len(r["hist"])==16 and min(r["hist"])>=0 and sum(r["hist"])==c["N"] for r in c["rows"])
    with (sweep/"results.csv").open(newline="",encoding="utf8") as f:
        points=[r for r in csv.DictReader(f) if r["series"]=="duration" and r["rule"]=="W+"]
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
    root=HERE/"long_duration"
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

