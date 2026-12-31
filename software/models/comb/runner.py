from fractions import Fraction as F
from models.common import load, work
from . import comb_simulation as sim
from .comb_dp import basic, evaluate, PS, hetero
def run(full=False):
    sim.WORK.mkdir(exist_ok=True)
    gold=load("comb_exact_dp")
    sizes=list(range(1,13)) if full else [4,6]
    pairs=comparisons=0
    for w in sizes:
        counts=sim.enumerate_types(w)
        pairs+=int(counts.sum())
        for p in (*PS,F(1,4)):
            sim.direct(w,counts,p)
            comparisons+=3*2  # Three message rules at two coverages.
    for p in PS:
        risks=evaluate(basic(200,p,"joint"))[0]
        for a,r in risks.items():assert str(r)==gold["homogeneous"][str(p)]["rows"]["200"]["modes"]["joint"][a]["rational"]
    if not full:
        import json
        assert json.loads(json.dumps(sim.monte()))==gold["MC"]
    if full:
        from .comb_analysis import publish
        record=dict(homogeneous=sim.sweep(),heterogeneous={key:{w:hetero(w,near) for w in range(4,201)} for key,near in [("fixed",False),("near_fair",True)]},MC=sim.monte(),environment={})
        record["enumeration"]=dict(sizes=sizes,word_pairs=pairs,rational_comparisons=comparisons,wire_budget_comparisons=sim.wire_checks(PS[0]),heterogeneous_physical_checks=sim.heterogeneous_oracle())
        publish(record)
    return "exhaustive word-pair DP; joint risks at w=200, both noise laws and coverages"
