from fractions import Fraction as F
from src.common import load, work
from . import verificar_g3_19c as sim
from .peine_dp_exacto import basic, evaluate, PS, hetero
def run(full=False):
    sim.WORK.mkdir(exist_ok=True)
    gold=load("comb_exact_dp")
    for w in (range(1,13) if full else (4,6)):
        counts=sim.enumerate_types(w)
        for p in (*PS,F(1,4)):sim.direct(w,counts,p)
    for p in PS:
        risks=evaluate(basic(200,p,"joint"))[0]
        for a,r in risks.items():assert str(r)==gold["homogeneous"][str(p)]["rows"]["200"]["modes"]["joint"][a]["rational"]
    if not full:
        import json
        assert json.loads(json.dumps(sim.monte()))==gold["MC"]
    if full:
        from .figura_g3_19c import publish
        record=dict(homogeneous=sim.sweep(),heterogeneous={key:{w:hetero(w,near) for w in range(4,201)} for key,near in [("fixed",False),("near_fair",True)]},MC=sim.monte(),environment={})
        record["enumeration"]=dict(wire_budget_comparisons=sim.wire_checks(PS[0]),heterogeneous_physical_checks=sim.heterogeneous_oracle())
        publish(record)
    return "exhaustive word-pair DP; joint risks at w=200, both noise laws and coverages"
