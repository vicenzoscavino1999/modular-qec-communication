from models.common import load
from .controls import validate
from . import circuit as sim
import json
def run(full=False,workers=4):
    checks=validate()
    record=load("circuit_2p1d")
    assert json.loads(json.dumps(checks))==record["unit_tests"]
    point=next(row for row in record["points"] if row["d"]==row["T"]==3 and row["mult"]==1)
    assert sim.prefix_hash((3,3,point["p_code"],1))==point["paired_prefix_sha256"]
    if full:
        from .analysis import finish
        sim.sweep(workers);sim.controls(workers);finish(checks)
    return "Stim rotated X/Z memories; d=3 collision; d=5 isolated catalogue 0/3,356"
