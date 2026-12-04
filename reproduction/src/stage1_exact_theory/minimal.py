"""Two data qubits, a fixed noisy nondemolition check repeated three times."""

from src.stage1_exact_theory.separation import Q,product,optimum,vertices,P

import json

def run():
    table={}
    for x,y,a1,a2,b in product(range(2),repeat=5):
        z=x^y
        mass=Q(1)
        for bit,p in ((x,Q(1,400)),(y,Q(1,12)),(a1^z,Q(1,8)),(a2^z,Q(1,8)),(b^z,Q(1,8))):
            mass*=p if bit else 1-p
        table.setdefault((2*a1+a2,b),[Q(),Q()])[y]+=mass
    alpha=Q(9,10);f=(0,1,1,2)
    one=optimum(table,product(range(2),repeat=4),alpha)
    two=optimum(table,[f],alpha)
    assert two['risk']==optimum(table,[(0,1,2,3)],alpha)['risk']
    assert Q(two['risk'])<Q(1,100)<Q(one['risk'])
    # Independent dual check over every deterministic encoder/decoder pair.
    t,k=Q(one['slope']),Q(one['intercept'])
    checked=0
    for enc in product(range(2),repeat=4):
        for act in product((0,1,2),repeat=4):
            acc=err=Q()
            for (a,b),mass in table.items():
                decision=act[2*enc[a]+b]
                if decision<2:acc+=sum(mass);err+=mass[1-decision]
            assert err>=t*acc+k
            checked+=1
    choices=[(e/a,a,e,r) for a,e,r in vertices(table,f) if a>=alpha]
    det=min(choices)
    obj=dict(masses={str(k):list(map(str,m)) for k,m in table.items()},one=one,two=two,
             det=[str(det[0]),str(det[1]),str(det[2]),det[3]],dual_vertices=checked)
    return obj
