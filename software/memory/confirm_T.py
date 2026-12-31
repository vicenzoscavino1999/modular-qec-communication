"""Held-out check at n=31, T=3. Independent from all 25 discovery cells."""
from concurrent.futures import ProcessPoolExecutor
import json
import paired_T as p
from analyse_T import stats, win, threshold
def run(j):
    p.SEED=1841270000+1000*j
    return p.task((31,3,100000))

def summary(shards):
    assert len(shards)==4
    assert len({r['seed'] for r in shards})==4
    assert all((r['n'],r['T'],r['shots'],r['seed'])==(31,3,100000,1841580030+1000*i) for i,r in enumerate(shards))
    assert all(r['global_raw_A']==shards[0]['global_raw_A'] for r in shards)
    group=[]
    for L in p.widths(31):
        v=[sum(r['counts'][str(L)][i] for r in shards) for i in range(8)]
        assert sum(v)==400000
        row=dict(L=L,bits=4*(L-1)+1,old_only_error=sum(v[4:6]),new_only_error=sum(v[2:4]))
        if L==31: assert not any(v[2:6])
        for key,e in [('old',sum(v[4:])),('new',sum(v[2:4])+sum(v[6:])),('global',sum(v[1::2]))]:
            row[key+'_errors']=e
            for k,a in zip(['risk','wilson95_low','wilson95_high','sim_low','sim_high'],stats(e,400000)):
                row[key+'_'+k]=a
        group.append(row)
    assert len({r['global_errors'] for r in group})==1
    return group

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        shards=list(pool.map(run,range(4)))
    group=summary(shards)
    (p.HERE/'confirmation.json').write_text(json.dumps(dict(shards=shards,results=group),indent=1)+'\n',encoding='utf8')
    for r in group:
        print(r['bits'],r['old_errors'],r['new_errors'],r['global_errors'],r['old_only_error'],r['new_only_error'],
              *[round(r[j]*100,5) for j in ('old_sim_low','old_sim_high','new_sim_low','new_sim_high')])
    for goal in p.TARGETS:print(goal,threshold(group,'old',goal),threshold(group,'new',goal),win(group,goal))
