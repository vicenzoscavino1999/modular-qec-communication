"""Report reproducible statistical results for the paired circuit comparison."""
import os,sys,math,csv,json
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import beta, binomtest
from paired_T import N,CELLS,NVALS,widths,SEED,FAMILY,TARGETS,HERE
M=sum(len(widths(n))-1 for n,t in CELLS)
J=2*M+2*len(CELLS) # Global and L=n each once per cell
RPL=2*len(widths(31)) # extra held-out cell, including global, counting L=n just once
rate=FAMILY/2/(J+RPL)
def stats(e,N=N):
    z=1.959963984540054
    p=e/N
    u=1+z*z/N
    w=(p+z*z/(2*N))/u
    h=z*math.sqrt(p*(1-p)/N+z*z/(4*N*N))/u
    return [p,max(0,w-h) if e else 0,min(1,w+h) if e<N else 1,
            float(beta.ppf(rate/2,e,N-e+1)) if e else 0,
            float(beta.isf(rate/2,e+1,N-e)) if e<N else 1]
def table(payload,timing):
    data=payload['results']
    assert [(x['n'],x['T']) for x in data]==CELLS
    rows=[]
    for cell in data:
        n,T=cell['n'],cell['T']
        assert cell['shots']==N and cell['seed']==SEED+10000*n+10*T
        assert set(map(int,cell['counts']))==set(widths(n))
        for L in widths(n):
            v=cell['counts'][str(L)]
            assert sum(v)==N and min(v)>=0
            old=sum(v[4:]); new=sum(v[2:4])+sum(v[6:8]); glob=sum(v[1::2])
            gain=sum(v[4:6]); loss=sum(v[2:4])
            if L==n:assert gain==loss==0
            if L==2:g0=glob
            assert glob==g0 and old-new==gain-loss
            p=binomtest(gain,gain+loss,.5).pvalue if gain+loss else 1.
            direction='same' if L==n else 'unclear'
            if L<n and p*M<=FAMILY/2:direction='lower' if old>new else 'higher'
            row=dict(n=n,T=T,L=L,shots=N,bits=(L-1)*(T+1)+1,global_bits=cell['global_raw_A'],
                     old_only_error=gain,new_only_error=loss,net_saved=old-new,
                     mcnemar_p=p,bonferroni_p=min(1.,M*p),comparison=direction)
            for method,e in [('old',old),('new',new),('global',glob)]:
                row[method+'_errors']=e
                for a,b in zip(['risk','wilson95_low','wilson95_high','sim_low','sim_high'],stats(e)):
                    row[method+'_'+a]=b
                if timing:
                    method_name={'old':'Frontier','new':'Prefix','global':'Global'}[method]
                    record=timing[n,T,method_name,n if method=='global' else L]
                    for name in ('half_us','median_us','p95_us'):
                        val=record[name]
                        row[method+'_'+name]=round(val,5) if val is not None else ''
            rows.append(row)
    return rows

def threshold(group,key,goal):
    def first(s):return next((r['L'] for r in group if r[key+'_'+s]<=goal),None)
    return first('sim_low'),first('risk'),first('sim_high')

def win(group,goal):
    # If a tested candidate succeeds and ALL smaller/equal competitor widths
    # fail, this is valid even if risk is nonmonotone in L.
    def test(a,b):
        best=threshold(group,a,goal)[2]
        if best is None or best>9:return False
        return all(r[b+'_sim_low']>goal for r in group if r['L']<=best)
    return 'new' if test('new','old') else 'old' if test('old','new') else 'unresolved'

def load(with_time=True):
    timing={}
    if with_time:
        items=json.loads((HERE/'timings.json').read_text())
        assert len(items)==len(CELLS)
        for a in items:
            for x in a['times']:
                timing[a['n'],a['T'],x['method'],x['L']]=x
    payload=json.loads((HERE/'paired_counts.json').read_text())
    rows=table(payload,timing)
    groups={z:[r for r in rows if (r['n'],r['T'])==z] for z in CELLS}
    return payload,rows,groups

def report(rows,groups):
    print('shots',len(CELLS)*N,'risk intervals incl. confirmation',J+RPL,'paired tests',M,'simultaneous CI tails',rate/2)
    print('paired results',Counter(r['comparison'] for r in rows))
    print('primary L3',Counter(r['comparison'] for r in rows if r['L']==3))
    for goal in TARGETS:
        print('certified cost gain',goal,Counter(win(g,goal) for g in groups.values()))
    print('n T  L3 Old / New / Global   paired savings / harms  1% (old,new) ranges, certified gain')
    for (n,T),g in groups.items():
        r=g[1]
        print(n,T,r['old_errors'],r['new_errors'],r['global_errors'],r['old_only_error'],r['new_only_error'],threshold(g,'old',.01),threshold(g,'new',.01),win(g,.01))
    for r in groups[31,3]:
        print('n=31,T=3',r['L'],r['bits'],r['old_errors'],r['new_errors'],*[round(r[x]*100,4) for x in ('old_sim_low','old_sim_high','new_sim_low','new_sim_high')],r.get('old_median_us'),r.get('new_median_us'))
    print('reversals',[(r['n'],r['T'],r['L'],r['old_errors'],r['new_errors'],r['comparison']) for r in rows if r['new_errors']>r['old_errors']])
if __name__=='__main__':
    payload,rows,groups=load()
    report(rows,groups)
    with (HERE/'paired_results.csv').open('w',encoding='utf8',newline='') as handle:
        out=csv.DictWriter(handle,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
