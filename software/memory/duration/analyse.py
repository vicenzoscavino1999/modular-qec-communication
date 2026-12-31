"""Error intervals and paired comparisons across storage durations."""
from pathlib import Path
import csv,json,math
from math import log,log1p,ceil
from functools import lru_cache
import simulate as s
from scipy.stats import beta,binomtest
import numpy as np
OUT=s.HERE
SRC=OUT.parent
n=s.n
target=.01
new=s.T
old=(1,3,4,31)
Ts=sorted(old+new)
methods=('F','W+','P','W0')
data={}
first={}
globs={}
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def readjson(p):
    return json.loads(p.read_text(encoding='utf8'))
def close(x,y):
    assert math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=2e-12),(x,y)
@lru_cache(None)
def bounds(e,N,K):
    tail=.005/(2*K)
    lo=float(beta.ppf(tail,e,N-e+1)) if e else 0.
    hi=float(beta.isf(tail,e+1,N-e)) if e<N else 1.
    test=binomtest(e,N)
    check=test.proportion_ci(1-.005/K,method='exact')
    close(check.low,lo); close(check.high,hi)
    wil=test.proportion_ci(.95,method='wilson')
    return lo,hi,wil.low,wil.high
def load():
    obj=readjson(OUT/'counts.json')
    prev=readjson(SRC/'width_counts.json')
    assert obj['design']==s.design()
    assert [x['T'] for x in obj['cells']]==list(new)
    assert {k:prev['meta'][k] for k in ('local','link','link_channel','coverage','block','hist_index','versions')}=={
        k:obj['design'][k] for k in ('local','link','link_channel','coverage','block','hist_index','versions')}
    assert prev['meta']['cp']==prev['meta']['paired']==.005
    cells={c['T']:c for c in prev['cells'] if c['n']==n}
    assert sorted(cells)==list(old)
    cells.update({c['T']:c for c in obj['cells']})
    oldrows={(int(a['T']),a['rule']):a for a in readcsv(SRC/'budgets'/'budgets.csv')
           if a['study']=='B' and int(a['n'])==n}
    assert len(oldrows)==16
    assert not ({x['seed']+j for x in prev['cells'] for j in range(7)} &
                {x['seed']+j for x in obj['cells'] for j in range(4)})
    tests=0
    for t in Ts:
        c=cells[t]; N=c['N']
        part='duration' if t in new else 'width'
        K,M=(s.K,s.P) if t in new else (924,1281)
        pairs=s.settings(n) if t in new else s.w.settings(n)
        assert c['n']==n and c['checks']==6*len(pairs)
        assert [(a['L'],a['W']) for a in c['rows']]==pairs
        assert c['seed']==(s.seed if t in new else s.w.seed)(n,t)
        assert N==(s.N if t in new else s.w.num(n,t))
        rows={(a['L'],a['W']):a['hist'] for a in c['rows']}
        def marginal(v,u):return sum(z for j,z in enumerate(v) if j&u)
        for L,W in s.settings(n):
            a=rows[L,W]; assert len(a)==16 and min(a)>=0 and sum(a)==N
            fo,er,pr,gl=[marginal(a,u) for u in (8,4,2,1)]
            assert fo==marginal(rows[L,L],4) and pr==marginal(rows[L,n],4)
            # Same subset of failures in F, P and Global for every W at a given L.
            assert all(a[j]+a[j+4]==rows[L,L][j]+rows[L,L][j+4] for j in range(16) if not j&4)
            assert globs.setdefault(t,(gl,N,*bounds(gl,N,K)))==(gl,N,*bounds(gl,N,K))
            lo,hi,wl,wh=bounds(er,N,K)
            bits,Q=s.w.counts(n,t,L,W)
            assert bits==(L-1)*(t+1)+1 and Q==(15*(W-1)+L-1)*(t+1)
            r=dict(series=part,n=n,T=t,N=N,L=L,W=W,bits=bits,Q_per_side=Q,errors=er,risk=er/N,
                sim_lo=lo,sim_hi=hi,wilson95_lo=wl,wilson95_hi=wh,global_errors=gl,global_sim_hi=globs[t][3],
                fits='yes' if hi<=target else 'no' if lo>target else 'unresolved')
            for name,u,z in [('F',8,fo),('P',2,pr)]:
                win=sum(v for j,v in enumerate(a) if j&u and not j&4)
                loss=sum(v for j,v in enumerate(a) if not j&u and j&4)
                assert win-loss==z-er
                same=W==(L if name=='F' else n)
                if same: assert win+loss==0
                if t in new and not same and not (name=='P' and W==L):tests+=1
                padj=min(1.,M*binomtest(win,win+loss,.5).pvalue) if win+loss else 1.
                r.update({name+'_only_wrong':win,'W_only_wrong_vs_'+name:loss,
                          'p_adj_vs_'+name:padj,'vs_'+name:'same' if same else
                          'unclear' if padj>.005 else 'lower' if win>loss else 'higher'})
            for m,v in [('F',L),('W+',L+5),('P',n),('W0',max(5,L))]:
                if W==v:data[t,m,L]=dict(rule=m,**r)
        for m in methods:
            arr=[data[t,m,L] for L in s.Ls]
            i,j,k=[next(r for r in arr if r[key]<=target) for key in ('sim_lo','risk','sim_hi')]
            assert i['bits']<=j['bits']<=k['bits']
            first[t,m]=(i,k)
            for r in arr:
                r.update(possible_bits=i['bits'],point_bits=j['bits'],certified_bits=k['bits'],
                    resolved_grid=int(i==k),certified_per_round=k['bits']/t,certified_log_norm=k['bits']/(t*log1p(t)))
            if t in old:
                a=oldrows[t,m]
                for key in ('possible_bits','point_bits','certified_bits','N','errors','W','L','sim_lo','sim_hi'):
                    close(a[key],k[key])
    assert tests==s.P and len(data)==len(Ts)*len(methods)*len(s.Ls)
    with (OUT/'results.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(next(iter(data.values()))))
        writer.writeheader()
        writer.writerows(data[t,m,L] for t in Ts for m in methods for L in s.Ls)
    print('T  Global   W+ intervals: first plausible, first passing, errors, upper%, F/P tests  |  F P W0 ranges')
    for t in Ts:
        a,r=first[t,'W+']
        print(t,globs[t][0],a['bits'],r['bits'],r['errors'],round(100*r['sim_hi'],4),r['vs_F'],r['vs_P'],
              ' | ',[[v['bits'] for v in first[t,m]] for m in ('F','P','W0')])
    print('PASS',len(data),'rows,',tests,'new tests,',sum(c['checks'] for c in obj['cells']),'reference checks')



def verify_examples():
    for t in new+(31,):
        # Ejemplos descriptivos de redondeo en el tramo T >= 6. Aritmética entera.
        linear=next(L for L in s.Ls if 4*((L-1)*(t+1)+1)>=17*t)
        logarithmic=3+next(j for j in range(10) if 4**j>=t)
        assert linear==logarithmic==first[t,'W+'][1]['L']
    assert all(globs[t][0]==0 and globs[t][3]<.0001094 for t in new)
    assert all(first[t,'P'][1]['bits']==first[t,'W+'][1]['bits'] for t in Ts)
    assert [t for t in new if first[t,'W+'][1]['bits']<first[t,'F'][0]['bits']]==[12,16,24]
    for t in new:
        r=first[t,'W+'][1]
        assert r['vs_F']=='lower' and r['vs_P']=='unclear'
        assert .65<1-r['Q_per_side']/first[t,'P'][1]['Q_per_side']<.70
if __name__=='__main__':
    load()
    verify_examples()
