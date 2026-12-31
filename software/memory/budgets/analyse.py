"""Minimum report sizes for paired duration, width and confirmation samples."""
import csv, json, math, re
from pathlib import Path
from collections import defaultdict, Counter
from functools import lru_cache
from math import log, log1p, ceil
import numpy as np
from scipy.stats import binomtest

OUT = Path(__file__).resolve().parent
SRC = OUT.parent
ns = [5,7,9,11,15,21,31]
cells = [(n,t) for n in ns for t in sorted({1,3,ceil(log(n)),n})]
target = .01
METHODS = {'A':['F','P'], 'B':['F','W0','W+','P'], 'R':['F','P']}
data = defaultdict(list)
global_ref = {}
def js(f):
    return json.loads((SRC / (f+'.json')).read_text(encoding='utf8'))
def read(f):
    with (SRC / (f+'.csv')).open(encoding='utf-8-sig',newline='') as obj:
        return list(csv.DictReader(obj))
def same(a,b):
    assert math.isclose(float(a),float(b),rel_tol=2e-7,abs_tol=2e-12), (a,b)
@lru_cache(None)
def interval(e,N,K):
    # Inversión binomial exacta independiente. Mismo presupuesto que el estudio original.
    test=binomtest(e,N)
    cp=test.proportion_ci(confidence_level=1-.005/K,method='exact')
    wi=test.proportion_ci(confidence_level=.95,method='wilson')
    return cp.low,cp.high,wi.low,wi.high
def count(v,mask,N):
    assert sum(v)==N and min(v)>=0
    return sum(e for i,e in enumerate(v) if i&mask)
def add(key,L,W,N,e,b,lo,hi,raw,pr=None,wil=None):
    study,n,t,m=key
    assert b==(L-1)*(t+1)+1 and 2<=L<=W<=n
    a,c,u,v=interval(e,N,924 if study=='B' else 398)
    same(lo,a);same(hi,c)
    if pr is not None:same(pr,e/N)
    if wil is not None:same(wil[0],u);same(wil[1],v)
    r=dict(L=L,W=W,N=N,e=e,b=b,lo=float(lo),hi=float(hi),risk=e/N,wl=u,wh=v,x=b/t)
    data[key].append(r)
    tag=key[:3]
    assert global_ref.setdefault(tag,raw)==raw

a,b,c=js('paired_counts'),js('width_counts'),js('confirmation')
assert a['meta']['rates']==[.001,.01] and b['meta']['local']==.001 and b['meta']['link']==.01
assert a['meta']['coverage']==b['meta']['coverage']==1
assert b['meta']['cp']==.005 and a['meta']['independent_fwer']==.01
assert 'depolarizing Bell' in a['meta']['channel'] and b['meta']['link_channel']=='depolarizing'
ar=read('paired_results')
br=read('width_results')
assert (len(ar),len(br),len(c['results']))==(190,899,9)
A={(x['n'],x['T']):x for x in a['results']}
B={(x['n'],x['T']):x for x in b['cells']}
assert sorted(A)==sorted(B)==cells and len(A)==len(a['results'])==len(b['cells'])
shards=c['shards']
assert len(shards)==4 and all((x['n'],x['T'],x['shots'])==(31,3,100000) for x in shards)
assert len({x['seed'] for x in [*A.values(),*B.values(),*shards]})==54
for study,rows in [('A',ar),('R',c['results'])]:
    for r in rows:
        n,t,N=(31,3,400000) if study=='R' else tuple(int(r[k]) for k in ('n','T','shots'))
        L=int(r['L'])
        chunks=shards if study=='R' else [A[n,t]]
        assert sum(z['shots'] for z in chunks)==N
        v=np.sum([z['counts'][str(L)] for z in chunks],axis=0).tolist()
        assert len(v)==8
        g=count(v,1,N)
        assert int(r['global_errors'])==g
        for m,k,mask in [('F','old',4),('P','new',2)]:
            e=count(v,mask,N)
            assert e==int(r[k+'_errors'])
            add((study,n,t,m),L,L if m=='F' else n,N,e,int(r['bits']),r[k+'_sim_low'],r[k+'_sim_high'],
                (g,N,chunks[0]['global_raw_A']),r[k+'_risk'],[r[k+'_wilson95_'+s] for s in ('low','high')])
hist={(n,t,r['L'],r['W']):r['hist'] for (n,t),z in B.items() for r in z['rows']}
assert len(hist)==len(br)
for r in br:
    n,t,L,W,N=[int(r[k]) for k in ('n','T','L','W','N')]
    v=hist.pop((n,t,L,W))
    assert len(v)==16 and N==B[n,t]['N'] and 2<=L<=W<=n
    f,e,p,g=[count(v,mask,N) for mask in (8,4,2,1)]
    assert [f,e,p,g]==[int(r[k]) for k in ('frontier_errors','errors','prefix_errors','global_errors')]
    assert int(r['bits'])==(L-1)*(t+1)+1 and int(r['Q_per_side'])==(n//2*(W-1)+L-1)*(t+1)
    same(e/N,r['risk'])
    same(interval(e,N,924)[0],r['cp_lo']); same(interval(e,N,924)[1],r['cp_hi'])
    w0=max(L,ceil((log(n)+L*log(1.001))/log(2.2022)))
    wp=min(n,L+ceil(log(n)/log(2.2022)))
    assert (w0,wp)==(int(r['W0']),int(r['Wplus']))
    for m,u in [('F',L),('W0',w0),('W+',wp),('P',n)]:
        if W==u:
            add(('B',n,t,m),L,W,N,e,int(r['bits']),r['cp_lo'],r['cp_hi'],
                (g,N,B[n,t]['raw_A']),r['risk'],(r['wilson95_lo'],r['wilson95_hi']))
assert not hist and len(data)==152
for (s,n,t,m),rows in data.items():
    rows.sort(key=lambda x:x['L'])
    Ls=set(range(2,min(n,9)+1))
    if s!='B':Ls.add(n)
    assert [r['L'] for r in rows]==sorted(Ls)
    assert all(r['N']==(400000 if s=='R' or (s,n,t)==('B',31,3) else 50000) for r in rows)
assert [sum(v[1] for k,v in global_ref.items() if k[0]==s) for s in ('A','R','B')]==[1250000,400000,1600000]

# Primer paquete compatible, primero observado y primero respaldado por el límite superior.
# No se interpola ni se supone que el error sea monótono.
def first(rows,col):
    return next((x for x in rows if x[col]<=target),None)
budgets={}
for key,rows in sorted(data.items()):
    s,n,t,m=key
    possible,point,upper=(first(rows,col) for col in ('lo','risk','hi'))
    # Each budget rule has at least one feasible choice.
    assert upper is not None and possible['b']<=point['b']<=upper['b']
    i,j=possible['b'],upper['b']
    result={'study':s,'n':n,'T':t,'rule':m,'N':upper['N'],'possible_bits':i,'point_bits':point['b'],
            'certified_bits':j,'resolved_grid':int(i==j),'L':upper['L'],'W':upper['W'],
            'errors':upper['e'],'risk':upper['risk'],'sim_lo':upper['lo'],'sim_hi':upper['hi'],
            'possible_per_round':i/t,'certified_per_round':j/t,
            'possible_log_norm':i/(t*log1p(t)),'certified_log_norm':j/(t*log1p(t))}
    budgets[key]=result
def cost(s,n,t,m):
    return budgets[s,n,t,m]['certified_bits']
assert [cost('B',31,t,'W+') for t in (1,3,4,31)]==[5,9,16,161]
# Comparación de las 25 filas con la copia del suplemento disponible en el proyecto.
source=SRC.parent/'modular_qec'/'nphys_values.tex'
if source.exists():
    tab=source.read_text(encoding='utf8').split('ev@durationTable')[1].split('\\bottomrule')[0]
    seen=set()
    for line in tab.splitlines():
        if re.match(r'^\d+ & ',line):
            vals=[int(re.sub(r'\D','',v)) for v in line.split('&')]
            n,t=vals[:2]
            assert vals[-2:]==[cost('B',n,t,k) for k in ('F','W+')]
            seen.add((n,t))
    assert seen==set(cells)
    print('S7 checked',len(seen))
with (OUT/'budgets.csv').open('w',encoding='utf8',newline='') as f:
    out=csv.DictWriter(f,list(next(iter(budgets.values()))))
    out.writeheader();out.writerows(budgets.values())
print('Rows A / repeat / B',len(ar),len(c['results']),len(br),'| cases per rule',len(budgets))
print('Ties unresolved at 1%',Counter((k[0],k[-1]) for k,v in budgets.items() if not v['resolved_grid']))
for s in METHODS:
    print(s,'Global zero events',sum(v[0]==0 for k,v in global_ref.items() if k[0]==s))
for m in ('F','W0','W+','P'):
    print(m,[cost('B',31,t,m) for t in (1,3,4,31)])

assert sum(cost('B',n,t,'W+')<budgets['B',n,t,'F']['possible_bits'] for n,t in cells)==12
assert all(cost('B',n,t,'W+')==cost('B',n,t,'P') for n,t in cells)
assert sum(budgets['B',n,t,'W+']['W']<n for n,t in cells)==20
for sample in ('A','R','B'):
    assert data[sample,31,3,'P'][1]['b']==9
    assert global_ref[sample,31,3][0]==0
