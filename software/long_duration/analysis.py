"""Recompute the two duration tests and the separate affine implication."""
from pathlib import Path
import csv, os, json, math, io, hashlib
from fractions import Fraction
from functools import lru_cache
root=Path(__file__).resolve().parent
if not __debug__:raise RuntimeError('Run without -O')
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from scipy.stats import beta, binomtest

def sha(b):return hashlib.sha256(b).hexdigest()
design=(root/'design.json').read_bytes()
assert sha(design)=='b68c637e25195d9667b1a52bd8cc0515e9235a062b2ffbd53444cda114423564'
d=json.loads(design)
memory=root.parent/'memory'
N=d['independent_blocks_per_T']
assert d['T']==[96,128] and d['n']==31 and d['widths']==[[l,l+5] for l in range(2,10)]
assert N==d['shards']*d['blocks_per_shard']==200000
alpha1=Fraction(6,1000)/4
alpha2=Fraction(3,1000)/14
alpham=Fraction(1,1000)/2
assert 4*alpha1+14*alpha2+2*alpham==Fraction(1,100)
def cost(t,l):return (l-1)*(t+1)+1
def rules(t):
    lin=next(l for l in range(2,32) if 4*cost(t,l)>=17*t)
    log=3+next(j for j in range(32) if 4**j>=t)
    return lin,log
def summary(statuses):
    # Lower envelope over non-excluded widths and first width with upper limit <= target.
    possible=next((l for l in range(2,10) if statuses[l]!='no'),None)
    passing=next((l for l in range(2,10) if statuses[l]=='yes'),None)
    return possible,passing
def prediction(statuses,l):
    if statuses[l]=='no' or 'yes' in (statuses[k] for k in range(2,l)):return 'excluida'
    if summary(statuses)==(l,l):return 'resuelta'
    return 'sin resolver'
@lru_cache(None)
def integer_limits():
    # At p = 1/100 the binomial masses have common denominator 100**N.
    den=100**N
    val=99**N
    total=0
    low={}
    high={}
    for k in range(N+1):
        for a in (alpha1,alpha2):
            if 2*a.denominator*total<=a.numerator*den: low[a]=k-1
            if 2*a.denominator*(den-total)<a.numerator*den: high.setdefault(a,k)
        if len(high)==2:break
        total+=val
        val,rem=divmod(val*(N-k),99*(k+1))
        assert rem==0
    return {a:(low[a],high[a]) for a in (alpha1,alpha2)}
def ci(k,l):
    a=alpha1 if l in (6,7) else alpha2
    tail=float(a/2)
    lower=0. if k==0 else float(beta.ppf(tail,k,N-k+1))
    upper=1. if k==N else float(beta.isf(tail,k+1,N-k))
    status='yes' if upper<=.01 else 'no' if lower>.01 else 'unresolved'
    lo,hi=integer_limits()[a]
    assert status==('yes' if k<=lo else 'no' if k>=hi else 'unresolved')
    return lower,upper,status
def paired(a,b):
    # Two-sided exact McNemar probability and Bonferroni across the two comparisons.
    m=a+b
    v=cum=1
    for j in range(1,min(a,b)+1):
        v,rest=divmod(v*(m-j+1),j)
        assert rest==0
        cum+=v
    den=1<<m
    exact=min(den,2*cum)
    if m:
        val=binomtest(a,m,.5).pvalue
        if val>1.e-270:assert math.isclose(val,exact/den,rel_tol=1.e-9)
    return dict(only6=a,only7=b,log10p=math.log10(exact)-m*math.log10(2),
                log10p_adj=math.log10(min(2*exact,den))-m*math.log10(2),
                significant=(exact*alpham.denominator<=den*alpham.numerator))
def historic():
    with (memory/'duration/results.csv').open(encoding='utf8',newline='') as f:
        cells=[r for r in csv.DictReader(f) if r['rule']=='W+' and int(r['n'])==31]
    past={}
    for t in [6,8,12,16,24,31]:
        sr={int(r['L']):r for r in cells if int(r['T'])==t}
        state={l:r['fits'] for l,r in sr.items()}
        a,b=summary(state)
        assert b==rules(t)[0]==rules(t)[1]
        assert int(sr[b]['certified_bits'])==cost(t,b)
        past[t]=(a,b)
    return past

def analyze():
    raw=json.loads((root/'counts.json').read_text(encoding='utf8'))
    assert raw['design']==sha(design) and len(raw['counts'])==8
    assert len({r['labels_digest'] for r in raw['counts']})==8
    assert len({r['seed']+j for r in raw['counts'] for j in [0,1]})==16
    rows=[]
    tests={}
    grids={}
    for t in d['T']:
        h=raw['checks'][str(t)]
        assert h['circuit']['measurements']==h['setup']['reference_bits'] and h['setup']['scalar_tests']==48
        assert h['circuit']['source']==d['software'] and h['circuit']['detectors']==930*(t+1)
        runs=sorted((r for r in raw['counts'] if r['T']==t),key=lambda r:r['shard'])
        assert [r['seed'] for r in runs]==d['seed'][str(t)]
        for i,r in enumerate(runs):
            assert r['design']==sha(design) and r['shard']==i and r['N']==sum(r['hist'])==50000
            assert len(r['hist'])==512 and all(type(v)==int and v>=0 for v in r['hist'])
        hist=[sum(c) for c in zip(*(r['hist'] for r in runs),strict=True)]
        assert sum(hist)==N
        state={}
        errors={}
        for l in range(1,10):  # bin bit 0 is Global
            k=sum(v for j,v in enumerate(hist) if (j>>(l-1))&1)
            lo,hi,status=ci(k,l)
            if l>1:
                state[l]=status
                errors[l]=k
            rows.append(dict(T=t,method='W+' if l>1 else 'Global',L=l if l>1 else '',W=l+5 if l>1 else '',
                             bits=cost(t,l) if l>1 else '',reads_per_module=(15*(l+4)+l-1)*(t+1) if l>1 else '',
                             blocks=N,errors=k,risk=k/N,lower=lo,upper=hi,status=status))
        a,b=summary(state)
        lin,log=rules(t)
        assert d['packets'][str(t)]==[cost(t,lin),cost(t,log)] and (lin,log)==(6,7)
        grids[t]=dict(possible=a,passing=b,linear=prediction(state,lin),logarithmic=prediction(state,log))
        both=sum(v for j,v in enumerate(hist) if j&32 and j&64)
        tests[t]=paired(errors[6]-both,errors[7]-both)
        tests[t]['both']=both
        tests[t]['gain_pp']=100*(errors[6]-errors[7])/N
    return rows,tests,grids

def affine(rows):
    # Additional finite implication, formulated before inspecting new counts.
    # Retain all 140 historical intervals in the union bound to allow selection.
    # No test, retuning, new shots or modification of the primary endpoints.
    prior=json.loads((memory/'duration/counts.json').read_bytes())
    h=prior['design']
    assert h['N']==100000 and h['T']==[6,8,12,16,24] and (h['cp'],h['K'])==(.005,140)
    assert h['cp_tail']==.005/280 and h['local']==.001 and h['link']==.01 and h['coverage']==1
    assert not {s+j for s in h['seeds'] for j in range(4)} & {s+j for t in d['seed'].values() for s in t for j in range(4)}
    historical={}
    for t in (8,16):
        c=next(v for v in prior['cells'] if v['T']==t)
        for l in (2,3,4,5):
            r=next(v for v in c['rows'] if v['L']==l and v['W']==l+5)
            k=sum(m for j,m in enumerate(r['hist']) if j&4)
            low=float(beta.ppf(h['cp_tail'],k,h['N']-k+1))
            high=float(beta.isf(h['cp_tail'],k+1,h['N']-k))
            assert (low>.01 if l<5 else high<=.01)
            historical[t,l]=(low,high)
    # On an upward-quantized affine rule g(t), first admissible L=5 at t=8,16
    # implies g(8)>28, g(16)<=69. Thus g(t)<69+(t-16)*41/8 for t>16.
    # The weak inequality extends to concave g and ties. For any constant
    # fractional threshold, subtract delta*(t+1) from g; concavity is preserved.
    upper8=cost(8,4)
    upper16=cost(16,5)
    bounds={}
    for t in d['T']:
        bound=upper16+(t-16)*Fraction(upper16-upper8,8)
        assert bound.denominator==1 and bound<cost(t,6)
        cells=[r for r in rows if r['T']==t and r['L'] in range(2,7)]
        assert len(cells)==5
        bounds[t]=dict(affine_upper=int(bound),necessary_over=cost(t,6),
                       excluded=all(r['lower']>.01 for r in cells))
    # The 10 selected new intervals are two primaries + eight secondaries.
    union=Fraction(5,1000)+2*alpha1+8*alpha2
    assert union==Fraction(17,1750)
    return bounds,float(union)

def compare(new,old):
    if isinstance(new,dict):
        assert new.keys()==old.keys()
        for k,v in new.items():compare(v,old[k])
    elif isinstance(new,list):
        for x,y in zip(new,old,strict=True):compare(x,y)
    elif isinstance(new,float):
        assert math.isclose(new,float(old),rel_tol=1e-10,abs_tol=1e-14),(new,old)
    else:
        assert new==old,(new,old)

def check():
    past=historic()
    assert [cost(t,past[t][1]) for t in past]==[29,37,53,69,126,161]
    rows,tests,grids=analyze()
    bounds,union=affine(rows)
    data=dict(sha256_counts=sha((root/'counts.json').read_bytes()),
              thresholds={'L=6 or 7':integer_limits()[alpha1],'secondary':integer_limits()[alpha2]},
              comparisons=tests,grid=grids,additional_affine=bounds,affine_union_bound=union)
    assert data['sha256_counts']=='69e2ed8dbf9562a06922fe788c7602ed67c097a19c12c56cb23c07ba20bd41cc'
    compare(json.loads(json.dumps(data)),json.loads((root/'comparison.json').read_bytes()))
    with (root/'risks.csv').open(encoding='utf8',newline='') as f:
        for x,y in zip(rows,csv.DictReader(f),strict=True):
            compare({k:str(v) if not isinstance(v,float) else v for k,v in x.items()},y)
    for t,L,b in ((96,7,583),(128,8,904)):
        assert grids[t]['passing']==grids[t]['possible']==L and cost(t,L)==b
        assert bounds[t]['excluded'] and tests[t]['significant']
    return rows,tests,grids

if __name__=='__main__':
    rows,tests,grids=check()
    for t,u in grids.items():
        l=u['passing']
        print(f'PASS {t} rounds, first resolved width {l}, {cost(t,l)} bits at 1% risk')
