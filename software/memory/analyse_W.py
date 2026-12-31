"""Family with 0.005 for exact binomial risk intervals and 0.005 for matched tests."""
import simulate_W as w, paired_T as p
import numpy as np
import csv,json
from collections import Counter
from scipy.stats import beta,binomtest
CELLS=p.CELLS
M=sum(len(w.settings(n)) for n,t in CELLS)
K=M+len(CELLS)
P=sum((W>L)+(L<W<n) for n,t in CELLS for L,W in w.settings(n))
assert (M,K,P)==(899,924,1281)
tail=.005/(2*K)
def interval(e,N):
    return (float(beta.ppf(tail,e,N-e+1)) if e else 0.,
            float(beta.isf(tail,e+1,N-e)) if e<N else 1.)
def ci95(e,N):
    z=1.959963984540054
    v=e/N
    m=(v+z*z/(2*N))/(1+z*z/N)
    h=z*(v*(1-v)/N+z*z/(4*N*N))**.5/(1+z*z/N)
    return max(0.,m-h),min(1.,m+h)

def read(times=True):
    cells=json.loads((w.ROOT/'width_counts.json').read_text())['cells']
    tm={}
    if times:
        import timing_W
        data=json.loads((w.ROOT/'width_times.json').read_text())
        assert [(x['n'],x['T']) for x in data]==timing_W.CASES
        for c in data:
            n,t=c['n'],c['T']
            assert len(c['rows'])==len(w.settings(n))+1
            for r in c['rows']:
                assert len(r['us'])==20 and r['median']==np.median(r['us'])
                tm[n,t,r['L'],r['W']]=(r['median'],r['p95'])
    assert [(x['n'],x['T']) for x in cells]==CELLS
    out={}
    tests=0
    for c in cells:
        n,t,N=c['n'],c['T'],c['N']
        assert c['seed']==w.seed(n,t) and N==w.num(n,t)
        assert [(a['L'],a['W']) for a in c['rows']]==w.settings(n)
        d={}
        for a in c['rows']:
            L,W=a['L'],a['W']
            bits,Q=w.counts(n,t,L,W)
            v=a['hist']
            assert len(v)==16 and sum(v)==N and min(v)>=0
            def val(mask,x):return sum(k for i,k in enumerate(v) if i&mask==x)
            old,e,full,glob=[val(j,j) for j in (8,4,2,1)]
            lo,hi=interval(e,N)
            gl,gh=interval(glob,N)
            wil=ci95(e,N)
            row=dict(n=n,T=t,L=L,W=W,W0=w.w0(n,L),Wplus=w.wplus(n,L),N=N,bits=bits,Q_per_side=Q,
                Q_prefix=w.counts(n,t,L,n)[1],errors=e,risk=e/N,cp_lo=lo,cp_hi=hi,
                wilson95_lo=wil[0],wilson95_hi=wil[1],frontier_errors=old,prefix_errors=full,
                global_errors=glob,global_lo=gl,global_hi=gh,global_raw_A=c['raw_A'])
            for key,u,ref in [('F',8,old),('P',2,full)]:
                won,lost=val(4+u,u),val(4+u,4)
                assert ref-e==won-lost
                same=(key=='F' and W==L) or (key=='P' and W==n)
                if same:assert won+lost==0
                if not same and not (key=='P' and W==L):tests+=1
                adj=min(1.,P*binomtest(won,won+lost,.5).pvalue) if won+lost else 1.
                row.update({key+'_only_wrong':won,'W_only_wrong_vs_'+key:lost,
                            'p_adj_vs_'+key:adj,'vs_'+key:'same' if same else
                            'unclear' if adj>.005 else 'lower' if won>lost else 'higher'})
            for akey,idx in [('',(L,W)),('global_',(0,0))]:
                med,top=tm.get((n,t,*idx),('',''))
                row[akey+'median_us']=med
                row[akey+'p95_us']=top
            d[L,W]=row
        for (l,u),r in d.items():
            assert r['errors']>=0 and r['frontier_errors']==d[l,l]['errors']
            assert r['prefix_errors']==d[l,n]['errors'] and r['global_errors']==glob
        out[n,t]=d
    assert tests==P
    return out

def rule(d,which):
    return [x for (l,v),x in d.items() if v=={'F':l,'P':x['n'],'0':x['W0'],'+':x['Wplus']}[which]]
def minimum(d,which,target):
    a=rule(d,which)
    def first(col):return next((x['bits'] for x in a if x[col]<=target),None)
    return first('cp_lo'),first('risk'),first('cp_hi')
def saves(d,which,target):
    b=minimum(d,which,target)[-1]
    return b is not None and all(x['cp_lo']>target for x in rule(d,'F') if x['bits']<=b)
def report(group):
    for z in ('0','+'):
        for j in ('F','P'):
            print(z,j,'all',Counter(x['vs_'+j] for d in group.values() for x in rule(d,z)),
                  'L3',Counter(rule(d,z)[1]['vs_'+j] for d in group.values()))
        print('savings',z,[(e,sum(saves(d,z,e) for d in group.values())) for e in (.01,.001)])
    print('n T W0 W+ F W0 W+ P G, 1% upper F/0/+/P')
    for (n,t),d in group.items():
        a,b=rule(d,'0')[1],rule(d,'+')[1]
        print(n,t,a['W'],b['W'],a['frontier_errors'],a['errors'],b['errors'],b['prefix_errors'],a['global_errors'],
              [minimum(d,z,.01)[-1] for z in ('F','0','+','P')])
    for k in [(31,3),(31,31)]:
        d=group[k]
        for z in ('F','0','+','P'):
            print(k,z,minimum(d,z,.01),minimum(d,z,.001))
        for (l,u),x in d.items():
            if l not in (3,5,6,7) or l!=3 and u not in (l,x['W0'],x['Wplus'],x['n']):continue
            print(k,l,u,x['bits'],x['Q_per_side'],x['errors'],*[round(x[col]*100,5) for col in ('risk','cp_lo','cp_hi')],
                  x['vs_F'],x['vs_P'],round(x['median_us'] or 0,3))
if __name__=='__main__':
    group=read()
    report(group)
    rows=[r for d in group.values() for r in d.values()]
    with (w.ROOT/'width_results.csv').open('w',newline='',encoding='utf8') as f:
        u=csv.DictWriter(f,list(rows[0]))
        u.writeheader();u.writerows(rows)
