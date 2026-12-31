"""Summarize the independent circuit shots and verify all paired controls."""
from experiment import DATA, HERE, SIZES, BATCH, SEED, seed, np, json, Counter
from scipy.stats import beta
import csv
from math import sqrt
PROBS=('overflow','diff','cap_diff','risk','cap_risk','skip_risk')
# Family covers every size and each named binomial observable, including zeros.
TAIL=.01/(2*len(SIZES)*len(PROBS))
def interval(k,N):
    return [float(beta.ppf(TAIL,k,N-k+1)) if k else 0.,
            float(beta.isf(TAIL,k+1,N-k)) if k<N else 1.]
def freq(x):return int(np.count_nonzero(x))
def avg(x):return float(np.mean(x))
def se(x):return float(np.std(x,ddof=1)/sqrt(len(x)))
def readjson(s):return json.loads((DATA/s).read_text())
def cell(n):
    with np.load(DATA/f'{n:02d}.npz') as f:t={k:f[k] for k in f.files}
    a=json.loads(str(t.pop('meta')))
    N=a['N']
    assert (n,n,100000,seed(n),seed(n)+1,BATCH)==tuple(a[k] for k in ('n','T','N','seed','hidden_seed','batch'))
    ages,cutages=t.pop('by_age'),t.pop('cutby_age')
    assert ages.shape==cutages.shape==(n,)
    assert all(k.shape==(N,) for k in t.values())
    C=t['changes'];X=t['cut'];b=t['late']
    assert np.array_equal(C==0,b==n+1)
    assert np.array_equal(t['age_max']==0,C==0)
    assert np.array_equal(t['cutage_max']==0,X==0)
    assert C.sum()==ages.sum() and X.sum()==cutages.sum()
    assert int(ages[0])==int(t['delta_age1'].sum())
    assert np.all((t['age_max']<=n)&(t['cutage_max']<=n))
    assert np.array_equal(t['decoded'],t['original'])
    exceed=b>2*n
    assert np.array_equal(t['capped'],np.where(exceed,t['skip'],t['decoded']))
    if n<=11:
        with np.load(DATA/f'exact_pair_{n:02d}.npz') as q:
            for k in q.files:assert np.array_equal(t[k][:len(q[k])],q[k]),(n,k)
    p=dict(overflow=freq(exceed),diff=freq(t['decoded']^t['original']),cap_diff=freq(t['capped']^t['original']),
           risk=freq(t['original']^t['truth']),cap_risk=freq(t['capped']^t['truth']),skip_risk=freq(t['skip']^t['truth']))
    assert tuple(p)==PROBS
    row=dict(n=n,N=N,old=n*(n-1),changed=int(C.sum()),nonzero=freq(C),mean_changes=avg(C),se_changes=se(C),
             changes_per_n=avg(C)/n,changes_per_position=avg(C)/(n*(n-1)),max_changes=int(max(C)),
             age1=int(ages[0]),age2=int(ages[1]),age1_share=float(ages[0]/ages.sum()),age12_share=float(ages[:2].sum()/ages.sum()),
             deepest=int(max(t['age_max'])),cut_changes=int(X.sum()),cut_nonzero=freq(X),mean_cut=avg(X),se_cut=se(X),
             cut_age1_share=float(cutages[0]/cutages.sum()),cut_zero_contacts_changed=freq((X==0)&(C>0)),
             literal_early=a['literal_early'],literal_late=a['literal_late'],full=n*n,early=n*(n-1),late_mean=avg(b),late_se=se(b),
             p50=int(np.quantile(b,.5,method='inverted_cdf')),p95=int(np.quantile(b,.95,method='inverted_cdf')),
             p99=int(np.quantile(b,.99,method='inverted_cdf')),late_max=int(max(b)),total_mean=n*(n-1)+avg(b),
             capped_mean=avg(np.where(exceed,n+1,b)),late_cap=2*n,skip_diff=freq(t['skip']^t['original']),
             queries=(n//2+1)*(n-1)*(n+1),queries_late=(n//2+1)*(n-1),**p)
    for key,val in p.items():
        row[key+'_lo'],row[key+'_hi']=interval(val,N)
    assert row['literal_early']==6+row['early']+a['inside']+a['cut_size']
    assert row['literal_late']==6+n+a['cut_size']
    return row,dict(meta=a,ages=ages.tolist(),cut_ages=cutages.tolist(),
                    counts_late=dict(sorted(Counter(b.tolist()).items())),counts_changes=dict(sorted(Counter(C.tolist()).items())))
def summarize():
    records=[];details={}
    for n in SIZES:
        row,details[n]=cell(n)
        records.append(row)
    with (HERE/'results.csv').open('w',newline='',encoding='utf8') as dest:
        w=csv.DictWriter(dest,fieldnames=records[0].keys());w.writeheader();w.writerows(records)
    cases=Counter()
    for n in [3,5,7,9,11]:
        r=readjson(f'exact_{n:02d}.json')
        assert r['shots']==2048 and r['counts']['mismatch_literal']==0
        cases.update(r['counts'])
    for n in [7,11,15,21,31]:
        r=readjson(f'cube_{n:02d}.json')
        assert r['shots']==64 and r['counts']['exact_contact_frame_mismatch']==0
        if n<=11:
            assert r['matched_across_all_edges']
        else:
            cases.update({**{k:r['counts'][k] for k in ['cases','cut_flips','contact_flips']},'exposed_bits':r['counts']['bits']})
    replay=readjson('replay31.json')
    assert sum(r['cut_zero_contacts_changed'] for r in records)==1
    assert not replay['lex']['detached'] and replay['unit']['detached']
    total=dict(blocks=sum(r['N'] for r in records),checked_bits=sum(r['full']*r['N'] for r in records),
               unequal=sum(r['diff'] for r in records),overflow=sum(r['overflow'] for r in records),
               cap_diff=sum(r['cap_diff'] for r in records),literal_controls={k:cases[k] for k in ('cases','cut_flips','contact_flips','exposed_bits')},
               caught_ties=readjson('labels_07.json')['counts'],paired_lex={k:cases[k] for k in (
                   'literal_vs_pymatching_packet','literal_vs_pymatching_frame','updates_differ')})
    test_info=dict(family_alpha=.01,sizes=SIZES,binomial_endpoints=PROBS,each_tail=TAIL,N_each=100000,
                   method='Two-sided exact binomial Clopper-Pearson intervals with Bonferroni correction. Counts use shots as units. SE columns are descriptive.')
    (HERE/'details.json').write_text(json.dumps(dict(total=total,inference=test_info,by_n=details),indent=2)+'\n')
    return records,details,total

if __name__=='__main__':
    records,details,total=summarize()
    print(total)
    for r in records:print(*(r[k] for k in ('n','mean_changes','age1_share','late_mean','p95','p99','late_max','overflow','cap_diff','risk','skip_risk','cap_risk')))
    print(records[-1])
