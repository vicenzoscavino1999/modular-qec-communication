"""Rebuild the predeclared family of 27 intervals from paired outcomes."""
from pathlib import Path
import sys, json, hashlib, csv, io
import numpy as np
from scipy.stats import beta, binom
ROOT=Path(__file__).resolve().parent
BASE=ROOT/'results'
cfg=json.loads((ROOT/'design.json').read_text(encoding='utf8'))
sha=hashlib.sha256((ROOT/'design.json').read_bytes()).hexdigest()
assert sha=='b41e1f89412dabb955607a04541573672c52f8d737d8a14fa96f4938290ffcfb'
pairs=list(map(tuple,cfg['pairs_W_L']))
n=cfg['total_blocks']
tail=cfg['family_alpha']/(2*cfg['intervals'])
assert cfg['intervals']==len(pairs)*3==27 and n==400000

def cp(k):
    low=beta.ppf(tail,k,n-k+1) if k else 0.
    high=beta.isf(tail,k+1,n-k) if k<n else 1.
    assert not k or abs(binom.sf(k-1,n,low)-tail)<1e-9
    assert k==n or abs(binom.cdf(k,n,high)-tail)<1e-9
    return float(low),float(high)

def result():
    names=['truth','single','compact','forwarded','changed','carry']
    arrays=[]
    groups=[]
    for i,s in enumerate(cfg['groups']):
        with np.load(BASE / f'paired_{i+1}.npz',allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            assert (meta['seed'],meta['hidden'],meta['design'],meta['circuit'])==(s,s+1,sha,cfg['circuit_sha256'])
            assert meta['pairs']==cfg['pairs_W_L'] and meta['blocks']==cfg['blocks_per_group']
            sample={k:z[k] for k in names}
        for k,x in sample.items():
            size=(meta['blocks'],) if k=='truth' else (len(pairs),meta['blocks'])
            assert x.shape==size and x.dtype==np.uint8 and x.max()<=1
        assert np.array_equal(sample['forwarded'],sample['compact'])
        meta['window_errors']=(sample['truth']!=sample['compact']).sum(axis=1).tolist()
        groups.append(meta)
        arrays.append(sample)
    assert len(set(t['observations'] for t in groups))==len(groups)
    y,single,com,raw,changed,carry=[np.concatenate([g[k] for g in arrays],axis=-1) for k in names]
    assert len(y)==n and np.array_equal(com,raw)
    assert not np.any((single!=com)&(changed==0))
    budgets=json.loads((ROOT/'checks.json').read_text())['budgets']
    primary={(v['W'],v['L']):(k,v['target']) for k,v in cfg['hypotheses'].items()}
    errors=com!=y
    refs=single!=y
    rows=[]
    control=pairs.index(tuple(cfg['comparator']))
    for i,(w,l) in enumerate(pairs):
        b=budgets[i]
        assert (b['W'],b['L'],b['early'],b['late'],b['total'])==(w,l,(l-1)*31,l,(l-1)*32+1)
        assert b['queries']==((w-1)*15+l-1)*32==b['raw_late']*32
        assert b['raw_early']==b['early']+1+b['residual_slots']
        assert b['raw_total']==b['raw_early']+b['raw_late']
        task,threshold=primary.get((w,l),('',None))
        row={'task':task,**b}
        for title,mask in [('window',errors[i]),('single',refs[i]),('disagreement',com[i]!=single[i])]:
            k=int(mask.sum())
            lo,hi=cp(k)
            row.update({title+'_count':k,title+'_p':k/n,title+'_lo':lo,title+'_hi':hi})
        row['changed_packets']=int(changed[i].sum())
        row['residual_blocks']=int(carry[i].sum())
        row['raw_mismatches']=int((raw[i]!=com[i]).sum())
        for label,other in (('single',refs[i]),('control',errors[control]),('equal_width',errors[pairs.index((l,l))])):
            lost=int(np.sum(~other & errors[i]))
            helped=int(np.sum(other & ~errors[i]))
            assert lost+helped==int((other!=errors[i]).sum())
            assert lost-helped==int(errors[i].sum())-int(other.sum())
            row[label+'_lost']=lost
            row[label+'_rescued']=helped
        row['target']=threshold
        row['status']='secondary' if threshold is None else (
            'below' if row['window_hi']<threshold else 'above' if row['window_lo']>threshold else 'unresolved')
        rows.append(row)
    c=rows[control]
    p=next(r for r in rows if r['task']=='A2')
    ratio={'relative_risk':p['window_p']/c['window_p'],
           'lower':p['window_lo']/c['window_hi'],'upper':p['window_hi']/c['window_lo'],
           'halved':2*p['window_hi']<c['window_lo'],
           'more_queries':p['queries']/c['queries']-1}
    return dict(sample=n,per_tail=tail,design=sha,paired_groups=groups,rows=rows,A2_vs_control=ratio)

def output(d):
    f=io.StringIO(newline='')
    writer=csv.DictWriter(f,fieldnames=list(d['rows'][0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(d['rows'])
    return {'summary.csv':f.getvalue(),'summary.json':json.dumps(d,indent=2)+'\n'}

if __name__=='__main__':
    data=result()
    for file,text in output(data).items():
        if '--check' in sys.argv:
            assert (BASE/file).read_text(encoding='utf8')==text
        else:
            (BASE/file).write_text(text,encoding='utf8',newline='\n')
    print('  W L   window  est(%)    lo(%)    hi(%)    single  disagreements  status')
    for r in data['rows']:
        print(f"{r['task']:2s} {r['W']} {r['L']} {r['window_count']:6d} {100*r['window_p']:8.5f} "
              f"{100*r['window_lo']:8.5f} {100*r['window_hi']:8.5f} {r['single_count']:8d} "
              f"{r['disagreement_count']:8d}      {r['status']}")
    print('A2 vs (7,7):',data['A2_vs_control'])
    print('PASS: all paired counts, raw controls, 27 exact intervals')
