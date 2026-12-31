"""Recompute all nine simultaneous intervals from the paired outcomes."""
from pathlib import Path
import csv, sys, json, hashlib
import numpy as np
from scipy.stats import beta, binom
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
design=ROOT/'design.json'
cfg=json.loads(design.read_text(encoding='utf8'))
sha=hashlib.sha256(design.read_bytes()).hexdigest()
assert sha=='739c396d22879e16df2fbda6263eda39d327614d0d265fb821136ee725569ff6'
n=cfg['n_blocks']
alpha=cfg['family_alpha']/(2*cfg['n_intervals'])
assert (n, cfg['n_intervals'])==(200000,1+2*len(cfg['all_h']))
def cp(k):
    lo=beta.ppf(alpha,k,n-k+1) if k else 0.
    hi=beta.isf(alpha,k+1,n-k) if k<n else 1.
    assert (not k or abs(binom.sf(k-1,n,lo)-alpha)<1e-9)
    assert (k==n or abs(binom.cdf(k,n,hi)-alpha)<1e-9)
    return k/n,float(lo),float(hi)

def profile(err):
    k=int(err.sum())
    risk,lo,hi=cp(k)
    status='below' if hi<cfg['target'] else 'above' if lo>cfg['target'] else 'unresolved'
    return dict(blocks=n,errors=k,risk=risk,risk_lo=lo,risk_hi=hi,status=status)

def analyze():
    cols=['truth','ref','compact','forwarded','packet_changed','residual']
    blocks=[]
    seeds=[]
    batches=[]
    for i,s in enumerate(cfg['seeds_stim']):
        with np.load(OUT/f'paired_{i+1}.npz',allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            assert (meta['seed'],meta['input_seed'],meta['batch'],meta['circuit'],meta['protocol'])==(
                s,cfg['seeds_input'][i],cfg['block_size'],cfg['circuit_sha256'],sha)
            assert meta['blocks']==cfg['blocks_per_seed']
            block={name:z[name] for name in cols}
        if seeds:
            assert seeds[0]['bits']==meta['bits']
        seeds.append(meta)
        for k,x in block.items():
            shape=(meta['blocks'],) if k in ['truth','ref'] else (4,meta['blocks'])
            assert x.shape==shape and x.dtype==np.uint8 and np.max(x)<=1
        assert np.array_equal(block['compact'],block['forwarded'])
        batches.append(dict(seed=s,reference_errors=int(np.sum(block['truth']!=block['ref'])),
                            window_errors=(block['truth']!=block['compact']).sum(axis=1).tolist(),
                            disagreements=(block['compact']!=block['ref']).sum(axis=1).tolist()))
        blocks.append(block)
    assert len(set(m['observations_and_truth'] for m in seeds))==len(seeds)
    truth,ref,compact,raw,changed,residual=[np.concatenate([b[k] for b in blocks],axis=-1) for k in cols]
    assert len(truth)==n and compact.shape==(4,n) and np.array_equal(compact,raw)
    assert not np.any((ref!=compact)&(changed==0))
    err0=ref!=truth
    rows=[dict(h=0,early=0,late=193,total=193,**profile(err0))]
    for i,h in enumerate(cfg['all_h']):
        bits=seeds[0]['bits'][i]
        assert (bits['h'],bits['early'],bits['late'],bits['total'])==(h,(32-h)*6,6*h+1,193)
        assert bits['raw_early']==bits['early']+bits['residual_slots']+1+(h-1)*96
        assert bits['raw_late']==96 and bits['raw_total']==bits['raw_early']+96
        err=compact[i]!=truth
        lost=int((~err0 & err).sum())
        rescued=int((err0 & ~err).sum())
        k=int((ref!=compact[i]).sum())
        assert k==lost+rescued and int(err.sum()-err0.sum())==lost-rescued
        rate,lo,hi=cp(k)
        rows.append(dict(**bits,**profile(err),changed_packets=int(changed[i].sum()),
            with_residual=int(residual[i].sum()),changed_decisions=k,disagreement=rate,disagreement_lo=lo,
            disagreement_hi=hi,lost=lost,rescued=rescued,net_errors=lost-rescued,
            raw_mismatches=int(np.count_nonzero(compact[i]!=raw[i]))))
    best=next((r['h'] for r in rows[1:] if r['status']=='below'),None)
    return dict(alpha_tail=alpha,design=sha,rows=rows,shortest_passing_h=best,batches=batches,meta=seeds)

def render(summary):
    import io
    out=io.StringIO(newline='')
    writer=csv.DictWriter(out,fieldnames=list(summary['rows'][1]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(summary['rows'])
    return {'results.csv':out.getvalue(),'results.json':json.dumps(summary,indent=2)+'\n'}

if __name__=='__main__':
    result=analyze()
    print(json.dumps(result['rows'],indent=1))
    for file,data in render(result).items():
        if '--check' in sys.argv:
            assert (OUT/file).read_text(encoding='utf8')==data
        else:
            (OUT/file).write_text(data,encoding='utf8',newline='\n')
    print('First qualifying h:',result['shortest_passing_h'])
