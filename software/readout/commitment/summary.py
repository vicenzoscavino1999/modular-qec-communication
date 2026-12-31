"""Read saved paired decisions, check bit identities, write the 60 comparisons."""
import csv, json
from commit import core, np, HERE, HS, N, ALPHA, FAMILY, digest
from scipy.stats import beta

def interval(k):
    a = ALPHA/(2*FAMILY)
    return (0.0 if k==0 else float(beta.ppf(a,k,N-k+1)),
            1.0 if k==N else float(beta.isf(a,k+1,N-k)))

def rows():
    result = []
    for n in core.SIZES:
        base = core.DATA/f'{n:02d}.npz'
        with np.load(base,allow_pickle=False) as f, np.load(HERE/'data'/base.name,allow_pickle=False) as r:
            meta = json.loads(str(r['meta']))
            assert meta['source_sha256'] == digest(base)
            assert (meta['n'],meta['N'],meta['seed'],meta['batch']) == (n,N,core.seed(n),core.BATCH)
            ref = r['reference']
            truth = r['truth']
            assert np.array_equal(ref, f['original']) and np.array_equal(truth, f['truth'])
            assert np.array_equal(r['compact'],r['raw'])
            assert r['compact'].shape == (len(HS),N)
            wrong0 = ref!=truth
            mixed_wrong = f["skip"]!=truth
            for j,h in enumerate(HS):
                bits = meta['counts'][j]
                assert bits['h']==h and bits['s']==n+1-h
                D = (n**2-1)//2
                s = n+1-h
                assert bits['late']==h*(n-1)+1 and bits['early']==s*(n-1)
                assert bits['early']+bits['late']==bits['total']==n*n
                assert bits['raw_early']==s*(n-1)+bits['carry']+int(s>0)
                assert bits['raw_late']==h*D and bits['raw_asap_late']==D
                assert bits['raw_total']==bits['raw_early']+h*D==bits['raw_asap_early']+D
                y = r['compact'][j]
                assert np.all(y<=1)
                changed = ref!=y
                wrong = y!=truth
                lost = ~wrong0 & wrong
                rescued = wrong0 & ~wrong
                assert np.array_equal(changed,lost|rescued)
                assert not np.any(changed & ~r['packet_changed'][j].astype(bool))
                assert not (s==0 and changed.any())
                row = dict(n=n,T=n,N=N, **bits,raw_plane=D,raw_all=(n+1)*D,
                           mixed_errors=int(mixed_wrong.sum()),mixed_errors_repaired=int((mixed_wrong & ~wrong).sum()),
                           mixed_correct_now_wrong=int((~mixed_wrong & wrong).sum()),
                           blocks_with_residual=int(r['carry_nonzero'][j].sum()),
                           packet_changed=int(r['packet_changed'][j].sum()),
                           raw_disagreements=int((y!=r['raw'][j]).sum()))
                for name,flags in [('reference',wrong0),('changed',changed),('errors',wrong),
                                   ('lost',lost),('rescued',rescued)]:
                    k = int(flags.sum())
                    row[name] = k
                    row[name+'_rate'] = k/N
                    row[name+'_lo'],row[name+'_hi'] = interval(k)
                assert row['errors']-row['reference']==row['lost']-row['rescued']
                row['delta'] = (row['lost']-row['rescued'])/N
                row['delta_lo'] = max(-row['changed_hi'],row['lost_lo']-row['rescued_hi'])
                row['delta_hi'] = min(row['changed_hi'],row['lost_hi']-row['rescued_lo'])
                assert row['delta_lo']<=row['delta']<=row['delta_hi']
                row['late_raw_ratio'] = bits['raw_late']/bits['late']
                row['late_asap_ratio'] = bits['raw_asap_late']/bits['late']
                result.append(row)
    assert len(result)==len(core.SIZES)*len(HS)
    return result

if __name__ == "__main__":
    data = rows()
    with (HERE/'results.csv').open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    print("n   h   ref   change   lost   rescued   fail   changed_packet   carry_nonzero   late   raw_early   raw_late")
    for row in data:
        print(*[row[k] for k in ('n','h','reference','changed','lost','rescued','errors','packet_changed',
                                 'blocks_with_residual','late','raw_early','raw_late')])
    print("Simultaneous upper limit at 0:",interval(0)[1])
    print("Paired decisions:",sum(r['N'] for r in data), "Reconstructed bits:",sum(r['N']*r['total'] for r in data))
