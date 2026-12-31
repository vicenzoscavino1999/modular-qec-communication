"""Paired disagreement and exploratory duration slopes for the virtual Willow cut."""
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, BOOT, N = 61625103, 200_000, 50_000
T = np.array([13, 30, 50, 70, 90, 110, 130, 150, 170, 190, 210, 230, 250])
SIZES = (1000, 500, 2000)
HS = (4, 5, 6)
TARGET = .001
FAMILY = 6
ALPHA = .01
BASIS = ('X', 'Z')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def exact_check(flag, size, family):
    """Law of the sum of empirical block counts with replacement, by convolution."""
    counts = flag.reshape(-1, size).sum(axis=1)
    m = len(counts)
    p = np.bincount(counts) / m
    dist = np.array([1.])
    for _ in range(m):
        dist = np.convolve(dist, p)
    assert abs(dist.sum()-1) < 1e-10
    assert abs(dist @ np.arange(len(dist)) - flag.sum()) < 1e-7
    q = ALPHA/(2*family)
    low, high = np.searchsorted(dist.cumsum(), [q, 1-q]) / N
    return low, high


def load():
    flags = np.empty((2, len(T), 3, N), dtype=bool)
    cells = []
    def get(path):
        return (HERE/'readout'/path).read_bytes()

    def table(path):
        records = csv.DictReader(io.StringIO(get(path).decode('utf-8-sig')))
        return {(r['basis'], int(r['T']), int(r['h'])): r for r in records}
    selection = get('willow/selection.json')
    design = json.loads(selection)
    assert design['test_rounds'] == T.tolist() and design['h'] == 4
    assert design['tolerance'] == TARGET and design['test_bases'] == list(BASIS)
    follow = get('willow_windows/selection.json')
    assert json.loads(follow)['original_1D'] == digest(selection)
    summary = table('tables/willow.csv')
    first = table('willow/results.csv')
    both = table('willow_windows/results.csv')
    for bi, b in enumerate(BASIS):
        for ti, t in enumerate(T.tolist()):
            name = f'data/{b}_{t:03}.npz'
            raw = get('willow/' + name)
            with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
                ref, y = archive['reference'], archive['truth']
                d4, m4 = archive['decision'], json.loads(str(archive['meta']))
            with np.load(io.BytesIO(get('willow_windows/'+name)), allow_pickle=False) as extra:
                d56, m56 = extra['decision'], json.loads(str(extra['meta']))
            assert m56['old_sha'] == digest(raw)
            assert m4['selection_sha'] == digest(selection) and m56['selection_sha'] == digest(follow)
            assert m4['mask_seed'] == m56['mask_seed']
            assert all(m['basis']==b and m['T']==t for m in [m4, m56])
            decisions = np.vstack((d4, d56))
            assert ref.shape == y.shape == (N,) and decisions.shape == (3,N)
            assert np.isin(np.vstack((decisions, ref, y)), [0,1]).all()
            bad = ref != y
            flags[bi,ti] = decisions != ref
            for j, info in enumerate(m4['bits'] + m56['bits']):
                h = HS[j]
                key = b,t,h
                a, u = summary[key], both[key]
                assert info['h']==h and info['total']==info['early']+info['late']==10*t
                assert info['late']==int(a['late'])==10*(h-1)+(7 if b=='X' else 4)
                risk = decisions[j]!=y
                lost, rescued = int((risk & ~bad).sum()), int((bad & ~risk).sum())
                flags_here = flags[bi,ti,j]
                change = int(flags_here.sum())
                assert change==int(a['changed'])==int(u['change'])==lost+rescued
                assert bad.sum()==int(a['reference_errors']) and risk.sum()==int(a['errors'])
                assert lost-rescued == risk.sum()-bad.sum()
                assert int(a['N'])==N and int(a['full'])==info['total']
                if h==4:
                    assert int(first[key]['change'])==change
                    assert first[key]['role']=='reserved'
                assert a['status']==u['status']
                fam = 26 if h==4 else 52
                lo,hi = (float(a[k]) for k in ('lo99_joint','hi99_joint'))
                assert float(u['lo'])==lo and float(u['hi'])==hi
                assert a['status']==('supported' if hi<=TARGET else 'undetermined')
                row = dict(basis=b,T=t,h=h,window='original' if h==4 else 'exploratory',
                    shots=N,changed=change,changed_pct=100*change/N,original_family=fam,
                    lo99_pct=round(100*lo,8),hi99_pct=round(100*hi,8),status=a['status'],
                    total_bits=info['total'],late_bits=info['late'],ref_errors=int(bad.sum()),
                    window_errors=int(risk.sum()),introduced=lost,removed=rescued)
                for size in SIZES:
                    low, high = exact_check(flags_here,size,fam)
                    assert low==float(u[f'conv_lo{size}']) and high==float(u[f'conv_hi{size}'])
                    row[f'conv_hi{size}_pct'] = round(100*high,8)
                cells.append(row)
    assert len(cells)==78 and len(flags[0])*N*2==1_300_000
    return flags,cells


def coeff(x):
    d = x - np.mean(x)
    return d / (d @ d)


def summarize(flags, cells):
    """Equal weighting of 13 fixed durations. Units are pp per 100 rounds."""
    a = coeff(T/100.)
    g = coeff(np.log2(T))
    estimates = []
    for bi,base in enumerate(BASIS):
        f = flags[bi]
        rates = f.mean(axis=2)*100
        beta = a @ rates
        assert np.allclose(beta,np.polyfit(T/100.,rates,1)[0])
        logbeta = g @ rates
        omit = np.array([coeff(np.delete(T,i)/100.) @ np.delete(rates,i,axis=0)
                         for i in range(len(T))])
        rows = []
        for j,h in enumerate(HS):
            x = [r for r in cells if r['basis']==base and r['h']==h]
            row = dict(basis=base,h=h,changes=int(f[:,j].sum()),N=N*len(T),
                       observed_pct=rates[:,j].mean(),peak_pct=rates[:,j].max(),
                       peak_T=int(T[rates[:,j].argmax()]),supported=sum(r['status']=='supported' for r in x),
                       late_bits=x[0]['late_bits'],slope_pp100=beta[j],
                       fitted_diff_pp=beta[j]*((T[-1]-T[0])/100.),
                       slope_pp_doubling=logbeta[j],omit_one_min=omit[:,j].min(),
                       omit_one_max=omit[:,j].max(),mean_ref_diff_pp=100*sum(
                           r['introduced']-r['removed'] for r in x)/(len(T)*N))
            rows.append(row)
        for size in SIZES:
            m = N//size
            # Counts on consecutive file rows. A single draw selects the same blocks for h=4,5,6.
            counts = f.reshape(len(T),3,m,size).sum(axis=-1)
            sims = np.zeros((BOOT,3))
            log_sims = np.zeros_like(sims) if size==1000 else None
            for ti,t in enumerate(T):
                # Group identical triples before drawing to keep all within-shot correlations.
                profiles, freq = np.unique(counts[ti].T,axis=0,return_counts=True)
                rng = np.random.default_rng([SEED,size,bi,int(t)])
                for start in range(0,BOOT,10000):
                    part = slice(start, min(start+10000, BOOT))
                    sampled = rng.multinomial(m, freq/m, size=part.stop-part.start)
                    y = (sampled @ profiles) * (100/N)
                    sims[part] += a[ti]*y
                    if log_sims is not None:
                        log_sims[part] += g[ti]*y
            # Exact variance under the empirical block bootstrap, for a Monte Carlo check.
            analytic_sd = (100/N)*np.sqrt((a*a) @ (m * counts.var(axis=2)))
            assert np.all(np.abs(sims.mean(0)-beta)<7*analytic_sd/np.sqrt(BOOT))
            assert np.allclose(sims.std(axis=0),analytic_sd,rtol=.013)
            tail = ALPHA/(2*FAMILY)
            low,hi,p025,p975 = np.quantile(sims,[tail,1-tail,.025,.975],axis=0,method='inverted_cdf')
            if log_sims is not None:
                llog,hlog=np.quantile(log_sims,[tail,1-tail],axis=0,method='inverted_cdf')
            for j,row in enumerate(rows):
                row[f'lo99_pp100_block{size}'] = low[j]
                row[f'hi99_pp100_block{size}'] = hi[j]
                row[f'conv_supported_block{size}'] = sum(
                    r[f'conv_hi{size}_pct']<=100*TARGET for r in cells if r['basis']==base and r['h']==HS[j])
                if size==1000:
                    row.update(lo95_marginal_pp100=p025[j],hi95_marginal_pp100=p975[j],
                               lo99_pp_doubling=llog[j],hi99_pp_doubling=hlog[j],
                               bootstrap_sd_pp100=analytic_sd[j])
        estimates.extend(rows)
    return sorted(estimates,key=lambda r:(r['h'],r['basis']))


def compare(name, records):
    with (HERE/name).open(encoding='utf8') as stream:
        archived = list(csv.DictReader(stream))
    assert len(records)==len(archived)
    for row, ref in zip(records, archived, strict=True):
        assert row.keys()==ref.keys()
        for key,value in row.items():
            if isinstance(value,(float,np.floating)):
                assert np.isclose(value,float(ref[key]),rtol=1.e-9,atol=1.e-12),key
            else:
                assert str(value)==ref[key],key


if __name__=='__main__':
    if not __debug__:
        raise ValueError('Run without -O')
    flags, cells = load()
    estimates = summarize(flags,cells)
    compare('willow_series.csv',cells)
    compare('willow_trends.csv',estimates)
    print('Basis  h  changed   slope and limits (percentage points per 100 rounds)')
    for r in estimates:
        print(r['basis'],r['h'],r['changes'],*[round(r[key],7) for key in
              ('slope_pp100','lo99_pp100_block1000','hi99_pp100_block1000')])
    print('PASS Willow duration estimates, 78 paired series and six slopes')
