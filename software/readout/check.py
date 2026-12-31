"""Reconcile the paired studies and estimate finite-range slopes. No new shots."""
from pathlib import Path
import csv, json, sys, hashlib, os
if not __debug__:
    raise RuntimeError('Use Python without -O')
sys.dont_write_bytecode = True
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[key]='1'
import numpy as np
from scipy.stats import chi2, beta
OUT = Path(__file__).resolve().parent
ROOT = OUT
SEED = 61615101
REPS = 30_000
SIZES = np.arange(3,32,2)
TS = (13,30,50,70,90,110,130,150,170,190,210,230,250)
def read(file):
    with (ROOT/file).open(encoding='utf-8-sig') as src:
        return list(csv.DictReader(src))
def write(name,rows):
    stored=read('tables/'+name)
    assert len(rows)==len(stored)
    for a,b in zip(rows,stored):
        assert set(a)==set(b)
        for k,v in a.items():
            if isinstance(v,(float,np.floating)):
                agree(v,float(b[k]))
            else:
                assert str(v)==b[k], (name,k,v,b[k])
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def exact(k,N,m):
    a=.01/(2*m)
    return [0. if not k else beta.ppf(a,k,N-k+1),1. if k==N else beta.isf(a,k+1,N-k)]
def agree(a,b):
    np.testing.assert_allclose(a,b,rtol=1.e-9,atol=1.e-12)
def sim():
    a={int(r['n']):r for r in read('results.csv')}
    b={(int(r['n']),int(r['h'])):r for r in read('commitment/results.csv')}
    assert len(a)==15 and len(b)==60
    rows=[]; means=[]; errors=[]; sims=[]
    for n0 in SIZES:
        n=int(n0)
        src=ROOT/f'data/{n:02}.npz'
        with np.load(src,allow_pickle=False) as z,np.load(ROOT/f'commitment/data/{n:02}.npz',allow_pickle=False) as p:
            m=json.loads(str(z['meta']))
            bmeta=json.loads(str(p['meta']))
            assert digest(src)==bmeta['source_sha256'] and bmeta['seed']==m['seed']==616021000+100*n
            y,ref,skip,dec=z['truth'],z['original'],z['skip'],p['compact']
            N=len(ref)
            assert N==100000 and np.array_equal(ref,p['reference']) and np.array_equal(y,p['truth'])
            assert np.array_equal(dec,p['raw']) and np.array_equal(ref,z['decoded'])
            packet=p['packet_changed']
            block=np.column_stack((z['changes'],z['cut'],z['late'].astype(int)-n))
            assert block[:,2].min()>=1 and np.array_equal(block[:,0]==0,block[:,2]==1)
            mu=block.mean(axis=0); se=block.std(axis=0,ddof=1)/np.sqrt(N)
            agree(mu,[float(a[n]['mean_changes']),float(a[n]['mean_cut']),float(a[n]['late_mean'])-n])
            agree(se,[float(a[n]['se_changes']),float(a[n]['se_cut']),float(a[n]['late_se'])])
            for h in range(1,5):
                r=b[n,h]; v=dec[h-1]
                k=int((v!=ref).sum())
                assert (k,int((v!=y).sum()),int(packet[h-1].sum()))==tuple(int(r[f]) for f in ('changed','errors','packet_changed'))
                assert int(r['late'])==h*(n-1)+1 and int(r['total'])==n*n
                assert int(r['raw_total'])==int(r['raw_early'])+h*((n*n-1)//2)
                assert int(r['raw_asap_late'])==(n*n-1)//2
                agree(exact(k,N,255),[float(r['changed_lo']),float(r['changed_hi'])])
            r=b[n,1]
            assert (skip!=y).sum()==int(r['mixed_errors']) and int(((skip!=y)&(dec[0]==y)).sum())==int(r['mixed_errors_repaired'])
            assert int(z['by_age'].sum())==int(block[:,0].sum())
            means.append(mu);errors.append(se)
            # Frequency compression of complete rows resamples joint outcomes, not individual edges.
            values,hist=np.unique(block,axis=0,return_counts=True)
            rng=np.random.default_rng([SEED,n])
            sample=rng.multinomial(N,hist/N,size=REPS)@values/N
            assert np.all(sample[:,:2]>0) and np.all(sample[:,2]>1)
            sims.append(sample)
            rows.append(dict(n=n,N=N,seed=m['seed'],hidden_seed=m['hidden_seed'],changes=mu[0],cut=mu[1],
                list_bits=mu[2],content_bits=mu[2]-1,mean_late=n+mu[2],contacts_changed=int(block[:,0].sum()),
                nearest=int(z['by_age'][0]),two_nearest=int(z['by_age'][:2].sum()),
                mixed_errors=int((skip!=y).sum()),fixed_mixed=int(r['mixed_errors_repaired']),
                packet_changes=int(packet[0].sum()),decision_changes=int(r['changed']),upper99=float(r['changed_hi']),
                errors=int(r['errors']),reference_errors=int((ref!=y).sum()),early=int(r['early']),
                late=int(r['late']),total=int(r['total']),raw_early=int(r['raw_early']),raw_late=int(r['raw_late']),
                raw_total=int(r['raw_total']),raw_all=int(r['raw_all']),literal_late=int(a[n]['literal_late'])))
    write('circuit.csv',rows)
    return np.array(means),np.array(errors),np.stack(sims,axis=1)

def fits(y,se,mc):
    # Empirical log-log slope, unweighted across sizes. Remove n and also
    # report sensitivity to the one list-termination bit.
    out=[]
    for lo in (3,7,11,15,19,21):
        keep=SIZES>=lo
        ns=SIZES[keep].astype(float)
        z=np.log(ns); z-=z.mean(); z/=z@z
        for j,title in enumerate(('contacts','cut_edges','list_with_stop','list_without_stop')):
            col=min(j,2); sub=int(j==3)
            v=y[keep,col]-sub
            s=se[keep,col]
            boot=mc[:,keep,col]-sub
            gamma=z@np.log(v)
            ci=np.percentile(np.log(boot)@z,[2.5,97.5])
            # Distance offsets matter: compare a line through the origin with a free intercept.
            H=np.column_stack((ns,np.ones_like(ns)))
            proj=np.linalg.pinv(H/s[:,None])/s[None,:]
            slope,offset=proj@v
            line_ci=np.percentile(boot@proj[0],[2.5,97.5])
            q=(((v-slope*ns-offset)/s)**2).sum()
            origin=(v@(ns/s**2))/(ns@(ns/s**2))
            q0=(((v-origin*ns)/s)**2).sum()
            out.append(dict(metric=title,n_min=lo,n_max=31,sizes=len(ns),gamma=gamma,gamma_lo=ci[0],gamma_hi=ci[1],
                slope=slope,slope_lo=line_ci[0],slope_hi=line_ci[1],intercept=offset,chi2=q,df=len(ns)-2,
                p_line=chi2.sf(q,len(ns)-2),chi2_origin=q0,p_origin=chi2.sf(q0,len(ns)-1)))
    write('scaling.csv',out)
    for r in out:
        if r['n_min'] in (3,15,19):
            print(r['metric'],r['n_min'],*(f'{r[k]:.5f}' for k in ('gamma','gamma_lo','gamma_hi','slope','intercept','chi2')))

def durations():
    data=read('duration/results.csv')
    assert len(data)==128
    for n in (7,15):
        for u in (1,3):
            group=[r for r in data if int(r['n'])==n and float(r['local'])==u/1000]
            assert len(group)==32
            for T in (10,16,25,40,64,100,160,250):
                with np.load(ROOT/f'duration/data/{n:02}_{T:03}_{u}.npz',allow_pickle=False) as z:
                    m=json.loads(str(z['meta']))
                    assert m['seed']==616300000+100000*n+10000*u+2*T and not m['pilot']
                    for r in group:
                        if int(r['T'])!=T:continue
                        dec=z['decisions'][int(r['h'])-1]
                        k=int((dec!=z['reference']).sum())
                        assert len(dec)==100000 and k==int(r['changed']) and int((dec!=z['truth']).sum())==int(r['errors'])
                        l,h=exact(k,len(dec),544)
                        agree([l,h],[float(r['changed_lo']),float(r['changed_hi'])])
                        assert r['status']==('sufficient' if h<=.001 else 'excluded' if l>.001 else 'undetermined')
            passed=[h for h in range(1,5) if all(r['status']=='sufficient' for r in group if int(r['h'])==h)]
            assert min(passed)==(1 if u==1 else (4 if n==7 else 3))
            print('duration',n,u,passed,max(int(r['changed']) for r in group if int(r['h'])==min(passed)))

def willow():
    # Recheck h=4 against the original table. Preserve the original 26 and the
    # exploratory 52 comparisons separately, even though they use the same shots.
    def key(r):
        return r['basis'],int(r['T']),int(r['h'])
    first={key(r):r for r in read('willow/results.csv')}
    later={key(r):r for r in read('willow_windows/results.csv')}
    relay={key(r):r for r in read('willow_plane/results.csv')}
    sel=json.loads((ROOT/'willow/selection.json').read_text())
    extra=json.loads((ROOT/'willow_windows/selection.json').read_text())
    assert sel['h']==4 and extra['selected']==5 and tuple(sel['test_rounds'])==TS
    assert len(first)==34 and len(later)==84 and len(relay)==56
    out=[]
    for T in (10,*TS):
        for b in 'XZ':
            name=f'data/{b}_{T:03d}.npz'
            orig=ROOT/'willow'/name
            follow=ROOT/'willow_windows'/name
            with np.load(orig,allow_pickle=False) as f, np.load(follow,allow_pickle=False) as z:
                meta=json.loads(str(f['meta']))
                other=json.loads(str(z['meta']))
                assert meta['selection_sha']==digest(ROOT/'willow/selection.json')
                assert other['old_sha']==digest(orig) and other['selection_sha']==digest(ROOT/'willow_windows/selection.json')
                assert meta['mask_seed']==other['mask_seed']==616402000+2*T+int(b=='Z')
                dec=np.vstack((f['decision'],z['decision']))
                ref,y=f['reference'],f['truth']
                if (T,b)==(10,'Z'):
                    assert (ref!=y).sum()==3882 and hashlib.sha256(ref.tobytes()).hexdigest()==sel['reference']['decision_sha']
                windows=[r['h'] for r in meta['bits']+other['bits']]
                assert windows==([1,2,3,4,5,6] if T==10 else [4,5,6])
            N=len(y)
            assert N==50000 and dec.shape==(len(windows),N)
            flags=(dec!=ref)
            # Same file blocks, seeds and percentile convention as the frozen analyses.
            counts=flags.reshape(len(windows),50,1000).sum(axis=2).T
            seed=616403000+2*T+int(b=='Z')
            rng=np.random.default_rng([seed,1000])
            draws=np.empty((200000,len(windows)),np.int32)
            for i in range(0,len(draws),5000):
                draws[i:i+5000]=rng.multinomial(50,np.full(50,1/50),size=5000)@counts
            q=np.quantile(draws,[.025,.975,.01/52,1-.01/52,.01/104,1-.01/104],axis=0,method='inverted_cdf')/N
            for i,h in enumerate(windows):
                k=b,T,h
                p=first[k] if h<=4 else later[k]
                lo,hi=q[2:4,i] if h<=4 else q[4:6,i]
                assert int(p['seed'])==seed and int(p['reference'])==(ref!=y).sum()
                assert int(p['change'])==flags[i].sum() and int(p['window' if h<=4 else 'errors'])==(dec[i]!=y).sum()
                agree(q[:2,i],[float(p['change_lo95' if h<=4 else 'lo95']),float(p['change_hi95' if h<=4 else 'hi95'])])
                assert int(p['late'])==10*h-(3 if b=='X' else 6) and int(p['total'])==10*T
                if T!=10:
                    v=later[k]
                    agree([lo,hi],[float(v['lo']),float(v['hi'])])
                    assert v['status']==p['status']==('supported' if hi<=.001 else 'undetermined')
                    if h==4:agree([lo,hi],[float(p['change_lower_simul']),float(p['change_upper_simul'])])
                if h>=5:
                    r=relay[k]
                    assert int(r['total'])==10*T+14*h-5 and int(r['late'])==12
                    assert int(r['early'])+12==int(r['total']) and int(r['raw'])==24*T
                    assert r['decision_sha256']==hashlib.sha256(dec[i].tobytes()).hexdigest()
                    assert r['saved_sha256']==digest(follow) and r['source_sha256']==r['recovered_sha256']
                    assert r['packet_diff']==r['bit_diff']==r['decision_diff']=='0' and r['exhaustive_endings']=='4096'
                out.append(dict(T=T,basis=b,h=h,N=N,role='anchor' if T==10 else 'original' if h==4 else 'exploratory',
                     mask_seed=meta['mask_seed'],block_seed=seed,changed=int(flags[i].sum()),share=flags[i].mean(),
                     lo95=q[0,i],hi95=q[1,i],lo99_joint=lo if T!=10 else '',hi99_joint=hi if T!=10 else '',
                     status=p['status'],reference_errors=int((ref!=y).sum()),errors=int((dec[i]!=y).sum()),
                     full=int(p['total']),late=int(p['late']),via_B_total=int(r['total']) if h>=5 else '',
                     via_B_late=int(r['late']) if h>=5 else '',raw_all=24*T))
    for h in (4,5,6):
        z=[r for r in out if r['T']>10 and r['h']==h]
        assert (sum(r['status']=='supported' for r in z),sum(r['changed'] for r in z))=={4:(18,647),5:(26,226),6:(26,111)}[h]
        print('Willow',h,'support',sum(r['status']=='supported' for r in z),'change',sum(r['changed'] for r in z),
              'X/Z',[(sum(r['changed'] for r in z if r['basis']==b),max(r['hi99_joint'] for r in z if r['basis']==b)) for b in 'XZ'],
              'err',sum(r['errors'] for r in z))
    write('willow.csv',out)

def cpu():
    d=ROOT/'willow_timing'
    rows=read('willow_timing/timings.csv')
    idx={(r['basis'],int(r['T']),r['mode']):r for r in rows}
    with np.load(d/'timings.npz',allow_pickle=False) as z:
        specs=json.loads(str(z['meta']))
        assert digest(d/'latency.py')=='fbf297a5b9465d1f4c6c8af625dac1d02ba8da43f78a715e95dfcbb15e483680'
        assert specs['timing_sha256']=='9a3ecb16a7f82f393ce7dd12038625ee65ed856f13ab0b11fd2d202b19865918'
        assert specs['protocol_sha256']=='0991c4b27d4c5dfa6d18bb43d4d0ac52e94b01989a65d19867d4db469c2a5dac'
        pairs=json.loads(str(z['pairs']))
        assert len(pairs)==28 and len(idx)==56
        times,ids,y=z['times'],z['ids'],z['expected']
        for j,(b,T) in enumerate(pairs):
            with np.load(ROOT/f'willow_windows/data/{b}_{T:03d}.npz',allow_pickle=False) as p:
                assert np.array_equal(p['decision'][1,ids[j]],y[j]) and np.all(np.bincount(ids[j]//1000)==40)
            for k,mode in [(0,'literal'),(2,'prepared')]:
                r=idx[b,T,mode]
                t=times[j,:,k:k+2]
                post=t[:,:,1]+t[:,:,2]
                assert int(r['N'])==len(t)==2000
                for label,a in [('post',post),('early',t[:,:,0]),('total',post+t[:,:,0]),('sender',t[:,:,3])]:
                    if label=='sender' and not k:continue
                    agree(np.median(a[:,1]-a[:,0])/1000,float(r['delta_'+label+'_med_us']))
                    for l,prefix in enumerate(('old','new')):
                        agree(np.percentile(a[:,l],[50,95])/1000,[float(r[f'{prefix}_{label}_p{u}_us']) for u in (50,95)])
    with np.load(d/'groups.npz',allow_pickle=False) as z:
        groups={(r['basis'],int(r['T']),r['mode']):r for r in read('willow_timing/groups.csv')}
        for j,(b,T) in enumerate(json.loads(str(z['pairs']))):
            assert np.array_equal(z['ids'][j],ids[pairs.index([b,T])])
            p=z['times'][j,:,:,1:3].sum(axis=2)
            for i,mode in enumerate(('literal','prepared')):
                agree(np.median(p[:,2*i+1]-p[:,2*i])/1000,float(groups[b,T,mode]['delta_post']))
    print('Paired CPU records',sum(int(r['N']) for r in rows if r['mode']=='prepared' and int(r['T'])>10))


def finite_checks():
    # Verify the lengths and the two original histograms without regenerating the shots.
    import forward
    for name in ("width","paired"):
        seed, hist, errors, ci=forward.original(name)
        s=forward.read_json(ROOT/'forward_results.json')['samples'][name]
        assert seed==s['seed'] and sum(hist)==s['blocks'] and hist==s['original_histogram']
        assert s['errors_dense']==s['errors_contacts']==errors and s['decision_mismatches']==s['packet_mismatches']==0
        agree(ci,s['archived_simultaneous_CP'])
    assert round(forward.DENSE/forward.SHORT,2)==15.92
    c=read('tables/circuit.csv')[-1]
    assert int(c['n'])==31
    assert (int(c['total']),int(c['late']),int(c['raw_late']),int(c['decision_changes']))==(961,31,480,0)
    with np.load(ROOT/'data/31.npz',allow_pickle=False) as z:
        original=json.loads(str(z['meta']))
    assert int(original['cut_size'])==1996 and int(c['literal_late'])==1996+31+1+5
    assert int(c['contacts_changed'])==10570 and int(c['packet_changes'])==10575
    agree(float(c['mean_late']),32.87789)
    shifted=read('willow_plane/results.csv')
    six=[x for x in shifted if x['T']!='10' and x['h']=='6']
    assert len(six)==26
    for row in six:
        t=int(row['T'])
        assert int(row['original_late'])=={'X':57,'Z':54}[row['basis']]
        assert int(row['total'])==10*t+79 and int(row['early'])==10*t+67
        assert (int(row['final_interior']),int(row['final_shares']))==(9,3)
        assert (int(row['packet_diff']),int(row['bit_diff']),int(row['decision_diff']))==(0,0,0)
    assert sum(int(row['changed_vs_single']) for row in six)==111
    times={r['basis']:r for r in read('willow_timing/timings.csv') if r['mode']=='prepared' and r['T']=='250'}
    for b,a,t in [('X',19.4,5.4),('Z',19.8,5.6)]:
        agree([float(times[b][k+'_sender_p50_us']) for k in ('old','new')],[a,t])
    print('PASS READOUT | dense 3072 / contacts 193 | literal 2033 / full 961 | Willow 57 54 -> 12 | +79 bits')

if __name__=='__main__':
    fits(*sim())
    durations()
    willow()
    cpu()
    finite_checks()
