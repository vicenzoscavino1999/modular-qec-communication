"""Replay 400,000 paired long memories, or run the historical control alone."""
from pathlib import Path
import os, sys, time, json, hashlib, io, math, csv, argparse, gc
from importlib.metadata import version
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT=Path(__file__).resolve().parent
TMP=ROOT/'_tmp'
TMP.mkdir(exist_ok=True)
for key in ('TEMP','TMP','TMPDIR','MPLCONFIGDIR'):
    os.environ[key]=str(TMP)
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True
if not __debug__: raise RuntimeError("Run without -O.")
assert sys.version_info[:3]==(3,12,10)
src=ROOT.parent
# Identifier of the original software archive used to freeze the design.
def sha(b):return hashlib.sha256(b).hexdigest()
archive_hash='114c7f480d679466a63bc0a62ff6edc887286239e54378497371c7bad39ffb7e'
modules={
    'memory/simulate_W.py':'46ee5abd1149300514e1db6bbea63db7b49a5a69004392a71868ac00b43e6ddf',
    'memory/paired_T.py':'202aaacb5a1caee0c1744f872fa3ada5f5bd1ec2f70264c36485a89927bbea0b',
    'memory/check_all_T.py':'ecb967d8385f292232519b39381ff946ad223432b25334f8f5256e86209f1fe6',
    'modular_qec/verify_circuit_area.py':'110803dbb1d9a3dafcd8cbfa093b3c2f224e681f4094040b81585f1f0f6cf6c5',
    'circuit/sim_certified_point.py':'bf341dd78cdecee65f1e59925c9180f15135b779871def0ad0a4ca96e08aa077',
    'requirements.txt':'b249abd54f4be47d3ba5cda62c49f5860c444b33c7d58a5fcbcc40d04475f7b8',
}
for f,fingerprint in modules.items():assert sha((src/f).read_bytes())==fingerprint,f
# The duration experiment froze six packages. The combined bundle adds two.
requirements=(src/'requirements.txt').read_bytes()
original,extras=requirements.split(b'networkx==')
assert sha(original)=='12279ffaac2dbfba41b8e11f846ea1058cf62b251f49fd62e0a8966bcc92aff0'
assert extras==b'3.7\npsutil==7.2.2\n'
for row in requirements.decode('ascii').splitlines():
    package,want=row.split('==')
    assert version(package)==want
sys.path.insert(0,str(src/'memory'))
import simulate_W as w
p=w.p
np=w.np
assert p.BLOCK==1024 and p.RATES==(.001,.01)
n=31
times=(96,128)
Ls=tuple(range(2,10))
M=4
each=50_000
def settings(N):
    assert N==n
    return [(L,w.wplus(n,L)) for L in Ls]
w.settings=settings
assert settings(n)==[(l,l+5) for l in Ls]
def seed(t,i):
    assert t in times and 0<=i<=M
    return 1926200000+t*100+4*i
def bits(t,L):return (L-1)*(t+1)+1
def rules(t):
    linear=next(l for l in Ls if 4*bits(t,l)>=17*t)
    log=3+next(j for j in range(n) if 4**j>=t)
    return [linear,log]
assert all(rules(t)==[6,7] for t in times)
def save(path,obj):
    dst=path.with_suffix('.partial')
    dst.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n', encoding='utf8')
    dst.replace(path)
def freeze():
    spec=dict(n=n,T=times,independent_blocks_per_T=M*each,shards=M,blocks_per_shard=each,stim_batch=p.BLOCK,
       seed={str(t):[seed(t,i) for i in range(M)] for t in times},
       seed_use='Stim circuit with seed s, independent hidden bit with seed s+1. Six validation blocks per T use the next pair s+4, s+5 after the last shard.',
       local=.001,bell=.01,law='depolarizing Bell link, unrotated Clifford memory, noisy destructive readout, fair hidden bit, full coverage',
       widths=settings(n),rule='Wplus, W=L+5. Global reference uses detector-model weights. All predictions within each duration share the same shots.',
       endpoint='Least tested L with conditional risk <=0.01 at full coverage. Do not assume monotonicity. This is not the minimum over protocols.',
       predictions={'linear':'Round 4.25 T up to the next available packet. L=6.',
         'logarithmic':'L=3+ceil(log_4 T). L=7.'},
       packets={str(t):[bits(t,L) for L in rules(t)] for t in times},
       FWER=.01,independent_of_previous_studies=True,
       simultaneous_intervals='Clopper-Pearson, two sided, Bonferroni. Spend 0.006 across four primary cells L=6,7 and 0.003 across 14 secondary cells (six other L plus Global per T).',
       paired_tests='Spend 0.001 on two two-sided exact McNemar tests, L=6 vs L=7 within each T. Secondary, not used to select a rule.',
       decision='Pass if upper limit <=1%, exclude if lower limit >1%, else unresolved. A unique width requires all smaller tested widths excluded. Rule contradicted if its width is excluded or a smaller width passes. Joint confirmation requires both durations resolved in its favour. Allow neither or indeterminate.',
       scope='Fixed finite predictions with no parameter fitting. No early stopping. No inference of a universal growth class from fixed n or from this decoder.',
       software=archive_hash, elapsed_excluded=True)
    fn=ROOT/'design.json'
    assert fn.is_file()
    assert json.loads(fn.read_text(encoding='utf8'))==json.loads(json.dumps(spec))
    print('Design SHA-256',sha(fn.read_bytes()),flush=True)
    return sha(fn.read_bytes())

def folder(t):
    return TMP/str(t)
def physical(t):
    begin=time.perf_counter()
    location=folder(t)
    location.mkdir(exist_ok=True)
    print(f'T={t} building original circuit',flush=True)
    m=p.c.Memory(n,t)
    circ=p.sim.target_circuit(m,'depolarizing')
    cf=location/'circuit.stim'
    circ.to_file(cf)
    assert p.stim.Circuit.from_file(cf)==circ
    assert circ.num_detectors==n*(n-1)*(t+1)
    print(f'T={t} circuit {circ.num_measurements} records in {time.perf_counter()-begin:.1f}s',flush=True)
    m.ops.clear()
    m.idles.clear()
    gc.collect()
    return m,circ

def circuit_job(t):
    m,circ=physical(t)
    info=dict(T=t,n=n,detectors=circ.num_detectors,measurements=circ.num_measurements,
              sha256=sha((folder(t)/'circuit.stim').read_bytes()),source=archive_hash)
    save(folder(t)/'circuit.json',info)
    return info
def circuits():
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(circuit_job,times):print(result,flush=True)

def layout_small(m,st,d):
    # As in paired_T.layout: measured bits are already available. This converter never
    # simulates the quantum circuit. M only reserves record indices. Reuse one dummy
    # wire instead of a wire per classical bit, to avoid an O(records^2) tableau.
    o=p.stim.Circuit()
    nr=len(m.rec_owners)
    o.append('M',[0]*nr)
    keys={v:i for i,v in enumerate(m.xy)}
    groups=[(1,st.local[1].vertices),(1,st.ports),(0,st.local[-1].vertices),(0,st.ports)]
    ix=[]
    for owner,vs in groups:
        ix.append(np.array([keys[v] for v in vs]))
        for v in vs:
            recs=m.checks[keys[v]]
            used=[r for r in recs if m.rec_owners[r]==owner]
            assert used and (v[1]==st.k or len(used)==len(recs))
            o.append('DETECTOR',[p.stim.target_rec(r-nr) for r in used])
    o.append('OBSERVABLE_INCLUDE',[p.stim.target_rec(r-nr) for r in m.obs],0)
    assert sorted(np.concatenate(ix[:3]))==list(range(len(m.xy)))
    assert o.num_qubits==1 and o.num_measurements==nr
    o.to_file(d/'converter.stim')
    return o.compile_m2d_converter(skip_reference_sample=True),ix

def local_check(m,ix,sample):
    # Independent parity check on all individual module inputs and their order.
    words=np.unpackbits(sample[6],axis=1,count=len(m.rec_owners),bitorder='little')
    for j,idx in enumerate(ix):
        owner=int(j<2)
        check=np.zeros_like(sample[j])
        for col,num in enumerate(idx):
            for r in m.checks[num]:
                if m.rec_owners[r]==owner:check[:,col]^=words[:,r]
        assert np.array_equal(check,sample[j])

def certify_reference(circ):
    # Deterministic validity certificate, never a filter on any noisy production shot.
    # Bias every noiseless Z measurement to zero, as in Stim's reference sample.
    end=len(circ)-circ.num_detectors-1
    assert circ[end].name=='DETECTOR' and circ[-1].name=='OBSERVABLE_INCLUDE'
    clean=circ[:end]
    assert clean.num_measurements==circ.num_measurements and clean.num_qubits==circ.num_qubits
    st=p.stim.TableauSimulator(seed=806)
    st.set_num_qubits(clean.num_qubits)
    measured=0
    group=[]
    pending=set()
    # Batch commuting Z projections. The only gates allowed to pass a pending
    # measurement are H on disjoint wires. Keep every record and every target.
    for o in clean:
        if o.name in ('X_ERROR','DEPOLARIZE1','DEPOLARIZE2'):continue
        if o.name=='M':
            for v in o.targets_copy():
                assert v.is_qubit_target and not v.is_inverted_result_target and v.value not in pending
                group.append(v.value)
                pending.add(v.value)
            continue
        assert o.name in ('R','H','I','CX')
        if group:
            if o.name=='H':assert not any(v.value in pending for v in o.targets_copy())
            else:
                st.postselect_z(group,desired_value=False)
                measured+=len(group)
                group.clear()
                pending.clear()
        st.do(o)
    if group:
        st.postselect_z(group,desired_value=False)
        measured+=len(group)
    assert measured==circ.num_measurements
    return measured
def sampler(circ,sd):
    # The zero trajectory has been certified on the complete noiseless circuit.
    return circ.compile_sampler(seed=sd,reference_sample=np.zeros(circ.num_measurements,dtype=np.bool_))

from types import SimpleNamespace
from scipy.sparse import csc_matrix
def opengraph(path):
    with np.load(path,allow_pickle=False) as f:
        def matrix(k):
            j=f[k+'j']
            return csc_matrix((np.ones(len(j),dtype=np.uint8),(f[k+'i'],j)),shape=(int(f[k+'r']),int(f['e'])))
        a=f['weights']
        return p.pymatching.Matching.from_check_matrix(matrix('h'),weights=a if a.ndim else int(a),faults_matrix=matrix('f'),merge_strategy='keep-original')

def storegraph(path,original,edges,vertices,outsets,weights):
    # Cache the same ordered CSC inputs as sim_certified_point.matrices to share across seeds.
    index={v:i for i,v in enumerate(vertices)}
    hi=[];hj=[];fi=[];fj=[]
    for j,(edge,out) in enumerate(zip(edges,outsets,strict=True)):
        for v in edge:
            if v in index:
                hi.append(index[v]);hj.append(j)
        for i in out:fi.append(i);fj.append(j)
    def a(l):return np.asarray(l,dtype=np.int32)
    np.savez(path,e=len(edges),hr=len(index),hi=a(hi),hj=a(hj),fr=max(fi,default=0)+1,fi=a(fi),fj=a(fj),weights=weights)
    del index,hi,hj,fi,fj
    rebuilt=opengraph(path)
    assert (original.num_nodes,original.num_fault_ids,original.boundary)==(rebuilt.num_nodes,rebuilt.num_fault_ids,rebuilt.boundary)
    assert original.edges()==rebuilt.edges()
    return original.num_edges

def storelocal(path,match,ports):
    decoder=p.sim.compact_local(match,ports)
    idx={v:i for i,v in enumerate(ports)}
    labels=[]
    for edge in match.edges:
        y=[idx[x] for x in edge if x in idx]
        if edge[0][0]==0:y.append(len(ports))
        labels.append(y)
    ne=storegraph(path,decoder,match.edges,match.vertices,labels,1)
    return decoder,ne

def read_circuit(t):
    info=json.loads((folder(t)/'circuit.json').read_text())
    cf=folder(t)/'circuit.stim'
    assert info['source']==archive_hash and info['T']==t and info['n']==n and sha(cf.read_bytes())==info['sha256']
    return p.stim.Circuit.from_file(cf)
def layout_read(d):
    with np.load(d/'layout.npz',allow_pickle=False) as q:
        m=SimpleNamespace(row=list(range(n)),final=q['final'].tolist(),xy=range(int(q['size'])))
        ix=[q[f'ix{i}'] for i in range(4)]
    conv=p.stim.Circuit.from_file(d/'converter.stim').compile_m2d_converter(skip_reference_sample=True)
    return m,conv,ix

def setup_job(t):
    tick=time.perf_counter()
    d=folder(t)
    circ=read_circuit(t)
    measured=certify_reference(circ)
    print('T',t,'checked noiseless reference',measured,flush=True)
    m=p.c.Memory(n,t)
    m.ops.clear()
    m.idles.clear()
    gc.collect()
    print('T',t,'building graphs',flush=True)
    pr=p.edges_from_dem(m,circ)
    edges=sorted(pr)
    labels=[[0] if e[0][0]==0 else [] for e in edges]
    weights=np.array([math.log1p(-pr[e])-math.log(pr[e]) for e in edges])
    del pr
    glob=p.sim.matrices(edges,m.xy,labels,weights)
    nedge=storegraph(d/'global.npz',glob,edges,m.xy,labels,weights)
    del labels,weights
    print('T',t,'global',nedge,flush=True)
    full=p.c.Strip(m,edges,n)
    p.c.check_free_representatives(full)
    conv,ix=layout_small(m,full,d)
    np.savez(d/'layout.npz',final=[m.final[q] for q in m.row],size=len(m.xy),**{f'ix{i}':y for i,y in enumerate(ix)})
    sd=seed(t,M)
    def pilot(mm,cv,idx):
        return p.shots(mm,sampler(circ,sd),np.random.default_rng(sd+1),cv,idx,6)
    sample=pilot(m,conv,ix)
    assert all(np.array_equal(a,b) for a,b in zip(sample,pilot(*layout_read(d)),strict=True))
    local_check(m,ix,sample)
    print('T',t,'checked all local detector values on validation blocks',flush=True)
    en=glob.decode_batch(sample[4])[:,0]
    assert all(int(y)==int(glob.decode(x)[0]) for x,y in zip(sample[4],en))
    vertices={side:full.local[side].vertices for side in (1,-1)}
    ports=full.ports
    del full,conv,circ
    gc.collect()
    decs={}
    for width in sorted(set(Ls)|{W for _,W in settings(n)}):
        st=p.c.Strip(m,edges,width)
        p.c.check_free_representatives(st)
        z=n//2*(width-1)*(t+1)
        k=(width-1)*(t+1)
        assert st.ports==ports[:k]
        assert all(st.local[side].vertices==vertices[side][:z] for side in (1,-1))
        ds=[None,None,None]
        for j,side in enumerate((1,-1,0)):
            if (side==0 and width not in Ls) or (side and width-5 not in Ls):continue
            ds[j],ne=storelocal(d/f'm{width}_{j}.npz',st.local[side],st.ports if side else [])
            nedge+=ne
        decs[width]=(st,ds,z,k)
    print('T',t,'validated matching edges',nedge,flush=True)
    checked=w.check(m,glob,ix,decs,sample)
    assert checked==6*len(Ls)
    stats=dict(T=t,reference_bits=measured,scalar_tests=checked,matching_edges=nedge,seconds=round(time.perf_counter()-tick,2))
    save(d/'setup.json',stats)
    print('T',t,'ready',stats,flush=True)
    return stats
def graphs():
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(setup_job,times))

def sample(t,i):
    start=time.perf_counter()
    d=folder(t)
    info=json.loads((d/'setup.json').read_text())
    assert info['scalar_tests']==48 and info['T']==t
    sd=seed(t,i)
    m,conv,ix=layout_read(d)
    gl=opengraph(d/'global.npz')
    decs={}
    for width in sorted(set(Ls)|{W for _,W in settings(n)}):
        ds=[None,None,None]
        for j,side in enumerate((1,-1,0)):
            if (side==0 and width not in Ls) or (side and width-5 not in Ls):continue
            ds[j]=opengraph(d/f'm{width}_{j}.npz')
        decs[width]=(None,ds,(n//2)*(width-1)*(t+1),(width-1)*(t+1))
    circ=read_circuit(t)
    sam=sampler(circ,sd)
    rng=np.random.default_rng(sd+1)
    hist=np.zeros(1<<(1+len(Ls)),dtype=np.int64)
    labels=hashlib.sha256()
    t0=time.perf_counter()
    print(t,i,'ready after',round(t0-start,1),'s',flush=True)
    for j in range(0,each,p.BLOCK):
        size=min(each-j,p.BLOCK)
        a,ap,b,bp,syn,truth,raw,hidden=p.shots(m,sam,rng,conv,ix,size)
        labels.update(hidden)
        labels.update(truth)
        del raw,hidden
        code=(gl.decode_batch(syn)[:,0]^truth).astype(np.uint16)
        del syn
        for l,width in settings(n):
            y,wire=w.decode(decs,l,width,a,ap,b,bp)
            nbits,reads=w.counts(n,t,l,width)
            assert nbits==bits(t,l) and nbits==decs[l][3]+1 and reads==decs[l][3]+decs[width][2]
            assert wire.shape==(size,(nbits+7)//8) and (nbits%8==0 or not (wire[:,-1]>>(nbits%8)).any())
            code|=(y^truth).astype(np.uint16)<<(l-1)
        del a,ap,b,bp
        hist+=np.bincount(code,minlength=len(hist))
        if j//p.BLOCK in (0,9,24,39):print(t,i,'blocks',int(hist.sum()),round(time.perf_counter()-t0,2),'s',flush=True)
    assert hist.sum()==each
    rec=dict(T=t,shard=i,seed=sd,N=each,hist=hist.tolist(),labels_digest=labels.hexdigest(),
             seconds=round(time.perf_counter()-start,3),design=sha((ROOT/'design.json').read_bytes()))
    save(d/f'counts_{i}.json',rec)
    print(t,i,'complete',each,rec['seconds'],'s',flush=True)
    return rec

def experiment(workers=4):
    fingerprint=freeze()
    todo=[(t,i) for i in range(M) for t in reversed(times)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(sample,t,i):(t,i) for t,i in todo if not (folder(t)/f'counts_{i}.json').exists()}
        for job in as_completed(jobs):job.result()
    records=[]
    checks={}
    for t in times:
        d=folder(t)
        checks[t]=dict(setup=json.loads((d/'setup.json').read_text()),circuit=json.loads((d/'circuit.json').read_text()))
        for i in range(M):
            r=json.loads((d/f'counts_{i}.json').read_text())
            assert r['T']==t and r['seed']==seed(t,i) and r['shard']==i and r['design']==fingerprint
            assert len(r['hist'])==512 and sum(r['hist'])==r['N']==each
            records.append(r)
    assert len(set(r['labels_digest'] for r in records))==len(records)
    res=dict(design=fingerprint,checks=checks,
             index='The binary digits of each joint bin mark errors. Bit 0 is Global, bit L-1 is Wplus for L=2,...,9. No decoder is omitted on a block.',
             counts=records)
    fixed=ROOT/'counts.json'
    if fixed.exists():
        before=json.loads(fixed.read_text(encoding='utf8'))
        for old,new in zip(before['counts'],records,strict=True):
            assert all(old[k]==val for k,val in new.items() if k!='seconds')
        assert before['design']==res['design']
        print('Replay matched every joint histogram, seed and input-label fingerprint.')
    else:raise FileNotFoundError(fixed)
    print('Paired blocks',sum(r['N'] for r in records),flush=True)

def validate_short():
    # Positive control outside the new sample. Compare archived unmodified calls
    # to the constant-size converter and noiseless reference, including a full
    # independent replay against the supplied 100,000-block historical counts.
    import tempfile
    old=json.loads((src/'memory/duration/counts.json').read_bytes())
    cell=next(d for d in old['cells'] if d['T']==6)
    m,circ,glob,conv,ix,_,decs=w.prepare(n,6)
    assert certify_reference(circ)==circ.num_measurements
    assert not circ.reference_sample().any()
    sd=cell['seed']
    with tempfile.TemporaryDirectory(dir=TMP) as name:
        cv,ixx=layout_small(m,decs[n][0],Path(name))
    for a,b in zip(ix,ixx,strict=True):assert np.array_equal(a,b)
    st1=circ.compile_sampler(seed=sd+2)
    st2=sampler(circ,sd+2)
    gen1,gen2=(np.random.default_rng(sd+3) for _ in range(2))
    for size in (6,p.BLOCK):
        d1=p.shots(m,st1,gen1,conv,ix,size)
        d2=p.shots(m,st2,gen2,cv,ixx,size)
        assert all(np.array_equal(a,b) for a,b in zip(d1,d2,strict=True))
    print('Raw, detector inputs, frame and hidden labels identical on 1030 control blocks.',flush=True)
    hist={L:np.zeros(4,dtype=np.int64) for L in Ls}
    sam=sampler(circ,sd)
    gen=np.random.default_rng(sd+1)
    for start in range(0,cell['N'],p.BLOCK):
        a,ap,b,bp,syn,truth,_,_=p.shots(m,sam,gen,cv,ixx,min(p.BLOCK,cell['N']-start))
        g=glob.decode_batch(syn)[:,0]^truth
        for L,W in settings(n):
            y,wire=w.decode(decs,L,W,a,ap,b,bp)
            hist[L]+=np.bincount(2*(y^truth)+g,minlength=4)
    for L,W in settings(n):
        row=next(d for d in cell['rows'] if (d['L'],d['W'])==(L,W))
        prior=[sum(v for j,v in enumerate(row['hist']) if (2*((j>>2)&1)+(j&1))==k) for k in range(4)]
        assert hist[L].tolist()==prior
    res=dict(T=6,n=n,equal_raw_records=1030,archived_blocks=cell['N'],matched_joint_Wplus_Global_tables=len(hist))
    save(TMP/'control.json',res)
    print('Control matched',res,flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control',action='store_true',help='Replay only the 6-round historical control')
    parser.add_argument('--workers',type=int,default=4,choices=range(1,9))
    args=parser.parse_args()
    freeze()
    # Fresh builds re-run the controls and every block. An independent process
    # may build each graph. For narrow-memory hosts one worker is enough.
    for t in times:
        if folder(t).exists():raise FileExistsError(f'Use a fresh extraction. Already present: {folder(t)}')
    validate_short()
    if args.control:return
    if args.workers==1:
        for t in times:
            circuit_job(t)
            setup_job(t)
    else:
        circuits()
        graphs()
    experiment(args.workers)
    import subprocess
    subprocess.run([sys.executable,'-B',str(ROOT/'analysis.py')],cwd=ROOT,check=True)
if __name__=='__main__':main()
