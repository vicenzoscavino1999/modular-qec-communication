"""Simulate the five intermediate durations with paired trials."""
import os, sys, json, hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[v]='1'
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import simulate_W as w
n=31
T=(6,8,12,16,24)
N=100_000
Ls=tuple(range(2,10))
def seed(n,t): return 1329000000+10000*n+10*t
def settings(n):
    return [(L,W) for L in Ls for W in sorted({L,w.w0(n,L),w.wplus(n,L),n})]
def budget(n,t):return N
def sample(t):
    # Las tres entradas del diseño se sustituyen solo en la memoria del proceso hijo.
    w.seed,w.settings,w.num=seed,settings,budget
    return w.cell((n,t))
K=len(T)*(1+len(settings(n)))
P=len(T)*sum((W>L)+(L<W<n) for L,W in settings(n))
assert K==140 and P==150 and w.p.RATES==(.001,.01)
assert len({seed(n,t)+j for t in T for j in range(4)})==4*len(T)
def source_digest(file):
    # The protocol identifies the circuit import by its name at selection.
    data=file.read_bytes()
    if file.name=="paired_T.py":
        assert hashlib.sha256(data).hexdigest()=="202aaacb5a1caee0c1744f872fa3ada5f5bd1ec2f70264c36485a89927bbea0b"
        data=data.replace(b"base=HERE.parent/'circuit'", b"base=HERE.parent/'scratch_circuit_area'")
    return hashlib.sha256(data).hexdigest()

def design():
    modules=[w,w.p,sys.modules['check_all_T'],w.p.c,w.p.sim]
    return dict(n=n,T=list(T),N=N,LW=[list(x) for x in settings(n)],seeds=[seed(n,t) for t in T],
        seed_offsets='0 circuit, 1 hidden input, 2/3 separate scalar checks',
        versions=[sys.version.split()[0],w.p.stim.__version__,w.np.__version__,w.p.pymatching.__version__,w.p.scipy.__version__],
        sources={Path(m.__file__).name:source_digest(Path(m.__file__)) for m in modules},
        local=.001,link=.01,link_channel='depolarizing',coverage=1,block=w.p.BLOCK,
        hist_index='8*Frontier_error + 4*W_error + 2*fullPrefix_error + Global_error',
        target=.01,primary='Wplus, first L with CP upper <= target; first L with lower <= target also reported',
        fwer=.01,cp=.005,K=K,cp_tail=.005/(2*K),paired=.005,P=P,
        paired_test='two-sided exact McNemar, Bonferroni. W>L vs F; L<W<n vs P; same L,T.')
def run():
    out=HERE/'counts.json'
    if out.exists():raise SystemExit('Use an empty output directory. Existing counts protected.')
    obj=dict(design=design(),cells=[])
    def save():
        tmp=out.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n',encoding='utf8')
        tmp.replace(out)
    save()
    print('Design saved. K, P, seeds:',K,P,obj['design']['seeds'],flush=True)
    with ProcessPoolExecutor(max_workers=5) as pool:
        jobs=[pool.submit(sample,t) for t in reversed(T)]
        for future in as_completed(jobs):
            cell=future.result()
            assert cell['N']==N and cell['seed']==seed(n,cell['T'])
            obj['cells'].append(cell)
            obj['cells'].sort(key=lambda c:c['T'])
            save()
            print('T',cell['T'],'N',N,'seconds',cell['seconds'],'checks',cell['checks'],flush=True)
    assert [c['T'] for c in obj['cells']]==list(T)
    print('PASS',N*len(T),'blocks')
if __name__=='__main__': run()
