"""Reproduce the article's numerical results from the supplied records."""
import argparse, hashlib, json, os, shutil, subprocess, sys, tempfile
from fractions import Fraction as Q
from pathlib import Path
from importlib.metadata import version

if not __debug__:
    raise RuntimeError("Assertions are required. Remove -O and PYTHONOPTIMIZE.")
BASE=Path(__file__).resolve().parent
SRC=BASE/'memory'
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', MPLBACKEND='Agg')
PY=[sys.executable,'-B','-u','-X','utf8']
def check_files():
    for s in (BASE/'SHA256SUMS').read_text(encoding='utf8').splitlines():
        digest,key=s.split('  ',1)
        if hashlib.sha256((BASE/key).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('SHA-256: '+key)
    for pair in (BASE/'requirements.txt').read_text().splitlines():
        name,need=pair.split('==')
        assert version(name)==need, (name,version(name),need)
    assert sys.version_info[:3]==(3,12,10), sys.version
    print('PASS SHA-256, Python and dependencies',flush=True)

def check_exponents():
    """Outward endpoints for the four columns of the Theorem 8 table."""
    from decimal import Decimal, ROUND_FLOOR, ROUND_CEILING, localcontext
    import verify_q2_rate1 as rate
    I=rate.Interval
    def down(x):return x.quantize(Decimal("0.0001"), rounding=ROUND_FLOOR)
    def up(x):return x.quantize(Decimal("0.0001"), rounding=ROUND_CEILING)
    with localcontext() as ctx:
        ctx.prec=64
        # H2(delta)<1/2 on the increasing branch gives an upper exponent.
        delta=I("0.11002786443")
        assert (-delta*delta.ln()-(1-delta)*(1-delta).ln()-I(2).ln()/2).hi<0
        for j,prob in zip((3,4,5,6,9,12),rate.RATES,strict=True):
            p=I(prob)
            # A feasible u just above the root gives a joint lower bound.
            u=I(rate.brentq(lambda x:rate.kl(x,prob)-rate.LOG3,prob,.95)+1e-10)
            def kl(x):return x*(x/p).ln()+(1-x)*((1-x)/(1-p)).ln()
            assert p.hi<u.lo and u.hi<(1-p).lo and (kl(u)-I(3).ln()).lo>0
            x=kl(1-u)
            assert (x-I(3).ln()).lo>0
            y=(x.exp()+3*(-x).exp())/2-1
            joint=(y+(y*y-1).sqrt()).ln()
            full=-(2*(p*(1-p)).sqrt()).ln()
            half=(1-2*delta)*(1-2*p)*((1-p)/p).ln()
            row=rate.optimize_row(prob)
            assert row['a1']==row['a2']==1e-7
            lower,_=rate.interval_witness(row)
            values=up(full.hi),down(joint.lo),down(lower),up(half.hi)
            assert values[2]>values[0]
            if j==3:assert down((x-I(3).ln()).lo)==Decimal("3.6129")
            if j==4:assert values[1]>values[3]
            print('Exponent',j,*values)
            print('Witness',j,*(format(row[k],fmt) for k,fmt in
                  [('u','.9f'),('d1','.8f'),('d2','.8f'),('t','.8f')]))
    print('PASS preprint exponent table: six rows, upper/lower/lower/upper rounding',flush=True)


def check_coefficients(c, rebuilt=None):
    # Reuse the packaged circuit and the common Bell path enumeration.
    sys.path.insert(0,str(SRC/'coefficients'))
    import bell_bounds, contact_code, feedback, identities, parity_transport
    tables=bell_bounds.path_counts(rebuilt)
    laws=bell_bounds.check(c,tables)
    contact_code.check(c,tables)
    feedback.fine()
    feedback.integration(c)
    identities.cycle(c)
    feedback.coarse()
    identities.grouping()
    print('PASS feedback: projection, confirmations and all minimizers on the test grid')
    feedback.flags()
    identities.affine()
    identities.arithmetic(feedback.coefficients(laws))
    print('PASS parity lower bounds: all 12 displayed floors, including the three strict separations at X-only noise')
    parity_transport.check(c)
    bell_bounds.memory_tail()
    print('PASS preprint coefficients: numerical bounds and finite identities',flush=True)


def check_paths(full):
    sys.path.insert(0,str(SRC/'bell_strips'))
    import check_strips as x
    e=x.e
    b=e.b
    b.channels()
    b.raw()
    b.fibres()
    b.geometry()
    e.contacts()
    e.implications()
    x.templates()
    physical(x)
    x.implications()
    if not full:
        print('Quick mode uses the saved path counts for Supplementary Note 2.')
        check_coefficients(x.c)
        return
    print('Rebuilding the shared counts from the physical circuit.',flush=True)
    data=x.full_counts()
    blocks,terms,short,mid=data
    b.certificate(blocks,terms[6],short,mid)
    check_coefficients(x.c,(blocks,terms[6],short,mid))
    x.verify_paths(data)
    values={}
    for n in range(29,63,2):
        if n<=33:
            values[n]=e.finite(*data,n,Q(122,100))
        else:
            values[n]=e.finite(*data,n,Q(119,100),R=6,H=4,mem=1,mod=4)
    assert max(values[n] for n in [29,31,33])<=Q(899,100000) and values[31]<Q(655,100000)
    assert max(values.values())<=Q(904,100000)
    print('PASS 17 distances, 11 widths and the right endpoint calculation.',flush=True)
    # Full physical endpoints, before the strip penalty in Note 2.
    tight = {n:(n+1)*(a*x.S**(-n)+86*n*(x.S*x.V)**(-n)) for n,a in x.CAPS.items()}
    assert set(tight)==set(range(29,51,2))
    assert max(tight.values())<=Q(7657545,10**9) and tight[31]<=Q(5632368,10**9)
    assert max(values[n] for n in range(51,63,2))<=Q(815780,10**9)
    for n,cap in zip(range(51,63,2), (111806,111888,111960,112031,112095,112157), strict=True):
        s=Q(119,100)
        coef=(values[n]/(n+1)-86*n*(s*x.V)**(-n))*s**n
        assert 0<coef<=Q(cap,10**6), (n,coef)
    assert x.risk(65,65,33)<Q(920,100000)
    print('PASS all 17 finite coefficients with both zero-jump orientations and the distance-65 strip.')
    s=Q(31,25)
    assert 64*(101*s**(-63)+86*63*(s*x.V)**(-63))<=Q(8412696,10**9)
    assert Q(65,64)<s and Q(65,63)<s*x.V
    print('PASS full width: <0.842% from odd distance 29 (depolarizing links)')
    right_exit(e,blocks,terms)

def right_exit(e,blocks,terms):
    # Independent positive polynomial count for the right boundary.
    # Keep all three labelled choices when marked or just the retained one when unmarked.
    from collections import Counter
    from fractions import Fraction as F
    from math import ceil
    s=F(61,50)
    v=F(21,10)
    h=s*v
    gamma=F(61,53)
    def words(rows):
        d=Counter()
        for row in rows:
            for (x,y,t,f),weight in row.items():
                d[x,f]+=weight
        return d
    def terminal(j):return words(terms[j].values())
    def bulk(j):return words([blocks[j]]) if j else {(0,0):1}
    def charges(x,f,j,coeff):
        return F(coeff,15000**f)*h**x * F(17)**(2*f-j)
    exitoptions=[(0,1),(1,45),(1,8),(1,8)]
    direct=F(76+80,15000)*h
    small=Counter({1:direct})
    for j in range(1,6):
        for (x,f),m in terminal(j).items():
            for k,r in exitoptions:
                if x>=0 and 2*(f+k)>=j+1:
                    small[x+1]+=F(m*r,15000**(f+k))*h**(x+1)
    # Convolve by mark count over the integers BEFORE applying the tilt, for each remainder length.
    seed=Counter()
    for j in range(5):
        by=Counter()
        for (x,f),m in terminal(6).items():
            for (xx,ff),mm in bulk(j).items():
                for k,r in exitoptions:
                    by[x+xx+1,f+ff+k]+=m*mm*r
        for (x,f),ar in by.items():seed[x,(2*f-7-j)%12]+=charges(x,f,7+j,ar)
    K=Counter()
    for (x,f),m in bulk(5).items():K[x,(2*f-5)%12]+=charges(x,f,5,m)
    prec=10**16
    Kint={t:ceil(a*prec) for t,a in K.items()}
    lam=sum(Kint.values())
    assert lam<prec
    def upper(L):
        from math import ceil
        add=[0]*(12*L)
        for (x,r),val in seed.items():add[12*(x%L)+r]+=ceil(val*prec)
        kernel=[[(a,12*((x-d)%L)+(r-w)%12) for (d,w),a in Kint.items()] for x in range(L) for r in range(12)]
        def apply(y):
            return [base+(prec-1+sum(p*y[k] for p,k in row))//prec for base,row in zip(add,kernel)]
        y=[ceil(F(max(add)*prec,prec-lam))]*len(add)
        for _ in range(150):
            y=apply(y)
        assert all(y1<=y0 for y1,y0 in zip(apply(y),y))
        prev=e.ends_by_position(blocks,terms,1,v,s,L,e.DEP)
        ratios=[]
        for x in range(1,L):
            bound=small[x]+sum(F(y[12*x+r],prec*17**r) for r in range(12))
            assert bound<=gamma*prev[x],(L,x,float(bound),float(prev[x]))
            ratios.append(bound/prev[x])
        print("L",L,'max folded ratio',float(max(ratios)),'sum',float(sum(ratios)),flush=True)
    for L in range(29,50,2):upper(L)
    print("PASS, all",sum(range(28,49,2)),"span comparisons")
    

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def equal_counts(actual,reference):
    a=read(actual)
    b=read(reference)
    for obj in (a,b):
        for cell in obj['cells']:
            assert cell.pop('seconds')>0
    assert a==b, 'Design or histogram mismatch'
    print('PASS 500,000 blocks, 135 complete histograms, 810 reference checks.')

def experiments(d,full):
    dest=d/'memory'
    for path in ('modular_qec','circuit','memory','long_duration'):
        shutil.copytree(BASE/path,d/path)
    os.environ['MPLCONFIGDIR']=str(d/'mpl')
    test=dest/'duration'
    if full:
        (test/'counts.json').rename(d/'reference.json')
        return subprocess.Popen(PY+[str(test/'simulate.py')],cwd=d)
    return None

def analyze(d,full):
    dest=d/'memory'
    if full:
        equal_counts(dest/'duration/counts.json',d/'reference.json')
    for folder,script,table in [('', 'analyse_T.py', 'paired_results.csv'),
                                ('', 'analyse_W.py', 'width_results.csv'),
                                ('budgets','analyse.py','budgets.csv'),
                                ('duration','analyse.py','results.csv')]:
        target=dest/folder/table
        target.rename(d/table)
        subprocess.run(PY+[str(dest/folder/script)],check=True,cwd=d)
        assert target.read_bytes()==(d/table).read_bytes(), table
    print('PASS width, budget and duration tables reproduced byte for byte.')
    subprocess.run(PY+[str(dest/'figures/duration.py'),str(d/'supp_duration.pdf')],check=True,cwd=d)
    assert (d/'supp_duration.pdf').stat().st_size>1000
    extra_checks(dest)

def physical(x):
    # Check the hypotheses actually used by the half-word and seam charges.
    # A longer schedule is included outside the catalogue of forty local cases.
    c=x.c
    for n,t in [(n,t) for n in range(3,18,2) for t in range(1,6)]+[(19,8)]:
        m=c.Memory(n,t)
        stats,edges,_,caps=c.inspect(m)
        assert stats[0]==2 and stats[2]==(1,1,1) and stats[5]==1
        assert {tuple(b-a for a,b in zip(u,v)) for u,v in edges}==set(c.OFFSETS)
        assert all(a<=b for row,bounds in zip(caps,((53,0),(68,8)))
                   for a,b in zip(row,bounds))
        if (n,t)==(19,8):
            for L in (9,17,19):
                x.free_columns(c.Strip(m,edges,L))
    print('PASS Stim supports, masses and contacts for 40 templates and n=19, T=8.')

def extra_checks(dest):
    import csv
    # Verify CP decisions at 1% by integer binomial tails, independently of beta quantiles.
    obj=read(dest/'duration/counts.json')
    N=100000
    den=100**N
    mass=99**N
    cum=0
    lo=hi=None
    for k in range(N+1):
        if hi is None and 56000*(den-cum)<den:
            hi=k
            break
        cum+=mass
        if 56000*cum<=den:
            lo=k
        mass,rem=divmod(mass*(N-k),99*(k+1))
        assert not rem
    assert (lo,hi)==(872,1134)
    def label(k):
        return 'yes' if k<=lo else 'no' if k>=hi else 'unresolved'
    # Exact two-sided binomial comparison with p=1/2 and family level 1/200.
    def paired(a,b):
        u=1
        cdf=1
        for i in range(1,min(a,b)+1):
            u=u*(a+b-i+1)//i
            cdf+=u
        return 'unclear' if 60000*cdf>1<<(a+b) else ('lower' if a>b else 'higher')
    with (dest/'duration/results.csv').open(encoding='utf8',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['series']=='duration']
    assert len(rows)==160
    count=tests=0
    for cell in obj['cells']:
        assert cell['N']==N
        t=cell['T']
        assert cell['checks']==162
        for a in cell['rows']:
            L,W,h=a['L'],a['W'],a['hist']
            assert len(h)==16 and all(isinstance(z,int) and z>=0 for z in h) and sum(h)==N
            err=sum(z for i,z in enumerate(h) if i&4)
            reps=[r for r in rows if (int(r['T']),int(r['L']),int(r['W']))==(t,L,W)]
            assert reps and all(int(r['errors'])==err and r['fits']==label(err) for r in reps)
            count+=1
            assert sum(z for i,z in enumerate(h) if i&1)==0
            for name,u in [('F',8),('P',2)]:
                if W==L or (name=='P' and W==31):
                    continue
                a0=sum(z for i,z in enumerate(h) if i&u and not i&4)
                b0=sum(z for i,z in enumerate(h) if i&4 and not i&u)
                decision=paired(a0,b0)
                assert all(r['vs_'+name]==decision for r in reps)
                tests+=1
        assert label(0)=='yes'
        count+=1
    assert (count,tests)==(140,150)
    first=[(int(r['T']),int(r['bits'])) for r in rows if r['rule']=='W+' and r['bits']==r['certified_bits']]
    assert first==[(6,29),(8,37),(12,53),(16,69),(24,126)]
    print('PASS integer decisions for CP and McNemar:',count,tests,'| accepted errors <=',lo,'| excluded >=',hi)

    # Regression checks for the restricted-source bound and uncompressed packet.
    from decimal import Decimal as D,localcontext
    with localcontext() as ctx:
        ctx.prec=60
        def coef(p):
            v=D(p.numerator)/D(p.denominator)
            return (2*v*(1-v)/(1-2*v))**2/D(2).ln()
        def odd(*ps):
            from math import prod
            return (1-prod(1-2*p for p in ps))/2
        p,z,u,v,bt=Q(1,2998),Q(1,1000),Q(1,14986),Q(2,14988),Q(1,373)
        assert coef(Q(2,375))<4*coef(bt)
        for beta,limit in [(0,'0.0000173724'),(bt,'0.000112908'),(Q(1,100),'0.000808640')]:
            eff=odd(p,z,beta,u,u,v,v)
            assert D(limit)<=coef(eff)<D(limit)+D('1e-9')
        for s,cap in [('1.24','4.64876'),('1.11','9.58222')]:
            assert 0<D(cap)-1/D(s).ln()<D('0.00001')
    print('PASS restricted-source and direct-packet cross-checks.')

def extensions(refit):
    for program in ("bounds/bell.py", "bounds/interior.py", "bounds/last_readout.py",
                    "bounds/two_messages.py", "matched/confidence.py"):
        print("Checking",program,flush=True)
        subprocess.run(PY+[str(BASE/program)],cwd=BASE,check=True)
    for program in ("readout/willow_plane/check.py", "readout/check.py"):
        subprocess.run(PY+[str(BASE/program)], cwd=BASE, check=True)
    if refit:
        subprocess.run(PY+[str(BASE/"matched/refit.py")],cwd=BASE,check=True)

def resource_checks():
    programs=('gate_counts','accepted_blocks','bandwidth','edge_bounds',
              'faces','windows','window_repair','routing')
    for name in programs:
        script=BASE/'checks'/(name+'.py')
        print('Checking',script.name,flush=True)
        subprocess.run(PY+[str(script)],cwd=BASE,check=True)
    print('PASS RESOURCES',flush=True)

def interface_checks(full=False):
    # These programs have distinct protocol parameters. Isolate their imports.
    root=BASE/'interface'
    def run(script,*args):
        print('Checking interface/'+script,flush=True)
        subprocess.run(PY+[str(root/script),*args],cwd=root,check=True)
    run('projection/reproduce.py', *(['--full'] if full else []))
    if full:
        run('projection/independent/verify.py')
        run('calibration/supports.py')
        run('calibration/orientation.py')
    run('window/reproduce.py')
    run('link/summary.py')
    run('calibration/reproduce.py')
    run('plot.py','--check')
    subprocess.run(PY+[str(BASE/'readout'/'contacts'/'check.py')],cwd=BASE,check=True)
    # Original controls use different samples, release times or references.
    run('window/baseline/reproduce.py')
    run('link/base/reproduce.py')
    run('reference/reproduce.py')
    print('PASS INTERFACE',flush=True)

def finite_checks():
    """Recompute fixed-matrix and rotated-code bounds and use each stored trial once."""
    root=BASE/'interface'
    for script in ('fixed/grid.py','fixed/certificate.py','fixed/results.py',
                   'projection/fraction.py','rotated/geometry.py','rotated/propagation.py','rotated/noise.py'):
        print('Checking interface/'+script,flush=True)
        subprocess.run(PY+[str(root/script)],cwd=root,check=True)
    data=root/'compression'
    report=json.loads((data/'results.json').read_bytes())
    for key,digest in report['code_files'].items():
        assert hashlib.sha256((data/key).read_bytes()).hexdigest()==digest
    assert report['training_blocks']==12288
    pilot,cc=report['exploration'],report['confirmation']
    assert (pilot['blocks'],cc['blocks'])==(12288,375424)
    for sample in (pilot,cc):
        assert sample['lossless_packets_checked']==3*sample['blocks']
        assert all(sample['mismatched_'+k]==0 for k in ('packets','records','decisions'))
    assert report['raw_rank']==3072 and report['reference_payload']==193
    # SI 8.1.1. Each round gives 6 fresh masks; 90 interior
    # values on each of 32 planes give the entropy contribution.
    from math import log2
    masks, interior = 6*31, 90*32
    assert report['last_plane_rank']==96 and interior+6*32==report['raw_rank']
    p=1/1000
    floor=masks+interior*(-p*log2(p)-(1-p)*log2(1-p))
    assert abs(floor-report['one_way_full_reconstruction_floor_bits'])<1e-10
    # 1000 h2(1/1000) = log2(1000**1000 / 999**999).
    # Compare with the printed threshold using integers, before rounding.
    threshold=Q('218.85')
    target=(threshold-masks)*1000/interior
    a,b=target.numerator,target.denominator
    assert 1000**(1000*b) > 2**a * 999**(999*b)
    assert threshold > report['reference_payload']
    print('PASS SI 8.1.1: lossless prefix coding > 218.85 bits on average; '
          'decision payload = 193 bits',flush=True)
    lengths=[cc[k]['payload']['sum'] for k in ('coordinates','combinatorial','arithmetic')]
    assert lengths==[302294616,211563805,182361071]
    bits=min(lengths)/cc['blocks']
    assert (round(bits,2),round(100*(1-193/bits),2))==(485.75,60.27)
    assert report['shared_table_bits']==314928 and round(bits+314928/cc['blocks'],2)==486.59
    print('PASS FINITE including saved compression counts',flush=True)

def geometry_checks():
    for name in ('orientation', 'layouts', 'staircase', 'crosscheck'):
        subprocess.run(PY+[str(BASE/'geometry'/(name+'.py'))],cwd=BASE,check=True)
    print('PASS GEOMETRY',flush=True)

def article_data(work):
    """Rebuild the strip and global error rates from the 64 production batches."""
    sys.path.insert(0, str(BASE/'modular_qec'))
    from circuit.sim_certified_point import METHODS, wilson
    record = read(BASE/'data/results_certified_point.json')
    shards = record['production_shards']
    rows = record['results']
    assert len(shards) == 64 and sum(r['shots'] for r in shards) == 3_200_000
    assert len(rows) == len(METHODS)*len(record['validation']) == 30
    for row in rows:
        group = [g for g in shards if (g['n'],g['scenario']) == (row['n'],row['scenario'])]
        i = METHODS.index(row['decoder'])
        shots = sum(g['shots'] for g in group)
        errors = sum(g['errors'][i] for g in group)
        assert shots == row['shots'] and errors == row['errors']
        assert row['risk'] == errors/shots and row['wilson95'] == wilson(errors,shots)
        assert all(g['packet' if i == 0 else 'raw'] == row['packet_bits'] for g in group)
    print("PASS Fig. 2a,b and SI Table 1: 30 results from 64 batches",flush=True)
    for study in ('rotated','devices'):
        subprocess.run(PY+[str(BASE/'experiments.py'),study,'--output',str(work)],cwd=BASE,check=True)
    subprocess.run(PY+[str(BASE/'willow_trends.py')],cwd=BASE,check=True)


def run_suite(full, figures):
    with tempfile.TemporaryDirectory(dir=BASE,prefix='local_') as t:
        d=Path(t)
        replay=experiments(d,full)
        try:
            print("\n1. Local records, communication and error bounds (Figs. 1 and 2)",flush=True)
            for script in ['check_W.py','hidden_signs/check_parity.py','constants/check_constant.py']:
                extra=['--quick'] if script=='check_W.py' else []
                subprocess.run(PY+[str(SRC/script),*extra],check=True,cwd=d)
            check_paths(full)
            print("\n2. Lossless compression and the fixed message (Figs. 2c and 3)",flush=True)
            finite_checks()
            geometry_checks()
            print("\n3. Late messages, gates and decision time (Fig. 4 and SI Notes 4-6)",flush=True)
            resource_checks()
            extensions(full)
            print("\n4. CPU traces and paired records (Extended Data and SI Note 8)",flush=True)
            interface_checks(full)
            article_data(d)
            print("\n5. Further bounds for the integral preprint",flush=True)
            check_exponents()
        finally:
            if replay is not None and replay.wait():
                raise RuntimeError("Intermediate duration replay failed")
        print("\n6. Widths and storage times (Figs. 1c, 2d-f and SI Fig. 1)",flush=True)
        analyze(d,full)
        subprocess.run(PY+[str(BASE/"long_duration/analysis.py")],cwd=BASE,check=True)
        if figures:
            subprocess.run(PY+[str(BASE/'make_figures.py'),'--output',str(BASE/'figures')],cwd=BASE,check=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--full',action='store_true',help='Rebuild path bounds and replay the additional 500,000 blocks')
    mode.add_argument('--coefficients',action='store_true',help='Check the preprint exponent and coefficient tables with saved path counts')
    mode.add_argument('--extensions', action='store_true', help='Raw parities, two messages, readout and paired comparisons')
    mode.add_argument('--resources', action='store_true', help='Fig. 4: finite tests of gate counts, accepted blocks and decision time')
    mode.add_argument('--interface',action='store_true',help='SI Tables 5-6, Willow contact selection and preprint controls')
    mode.add_argument('--finite',action='store_true',help='Figs. 2c and 3: compression, fixed matrix, paired decisions, timing traces and rotated-code control')
    mode.add_argument('--geometry',action='store_true',help='Logical paths, circuit signatures and staircase transfer bounds')
    p.add_argument('--figures',action='store_true',help='Also generate the eight article and supplement plots in figures/')
    args=p.parse_args()
    if args.figures and any((args.geometry,args.finite,args.interface,args.resources,args.extensions,args.coefficients)):
        p.error("Use --figures alone or with --full.")
    check_files()
    if args.geometry:
        geometry_checks()
        return
    if args.finite:
        finite_checks()
        return
    if args.interface:
        interface_checks()
        return
    if args.resources:
        resource_checks()
        return
    if args.extensions:
        extensions(False)
        print('PASS EXTENSIONS')
        return
    if args.coefficients:
        check_exponents()
        sys.path.insert(0,str(SRC/'bell_strips'))
        import check_strips
        check_coefficients(check_strips.c)
        return
    run_suite(args.full, args.figures)
    print('PASS', 'FULL' if args.full else 'QUICK')
if __name__=='__main__':
    main()
