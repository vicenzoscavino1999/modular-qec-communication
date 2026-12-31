"""Numerical and finite checks of the 193-bit certificate. No random trials."""
import sys,os,json,hashlib,argparse
from fractions import Fraction as Q
sys.dont_write_bytecode=True
if not __debug__:raise RuntimeError("Run without -O")
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import fault_model,path_counts,label_masses,transfer_bounds
from path_counts import D
from label_masses import up
def frozen():
    # Numerical inputs and code shared with the primary calculation.
    files=['central.py', 'projection_bounds.py', 'projection_data.py', 'projection_rule.py', 'reproduce.py', 'result.json', 'memory/coefficients/path_counts.json.gz']
    entries=[(n,D.parent/n) for n in files[:-1]]
    entries.append((files[-1],D.parents[2]/files[-1]))
    digest=hashlib.sha256(b''.join(n.encode()+b'\0'+hashlib.sha256(f.read_bytes()).digest()
                                   for n,f in entries)).hexdigest()
    assert digest=='f8013c77c645bd7c8454935976b72a88d23695a0a58ca412fde2fdde9f572d94'
    assert hashlib.sha256((D/'ends.json').read_bytes()).hexdigest()=='b804d494bd70ee8be6a3e61a7dca02e19263938f7f2baed2a8192698e86096f7'
    return json.loads((D.parent/'result.json').read_bytes())
def contrast(J,E):
    # Only AFTER proving the bound, compare against the actual protocol and its scores.
    sys.path.insert(0,str(D.parent))
    import projection_data,projection_bounds,projection_rule
    assert J==projection_data.tabs and E==projection_data.exits()
    scores=label_masses.generate_labels(J,E)
    assert scores=={(i,j):p for i,j,p in projection_bounds.labels()}
    assert len(scores)==70679 and len(projection_rule.catalogue())==70679
    for i in range(448):
        assert all((i,j) in scores for j in (-1,-2))
    # Check all 960 packet coordinates, the frame, and nontrivial linear combinations.
    seed=(1<<446)|int('1001110011'*44,2)
    for k in range(961):
        w=1<<k if k<960 else 0
        msg=projection_rule.send(w,int(k==960),seed)
        a=k-256
        z=0
        if 0<=a<192:z=1<<a
        if 192<=a<448:z=sum(((seed>>(r+447-a))&1)<<r for r in range(192))
        expected=tuple((z>>r)&1 for r in range(192))+(int(k<256 or k==960),)
        assert msg==expected
    assert projection_rule.mix(1<<192,0)==0
    print('PASS protocol and all 70679 score entries')
    print('PASS base protocol controls',projection_rule.check())
def run(complete):
    baseline=frozen()
    print('PASS input fingerprints')
    print('PASS Stim',fault_model.check(),flush=True)
    if complete:path_counts.rebuild(True)
    J,E,other=label_masses.audit()
    c,rows,slack=transfer_bounds.verify(J,E,False)
    r,rrows,rslack=transfer_bounds.verify(J,E,True)
    assert (rows,slack,rrows,rslack)==(81648,44,43344,44)
    vals=dict(central=c,**other)
    upper={k:up(10**12*z) for k,z in vals.items()}
    assert all(v<=baseline['upper'][k] for k,v in upper.items())
    assert sum(baseline['upper'].values())==6061054869
    cases={'ordinary':(c+sum(other.values()),'total_upper'),
           'relaxed_geometry':(r+sum(other.values()),'loose_geometry_upper'),
           'both_orientations':(c+sum(other.values())+other['long_returns'],'full_orientation_upper')}
    for name,(value,key) in cases.items():
        ub=up(value*10**12)
        assert ub<=baseline[key]<10**10
        print('PASS',name,'independent upper bound',ub,'reference upper bound',baseline[key],'units of 1e-12')
    contrast(J,E)
    assert baseline==frozen()
    print('PASS 193 bits, risk below 1 percent, no Monte Carlo')
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--full',action='store_true',help='rebuild the independent path tables first')
    run(ap.parse_args().full)
