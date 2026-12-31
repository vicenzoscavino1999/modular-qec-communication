"""Arithmetic of Note 2 and optional independent recomputation of both path tables."""
from fractions import Fraction as Q
from pathlib import Path
import os,sys,json,math,argparse
if not __debug__: raise RuntimeError('Keep assertions enabled')
ROOT=Path(__file__).resolve().parent
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
S=Q(61,50)
V=Q(21,10)
CAP={29:Q(81545,10**6),31:Q(83694,10**6)}
n=T=31
TARGET=Q(1,100)
def table(L):
    assert L in CAP
    gamma=Q(61,53) if L<n else Q(1)
    return (T+1)*(gamma*CAP[L]*S**(-L)+86*n*(S*V)**(-L))
def generic(W,L):
    s=Q(31,25)
    return (T+1)*13_000_000*s**(-L), (T+1)*86*n*(s*V)**(-W)
def main(full):
    sys.path.insert(0,str(ROOT.parents[1]/'memory'/'bell_strips'))
    import check_strips as c
    assert c.S==S and c.V==V and c.GAMMA==Q(61,53)
    assert all(c.CAPS[i]==a for i,a in CAP.items())
    assert c.risk(n,T,29)==table(29)
    assert Q(56323,10**7)<table(31)<Q(56324,10**7)
    assert Q(94,10000)<table(29)<TARGET
    for W in (7,9):
        a,b=generic(W,7)
        assert a>1 and b>1
        print('Generic W,L',W,7,'before clipping',float(a),float(b))
    for L in CAP:
        print('Width',L,'ceiling',float(table(L)),'budget',float(TARGET-table(L)),flush=True)
    if not full:return
    c.templates()
    c.e.contacts()
    data=c.full_counts()
    for L,cap in CAP.items():
        c.time_check(L)
        x=c.e.finite(*data,L,S,v=V,R=8,H=6,mem=2,mod=12)
        assert isinstance(x,Q)
        a=(x/(L+1)-86*L*(S*V)**(-L))*S**L
        assert 0<a<=cap
        print('PASS physical path coefficient for',L,'<=',str(cap),'value',float(a),flush=True)
    print('PASS path tables, sharp physical width 31, cut width 29.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true')
    main(p.parse_args().full)
