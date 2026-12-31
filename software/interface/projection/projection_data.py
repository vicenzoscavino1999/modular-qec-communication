"""Input tables for the finite circuit certificate. Rebuilt by reproduce.py --full."""
from pathlib import Path
import os,sys,hashlib,gzip,json
from fractions import Fraction as Q
from collections import Counter
from functools import lru_cache
if not __debug__:raise RuntimeError("Run without -O")
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
D=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(D.parents[1]/'memory/bell_endpoints'))
from check_ends import b,c,DEP,RB,ends_by_position,np
raw=gzip.decompress((D.parents[1]/'memory/coefficients/path_counts.json.gz').read_bytes())
assert hashlib.sha256(raw).hexdigest()=='032df78fd05515bc6772e49e204a89a2f7acde92fd088684fcdbc211b1cca3c2'
def rows(items):return Counter({tuple(u[:-1]):u[-1] for u in items})
def decode():
 a,b,c1,e1=json.loads(raw)
 return ({k:rows(v) for k,v in a},{k:rows(v) for k,v in b},{tuple(k):rows(v) for k,v in c1},rows(e1))
blocks,ends,short,mid=decode()
tabs=c.seam_jump_tables(RB,DEP,Q(1),Q(1),mid,short)
@lru_cache(None)
def more():
 terms={j:{i:c.labelled_blocks(j,i) for i in (-1,1)} for j in range(1,6)}
 terms[6]=ends
 return terms
@lru_cache(None)
def exits():
 n=31
 s=Q(61,50);v=Q(21,10)
 return [[q/(s*v)**j for j,q in enumerate(ends_by_position(blocks,more(),sg,v,s,n,DEP))] for sg in (-1,1)]
