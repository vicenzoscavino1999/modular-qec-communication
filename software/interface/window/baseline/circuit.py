"""Reuse the public physical model. The compressed Stim circuit is also used by the independent projection check."""
from pathlib import Path
import sys, os, time, hashlib, json, gzip
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
if not __debug__:
    raise RuntimeError("Assertions required. Do not use -O.")
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
READOUT=ROOT.parents[2]/'readout'
sys.path.insert(0,str(READOUT/'commitment'))
import commit
core=commit.core
pt=commit.pt
np=core.np
N=T=31
W=7
Z=2880
K=192
HASH='19495cb20629bda0d2310288d15f36fceacf72edebef5fbc949a15cc178ebe08'
def get_circuit():
    m=pt.c.Memory(N,T)
    source=ROOT.parents[1]/'projection'/'independent'/'circuit.stim.gz'
    c=pt.stim.Circuit(gzip.decompress(source.read_bytes()).decode('ascii'))
    assert hashlib.sha256(str(c).encode()).hexdigest()==HASH
    with np.load(READOUT/'data'/'31.npz',allow_pickle=False) as z:
        assert HASH==json.loads(str(z['meta']))['circuit_hash']
    return m,c

if __name__=='__main__':
    m,c=get_circuit()
    print('Verified circuit',N,T,HASH,'measurements',c.num_measurements,flush=True)
