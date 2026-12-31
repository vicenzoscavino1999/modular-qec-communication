"""Recover the two W=L=7 records of each trial and check its identity."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import sys

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError('Use Python without -O')
HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'window'
BPLUS = HERE.parent / 'link'
sys.path.insert(0, str(BASE))
from model import Memory, pt, np, cfg, HASH, DIGEST, pairs
sys.path.insert(0, str(BPLUS))
from records import inputs

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

DESIGN = HERE / 'design.json'
assert sha(DESIGN) == '714a0d413eeb1e231fe7c093d7de06042691d9637f1ee15fb55f707e6ef30df7'
spec = json.loads(DESIGN.read_text(encoding='utf8'))
assert DIGEST == spec['design_sha256'] and HASH == spec['circuit_sha256']
assert cfg['groups'] == spec['groups'] and cfg['batch'] == 1024
assert (BASE.parent/'projection/independent/circuit.stim.gz').is_file()
idx = pairs.index((7,7))

def reference(group):
    with np.load(BASE / 'results' / f'paired_{group+1}.npz', allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
        assert meta['seed'] == cfg['groups'][group] and meta['design'] == DIGEST
        assert meta['pairs'][idx] == [7,7] and meta['circuit'] == HASH
        return meta, data['single'][idx], data['truth']

def archived(which, side):
    path = (HERE/'development.npz' if which == 'training' else BPLUS/'heldout.npz')
    assert sha(path) == spec[which+'_sha256']
    with np.load(path, allow_pickle=False) as z:
        assert str(z['circuit']) == HASH
        rec = inputs(z[side+'z'], z[side+'f'], z['mask'+side.upper()])
    return np.column_stack((rec[:, :2880], rec[:, 3840:4032]))

def generate(task):
    group, directory = task
    meta, single, truth = reference(group)
    mem = Memory()
    strip = mem.strips[7]
    assert strip.local[1].vertices == [(x,y,t) for x in range(1,7)
                                          for y in range(16,31) for t in range(32)]
    assert strip.ports == [(x,15,t) for x in range(1,7) for t in range(32)]
    size = meta['blocks']
    assert size == spec['confirmation'][1] == 100_000
    rows = np.empty((size, 2, 384), dtype=np.uint8)
    h = hashlib.sha256()
    pos = 0
    for sample in mem.sample(meta['seed'], size, cfg['batch']):
        for field in sample:
            h.update(np.packbits(field, bitorder='little').tobytes())
        a, ap, b, bp, y = sample
        sl = slice(pos, pos + len(y))
        assert np.array_equal(y, truth[sl])
        for j, (core, shares) in enumerate(((a, ap), (b, bp))):
            rec = np.column_stack((core[:, :2880], shares[:, :192]))
            rows[sl, j] = np.packbits(rec, axis=1, bitorder='little')
        pos += len(y)
        if pos % 32768 == 0:
            print('Replay', group+1, pos, flush=True)
    assert pos == size and h.hexdigest() == meta['observations']
    for which in ('training', 'exploration'):
        lo, hi = spec[which]
        sl = slice(group*(hi-lo), (group+1)*(hi-lo))
        for j, side in enumerate('ab'):
            cached = np.packbits(archived(which, side)[sl], axis=1, bitorder='little')
            assert np.array_equal(rows[lo:hi, j], cached)
    path = Path(directory) / f'pair{group+1}.npy'
    with path.open('xb') as f:
        np.save(f, rows, allow_pickle=False)
    print('Verified window and link records', group+1, meta['observations'], flush=True)
    return sha(path)

def generate_all(directory, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(generate, [(i, directory) for i in range(4)]))

if __name__ == '__main__':
    from tempfile import mkdtemp
    folder = Path(mkdtemp(dir=HERE, prefix='replay_'))
    print(folder, flush=True)
    print(generate_all(folder, 4))
