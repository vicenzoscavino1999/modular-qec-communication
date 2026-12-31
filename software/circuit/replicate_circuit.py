"""Simulate the 64 paired batches and compare the complete production counts."""
from pathlib import Path
import os, sys, subprocess, json

if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run without -O')
    folder = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONPATH=str(folder.parent/'modular_qec'))
    subprocess.run([sys.executable, '-B', str(folder/'sim_certified_point.py')], env=env, check=True)
    def read(where):
        return json.loads((where/'results_certified_point.json').read_bytes())
    current, gold = read(folder), read(folder.parent/'data')
    for field in ('validation', 'production_shards', 'results'):
        assert current[field]==gold[field], field
    print('PASS all 30 result rows for the two link models')
