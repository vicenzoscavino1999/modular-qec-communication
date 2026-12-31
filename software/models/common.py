"""Paths and immutable inputs of the public reproduction."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NAMES = ("planar_2d", "erasures_3L2", "comb_exact_dp", "circuit_2p1d", "hardware_willow", "hardware_kunlun_ibm")
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def manifest():
    return json.loads((DATA / "manifest.json").read_bytes())
def load(name):
    return json.loads(gzip.decompress((DATA / (name+".json.gz")).read_bytes()))
def work():
    return Path(os.environ.get("QEC_WORK", ROOT/"runs")).resolve()
def save(name, record):
    (work() / name).write_text(json.dumps(record, indent=1, ensure_ascii=False, allow_nan=False), encoding="utf8")
def frozen():
    path = ROOT / "readout/willow/frontier_2p1d.py"
    assert sha(path) == "c24a1c43417cf5ecb524086600ef529d44a4e7c0ddcc893452e57943b15daad9"
    return path
