import gzip, hashlib, json, re, zipfile, tarfile
from src.common import ROOT, frozen, sha, manifest, NAMES
from src.stage6_manuscript.release import files, inventory
from src.stage6_manuscript.build import bibliography
def test_integrity():
    expected=json.loads((ROOT/"MANIFEST_SHA256.json").read_bytes())
    assert inventory(ROOT)==expected
    frozen()
    for name in NAMES:
        key="data/"+name+".json.gz";data=gzip.decompress((ROOT/key).read_bytes())
        assert hashlib.sha256(data).hexdigest()==manifest()[key]["public_payload_sha256"]
    from src.common import load
    for k,item in load("finite_theory").items():
        canonical=json.dumps(item,ensure_ascii=True,sort_keys=True,separators=(",",":")).encode()
        assert hashlib.sha256(canonical).hexdigest()==manifest()["finite/"+k]["canonical_object_sha256"]
    for path,record in manifest().items():
        if path.startswith("manuscript/figures/"):
            assert sha(ROOT/path)==record["sha256"]
    assert bibliography((ROOT/"manuscript/main.tex").read_text("utf8"))==67

def test_public_tree():
    forbidden=re.compile(rb"(?i)(?<![a-z])[cd]:[\\/]+|/(?:home|users)/[^/\s]+/")
    def inspect(name,raw):
        assert not forbidden.search(raw),name
        if name.endswith(".json.gz"):assert not forbidden.search(gzip.decompress(raw)),name
    for f in files(ROOT):
        assert f.suffix.lower() not in {".pyc",".pyo",".dll",".so",".npz",".b8"}
        inspect(f.name,f.read_bytes())
    assert not list(ROOT.rglob("__pycache__"))
    public=ROOT/"dist/zenodo_public_package.zip"
    if public.exists():
        with zipfile.ZipFile(public) as z:
            assert len(z.namelist())==len(set(z.namelist()))
            assert set(z.namelist())=={f.relative_to(ROOT).as_posix() for f in files(ROOT)}
            for n in z.namelist():
                raw=z.read(n);assert raw==(ROOT/n).read_bytes();inspect(n,raw)
    bundle=ROOT/"dist/arxiv_v1_source.tar.gz"
    if bundle.exists():
        with tarfile.open(bundle) as tar:
            for f in tar:
                assert f.isfile() and not f.name.endswith(".bib")
                inspect(f.name,tar.extractfile(f).read())
