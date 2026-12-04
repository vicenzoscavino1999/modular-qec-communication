"""Inventory and deterministic release archives."""
import json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
from src.common import ROOT, sha
INVENTORY="MANIFEST_SHA256.json"
PACKAGE="zenodo_public_package.zip"
def files(root):
    return sorted((f for f in root.rglob("*") if f.is_file() and f.relative_to(root).parts[0]!="dist"),key=lambda f:f.relative_to(root).as_posix())
def inventory(root):
    return {f.relative_to(root).as_posix():{"bytes":f.stat().st_size,"sha256":sha(f)} for f in files(root) if f.name!=INVENTORY}
def seal(root):
    (root/INVENTORY).write_bytes((json.dumps(inventory(root),indent=2)+"\n").encode())
    out=root/"dist";out.mkdir(exist_ok=True)
    tmp=out/(PACKAGE+".part")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for f in files(root):
            name=f.relative_to(root).as_posix()
            assert not any(x.startswith(".") or x=="__pycache__" for x in Path(name).parts)
            assert f.suffix.lower() not in {".pyc",".pyo",".dll",".so",".b8",".npz"}
            info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
            info.create_system=3;info.external_attr=0o100644<<16
            z.writestr(info,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    tmp.replace(out/PACKAGE)

def set_ids(ids):
    # Build and verify a release in isolation before replacing current outputs.
    from .build import replace_ids
    replace_ids("",ids)
    with tempfile.TemporaryDirectory(prefix="paper3-release-") as temporary:
        stage=Path(temporary)/"package"
        shutil.copytree(ROOT,stage,ignore=shutil.ignore_patterns("dist","__pycache__","*.pyc"))
        subprocess.run([sys.executable,"-B","-m","src.stage6_manuscript.release",*ids],cwd=stage,check=True)
        subprocess.run([sys.executable,"-B","verify_all.py","--stage","0","--stage","6"],cwd=stage,check=True)
        for name in ("README.md","CITATION.cff","manuscript/main.tex","manuscript/main.pdf","data/manifest.json",INVENTORY,"dist/arxiv_v1_source.tar.gz","dist/"+PACKAGE):
            dest=ROOT/name;dest.parent.mkdir(exist_ok=True);staged=dest.with_name(dest.name+".part")
            shutil.copyfile(stage/name,staged);os.replace(staged,dest)

def prepare(ids):
    import re
    from .build import verify
    print(verify(ids=ids),flush=True)
    doi,url=ids
    path=ROOT/"README.md"
    t=re.sub(r"<!-- ids -->.*?<!-- /ids -->",lambda _:f"<!-- ids -->Archive DOI [{doi}](https://doi.org/{doi}). Source repository [GitHub]({url}).<!-- /ids -->",path.read_text("utf8"),flags=re.S)
    path.write_bytes(t.encode())
    path=ROOT/"CITATION.cff"
    text=path.read_text("utf8").split("# archive identifiers")[0]
    path.write_bytes((text+"# archive identifiers\n"+f'doi: "{doi}"\nrepository-code: "{url}"\n').encode())
    path=ROOT/"data/manifest.json";meta=json.loads(path.read_bytes())
    meta["release/arxiv"]["distribution_sha256"]=sha(ROOT/"dist/arxiv_v1_source.tar.gz")
    path.write_bytes((json.dumps(meta,indent=2)+"\n").encode())
    seal(ROOT)
if __name__=="__main__":prepare(sys.argv[1:])
