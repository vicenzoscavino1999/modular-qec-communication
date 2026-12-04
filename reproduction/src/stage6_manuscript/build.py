import gzip, hashlib, re, shutil, subprocess, tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from src.common import ROOT, manifest, sha
from .evidence import evidence, tex_evidence
HERE=ROOT/"manuscript"
def run(args, cwd):
    cmd=subprocess.run(args,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if cmd.returncode:
        raise RuntimeError(" ".join(args)+"\n"+cmd.stdout.decode("utf8","replace")[-5000:])
    return cmd.stdout

def check_log(folder):
    log=(folder/"main.log").read_text("utf8",errors="replace")
    faults=re.findall(r"^!.*|.*(?:undefined (?:references|citations)|(?:Citation|Reference).*undefined|multiply defined|Rerun to get cross-references right).*",log,re.I|re.M)
    over=[float(v) for v in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide",log)]
    if faults or max(over,default=0)>0:
        raise ValueError((faults,over))
    return max(over,default=0)

def typeset(folder, do_bib):
    cmd=["pdflatex","-interaction=nonstopmode","-halt-on-error","-file-line-error","main.tex"]
    run(cmd,folder)
    if do_bib:
        run(["bibtex","main"],folder)
        blg=(folder/"main.blg").read_text("utf8",errors="replace")
        if re.search(r"Warning--|error message|Repeated entry",blg,re.I):
            raise ValueError(blg)
    run(cmd,folder)
    for _ in range(4):
        run(cmd,folder)
        log=(folder/"main.log").read_text("utf8",errors="replace")
        if "Rerun to get cross-references right" not in log:
            break
    return check_log(folder)

def replace_ids(tex, ids):
    doi,url=ids
    if not re.fullmatch(r"10\.\d{4,9}/[A-Za-z0-9./-]+",doi) or not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/?",url):
        raise ValueError("Expected a DOI and an HTTPS GitHub repository URL")
    for key, link, label in [("archiveDOI","https://doi.org/"+doi,doi),("archiveCode",url,"GitHub repository")]:
        tex=re.sub(r"\\newcommand\{\\"+key+r"\}\{[^\n]*\}",
            lambda _:r"\newcommand{\%s}{\href{%s}{%s}}"%(key,link,label),tex)
    return tex
def bibliography(tex):
    keys=re.findall(r"^@\w+\{([\w-]+),", (HERE/"references.bib").read_text("utf8"),re.M)
    used={k for group in re.findall(r"\\cite\{([^}]+)\}",tex) for k in group.split(",")}
    assert len(keys)==len(set(keys))==len(used)==67 and set(keys)==used
    return len(keys)

def verify(no_latex=False, ids=None):
    vals=evidence()
    ev=tex_evidence(vals).replace("\n","\r\n").encode()
    assert ev==(HERE/"evidence.tex").read_bytes()
    original=(HERE/"main.tex").read_bytes()
    tex=original.decode("utf8").replace("\r\n","\n")
    if ids:tex=replace_ids(tex,ids)
    used=set(re.findall(r"\\ev\{(\w+)\}",tex))
    assert len(vals)==93 and used<=set(vals) and set(vals)-used=={"tableHashes"}
    tokens=re.findall(r'\\ev\{\w+\}|[-+]?\d+(?:\.\d+)?',tex.split(r'\begin{document}',1)[1])
    assert hashlib.sha256('\n'.join(tokens).encode()).hexdigest()=='4dedfa35abd025d47815fc096f2fc8f2750682d03150c7a7a9f3d9cb9a8b85d4'
    bibliography(tex)
    figs=sorted((HERE/"figures").glob("*.pdf"))
    assert len(figs)==6 and all(sha(f)==manifest()["manuscript/figures/"+f.name]["sha256"] for f in figs)
    if no_latex:return "93 regenerated fields, 67 cited keys, 6 verified figures; TeX skipped by request"
    with TemporaryDirectory(prefix="paper3-tex-") as tmp:
        root=Path(tmp);build=root/"build";build.mkdir()
        (build/"main.tex").write_bytes(tex.replace("\n","\r\n").encode() if ids else original)
        (build/"evidence.tex").write_bytes(ev)
        shutil.copyfile(HERE/"references.bib",build/"references.bib")
        shutil.copytree(HERE/"figures",build/"figures")
        typeset(build,True)
        bbl=(build/"main.bbl").read_text("utf8").replace("\n","\r\n").encode()
        assert len(re.findall(rb"\\bibitem\b",bbl))==67 and bbl==(HERE/"main.bbl").read_bytes()
        (build/"main.bbl").write_bytes(bbl)
        names=["main.tex","evidence.tex","main.bbl"]+["figures/"+f.name for f in figs]
        bundle=root/"arxiv_v1_source.tar.gz"
        with bundle.open("wb") as raw,gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0) as gz,tarfile.open(fileobj=gz,mode="w|",format=tarfile.USTAR_FORMAT) as tar:
            for name in names:
                path=build/name;info=tarfile.TarInfo(name);info.size=path.stat().st_size;info.mode=0o644
                with path.open("rb") as stream:tar.addfile(info,stream)
        clean=root/"clean";clean.mkdir()
        with tarfile.open(bundle) as tar:
            assert tar.getnames()==names
            tar.extractall(clean,filter="data")
        assert not list(clean.rglob("*.bib"))
        typeset(clean,False)
        assert run(["pdftotext","-layout","main.pdf","-"],build)==run(["pdftotext","-layout","main.pdf","-"],clean)
        checks=[build,clean]
        if not ids:
            reference=root/"reference";reference.mkdir();shutil.copyfile(HERE/"main.pdf",reference/"main.pdf");checks.append(reference)
        for folder in checks:run(["pdftoppm","-r","72","main.pdf","page"],folder)
        pages=sorted(x.name for x in build.glob("page-*.ppm"))
        assert len(pages)>0 and all(sorted(x.name for x in folder.glob("page-*.ppm"))==pages for folder in checks)
        assert all(sha(folder/page)==sha(build/page) for folder in checks for page in pages)
        target=ROOT/"dist"/bundle.name;target.parent.mkdir(exist_ok=True)
        release=manifest()["release/arxiv"]
        pin=release.get("distribution_sha256",release["sha256"])
        if not ids:assert sha(bundle)==pin,(sha(bundle),pin)
        if ids:
            for name in ("main.tex","main.pdf"):shutil.copyfile(build/name,HERE/name)
        shutil.copyfile(bundle,target)
    return f"93 regenerated fields, 67 cited keys, 0 BibTeX warnings, 0 pt overfull (both builds), {len(pages)} pixel-identical pages at 72 dpi, clean build without .bib"
