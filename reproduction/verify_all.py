"""Verify a self-contained public release, or run selected experiments."""
import argparse, os, subprocess, sys, tempfile, time
from pathlib import Path
from src.common import ROOT
STAGES=("Distribution and unit tests","Finite theory","Planar and erasures","Exact comb","Circuit decoding","Hardware","Manuscript")
def figures():
    from src.common import work
    for i,ref in enumerate(sorted((ROOT/"manuscript/figures").glob("*.pdf")),1):
        subprocess.run([sys.executable,"-B","-m","src.stage6_manuscript.figures",str(i)],cwd=ROOT,check=True)
        raster=["pdftoppm","-singlefile","-r","72"]
        assert subprocess.check_output(raster+[str(ref)])==subprocess.check_output(raster+[str(work()/ref.name)]),ref.name
    print("6 regenerated figure PDFs match the archived figures at 72 dpi",flush=True)
def execute(i,args):
    if i==0:
        subprocess.run([sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider","tests"],cwd=ROOT,check=True)
        return "inventory, public hygiene, decoder lock, citations and unit tests"
    if i==1:
        from src.stage1_exact_theory.runner import run
        return run()
    if i==2:
        # A Windows DLL remains mapped until its process exits. Keep the native
        # stage in a child so the parent can remove the entire temporary build.
        cmd=[sys.executable,"-B","-m","src.stage2_planar_erasures.runner",str(args.workers)]
        if args.full:cmd.append("--full")
        with subprocess.Popen(cmd,cwd=ROOT,stdout=subprocess.PIPE,text=True) as child:
            summary=""
            for line in child.stdout:
                summary=line.rstrip()
                print(summary,flush=True)
            if child.wait():raise subprocess.CalledProcessError(child.returncode,cmd)
        return summary
    if i==3:
        from src.stage3_comb_exact.runner import run
        return run(args.full)
    if i==4:
        from src.stage4_circuit_2p1d.runner import run
        return run(args.full,args.workers)
    if i==5:
        from src.stage5_hardware.runner import run
        return run(args.from_cache,args.full,args.workers)
    if args.regen_figures:figures()
    from src.stage6_manuscript.build import verify
    return verify(no_latex=args.no_latex)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",type=int,choices=range(7),action="append")
    for flag in ("no-latex","regen-figures","from-cache","full","fetch-hardware"):
        parser.add_argument("--"+flag,action="store_true")
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--work-dir",type=Path)
    parser.add_argument("--set-ids",nargs=2,metavar=("DOI","GITHUB_URL"))
    args=parser.parse_args()
    if not __debug__:parser.error("checks require Python without optimization")
    if args.workers<1:parser.error("worker count must be positive")
    if args.set_ids and (args.no_latex or args.full or args.stage or args.regen_figures or args.fetch_hardware):
        parser.error("--set-ids is a separate release operation")
    if args.full and not args.work_dir:parser.error("use --work-dir outside the package to retain full-run results")
    if args.regen_figures and args.stage and 6 not in args.stage:parser.error("figure regeneration belongs to stage 6")
    os.environ.update(PYTHONDONTWRITEBYTECODE="1",PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",MPLBACKEND="Agg",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    sys.dont_write_bytecode=True
    with tempfile.TemporaryDirectory(prefix="paper3-check-") as temporary:
        scratch=Path(temporary)
        work=(args.work_dir or scratch).resolve()
        if work.is_relative_to(ROOT):parser.error("choose a work directory outside this package")
        work.mkdir(parents=True,exist_ok=True);os.environ["PAPER3_WORK"]=str(work)
        os.environ["PAPER3_BUILD"]=str(scratch/"cpp");os.environ["MPLCONFIGDIR"]=str(scratch/"mpl")
        if args.set_ids:
            from src.stage6_manuscript.release import set_ids
            set_ids(args.set_ids);return
        if args.fetch_hardware:
            from src.stage5_hardware.sources import fetch
            fetch();return
        started=time.perf_counter();results=[]
        for i in sorted(set(args.stage or range(7))):
            tick=time.perf_counter();message=execute(i,args)
            results.append(f"{i} PASS  {time.perf_counter()-tick:.2f}s  {STAGES[i]}: {message}")
            print(results[-1],flush=True)
        print("Stage summary")
        print("\n".join(results))
        print(f"EXIT 0 | {time.perf_counter()-started:.2f}s",flush=True)
if __name__=="__main__":main()
