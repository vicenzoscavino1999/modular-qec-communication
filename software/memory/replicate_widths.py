"""Regenerate the width and duration samples and check the paired tables."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse, json, os, shutil, subprocess, sys

ROOT = Path(__file__).resolve().parents[1]

def counts(path):
    def clean(obj):
        if isinstance(obj, list):
            return [clean(v) for v in obj]
        if isinstance(obj, dict):
            return {k: clean(v) for k,v in obj.items()
                    if k not in {'seconds','elapsed','setup_s','total_s','wall_s'}}
        return obj
    return clean(json.loads(path.read_bytes()))

def main():
    if not __debug__:
        raise RuntimeError("Python assertions required")
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--workers',type=int,default=4,choices=range(1,17))
    opt=cli.parse_args()
    with TemporaryDirectory(dir=ROOT) as tmp:
        run=Path(tmp)
        for sub in ('memory','modular_qec','circuit'):
            shutil.copytree(ROOT/sub,run/sub)
        tests=[('paired_T.py','paired_counts.json'),('confirm_T.py','confirmation.json'),
               ('simulate_W.py','width_counts.json')]
        for program, filename in tests:
            target=run/'memory'/filename
            target.rename(run/filename)
            opts=[] if program=='confirm_T.py' else ['--workers',str(opt.workers)]
            subprocess.run([sys.executable,'-B',str(run/'memory'/program),*opts],cwd=run,check=True)
            assert counts(target)==counts(run/filename), filename
            print('PASS regenerated counts, seeds and comparisons',filename,flush=True)
        for opt in ('T','W'):
            out=run/'memory'/('paired_results.csv' if opt=='T' else 'width_results.csv')
            copy=run/out.name
            out.rename(copy)
            subprocess.run([sys.executable,'-B',str(run/'memory'/('analyse_'+opt+'.py'))],cwd=run,check=True)
            assert copy.read_bytes()==out.read_bytes(),out.name
        print('PASS 3,250,000 paired blocks and both uncertainty tables')

if __name__=='__main__':
    main()
