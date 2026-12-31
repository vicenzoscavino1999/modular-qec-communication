"""Verify stored measurements, then optionally rerun on a new pair of local CPUs."""
from pathlib import Path
import sys,subprocess,argparse
D=Path(__file__).resolve().parent
def run(program,*args):
    subprocess.run([sys.executable,'-B','-u',program,*args],cwd=D,check=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--measure',metavar='NEW_DIRECTORY',help='Store a fresh, independent set of time measurements')
    ap.add_argument('--cpu',nargs=2,type=int,default=[4,6])
    args=ap.parse_args()
    if args.measure:
        name=args.measure
        if Path(name).name!=name or name in ('','.','..') or (D/name).exists():
            raise ValueError('Choose a new directory name')
        cpus=['--cpu',*map(str,args.cpu)]
        run('latency.py','--out',name,*cpus)
        run('analyze.py','--folder',name,'--write')
        run('sensitivity.py','--folder',name,'--measure','--cpu',*map(str,args.cpu[::-1]))
        run('spaced.py','--folder',name,'--measure',*cpus)
    else:
        run('analyze.py')
        run('sensitivity.py')
        run('spaced.py')
        print('PASS. All tables agree with the original timing traces.')
