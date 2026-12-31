from models.common import work, load
from . import planar_simulation as a, erasure_simulation as b

def run(full=False,workers=4):
    from . import boundary_pfaffians as pf
    from pathlib import Path
    import numpy as np
    cache=work()/"planar";cache.mkdir(exist_ok=True)
    check=a.validate_reference()
    b.WORK.mkdir(exist_ok=True);b.library()
    valid=b.validate()
    if full:
        from . import planar_analysis as aa, erasure_analysis as ab
        a.launch(cache,workers);aa.finish(cache,check,pf.validate_reference())
        b.launch(workers);ab.finish(valid)
    else:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=cache) as tmp:
            path=a.trial((9,500,400,True,0,400,tmp))
            with np.load(Path(tmp)/path) as result:
                assert result["errors"].shape==(400,len(a.labels(9,True)))
        for n in (9,15):b.run_batch(n,500,200,b.rng(4,n))
    return f"planar paired decoding; {valid['posterior_and_wire']} exact erasure posteriors and wires; {valid['mask_checks']} mask checks"

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("workers",type=int);parser.add_argument("--full",action="store_true")
    args=parser.parse_args()
    print(run(args.full,args.workers),flush=True)
