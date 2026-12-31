"""Rebuild reference data for figures using the original sampling schedules."""
import argparse
import os
from pathlib import Path
import json
from models.common import ROOT, load

def comparable(x):
    """Compare predictions and statistics independently of host timings."""
    if isinstance(x,dict):
        return {k:comparable(v) for k,v in x.items() if k not in
                ('median_us','p95_us','elapsed_seconds','seconds','computing_s')}
    if isinstance(x,list):
        return [comparable(v) for v in x]
    return x

def compare_outputs(out,name,fields,reference=None):
    current=json.loads((out/(name+'.json')).read_bytes())
    saved=load(reference or name)
    for field in fields:
        assert comparable(current[field])==comparable(saved[field]), (name,field)
    print('PASS', name, ', '.join(fields))

def compare_devices(out):
    compare_outputs(out,'willow',('cells','unique_hardware_shots','seed'),'hardware_willow')
    compare_outputs(out,'kunlun_ibm',('kunlun','ibm','smoke'),'hardware_kunlun_ibm')

def compare_rotated(out):
    saved = load('circuit_2p1d')
    actual = json.loads((out/'rotated.json').read_bytes())
    def key(r):
        return r['d'],r['T'],r['p_code'],r['mult']
    by_setting = {key(r): r for r in saved['points']}
    assert len(by_setting)==len(actual['points'])==180
    for r in actual['points']:
        old = by_setting.pop(key(r))
        for field in ('paired_hash','paired_prefix_sha256','shots','seed_prefix','tie_seed'):
            assert r[field]==old[field], (key(r), field)
        for method, obs in r['methods'].items():
            ref = old['methods'][method]
            assert (obs['bits'], obs['raw_reference_bits'])==(ref['bits'],ref['raw_reference_bits'])
            for alpha, cell in obs['alpha'].items():
                for field,value in cell.items():
                    if field!='latency':
                        assert value==ref['alpha'][alpha][field], (key(r), method, alpha, field)
    assert not by_setting
    print('PASS all 180 paired histograms, bit budgets and error counts on 9,000,000 blocks')

def main():
    if not __debug__:
        raise RuntimeError('Python assertions must be enabled.')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',choices=['rotated','finite','comb','planar','devices','willow'])
    p.add_argument('--full',action='store_true',help='Regenerate raw trials, including timings where available.')
    p.add_argument('--workers',type=int,choices=range(1,17),default=4)
    p.add_argument('--cache', type=Path,help='Directory with the original device files')
    p.add_argument('--output',type=Path,default=ROOT/'runs')
    args=p.parse_args()
    path=args.output.resolve()/args.study
    path.mkdir(exist_ok=True,parents=True)
    os.environ['QEC_WORK']=str(path)
    os.environ['QEC_BUILD']=str(path/'build')
    for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
        os.environ[k]='1'
    if args.cache:
        os.environ['QEC_INPUTS']=str(args.cache.resolve())
    if args.study=='rotated':
        from models.rotated.runner import run
        result=run(args.full,args.workers)
        if args.full:
            compare_rotated(path)
    elif args.study=='finite':
        from models.finite.runner import run
        result=run()
    elif args.study=='comb':
        from models.comb.runner import run
        result=run(args.full)
        if args.full:
            compare_outputs(path,'comb_exact_dp',('homogeneous','heterogeneous','MC','enumeration',
                'minima','finite_equality_witness'))
    elif args.study=='planar':
        from models.planar.runner import run
        result=run(args.full,args.workers)
        if args.full:
            compare_outputs(path,'planar_2d',('points','shots_total_unique','fits','crossings','pfaffian'))
            compare_outputs(path,'erasures_3L2',('points','unique_shots','fits','crossings','plateaus'))
    elif args.study=='devices':
        from models.devices.runner import run
        result=run(bool(args.cache),args.full,args.workers)
        if args.full:
            compare_devices(path)
    else:
        from models.devices import willow
        if not args.cache:
            p.error("Pass --cache with the inputs used for the devices experiment.")
        result=willow.run(quick=not args.full)
    print('PASS',args.study,result or '')

if __name__=='__main__':
    main()
