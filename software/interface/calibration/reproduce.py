"""Recalculate the paired calibration bounds or simulate the underlying comparisons."""
from pathlib import Path
import argparse,os,subprocess,sys,json,hashlib
from concurrent.futures import ProcessPoolExecutor
if not __debug__:raise RuntimeError("Run without -O")
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode=True
D=Path(__file__).resolve().parent

def full_syndromes(group):
    # Different route to the same two indicators. No split, no packets, no observables.
    # A logical input translation cancels in the syndromes and in P0 xor P10.
    from compare import np,Memory,Local,Route,auxiliary,cfg,z,K,T
    mem=Memory()
    _,right=auxiliary(mem)
    paths=[]
    for w,l in cfg['left']:
        loc=Local(mem,w)
        rt=Route(mem,loc,l)
        endpoint={v:k for k,v in enumerate(loc.tail.vertices+rt.ports)}
        incidence=[]
        for j,edge in enumerate(loc.cross):
            dest,=[v for v in edge if v[2]==T]
            if dest in endpoint:incidence.append((j,endpoint[dest]))
        paths.append((loc,rt,incidence))
    bridge=[i for i,v in enumerate(mem.m.xy) if 1<=v[0]<=10]
    conv=mem.c.compile_m2d_converter(skip_reference_sample=True)
    packed=np.frombuffer((D/'pairs.bin').read_bytes(),np.uint8)
    indicators=np.unpackbits(packed,bitorder='little').reshape(-1,2)
    def decode(obj,data):
        return obj.decode_batch(np.ascontiguousarray(data))
    checked=0
    for i in group:
        sampler=mem.c.compile_sampler(seed=cfg['seeds'][i])
        size=cfg['group_size']
        offset=i*size
        for j in range(0,size,cfg['batch']):
            n=min(cfg['batch'],size-j)
            raw=sampler.sample(n,bit_packed=True)
            det=conv.convert(measurements=raw,append_observables=False).view(np.uint8)
            assert det.shape==(n,len(mem.m.xy))
            a,ports,b=(det[:,ix] for ix in mem.ix[:3])
            A=decode(right[0],a[:,-z:])
            B=decode(right[1],b[:,-z:])
            C=decode(right[2],ports[:,-K:]^A[:,:K]^B[:,:K])
            aux=A[:,-1]^B[:,-1]^C[:,0]^np.bitwise_xor.reduce(det[:,bridge],axis=1)
            for k,(loc,rt,inc) in enumerate(paths):
                tagged=decode(loc.marked,a[:,:loc.z][:,loc.past])
                end=np.column_stack((a[:,rt.a_idx],ports[:,rt.p_idx]))
                for old,new in inc:end[:,new]^=tagged[:,loc.m+1+old]
                tail=decode(rt.decoder,end[:,:len(rt.a_idx)])
                lower=decode(loc.dec[1],b[:,:loc.z])
                req=ports[:,:rt.K].copy()
                req[:,rt.past]^=tagged[:,rt.past]
                req[:,rt.p_idx]=end[:,len(rt.a_idx):]^tail[:,:-1]
                seam=decode(rt.seam,req^lower[:,:rt.K])
                cnt=tagged[:,loc.m]^tail[:,-1]^lower[:,-1]^seam[:,0]
                assert np.array_equal(cnt^aux,indicators[offset+j:offset+j+n,k])
            checked+=n
    return checked

def run(file,*args):
    subprocess.run([sys.executable,'-B','-u',file,*args],cwd=D,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true',help='Rebuild support, path sum, samples and control.')
    p.add_argument('--control',action='store_true',help='Check all recorded pairs again from unsplit syndromes.')
    p.add_argument('--workers',type=int,choices=(1,2,4),default=2)
    opt=p.parse_args()
    if opt.full:
        run('supports.py')
        run('orientation.py')
        run('compare.py','--workers',str(opt.workers))
    if opt.full or opt.control:
        groups=[list(range(i,4,opt.workers)) for i in range(opt.workers)]
        with ProcessPoolExecutor(max_workers=opt.workers) as pool:
            n=sum(pool.map(full_syndromes,groups))
        assert n==200000
        print('PASS alternate full-syndrome reconstruction',n,'pairs',flush=True)
    from result import compute
    a=compute()
    assert a==json.loads((D/'result.json').read_bytes())
    assert a['sha256']=='b93c7a2dc4d64f99e46a8e0e110f2fbc0004766124e3d540316bfaa3af4319ee'
    for row in a['routes']:
        print('W',row['W'],'events',row['disagreements'],'limit',row['upper_risk'],'target',row['target'],flush=True)
    assert [(r['W'],r['disagreements'],r['upper_risk']) for r in a['routes']]==[(9,578,.00321377),(7,1520,.00811458)]
    print('PASS calibration from paired disagreements',flush=True)

if __name__=='__main__':main()
