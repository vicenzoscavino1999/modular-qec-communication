"""Exact finite checks of the detector reduction. No sampling or parameter fitting."""
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
import gzip
import hashlib
import json
import sys

if not __debug__:
    raise RuntimeError("Run without -O")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = HERE
SW = HERE.parents[1]
sys.path[:0] = [str(G), str(SW/'modular_qec')]
import stim
sys.path.insert(0, str(SW))
from models.rotated import circuit as rot
import verify_circuit_area as square

def sha(buf):
    return hashlib.sha256(buf).hexdigest()

def words(dem):
    return {square.xor(1 << (dem.num_detectors if x.is_logical_observable_id() else x.val)
                       for x in op.targets_copy())
            for op in dem.flattened() if op.type == 'error'}

def pauli_masks(c):
    # Propagate measurement sensitivities backwards, keeping both X and Z checks.
    xy = c.get_final_qubit_coordinates()
    mask = [0]*c.num_measurements
    m = j = 0
    for op in c:
        if op.name in ('M','MR'):
            m += len(op.targets_copy())
        elif op.name in ('DETECTOR','OBSERVABLE_INCLUDE'):
            for x in op.targets_copy():
                mask[m+x.value] ^= 1 << (j if op.name=='DETECTOR' else c.num_detectors)
            j += int(op.name=='DETECTOR')
    assert m==len(mask) and j==c.num_detectors and c.num_observables==1
    x = [0]*c.num_qubits
    z = x.copy()
    before = defaultdict(list)
    all_modes = set()
    cases = 0
    for op in reversed(list(c)):
        name = op.name
        if name in ('TICK','QUBIT_COORDS','DETECTOR','OBSERVABLE_INCLUDE'):
            continue
        qs = [item.value for item in op.targets_copy()]
        if name in ('M','MR'):
            for q in reversed(qs):
                m -= 1
                x[q],z[q] = mask[m],0
        elif name == 'R':
            for q in qs:
                x[q]=z[q]=0
        elif name == 'H':
            for q in qs:
                x[q],z[q]=z[q],x[q]
        elif name == 'CX':
            for a,b in zip(qs[::2],qs[1::2]):
                x[a] ^= x[b]
                z[b] ^= z[a]
        elif name == 'X_ERROR':
            cases += len(qs)
            all_modes.update(x[q] for q in qs)
        elif name == 'DEPOLARIZE1':
            cases += 3*len(qs)
            for q in qs:
                all_modes.update((x[q],z[q],x[q]^z[q]))
                a,b = map(int,xy[q])
                if a%2 and b%2:
                    before[(a+1)//2,(b+1)//2].append(x[q])
        elif name == 'DEPOLARIZE2':
            cases += 15*(len(qs)//2)
            for a,b in zip(qs[::2],qs[1::2]):
                for u in (0,x[a],z[a],x[a]^z[a]):
                    for v in (0,x[b],z[b],x[b]^z[b]):
                        all_modes.add(u^v)
        else:
            raise ValueError(name)
    assert m==0
    all_modes.discard(0)
    # Stim provides an independent set of signatures without graph decomposition.
    assert all_modes==words(c.detector_error_model(decompose_errors=False))
    return {q:list(reversed(r)) for q,r in before.items()},all_modes,cases

def hidden_column(n,T,c,idles):
    k=n//2
    site={tuple(map(int,v)):1<<i for i,v in c.get_detector_coordinates().items()}
    flag=1<<c.num_detectors
    assert len(idles)==n*n
    cuts=[0]+[j for j in range(1,n) if j%2==k%2]+[n]
    assert len(cuts)==k+2 and all(1<=b-a<=2 for a,b in zip(cuts,cuts[1:]))
    for t in range(T):
        used=set()
        for i in range(1,n+1):
            acc=0
            for j in range(1,n+1):
                assert len(idles[i,j])==T
                acc ^= idles[i,j][t]
                s=i-((i-j)%2)
                expected=site[(2*s,2*j,t)] if j<n else 0
                assert acc==flag^expected
                if j<n and (i<k or i>=k+2):
                    assert (s<k if i<k else s>k)
                    if i%2==1:
                        assert expected not in used
                        used.add(expected)
        prefix=0
        for a,b in zip(cuts,cuts[1:]):
            prefix ^= square.xor(idles[k,j][t] for j in range(a+1,b+1))
            assert prefix==flag^(site[2*k,2*b,t] if b<n else 0)
    return n*n*T,(k+1)*T

def virtual_check(n,T,c,modes):
    # Reuse the existing graph, not the graphlike decomposition of the rotated DEM.
    N=n+2
    m=square.Memory(N,T)
    graph={square.endpoints(m,w) for w in words(m.circuit().detector_error_model())}
    graph={e for e in graph if e[1][0]<=n and any(0<v[0]<n for v in e)}
    for edge in graph:
        u,v=edge
        a,b=(square.projection(z,N//2) for z in edge)
        assert a==b or tuple(sorted((a,b))) in graph
        assert abs(u[0]-v[0])<=1 and abs(u[1]-v[1])<=1
    for j,y,t in product(range(1,n),range(N),range(T+1)):
        u=(j,y,t)
        for v in ((j-1,y,t),(j+1,y,t),(j,y+1,t),(j,y,t+1)):
            if v[1]<N and v[2]<=T:
                assert tuple(sorted((u,v))) in graph
    xyz=c.get_detector_coordinates()
    zv={i:(int(b)//2,n-int(a)//2,int(t)) for i,(a,b,t) in xyz.items() if (a+b)%4==0}
    assert set(zv.values())=={(j,n-s,t) for j,s,t in product(range(1,n),range(n+1),range(T+1)) if (s+j)%2==0}
    assert all((xyz[i][0]<n-1)==(v[1]>N//2) and (xyz[i][0]==n-1)==(v[1]==N//2)
               for i,v in zv.items())
    flag=1<<c.num_detectors
    jumps=set()
    max_len=0
    for w in modes:
        pts=[zv[i] for i in square.bits(w & (flag-1)) if i in zv]
        if not pts:
            assert not w&flag
            continue
        if len(pts)==1:
            x,y,t=pts[0]
            assert x==(1 if w&flag else n-1)
            length=1
        else:
            assert len(pts)==2 and not w&flag
            a,b=pts
            length=sum(abs(i-j) for i,j in zip(a,b))
            if (a[1]-N//2)*(b[1]-N//2)<0:
                jumps.add(tuple(sorted(pts)))
        assert length<=3  # observed check only; the all-size argument uses 13
        max_len=max(max_len,length)
    return max_len,len(jumps)

def mixture():
    # All-size positivity is algebraic. Test the exact rational identities at p=0.001.
    a=Fraction(1,1000)
    p=a/(3-2*a)
    r=p*p/(p*p+(1-p)**2)
    for s in (1,2):
        mu=[p**i.bit_count()*(1-p)**(s-i.bit_count()) for i in range(1<<s)]
        rest=[((1-r)*x-r*y)/(1-2*r) for x,y in zip(mu,reversed(mu))]
        assert min(rest)>=0 and sum(rest)==1
        assert all((1-r)*x+r*y==z for x,y,z in zip(rest,reversed(rest),mu))
    return str(r)

def main():
    ref=json.loads(gzip.decompress((SW/'data/circuit_2p1d.json.gz').read_bytes()))
    # Match the reference generator and the shared implementation used here.
    assert 'a2cb2323b377fc1c1956458ae46b6601a82e786296a38375807cdadb48be18b8' in ref['source_sha256'].values()
    assert hashlib.sha256((SW/'readout/willow/frontier_2p1d.py').read_bytes()).hexdigest()==ref['source_sha256']['frontier_2p1d.py']
    assert hashlib.sha256((SW/'models/rotated/circuit.py').read_bytes()).hexdigest()=='913711e105634056fdffdd4709825f0507c91eadf8be4bb6902625949ca418ba'
    for item in ref['points']:
        c,cross,total=rot.circuit(item['d'],item['T'],item['p'],item['mult'])
        assert sha(str(c).encode())==item['model']['circuit_hash']
        assert (cross,total)==(item['model']['cross'],item['model']['total'])
        cfg=item['model']['layouts']['bell']
        assert cfg['cut']==item['d']-1 and cfg['axis']=='x'
    rows=[]
    for n in (3,5,7,9,11):
        for T in (1,n,10):
            c,_,_=rot.circuit(n,T,.001,1)
            idles,modes,count=pauli_masks(c)
            prefixes,groups=hidden_column(n,T,c,idles)
            longest,jumps=virtual_check(n,T,c,modes)
            rows.append(dict(n=n,T=T,prefixes=prefixes,seam_groups=groups,
                             physical_alternatives=count,unique_signatures=len(modes),
                             longest_Z_route=longest,crossing_pairs=jumps))
            print('PASS',n,T,flush=True)
    c,_,_=rot.circuit(3,3,.001,1)
    pair=stim.DetectorErrorModel('error(0.125) D2 D8')
    witness=c.explain_detector_error_model_errors(dem_filter=pair)[0]
    assert any('X16[coords 2,4]' in str(loc) for loc in witness.circuit_error_locations)
    assert [c.get_detector_coordinates()[i] for i in [2,8]]==[[4.,4.,0.],[0.,4.,1.]]
    report=dict(archived_circuits=len(ref['points']),stim=stim.__version__,trials=rows,
                pair_rate_at_one_per_thousand=mixture(),
                jump= str(c.explain_detector_error_model_errors(dem_filter=pair,reduce_to_one_representative_error=True)[0]),
                totals={k:sum(row[k] for row in rows) for k in ['physical_alternatives','prefixes','seam_groups','unique_signatures']})
    print(report['totals'],report['pair_rate_at_one_per_thousand'])
    target=HERE/'result.json'
    if target.exists():
        assert json.loads(target.read_text(encoding='utf8'))==report
    else:
        target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
