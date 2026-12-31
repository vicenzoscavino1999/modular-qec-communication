"""Interior rows, adaptive affine answers and posterior bias."""
from pathlib import Path
from fractions import Fraction as F
from math import comb, factorial, log, prod
from hashlib import sha256
from collections import defaultdict, Counter
from functools import reduce
from operator import xor
from itertools import product
import sys, json
if not __debug__:raise RuntimeError("Enable Python assertions.")
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
src=ROOT.parent/"modular_qec"/"verify_circuit_area.py"
source_hash=sha256(src.read_bytes()).hexdigest()
assert source_hash=="110803dbb1d9a3dafcd8cbfa093b3c2f224e681f4094040b81585f1f0f6cf6c5"
sys.path.insert(0,str(src.parent))
import verify_circuit_area as mem
import stim

def X(seq):return reduce(xor,seq,0)
def mask(seq):return X(1<<int(i) for i in seq)
def bit(u):return u.bit_count()&1
def reducev(v,b):
    while v and (i:=v.bit_length()-1) in b:v^=b[i]
    return v
def insert(v,b):
    v=reducev(v,b)
    if v:b[v.bit_length()-1]=v
    return bool(v)
def rank(vs):
    b={}
    for v in vs:insert(v,b)
    return len(b)
def mv(M,w):return sum(bit(a&w)<<j for j,a in enumerate(M))
def bern(z,w,p):return p**z.bit_count()*(1-p)**(w-z.bit_count())

def depolarizing():
    for sigma in (F(1),F(1,10),F(1,100),F(1,1000)):
        a=sigma/1000;p=a/(3-2*a)
        assert p==sigma/(3000-2*sigma)
        # Order I, X, Y, Z. Split off the independent X switch.
        mu=[1-2*a/3,0,a/3,a/3]
        law=[(1-p)*mu[j]+p*mu[j^1] for j in range(4)]
        assert law==[1-a,a/3,a/3,a/3]
def ref(c):
    return mask(i for i,w in enumerate(c.reference_sample()) if w)
def physical(n,T):
    f=mem.Memory(n,T);k=n//2
    c=f.circuit(noise=False)
    base=ref(c)
    input_delta=base^ref(f.circuit(noise=False,input_one=True))
    C={}
    for g in c.flow_generators():
        if g.input_copy().weight==g.output_copy().weight==0:
            insert(mask(g.measurements_copy()),C)
    assert len(C)==c.count_determined_measurements()
    logical=mask(f.obs)
    assert not reducev(logical,C) and bit(input_delta&logical)==1
    responses=f.responses([1<<i for i in range(c.num_measurements)])
    B=mask(i for i,owner in enumerate(f.rec_owners) if owner==0)
    all_rows=[];all_dets=[];idle_count=direct=0
    for y in range(k+1,n):
        row=mask(f.final[f.data['h',i,y]] for i in range(n))
        assert not row&B and bit(row&logical)==1
        assert all(bit(g&(row^input_delta))==0 for g in C.values())
        for t in range(T):
            block=[]
            for i in range(n):
                q=f.data['h',i,y];op=f.idles[t,q]
                assert f.ops[op].noise=='data'
                word=responses[op][0][0]
                expected=mask([f.final[q]]+[r for s in range(t,T) for x in (i,i+1)
                              if 0<x<n for r in f.meas[s,'Z',x,y]])
                assert word==expected and not word&B
                assert bit(word&logical)==(i==0)
                if n<=5:
                    b=base^ref(f.circuit(noise=False,faults={op:'X'}))
                    assert all(bit(g&(b^word))==0 for g in C.values())
                    direct+=1
                block.append(word);idle_count+=1
            assert X(block)==row
            # Use the differences to the pivot, deleting the pivot column.
            adjusted=[block[0]^row]+block[1:]
            assert X(adjusted)==0
            for j in range(n-1):
                assert not adjusted[j+1]&B and bit(adjusted[j+1]&logical)==0
            if n<=7:
                for u in range(1<<n):
                    z=u&1
                    assert X(v for i,v in enumerate(block) if u>>i&1)^(row*z)==X(
                        v for i,v in enumerate(block[1:],1) if (u>>i&1)^z)
            all_rows+=adjusted
            all_dets.extend([mask(f.meas[t,'Z',x,y]) for x in range(1,n)])
    m=k*T
    assert rank(all_rows)==m*(n-1) and len(all_dets)==m*(n-1)
    detected=mask(v.bit_length()-1 for v in all_dets)
    assert rank(w&detected for w in all_rows)==m*(n-1)
    # The receiver can run both local decoders on the transmitted raw data.
    for L in range(2,n+1):
        Achecks=[mask(j for j in ch if f.rec_owners[j])
                 for (x,y,t),ch in zip(f.xy,f.checks) if x<L and y>=k]
        assert all(v and not v&B for v in Achecks)
        assert len(Achecks)==(k+1)*(L-1)*(T+1)
    return dict(n=n,T=T,groups=m,raw_bits=c.num_measurements,individual_X=idle_count,
                stim_injections=direct,observed_rank=m*(n-1))

def flats(w):
    # Enumerate distinct row spaces only once.
    todo=[((0,),())]
    seen={(0,)}
    while todo:
        span,M=todo.pop()
        yield M
        for v in range(1,1<<w):
            if v in span:continue
            s=tuple(sorted(span+tuple(x^v for x in span)))
            if s not in seen:
                seen.add(s);todo.append((s,M+(v,)))
def lemma():
    # n=3, T=2. Two groups of two nonpivots.
    p=F(1,2998);r=p/2
    theta=2*(p-r)/(1-2*r)
    q=theta/(2*(1-p))
    assert theta/2+(1-theta)*r==p
    assert q/(1-q)==(p-r)/((1-2*p)*(1-r))
    m=2;w=4
    history=tuple(range(1<<w))
    probs=[theta/(2*(1-p)),theta/(2*p)]
    flags={x:[prod(probs[x>>j&1] if g>>j&1 else 1-probs[x>>j&1] for j in range(w))
              for g in history] for x in history}
    assert all(sum(pp)==1 for pp in flags.values())
    # W in this test is the vector of differences U in the proof.

    def rep(h):return 3*(h&1)+12*(h>>1)
    masses={g:[[bern(h,m,p)*bern((u^rep(h))&~g,w-g.bit_count(),r)/2**g.bit_count()
                 for h in range(1<<m)] for u in history] for g in history}
    assert all(sum(sum(v) for v in tbl)==1 for tbl in masses.values())
    count=cells=comparisons=tail_checks=prob_checks=0
    for M in flats(w):
        count+=1
        R=len(M);cells+=2**R;cols=[mv(M,1<<j) for j in range(w)]
        surv=[]
        for g in history:
            B={}
            for j,v in enumerate(cols):
                if g>>j&1:insert(v,B)
            S=mask(j for j,v in enumerate(cols) if reducev(v,B))
            assert S&g==0
            surv.append(S.bit_count())
            post=defaultdict(lambda:[F(0)]*(1<<m))
            for u in history:
                row=post[mv(M,u),u&S]
                for h,v in enumerate(masses[g][u]):row[h]+=v
            for (label,u),vals in post.items():
                pred=[bern(h,m,p)*bern((u^rep(h))&S,S.bit_count(),r)/2**len(B) for h in range(1<<m)]
                assert vals==pred
                miss=sum(v for h,v in enumerate(vals) if bit(h))
                b0=abs(1-2*miss/sum(vals))
                prod_bias=F(1)
                for i in range(m):
                    d=(S&(3<<(2*i))).bit_count()
                    prod_bias*=1-2*p*(r/(1-r))**d
                assert b0<=prod_bias
                comparisons+=1
        # Uniform tail conditional on the actual noise, allowing history-dependent rows.
        for d in range(w+1):
            bound=sum(comb(d+R,j)*q**j*(1-q)**(d+R-j) for j in range(R))
            for U,ff in flags.items():
                assert sum(prob for k,prob in zip(surv,ff) if k>d)<=bound
                tail_checks+=1
        for h in range(4):
            law=Counter()
            for u in history:law[mv(M,u)]+=bern(u^rep(h),w,p)
            assert max(law.values())<=(1-p)**R
            prob_checks+=len(law)
    assert count==67 and cells==307
    return dict(subspaces=count,affine_cells=cells,conditional_posteriors=comparisons,
                tail_bounds=tail_checks,mass_bounds=prob_checks)
if __name__=='__main__':
    depolarizing()
    rows=[physical(n,t) for n,t in [(3,1),(3,2),(3,4),(5,1),(5,3),(5,5),(7,2),(7,5),(9,4),(11,7),(13,6)]]
    totals={f:sum(r[f] for r in rows) for f in ('groups','individual_X','stim_injections')}
    assert totals==dict(groups=133,individual_X=1255,stim_injections=111)
    print("Interior rows",totals,lemma())
    print("PASS raw parity checks")
