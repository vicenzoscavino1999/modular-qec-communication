"""Physical input and graph reconstruction from the Stim circuit."""
import os, sys, subprocess, hashlib, json, ctypes as ct, gzip, re
from pathlib import Path
from collections import Counter,defaultdict
if not __debug__:raise RuntimeError('Run without -O')
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
B=ROOT.parent
for k in ('TEMP','TMP'):os.environ[k]=str(ROOT)
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import pymatching,stim,networkx as nx
from scipy.sparse import csc_matrix
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def js(f):return json.loads(f.read_bytes())
def pack(v):return np.packbits(v,axis=1,bitorder='little')
def unpack(v,n):return np.unpackbits(v,count=n,axis=-1,bitorder='little')

C=ROOT
def matrix():
    f=ROOT/'matrix_192x448.txt'
    assert sha(f)=='42c6ad63981c63c9409cd2d81ac79ed8f3df6788273d4164150335ed9501e74f'
    M=np.array([[int(v) for v in row] for row in f.read_text().splitlines()],np.uint8)
    assert np.array_equal(M,np.arange(192)[:,None]==np.arange(448)[None,:]//2)
    return M
def physical():
    z=gzip.decompress((B/'projection/independent/circuit.stim.gz').read_bytes())
    assert hashlib.sha256(z).hexdigest()=='19495cb20629bda0d2310288d15f36fceacf72edebef5fbc949a15cc178ebe08'
    circuit=stim.Circuit(z.decode())
    assert str(circuit).encode()==z
    det={}; owners={}; used=[];order=[]
    for line in z.decode().splitlines():
        if line.startswith('CX '):
            _,a,b=line.split();a=int(a);b=int(b)
            if a<1861 and b>=1861:
                side=int(a<915)
                assert owners.setdefault(b,side)==side
        if line.startswith('M(0) '):used.append(int(line.split()[1]))
        if line.startswith(('OBS','DET')):
            ids=[len(used)+int(x) for x in re.findall(r'rec\[(-\d+)\]',line)]
            if line.startswith('DET'):
                q=tuple(map(int,line[9:].split(')')[0].split(',')))
                det[q]=set(ids);order.append(q)
            else:obs=ids
    m=len(used)-1861
    assert m==59551 and used[m:]==list(range(1861))
    assert obs==[m+61*y for y in range(31)]
    assert len(det)==len(order)==29760
    rep=[]
    for s in (0,1):
        pts=[(x,y) for x in range(1,31) for y in (range(15) if s else range(16,31))]+[(x,15) for x in range(1,22)]
        zi=[];fi=[]
        for x,y in pts:
            prev=set();seq=[]
            for t in range(31):
                cur=det[x,y,t]^prev
                assert len(cur)==(2 if y==15 else 1) and not cur&prev
                assert all(t*1921<=i<(t+1)*1921 for i in cur)
                r,=[i for i in cur if owners[used[i]]==s]
                seq.append(r);prev=cur
            zi.append(seq)
            v=det[x,y,31]^prev
            assert all(k>=m for k in v)
            fi.append(sorted(k for k in v if int(used[k]<915)==s))
        fs=sorted(set().union(*fi));index={v:j for j,v in enumerate(fs)}
        assert len(fs)==(915 if s else 937)
        expected=np.full((471,4),len(fs),np.uint16)
        for j,a in enumerate(fi):expected[j,:len(a)]=[index[v] for v in a]
        with np.load(C/'graphs.npz') as g:
            assert np.array_equal(np.sort(g['ab'[s]+'map'],axis=1),expected)
        rep.append((np.array(zi).T,np.array(fs),expected))
    return circuit,order,np.array(obs),np.arange(m+915,m+946),rep

def read_graph(c,order,M):
    edges=set()
    for inst in c.detector_error_model().flattened():
        if inst.type!='error':continue
        t=inst.targets_copy()
        a=[order[v.val] for v in t if v.is_relative_detector_id()]
        obs=[v.val for v in t if v.is_logical_observable_id()]
        if len(a)==1:
            (x,y,r),=a
            assert x in (1,30) and obs==([0] if x==1 else [])
            a.append((0 if x==1 else 31,y,r))
        else:assert len(a)==2 and not obs
        edges.add(tuple(sorted(a)))
    assert len(edges)==171121
    graphs=[]
    def output(a):
        x,y,r=a
        if x==0 or (x<=9 and y==15):return 192
        if x==31 or x>21:return -1
        assert y==15
        j,=np.flatnonzero(M[:,(x-10)*32+r])
        return int(j)
    for side,k in enumerate('ab'):
        ids={(x,y,t):j for j,(x,y,t) in enumerate((x,y,t) for x in range(1,31) for y in (range(15) if side else range(16,31)) for t in range(32))}
        graph={};source=[];non=0
        for e in sorted(edges):
            hit=sorted(ids[a] for a in e if a in ids)
            if not hit:continue
            ext=[a for a in e if a not in ids]
            if ext:
                (a,)=ext
                assert a[0] in (0,31) or a[1]==15
                hit.append(14400);v=output(a);non+=1
            else:v=-1
            source.append((*hit,v))
            graph.setdefault(tuple(hit),v)
        with np.load(C/'graphs.npz') as g:
            assert str(g['circuit'])==hashlib.sha256(str(c).encode()).hexdigest()
            arr=g[k+'graph'];assert len(graph)==len(arr)==82257
            assert graph=={(int(a),int(b)):int(v) for a,b,v in arr}
            for u,v in graph:
                if v!=14400:assert abs(u//480-v//480)<=1 and abs((u%32)-(v%32))<=1
            def matrix(letter,n):
                idx=g[k+letter+'i'];p=g[k+letter+'p']
                return csc_matrix((np.ones(len(idx),np.uint8),idx,p),shape=(n,len(p)-1))
            H=matrix('H',14400);F=matrix('F',193)
            # Independently compare unmerged columns including all alternatives.
            left=H.indices[H.indptr[:-1]]
            right=np.where(np.diff(H.indptr)==2,H.indices[H.indptr[1:]-1],14400)
            labels=np.full(H.shape[1],-1,np.int32)
            labels[np.diff(F.indptr)==1]=F.indices
            assert sorted(zip(left.tolist(),right.tolist(),labels.tolist()))==sorted(source)
            mt=pymatching.Matching.from_check_matrix(H,weights=1,faults_matrix=F,merge_strategy='keep-original')
            check={(i,j if j is not None else 14400):next(iter(v['fault_ids']),-1) for i,j,v in mt.edges()}
            assert check==graph
        print('Lexicographic graph',k,len(graph),'edges,',non,'unmerged exits',flush=True)
        graphs.append((mt,arr,graph))
    return graphs


