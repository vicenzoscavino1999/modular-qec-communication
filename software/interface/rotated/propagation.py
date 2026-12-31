"""Propagation, path lengths and affine decisions on the rotated memory."""
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import product
from math import comb
from pathlib import Path
import json
import sys

if not __debug__:
    raise RuntimeError("Assertions must be enabled.")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
G = HERE
SW = HERE.parents[1]
sys.path[:0] = [str(G), str(SW/'modular_qec')]
import stim
sys.path.insert(0, str(SW))
from models.rotated import circuit as experiment
from verify_circuit_area import Memory


def ones(value):
    while value:
        bit = value & -value
        yield bit.bit_length()-1
        value -= bit


def linear(cols, word):
    y = 0
    for i in ones(word):
        y ^= cols[i]
    return y


def forward(c):
    # Each bit is an independent formal Pauli generator. Propagate to future gates.
    x, z = [0]*c.num_qubits, [0]*c.num_qubits
    coords = c.get_final_qubit_coordinates()
    rec, det, label, idle, locations = [], [], 0, defaultdict(list), []
    next_id = 0
    for gate in c.flattened():
        op = gate.name
        q = [t.value for t in gate.targets_copy()]
        if op in ('TICK','QUBIT_COORDS'):
            continue
        if op in ('X_ERROR','DEPOLARIZE1','DEPOLARIZE2'):
            arity = 2 if op == 'DEPOLARIZE2' else 1
            for start in range(0,len(q),arity):
                base = next_id
                for v in q[start:start+arity]:
                    if op == 'DEPOLARIZE1' and int(coords[v][0]) % 2 == 1:
                        i,j = (int(s)//2 + 1 for s in coords[v])
                        idle[i,j].append(next_id)
                    x[v] ^= 1 << next_id
                    next_id += 1
                    if op != 'X_ERROR':
                        z[v] ^= 1 << next_id
                        next_id += 1
                locations.append((base,next_id))
        elif op == 'R':
            for v in q:
                x[v] = z[v] = 0
        elif op == 'H':
            for v in q:
                x[v],z[v] = z[v],x[v]
        elif op == 'CX':
            for u,v in zip(q[::2],q[1::2]):
                x[v] ^= x[u]
                z[u] ^= z[v]
        elif op in ('M','MR'):
            for v in q:
                rec.append(x[v])
                x[v] = z[v] = 0
        elif op in ('DETECTOR','OBSERVABLE_INCLUDE'):
            value = 0
            for i in q:
                value ^= rec[i]
            if op == 'DETECTOR':
                det.append(value)
            else:
                assert gate.gate_args_copy() == [0]
                label ^= value
        else:
            raise ValueError(op)
    assert len(det)==c.num_detectors and len(rec)==c.num_measurements
    responses = [0]*next_id
    for index, form in enumerate(det+[label]):
        for token in ones(form):
            responses[token] |= 1<<index
    return idle, locations, responses


def prefix(word):
    result = 0
    while word:
        result ^= word
        word >>= 1
    return result


def exact_row(n, cols, seam, label):
    # Reverse the ordering of bits in the integer: the first cut is the high bit.
    # p=1/h, r=1/R. Use common integer denominators for exact comparison.
    h = 2998
    R = (h-1)**2+1
    cuts = [0]+[j for j,_ in seam]+[n]
    blocks = [b-a for a,b in zip(cuts,cuts[1:])]
    g = len(blocks)
    assert set(blocks) <= {1,2} and g == n//2 + 1
    raw, residual, reconstructed = Counter(), Counter(), Counter()
    for v in range(1<<n):
        effect = linear(cols,v)
        raw[effect] += (h-1)**(n-v.bit_count())
        weight = 1
        for a,b in zip(cuts,cuts[1:]):
            u = ((v>>a) & ((1<<(b-a))-1)).bit_count()
            term = (R-1)*(h-1)**(b-a-u) - (h-1)**u
            assert term>=0
            weight *= term
        if weight:
            residual[effect] += weight
    k = g-1
    prefixes = {prefix(mask) for mask in range(1<<k)}
    assert prefixes == set(range(1<<k))
    for signs in range(1<<g):
        pivot = signs >> k
        # Invert local prefixes to place the hidden signs on real detectors.
        bits = (signs & ((1<<k)-1)) ^ (pivot*((1<<k)-1))
        delta = bits ^ (bits>>1)
        assert prefix(delta)==bits
        change = pivot*label ^ linear([s for _,s in reversed(seam)],delta)
        freq = (R-1)**(g-signs.bit_count())
        for effect,weight in residual.items():
            reconstructed[effect^change] += weight*freq
    assert sum(raw.values()) == h**n and set(raw)==set(reconstructed)
    assert all(reconstructed[v]==w*(R*(R-2))**g for v,w in raw.items())
    return len(raw)


def physical(n,T):
    c,_,_ = experiment.circuit(n,T,.001,5)
    idle, loc, rep = forward(c)
    xyz = [tuple(map(int,v)) for _,v in sorted(c.get_detector_coordinates().items())]
    assert len(set(xyz))==len(xyz)
    mark = {coord:1<<i for i,coord in enumerate(xyz)}
    label, k = 1<<len(xyz), n//2
    assert len(idle)==n*n and all(len(x)==T for x in idle.values())
    zpos = {h:(b//2,n-a//2,t) for h,(a,b,t) in enumerate(xyz) if (a+b)%4==0}
    assert set(zpos.values())=={(j,n-s,t) for j in range(1,n) for s in range(n+1)
                              if (j+s)%2==0 for t in range(T+1)}
    assert all((xyz[h][0]-(n-1))==2*(k+1-v[1]) for h,v in zpos.items())
    patterns = 0
    for t in range(T):
        used = set()
        for i in range(1,n+1):
            cols = [rep[idle[i,j][t]] for j in range(1,n+1)]
            change = 0
            for j,val in enumerate(cols,1):
                change ^= val
                if j==n:
                    assert change==label
                else:
                    pts = [u for u in (i-1,i) if (u+j)%2==0]
                    assert len(pts)==1
                    coord = (2*pts[0],2*j,t)
                    assert change == label ^ mark[coord]
                    if i<k or i>k+1:
                        assert (coord[0]<n-1 if i<k else coord[0]>n-1)
                        if i%2:
                            assert coord not in used
                            used.add(coord)
            if i==k:
                seam = [(j,mark[n-1,2*j,t]) for j in range(1,n) if (k+j)%2==0]
                for u,v in zip([0]+[j for j,_ in seam],[j for j,_ in seam]+[n]):
                    expected = (label if u==0 else mark[n-1,2*u,t]) ^ (0 if v==n else mark[n-1,2*v,t])
                    assert linear(cols, (1<<v)-(1<<u))==expected
                if t==0:
                    patterns=exact_row(n,cols,seam,label)
    zmask = sum(1<<h for h in zpos)
    total = 0
    effects = set()
    for i,j in loc:
        group = rep[i:j]
        for w in range(1,1<<(j-i)):
            effects.add(linear(group,w)&(zmask|label))
            total += 1
    paths = set()
    jumps = 0
    for w in effects:
        pts = [zpos[h] for h in ones(w&zmask)]
        if len(pts)==1:
            a, = pts
            pts.append((0 if w&label else n, a[1],a[2]))
        else:
            assert not w&label and len(pts) in (0,2)
        if not pts:
            continue
        a,b = sorted(pts)
        jumps += int((a[1]-k-1)*(b[1]-k-1)<0)
        # Independent canonical axial path. All endpoints and the frame are checked.
        chain = []
        u = a
        for axis in (0,1,2):
            while u[axis]!=b[axis]:
                v = list(u)
                v[axis]+=1 if v[axis]<b[axis] else -1
                v=tuple(v)
                chain.append((u,v))
                u=v
        assert len(chain)<=13 and u==b
        assert sum(int(v[0]==0) for edge in chain for v in edge)%2==int(bool(w&label))
        paths.add(tuple(chain))
    return dict(n=n,T=T,alternatives=total,prefixes=T*n*n,patterns=patterns,
                max_path=max(map(len,paths)),jumps=jumps), paths


def graph(n,T):
    # Use just the physical definition of the auxiliary square as an input.
    # Read its DEM directly without the previous verifier's edge/projection helpers.
    N=n+2
    c=Memory(N,T).circuit()
    xyz={i:tuple(map(int,v)) for i,v in c.get_detector_coordinates().items()}
    edges=set()
    for op in c.detector_error_model().flattened():
        if op.type!='error':
            continue
        ts=op.targets_copy()
        flip=any(t.is_logical_observable_id() for t in ts)
        pts=[xyz[t.val] for t in ts if t.is_relative_detector_id()]
        if len(pts)==1:
            x,y,t=pts[0]
            assert x==(1 if flip else N-1)
            pts.append((0 if flip else N,y,t))
        else:
            assert len(pts)==2 and not flip
        edges.add(tuple(sorted(pts)))
    return edges


def geometry(n,T,paths):
    mid=n//2+1
    edges=graph(n,T)
    width_checks=0
    for chain in paths:
        assert all(tuple(sorted(e)) in edges for e in chain)
    def keep(edge,w):
        a,b=edge
        return b[0]<=w and any(0<v[0]<w for v in edge)
    # The incidence at every inner vertex survives exactly, for every W.
    # When L<=W, the x-clipping of the projection depends on L only.
    for e in edges:
        a,b=e
        assert max(abs(u-v) for u,v in zip(a,b))<=1
        assert (a[1]-mid)*(b[1]-mid)>=0
        image=tuple(sorted((x,mid,t) for x,y,t in e))
        if image[0]!=image[1]:
            assert image in edges
        for w in range(2,n+1):
            if not keep(e,w):
                assert all(not 0<x<w and x!=0 for x,y,t in e)
        # This identity extends to arbitrary walks by XOR, including re-entry.
        for L in range(2,n+1):
            rhs=set()
            for x,_,t in e:
                if 0<x<L:
                    rhs.symmetric_difference_update({(x,mid,t)})
            lhs=set()
            if image[0]!=image[1] and keep(image,L):
                lhs={p for p in image if 0<p[0]<L}
            assert lhs==rhs
            width_checks+=1
    # Verify all required axes, including the artificial side at x=n.
    for x,y,t in product(range(1,n),range(n+2),range(T+1)):
        u=x,y,t
        for v in [(x-1,y,t),(x+1,y,t),(x,y+1,t),(x,y,t+1)]:
            if v[1]<n+2 and v[2]<=T:
                assert tuple(sorted((u,v))) in edges
    return width_checks


def affine_leaves():
    # Two hidden bits, two noisy entries per group. Every reachable affine leaf
    # of any adaptive parity protocol is among the following affine subspaces.
    universe=tuple(range(16))
    todo={universe:()}
    visited={}
    while todo:
        leaf,F=todo.popitem()
        visited[leaf]=F
        for form in range(1,16):
            for y in [0,1]:
                sub=tuple(u for u in leaf if (u&form).bit_count()%2==y)
                if sub and sub not in visited and sub not in todo:
                    todo[sub]=F+(form,)
    assert len(visited)==307
    # p=1/5, unmarked rate=1/10, mark probability=1/4.
    # Given N=0,1 the mark probabilities are 5/32 and 20/32.
    tests=0
    for leaf,F in visited.items():
        b=len(F)
        assert len(leaf)==1<<(4-b)
        cols=[sum(((row>>i)&1)<<j for j,row in enumerate(F)) for i in range(4)]
        ds=[]
        for marks in universe:
            P={0}
            for i in ones(marks):
                P |= {v^cols[i] for v in P}
            D=sum(1<<i for i,col in enumerate(cols) if col not in P)
            d=D.bit_count()
            assert not marks&D
            ds.append(d)
            for H in [0,3,12,15]:
                exposed=Counter()
                for u in leaf:
                    flips=((u^H)&~marks).bit_count()
                    exposed[u&D]+=5**marks.bit_count()*9**(4-marks.bit_count()-flips)
                for xi,w in exposed.items():
                    # Pr(leaf | G,H,marks,U_D=xi) is exactly 1/|P| on support.
                    assert w*len(P)==10**(4-d)*9**(d-((xi^H)&D).bit_count())
                    tests+=1
        for N in universe:
            masses=Counter()
            for marks,d in enumerate(ds):
                w=1
                for i in range(4):
                    freq=20 if N&(1<<i) else 5
                    w*=freq if marks&(1<<i) else 32-freq
                masses[d]+=w
            assert sum(masses.values())==32**4
            for z in range(5):
                tail=sum(w for d,w in masses.items() if d>z)
                bound=sum(comb(b+z,i)*5**i*27**(b+z-i) for i in range(b))
                assert tail*32**(b+z)<=bound*32**4
    return dict(leaves=len(visited),likelihoods=tests,tail_bounds=16*5*len(visited))


def inputs():
    ref=json.loads(gzip.decompress((SW/'data/circuit_2p1d.json.gz').read_bytes()))
    # Match the reference generator and the shared implementation used here.
    assert 'a2cb2323b377fc1c1956458ae46b6601a82e786296a38375807cdadb48be18b8' in ref['source_sha256'].values()
    assert hashlib.sha256((SW/'readout/willow/frontier_2p1d.py').read_bytes()).hexdigest()==ref['source_sha256']['frontier_2p1d.py']
    assert hashlib.sha256((SW/'models/rotated/circuit.py').read_bytes()).hexdigest()=='913711e105634056fdffdd4709825f0507c91eadf8be4bb6902625949ca418ba'
    layouts=0
    for row in ref['points']:
        n,T=row['d'],row['T']
        meta=row['model']
        c,_,_=experiment.circuit(n,T,row['p'],row['mult'])
        assert hashlib.sha256(str(c).encode()).hexdigest()==meta['circuit_hash']
        ids=c.get_detector_coordinates()
        groups=[[],[],[]]
        for i,(x,_,_) in ids.items():
            groups[0 if x<n-1 else 1 if x==n-1 else 2].append(i)
        cfg=meta['layouts']['bell']
        assert cfg['axis']=='x' and cfg['cut']==n-1
        assert list(map(len,groups))==[cfg[key] for key in ['alice','physical_seam','bob']]
        if row['p']==.001 and row['mult']==5:
            f=experiment.Frontier(c.detector_error_model(decompose_errors=True),
                                  cut_axis='x',cut_coord=n-1,rho=1)
            assert groups==[v.tolist() for v in (f.alice_ids,f.seam_ids,f.bob_ids)]
            layouts+=1
    return len(ref['points']),layouts


def adversarial(n,T,L):
    """All virtual error chains of weight <=2, all cheapest corrections, W=n."""
    from itertools import combinations
    from collections import deque
    mid=n//2+1
    edges=sorted(e for e in graph(n,T) if e[1][0]<=n and any(0<v[0]<n for v in e))
    def bit(v):
        x,y,t=v
        return 1<<((x*(n+2)+y)*(T+1)+t)
    def family(a,b):
        return 1 if max(a[1],b[1])>mid else -1 if min(a[1],b[1])<mid else 0
    part={side:[i for i,e in enumerate(edges) if family(*e)==side] for side in [-1,0,1]}
    part[0]=[i for i in part[0] if edges[i][1][0]<=L and any(0<v[0]<L for v in edges[i])]
    incidence=[bit(a)^bit(b) for a,b in edges]
    def boundary(word):
        return linear(incidence,word)
    masks={s:0 for s in part}
    left=0
    for x,y,t in product(range(n+1),range(n+2),range(T+1)):
        side=(y>mid)-(y<mid)
        if x==0:
            left |= bit((x,y,t))
        if 0<x<(n if side else L):
            masks[side] |= bit((x,y,t))
    def chains(indices,limit):
        for w in range(1+limit):
            for group in combinations(indices,w):
                yield sum(1<<i for i in group)
    def minima(s,limit):
        table=defaultdict(list)
        for word in chains(part[s],limit):
            solutions=table[boundary(word)&masks[s]]
            if not solutions or solutions[0].bit_count()==word.bit_count():
                solutions.append(word)
        return table
    plus,minus,close=minima(1,2),minima(-1,2),minima(0,4)
    # The two halves can each use E on their side. Projecting E xor CA xor CB
    # gives a feasible seam correction of weight <=4. Hence no ties are omitted.
    def path(residual):
        adj=defaultdict(list)
        for i in ones(residual):
            u,v=edges[i]
            adj[u].append((v,i))
            adj[v].append((u,i))
        queue=deque((v,()) for v in adj if v[0]==0)
        visited={v for v,_ in queue}
        while queue:
            v,history=queue.popleft()
            if v[0]==n or (v[1]==mid and v[0]>=L):
                return history
            for u,i in adj[v]:
                if u not in visited:
                    visited.add(u)
                    queue.append((u,history+(i,)))
        raise AssertionError('Odd left parity but no crossing')
    above=sum(1<<i for i in part[1])
    below=sum(1<<i for i in part[-1])
    trials=checks=failed=tight=0
    example=None
    for E in chains(range(len(edges)),2):
        trials+=1
        d=boundary(E)
        ca,cb=plus[d&masks[1]],minus[d&masks[-1]]
        assert ca and cb
        for A,B in product(ca,cb):
            r=E^A^B
            assert not boundary(r)&(masks[1]|masks[-1])
            seam=close[boundary(r)&masks[0]]
            assert seam
            for S in seam:
                checks+=1
                odd=boundary(r^S)
                assert not (odd & (masks[1]|masks[0]|masks[-1]))
                if (odd&left).bit_count()%2==0:
                    continue
                failed+=1
                pth=path(r^S)
                P=sum(1<<i for i in pth)
                length=len(pth)
                marked=(E&P).bit_count()
                assert L<=length<=4*marked and 2*(S&P).bit_count()<=length
                assert 2*(A&P).bit_count()<=((E^A)&P&above).bit_count()
                assert 2*(B&P).bit_count()<=((E^B)&P&below).bit_count()
                tight+=int(length==4*marked)
                if example is None and length==4*marked:
                    example={k:[edges[j] for j in ones(mask)] for k,mask in
                             [('E',E),('A',A),('B',B),('S',S),('path',P)]}
    return dict(n=n,T=T,W=n,L=L,graph_edges=len(edges),error_chains=trials,
                choices=checks,wrong_frame_witnesses=failed,equality_examples=tight,example=example)


def main():
    archive=inputs()
    leaves=affine_leaves()
    print('Archive and affine tests',archive,leaves,flush=True)
    rows=[]
    for n in [3,5,7,9,11,13]:
        for T in [1,2,4,n,10]:
            r,paths=physical(n,T)
            r['edge_width_tests']=geometry(n,T,paths)
            rows.append(r)
            print('OK',n,T,flush=True)
    totals={key:sum(v[key] for v in rows) for key in
            ['alternatives','prefixes','patterns','edge_width_tests']}
    print('Totals',totals,flush=True)
    cases=[(3,2,2),(3,2,3),(5,1,3),(5,1,5)]
    ties=[adversarial(*case) for case in cases]
    print("Corrections",sum(r['choices'] for r in ties))
    result=dict(stim=stim.__version__,python=sys.version.split()[0],ties=ties,
                archived_circuits=archive[0],ordered_layout_checks=archive[1],
                affine=leaves,totals=totals,circuits=rows)
    dest=HERE/'controls.json'
    saved=json.loads(json.dumps(result))
    if dest.exists():
        previous=json.loads(dest.read_text(encoding='utf8'))
        assert saved==previous
        print('Exact comparison with controls.json passed.')
    else:
        dest.write_text(json.dumps(saved,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
