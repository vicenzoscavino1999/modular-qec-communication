"""Paired test of a prefix commitment with 1..4 final detector planes (T=n).

The parent directory is a frozen, local copy of the circuit and reference experiment.
No communication, device access, network calls or manuscript dependencies.
"""
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O.")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
import experiment as core
pt, np = core.pt, core.np
HS = (1, 2, 3, 4)
N = 100_000
# One simultaneous family across widths. Reference risk, then changed, failed, lost
# and rescued for each h at each n. Uses the same blocks as the contact experiment.
ALPHA = 0.01
FAMILY = len(core.SIZES) * (1 + 4 * len(HS))
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def times(e):
    return min(e[0][2], e[1][2]), max(e[0][2], e[1][2])

def transmit(bits, width):
    assert bits.ndim == 2 and bits.shape[1] == width
    wire = np.packbits(bits, axis=1, bitorder="little")
    received = np.unpackbits(wire, axis=1, count=width, bitorder="little")
    assert np.array_equal(bits, received)
    return received

def indices(vertices, start):
    return np.flatnonzero([v[2] >= start for v in vertices])

def stitch(k, old, late, prefix, packet):
    out = np.empty((len(packet), k+1), dtype=np.uint8)
    out[:, old] = prefix
    out[:, late] = packet[:, :-1]
    out[:, -1] = packet[:, -1]
    return out

class Plan:
    """Public split, graph, indices and bit counts. No shot-specific data."""
    def __init__(self, o, h, labels):
        n, k, K = o.n, o.full.k, o.K
        self.n, self.h, self.K = n, h, K
        s = self.s = n+1-h
        A = o.full.local[1]
        self.D = (n-1)*(k+1)
        self.L = (n-1)*h
        self.P = (n-1)*s
        self.a_idx = indices(A.vertices, s)
        self.p_idx = indices(o.full.ports, s)
        self.past = np.flatnonzero([v[2]<s for v in o.full.ports])
        self.early_idx = np.flatnonzero([v[2]<s for v in o.full.ports if v[2]<n])
        self.ports = [o.full.ports[i] for i in self.p_idx]
        interior = {A.vertices[i] for i in self.a_idx}
        self.tail = pt.c.Match([e for e in A.edges if times(e)[0]>=s], interior)
        assert self.tail.vertices == [A.vertices[i] for i in self.a_idx]
        assert self.P+self.L == K and len(self.ports) == self.L
        assert len(self.a_idx)+self.L == self.D*h
        self.decoder = pt.sim.compact_local(self.tail, self.ports)
        assert self.decoder.num_fault_ids == self.L+1
        # Detector order on the wire is time-major. The receiver knows this permutation.
        vertices = self.tail.vertices + self.ports
        self.order = np.argsort([v[2] for v in vertices], kind="stable")
        self.undo = np.argsort(self.order)
        assert [vertices[j][2] for j in self.order] == [t for t in range(s,n+1) for _ in range(self.D)]
        loc = {v:i for i,v in enumerate(vertices)}
        # Only possible endpoints of retained boundary representatives are transmitted.
        # The support is determined by the graph, never by the sample.
        by_vertex = {}
        self.subtract = []
        for j,e in enumerate(labels):
            lo, hi = times(e)
            if lo >= s and e[0][0] == 0:
                self.subtract.append(j)
            if lo < s <= hi:
                v, = [v for v in e if v[2]==s]
                if v in loc:
                    by_vertex.setdefault(loc[v], []).append(j)
                else:
                    assert v[0] in (0, n)
        self.dest = np.array(sorted(by_vertex), dtype=int)
        self.groups = []
        for r in range(max(map(len, by_vertex.values()), default=0)):
            ds = [i for i,v in enumerate(self.dest) if len(by_vertex[v])>r]
            self.groups.append((ds,[by_vertex[self.dest[i]][r] for i in ds]))
        self.R = len(self.dest)
        assert self.R <= self.D and (s or self.R==0)
        self.state = self.R + int(s>0)
        self.count = dict(h=h, s=s, carry=self.R, carry_ports=int((self.dest>=len(interior)).sum()),
                          early=self.P, late=self.L+1, total=K+1, raw_early=self.P+self.state,
                          raw_late=h*self.D, raw_total=self.P+self.state+h*self.D,
                          raw_asap_early=self.P+self.state+(h-1)*self.D, raw_asap_late=self.D)
        assert self.count['raw_total'] == self.count['raw_asap_early'] + self.D

    def freeze(self, oldshares, prior, mask):
        # All inputs are known at the end of the ancilla rounds.
        prefix = oldshares[:, self.early_idx] ^ prior[:, self.past]
        frame = prior[:, -1].copy()
        if self.subtract:
            frame ^= np.bitwise_xor.reduce(mask[:, self.subtract], axis=1)
        if self.s == 0:
            assert not np.any(frame)
        residual = np.zeros((len(prior), self.R), dtype=np.uint8)
        for dest, source in self.groups:
            residual[:,dest] ^= mask[:,source]
        return prefix, frame, residual

    def finish(self, frame, residual, inside, shares):
        # Supply only h planes. Prefix edges that touch the first open plane
        # contribute odd endpoints, and are excluded from the new graph.
        m = len(self.a_idx)
        z = np.column_stack((inside,shares))
        assert z.shape[1] == self.D*self.h
        z[:,self.dest] ^= residual
        suffix = self.decoder.decode_batch(np.ascontiguousarray(z[:,:m]))
        suffix[:,:-1] ^= z[:,m:]
        suffix[:,-1] ^= frame
        return suffix

    def receive_raw(self, early, raw):
        # No access to A's hidden decisions, measurements or decoder outputs.
        prefix = early[:, :self.P]
        residual = early[:, self.P:self.P+self.R]
        frame = early[:, -1] if self.s else np.zeros(len(raw),dtype=np.uint8)
        unpacked = raw[:,self.undo]
        last = self.finish(frame,residual,unpacked[:,:len(self.a_idx)],unpacked[:,len(self.a_idx):])
        return stitch(self.K, self.past, self.p_idx, prefix, last)

    def pair(self, frozen, inside, shares):
        prefix, frame, residual = frozen
        compact_pre = transmit(prefix, self.P)
        compact_post = transmit(self.finish(frame,residual,inside,shares), self.L+1)
        compact = stitch(self.K, self.past, self.p_idx, compact_pre, compact_post)
        state = np.column_stack((prefix,residual,frame)) if self.s else prefix
        raw_pre = transmit(state, self.P+self.state)
        raw_input = np.column_stack((inside,shares))[:,self.order]
        raw_late = transmit(raw_input, self.h*self.D)
        # Also schedule h-1 known planes early. Compare the resulting bit streams.
        asap_pre = transmit(np.column_stack((state,raw_input[:,:-self.D])), self.count["raw_asap_early"])
        asap_post = transmit(raw_input[:,-self.D:], self.D)
        assert np.array_equal(asap_pre[:,:state.shape[1]], raw_pre)
        assert np.array_equal(asap_pre[:,state.shape[1]:], raw_late[:,:-self.D])
        assert np.array_equal(asap_post, raw_late[:,-self.D:])
        reconstructed = self.receive_raw(raw_pre,raw_late)
        assert np.array_equal(compact,reconstructed)
        return compact,reconstructed

class Setup:
    def __init__(self,o):
        self.o = o
        A = o.full.local[1]
        assert all(hi-lo<=1 for lo,hi in map(times,A.edges))
        floor = o.n+1-max(HS)
        retained = set()
        for _,_,edge in o.before.decoder.edges():
            j, = edge["fault_ids"]
            retained.add(o.before.edges[j])
        # For the frozen frame, remove the part of the provisional left parity
        # entirely in the suffix. Read individual edge labels only where needed.
        labels = sorted(e for e in retained if
                        (times(e)[1] >= floor and times(e)[0]<times(e)[1]) or
                        (e[0][0]==0 and times(e)[0]>=floor))
        self.read = core.CutChannels(o.before, o.full.ports, labels)
        self.plans = [Plan(o,h,labels) for h in HS]

    def early(self,past,shares):
        o = self.o
        v = np.ascontiguousarray(past)
        tags = self.read.decode_batch(v)
        prior, mask = tags[:,:o.K+1],tags[:,o.K+1:]
        assert np.array_equal(prior, o.ref_before.decode_batch(v))
        return shares ^ prior[:,:o.K][:,o.oldp], [p.freeze(shares,prior,mask) for p in self.plans]

    def run(self,a,ap,b,bp):
        o = self.o
        prev,frozen = self.early(a[:,o.old],ap[:,o.oldp])
        up,dn = pt.solve([o.ref,o.bottom],a,b,a.shape[1])
        ref,wire = pt.close(up,dn,ap,bp,o.seam,o.K)
        full = np.unpackbits(wire,axis=1,count=o.K+1,bitorder='little')
        hybrid = full[:,:-1].copy()
        hybrid[:,o.oldp] = prev
        check_old = o.decision(dn,bp,hybrid,up[:,-1])
        rows = []
        for p,state in zip(self.plans,frozen,strict=True):
            comp,raw = p.pair(state,a[:,p.a_idx],ap[:,p.p_idx])
            resp = o.decision(dn,bp,comp[:,:-1],comp[:,-1])
            twin = o.decision(dn,bp,raw[:,:-1],raw[:,-1])
            assert np.array_equal(resp,twin)
            if p.s==0:
                assert np.array_equal(comp,full)
            rows.append((resp,twin,np.any(state[2],axis=1),np.any(comp!=full,axis=1)))
        return ref,check_old,np.asarray(rows,dtype=np.uint8)

def verify_chain(n):
    """An independent check on explicit edge sets, including dense synthetic inputs."""
    o = core.Memory(n)
    model = Setup(o)
    seed = core.seed(n)+52
    a,ap,b,bp,*_ = o.shots(o.tapes(seed),256)
    model.run(a,ap,b,bp)
    rng = np.random.default_rng(seed+2)
    a = np.vstack((a[:32], rng.integers(0,2,(64,a.shape[1]),dtype=np.uint8)))
    ap = np.vstack((ap[:32], rng.integers(0,2,(64,ap.shape[1]),dtype=np.uint8)))
    _,frozen = model.early(a[:,o.old],ap[:,o.oldp])
    A = o.full.local[1]
    def chains(graph,ports,z):
        tags = core.CutChannels(graph,ports,graph.edges).decode_batch(np.ascontiguousarray(z))
        return [{graph.edges[j] for j in np.flatnonzero(row)} for row in tags[:,len(ports)+1:]]
    before = chains(o.before,o.full.ports,a[:,o.old])
    nonzero = 0
    for p,fr in zip(model.plans, frozen, strict=True):
        x = a[:,p.a_idx]
        packed,_ = p.pair(fr,x,ap[:,p.p_idx])
        old = [{e for e in chain if min(v[2] for v in e)<p.s} for chain in before]
        for j,chain in enumerate(old):
            ends = pt.c.boundary(chain)
            assert pt.c.left(chain)==fr[1][j]
            for i,v in enumerate(p.tail.vertices):
                if v in ends:
                    assert v[2]==p.s
                    x[j,i] ^= 1
                    nonzero += 1
        tails = chains(p.tail,p.ports,x)
        for j,(fixed,late) in enumerate(zip(old,tails,strict=True)):
            assert fixed.isdisjoint(late)
            combined = fixed|late
            ends = pt.c.boundary(combined)
            assert all((v in ends)==a[j,i] for i,v in enumerate(A.vertices))
            assert all(((v in ends)^ap[j,i])==packed[j,i] for i,v in enumerate(o.full.ports))
            assert pt.c.left(combined)==packed[j,-1]
    assert nonzero
    return dict(n=n,seed=seed,physical=256,chains=len(a)*len(HS),residual_endpoints=nonzero)

def simulate(n):
    start = time.perf_counter()
    source = core.DATA/f"{n:02d}.npz"
    with np.load(source, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        ref,truth,mixed = [z[key] for key in ("original","truth","skip")]
        assert np.array_equal(ref,z["decoded"])
    assert (meta['n'],meta['T'],meta['N'],meta['seed'],meta['hidden_seed'],meta['batch'])==(
        n,n,N,core.seed(n),core.seed(n)+1,core.BATCH)
    o = core.Memory(n)
    assert o.c_hash==meta['circuit_hash']
    assert (meta['stim'],meta['pymatching'],meta['numpy'])==(
        pt.stim.__version__,pt.pymatching.__version__,np.__version__)
    del o.final,o.early
    model = Setup(o)
    out = np.empty((len(HS),4,N),dtype=np.uint8)
    tapes = o.tapes(core.seed(n))
    ready = time.perf_counter()
    print(f"n={n} ready in {ready-start:.1f}s", flush=True)
    for j in range(0,N,core.BATCH):
        stop = min(j+core.BATCH,N)
        a,ap,b,bp,_,actual,_,_ = o.shots(tapes,stop-j)
        r,old,out[:,:,j:stop] = model.run(a,ap,b,bp)
        assert np.array_equal(actual,truth[j:stop])
        assert np.array_equal(r,ref[j:stop]) and np.array_equal(old,mixed[j:stop])
        if n>=21 and (j//core.BATCH+1)%125==0:
            print(f"n={n} checked {stop}", flush=True)
    params = {k:meta[k] for k in ("n","T","N","seed","hidden_seed","batch","stim","pymatching",
                                    "numpy","py","circuit_hash")}
    params.update(source_sha256=digest(source), counts=[p.count for p in model.plans],
                  preparation_seconds=round(ready-start,3), elapsed_seconds=round(time.perf_counter()-start,3))
    output = HERE/'data'/f"{n:02d}.npz"
    np.savez_compressed(output,meta=json.dumps(params),truth=truth,reference=ref,
                        compact=out[:,0],raw=out[:,1],carry_nonzero=out[:,2],packet_changed=out[:,3])
    return dict(n=n, changed=(out[:,0]!=ref).sum(axis=1).tolist(),
                failed=(out[:,0]!=truth).sum(axis=1).tolist(),seconds=params['elapsed_seconds'])

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--check",action="store_true",help="Explicit chains only")
    parser.add_argument("--sizes",nargs="+",type=int,choices=core.SIZES,default=core.SIZES)
    args = parser.parse_args()
    (HERE/'data').mkdir(exist_ok=True)
    tests = [verify_chain(n) for n in (3,5,7,9)]
    print(tests,flush=True)
    if not args.check:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = [pool.submit(simulate,n) for n in sorted(set(args.sizes),reverse=True)]
            for job in as_completed(jobs):
                print(job.result(),flush=True)
