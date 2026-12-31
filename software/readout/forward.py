"""Reproduce the equal-width comparison for Article Fig. 2c.
Run python -B readout/forward.py from the extracted directory. --quick is a smoke test.
The two receivers get only a byte string, their own observations and the public decoder.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
IN = HERE / "input"
SRC = HERE.parent / "memory"

def read_json(p):
    return json.loads(p.read_text(encoding="utf8"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

for name, digest in read_json(IN / "source.json").items():
    if name.endswith(".py") and not name.startswith("bounds/"):
        assert sha(HERE.parent / name) == digest
for name, digest in read_json(HERE / "input" / "forward_hashes.json").items():
    assert sha(SRC / name) == digest
sys.path.insert(0, str(SRC))
import paired_T as pt
from scipy.stats import beta
np = pt.np

N = T = 31
W = L = 7
K = (L - 1) * (T + 1)
Z = ((N - 1) // 2) * K
DENSE, SHORT = Z + K, K + 1
assert (K, Z, DENSE, SHORT) == (192, 2880, 3072, 193)

def encode(bits, size):
    assert bits.ndim == 2 and bits.shape[1] == size and bits.max() <= 1
    wire = np.packbits(bits, axis=1, bitorder="little")
    assert wire.shape[1] == (size + 7) // 8
    return wire

def read(wire, size):
    assert wire.shape[1] == (size + 7) // 8
    bits = np.unpackbits(wire, axis=1, bitorder="little")
    assert not bits[:, size:].any()
    return bits[:, :size]

def send_contacts(a, shares, upper):
    correction = upper.decode_batch(np.ascontiguousarray(a))
    msg = correction.copy()
    msg[:, :K] ^= shares
    return encode(msg, SHORT)

def receive_contacts(wire, b, shares, lower, seam):
    packet = read(wire, SHORT)
    local = lower.decode_batch(np.ascontiguousarray(b))
    ports = packet[:, :K] ^ shares ^ local[:, :K]
    return packet[:, K] ^ local[:, K] ^ seam.decode_batch(ports)[:, 0]

def receive_dense(wire, b, shares, upper, lower, seam):
    # B reconstructs A's interface using a fresh copy of the public matching rule.
    bits = read(wire, DENSE)
    up = upper.decode_batch(np.ascontiguousarray(bits[:, :Z]))
    contacts = up[:, :K] ^ bits[:, Z:]
    local = lower.decode_batch(np.ascontiguousarray(b))
    ports = contacts ^ shares ^ local[:, :K]
    decision = up[:, K] ^ local[:, K] ^ seam.decode_batch(ports)[:, 0]
    return decision, np.column_stack((contacts, up[:, K]))

def parities_A(m, ix):
    # Specify fixed parities of A's physical measurement record, independently of Stim.
    columns = [[r for r in m.checks[i] if m.rec_owners[r] == 1]
               for i in np.r_[ix[0][:Z], ix[1][:K]]]
    assert len(columns) == DENSE and all(columns)
    return [tuple(np.array(x, dtype=np.int64) for x in
                  zip(*[(j, c[h]) for j, c in enumerate(columns) if len(c) > h]))
            for h in range(max(map(len, columns)))]

def send_dense(raw_A, terms):
    # All unused entries are zero. No B measurement is available here.
    x = np.zeros((len(raw_A), DENSE), dtype=np.uint8)
    for j, r in terms:
        x[:, j] ^= (raw_A[:, r // 8] >> (r % 8).astype(np.uint8)) & 1
    return encode(x, DENSE)

def original(kind):
    with (SRC / (kind + "_results.csv")).open(encoding="utf8", newline="") as f:
        row, = [r for r in csv.DictReader(f) if r["n"] == r["T"] == "31"
                and r["L"] == r.get("W", "7") == "7"]
    assert int(row["bits"]) == SHORT
    data = read_json(SRC / (kind + "_counts.json"))
    if kind == "width":
        rec, = [v for v in data["cells"] if v["n"] == v["T"] == N]
        hist, = [v["hist"] for v in rec["rows"] if v["L"] == v["W"] == L]
        keys = ("errors", "cp_lo", "cp_hi")
        assert int(row["Q_per_side"]) == DENSE and rec["seed"] == 298480310
        family = 924
    else:
        rec, = [v for v in data["results"] if v["n"] == v["T"] == N]
        hist = rec["counts"][str(L)]
        keys = ("old_errors", "old_sim_low", "old_sim_high")
        assert rec["seed"] == 923767310
        family = 398
    total, errors = sum(hist), int(row[keys[0]])
    assert total == 50000 and sum(hist[len(hist)//2:]) == errors
    tail = .005 / (2 * family)
    ci = [beta.ppf(tail, errors, total-errors+1), beta.ppf(1-tail, errors+1, total-errors)]
    for p, name in zip(ci, keys[1:]):
        assert abs(p - float(row[name])) < 1e-12, (name, p, row[name])
    return rec["seed"], hist, errors, ci

def witness(m, st, conv, ix, terms, mask, ds, second):
    # A rectangle of physical readout strings. Each single chain starts at the left.
    words = np.tile(m.circuit(False).reference_sample(), (4, 1))
    for j, x in enumerate((3, 4)):
        for i in range(x):
            r = m.final[m.data["h", i, 25]]
            assert m.rec_owners[r] == 1
            words[j+1, r] ^= True
            words[3, r] ^= True
    assert not np.bitwise_xor.reduce(words, axis=0).any()
    raw = np.packbits(words, axis=1, bitorder="little")
    det, _ = conv.convert(measurements=raw, separate_observables=True)
    a, ap, b, bp = np.split(det.view(np.uint8), np.cumsum([len(g) for g in ix[:3]]), axis=1)
    a, ap, b, bp = a[:, :Z], ap[:, :K], b[:, :Z], bp[:, :K]
    pts = [[st.local[1].vertices[i] for i in np.flatnonzero(row)] for row in a]
    assert pts == [[], [(3,25,T)], [(4,25,T)], [(3,25,T),(4,25,T)]], pts
    assert not (b.any() or bp.any() or ap.any())
    short = send_contacts(a, ap, ds[0])
    dense = send_dense(raw & mask, terms)
    y = receive_contacts(short, b, bp, *ds[1:])
    x, rebuilt = receive_dense(dense, b, bp, *second)
    assert np.array_equal(y, x) and np.array_equal(rebuilt, read(short, SHORT))
    assert not rebuilt[:, :K].any() and y.tolist() == [0, 1, 0, 0]
    assert not np.bitwise_xor.reduce(dense, axis=0).any()
    return dict(defects=pts, frame=rebuilt[:, -1].tolist(), decision=y.tolist())

def run(fast):
    m, circ, glob, conv, ix, _, decs = pt.setup(N, T)
    st, ds, size, k = decs[L]
    _, whole, lim, _ = decs[N]
    assert (size, k) == (Z, K) and pt.BLOCK == 1024
    second = [pt.sim.compact_local(st.local[s], st.ports if s else []) for s in (1,-1,0)]
    terms = parities_A(m, ix)
    mask = np.packbits(np.asarray(m.rec_owners) == 1, bitorder="little")
    ex = witness(m, st, conv, ix, terms, mask, ds, second)
    print("Final-plane witness", ex, flush=True)
    # Bounds on the RHS of the displayed finite inequality in the lossless comparison.
    # D < 160, b_A >= 1: binomial requires a success in the first D+1 trials.
    # D >= 160: exp(-L_r D/m) <= 2997^(-160/465).
    groups = ((N-1)//2)*T
    assert groups == 465 and 100*160*groups < 2997*2998
    assert (100*groups)**groups < 2998**groups * 2997**160
    results = dict(n=N, T=T, W=W, L=L, interior=Z, shares=K, bits=[DENSE,SHORT],
                   bytes_aligned=[(j+7)//8 for j in (DENSE, SHORT)], ratio=DENSE/SHORT,
                   fraction_saved=1-SHORT/DENSE, readout_example=ex,
                   versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                                 stim=pt.stim.__version__, pymatching=pt.pymatching.__version__,
                                 scipy=pt.scipy.__version__), samples={})
    for kind in ("width", "paired"):
        seed, baseline, errors, ci = original(kind)
        total = 128 if fast else sum(baseline)
        sampler = circ.compile_sampler(seed=seed)
        gen = np.random.default_rng(seed+1)
        hist = np.zeros(len(baseline), dtype=np.int64)
        pairs = np.zeros(4, dtype=np.int64)
        digest = hashlib.sha256()
        scalar = 0
        for start in range(0, total, pt.BLOCK):
            num = min(total-start, pt.BLOCK)
            a, ap, b, bp, syn, truth, raw, _ = pt.shots(m,sampler,gen,conv,ix,num)
            # Two arms on identical inputs. First use the public decoder at B.
            rb, rs = b[:, :Z], bp[:, :K]
            dense = send_dense(raw & mask, terms)
            y_dense, rebuilt = receive_dense(dense, rb, rs, *second)
            # Next use local matching at A. B gets no dense record here.
            short = send_contacts(a[:, :Z], ap[:, :K], ds[0])
            y_short = receive_contacts(short, rb, rs, *ds[1:])
            # Reference convention from the frozen study and the scalar implementation.
            up, down = pt.solve(ds, a, b, Z)
            y0, pkt = pt.close(up, down, ap, bp, ds[2], K)
            assert np.array_equal(read(dense, DENSE), np.column_stack((a[:, :Z], ap[:, :K])))
            assert np.array_equal(read(short, SHORT), rebuilt) and np.array_equal(short, pkt)
            assert np.array_equal(y_dense, y_short) and np.array_equal(y0, y_short)
            if start == 0:
                for j in range(4):
                    u, v = pt.local_records(m, int.from_bytes(raw[j].tobytes(), "little"))
                    msg = st.send(u)
                    assert msg == (SHORT, short[j].tobytes()) and st.receive(v,msg) == y_short[j]
                    scalar += 1
            pairs += np.bincount(2*(y_dense ^ truth)+(y_short ^ truth), minlength=4)
            digest.update(np.column_stack([truth, y_dense, y_short]).tobytes())
            # Cross-check the complete archived joint histogram, including controls.
            fa, fb = pt.solve(whole, a, b, lim)
            prefix, _ = pt.close(fa, fb, ap, bp, ds[2], K)
            global_err = glob.decode_batch(syn)[:, 0] ^ truth
            idx = (12 if kind == "width" else 4)*(y0 ^ truth) + 2*(prefix ^ truth) + global_err
            hist += np.bincount(idx, minlength=len(hist))
            if (start // pt.BLOCK + 1) % 12 == 0:
                print(kind, start + num, "/", total, flush=True)
        assert sum(pairs) == total and pairs[1] == pairs[2] == 0
        print(kind, "paired outcomes", pairs.tolist(), "archived bins replayed", hist.tolist(), flush=True)
        if not fast:
            assert pairs[3] == errors and hist.tolist() == baseline
            results["samples"][kind] = dict(seed=seed, seed_hidden=seed+1, blocks=total,
               errors_dense=errors, errors_contacts=errors, risk=errors/total,
               archived_simultaneous_CP=ci, scalar_checks=scalar, packet_mismatches=0,
               decision_mismatches=int(pairs[1]+pairs[2]), error_pairs_00_01_10_11=pairs.tolist(),
               original_histogram=hist.tolist(), sha256_truth_dense_contacts=digest.hexdigest())
    if not fast:
        expected = read_json(HERE / "forward_results.json")
        for kind in results["samples"]:
            actual = results["samples"][kind]
            for name in ("original_histogram", "sha256_truth_dense_contacts", "error_pairs_00_01_10_11"):
                assert actual[name] == expected["samples"][kind][name]
    print("PASS", "quick check only" if fast else "complete paired replay")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="128 blocks per seed, no output file")
    run(parser.parse_args().quick)
