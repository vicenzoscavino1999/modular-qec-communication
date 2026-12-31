"""Conditional records and lower bounds after readout."""
import sys
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
from itertools import product
from math import prod
from collections import Counter
from functools import reduce
from operator import xor
import json

if not __debug__:
    raise RuntimeError("Enable Python assertions.")
sys.dont_write_bytecode = True
src = Path(__file__).resolve().parents[1] / "modular_qec" / "verify_circuit_area.py"
assert sha256(src.read_bytes()).hexdigest() == "110803dbb1d9a3dafcd8cbfa093b3c2f224e681f4094040b81585f1f0f6cf6c5"
sys.path.insert(0, str(src.parent))
import verify_circuit_area as mem
import stim


def mask(seq):
    return reduce(xor, (1 << int(i) for i in seq), 0)


def bit(x):
    return x.bit_count() % 2


def dot(M, v):
    return sum(bit(a & v) << j for j, a in enumerate(M))


def basis(rows):
    out = {}
    for v in rows:
        while v and (i := v.bit_length()-1) in out:
            v ^= out[i]
        if v:
            out[v.bit_length()-1] = v
    return list(out.values())


def ref(c):
    return mask(i for i, x in enumerate(c.reference_sample()) if x)


def words(bits):
    for take in product((0, 1), repeat=len(bits)):
        yield mask(i for i, a in zip(bits, take) if a)


def check_fibres(stars, left, centre, A, B):
    # Fix the ancillas and remove common translations at n=3.
    kernel = [w for w in words(A+B) if dot(stars, w) == 0]
    assert len(kernel) == 128
    def shares(w):
        x = dot(stars, w)
        assert (x & ~12) == 0
        return (x >> 2) & 3
    def prefix(x):
        return x ^ ((x & 1) << 1)
    def local(data):
        return [(w, prefix(shares(w))) for w in words(data) if not dot(stars, w) & ~12]
    a, b = local(A), local(B)
    for side in (a, b):
        counts = Counter(u for _, u in side)
        assert len(set(counts.values())) == 1 and len(counts) == 4
    for flips in words(centre):
        z = bit(flips & left)
        change = prefix(shares(flips))
        assert change == sum((z ^ ((flips >> i) & 1)) << j for j, i in enumerate(centre[1:]))
        actual = Counter((w ^ flips, bit(w & left) ^ bit((w ^ flips) & left)) for w in kernel)
        rebuilt = Counter((u ^ v, z) for u, ra in a for v, rb in b if ra ^ rb == change)
        assert actual == rebuilt
        assert Counter(prefix(shares((w ^ flips) & mask(A))) for w in kernel) == {i: 32 for i in range(4)}
        assert Counter(prefix(shares((w ^ flips) & mask(B))) for w in kernel) == {i: 32 for i in range(4)}
    return 8 * len(kernel)


def physical(n, T):
    f = mem.Memory(n, T)
    c = f.circuit(noise=False)
    shift = ref(c) ^ ref(f.circuit(noise=False, input_one=True))
    C = basis(mask(g.measurements_copy()) for g in c.flow_generators()
              if g.input_copy().weight == g.output_copy().weight == 0)
    assert len(C) == c.count_determined_measurements()
    left = mask(f.obs)
    assert bit(shift & left) == 1 and len(basis(C + [left])) == len(C)
    data = list(f.final.values())
    final = mask(data)
    A = [i for i in data if f.rec_owners[i]]
    B = [i for i in data if not f.rec_owners[i]]
    # Restrict to a fixed past, mixing both sectors.
    constraints = basis((v ^ (left if bit(shift & v) else 0)) & final for v in C)
    terminal = [(x, y, mask(ch) & final) for (x, y, t), ch in zip(f.xy, f.checks) if t == T]
    terminal.sort(key=lambda t: (t[1], t[0]))
    stars = [a for x, y, a in terminal]
    assert len(basis(stars)) == len(constraints) == len(basis(stars + constraints)) == n*(n-1)
    k = n//2
    assert all(not (mask(ch) & final) for (_, _, t), ch in zip(f.xy, f.checks) if t < T)
    for owner, sign in ((A, 1), (B, -1)):
        parts = [v & mask(owner) for x, y, v in terminal if sign*(y-k) >= 0]
        assert len(basis(parts)) == len(parts) == (k+1)*(n-1)
        assert all(not v & mask(owner) for x, y, v in terminal if sign*(y-k) < 0)
    for y in range(n):
        ids = [f.final[f.data['h', i, y]] for i in range(n)]
        row = mask(ids)
        assert all(f.rec_owners[i] == (y >= k) for i in ids)
        assert bit(row & left) == 1 and not dot(C, row ^ shift)
        for i, j in enumerate(ids):
            assert bit(left & (1 << j)) == (i == 0)
            assert dot(stars, 1 << j) == mask(y*(n-1)+x-1 for x in (i, i+1) if 0 < x < n)
        for s in range(1, n+1):
            assert dot(stars, mask(ids[:s])) == ((1 << (y*(n-1)+s-1)) if s < n else 0)
        if y == k:
            centre = ids
    result = dict(n=n, T=T, conditional_dimension=len(data)-len(constraints),
                  local_rank=(k+1)*(n-1), prefixes=n*n)
    if n == 3:
        result["raw_pairs_rebuilt"] = check_fibres(stars, left, centre, A, B)
    return result


def rectangles():
    # Two pairs of row bits. Include empty rectangles.
    tests = 0
    for p in (F(1, 1000), F(1, 4), F(2, 5)):
        K = max(2, -(-p.denominator // (2*p.numerator)))
        def law(u, v, z):
            j = (u ^ v ^ (3*z)).bit_count()
            return p**j * (1-p)**(2-j) / 4
        for C, D in product(range(16), repeat=2):
            pairs = [(u, v) for u in range(4) for v in range(4) if (C>>u)&(D>>v)&1]
            P = [sum((law(u, v, z) for u, v in pairs), F(0)) for z in (0, 1)]
            lower = F(C.bit_count()*D.bit_count(), 16)**K
            for z in (0, 1):
                assert P[1-z] >= lower >= P[z]**(2*K)
                tests += 1
    return tests


def g(s, p):
    r = (p/(1-p))**s
    return (1-r)/(1+r)


def G(m, q, n, p):
    j, u = divmod(min(q, m*(n-1)), m)
    return g(1+j, p)**(m-u)*g(2+j, p)**u


def row_orbits(n, p):
    # There are n-1 detectors and n raw readout bits per row.
    full = (1 << n)-1
    mass = [p.numerator**w.bit_count() * (p.denominator-p.numerator)**(n-w.bit_count())
            for w in range(1 << n)]
    total = 0
    for links, paid in product(range(1 << (n-1)), range(1 << n)):
        S = paid | 1
        for _ in range(n):
            S |= ((links & S) << 1) | (links & (S >> 1))
        change = full ^ S
        assert S.bit_count() <= 1 + paid.bit_count() + links.bit_count()
        assert not change & (paid | 1)
        assert not (change ^ (change >> 1)) & links
        b = g(S.bit_count(), p)
        for w, a in enumerate(mass):
            other = mass[w ^ S]
            assert abs(a-other)*b.denominator <= (a+other)*b.numerator
            assert ((w ^ S) & 1) != (w & 1)
            total += 1
    return total


def all_leaves(p):
    # Give the other faults for free. Enumerate all readout errors at n=3.

    counts = 0
    for take in range(64):
        hist = Counter()
        for flips in range(512):
            parity = bit(flips & 0b001001001)
            answers = sum((((flips >> (3*j)) ^ (flips >> (3*j+1))) & 3) << (2*j)
                          for j in range(3)) & take
            hist[answers, parity] += p.numerator**flips.bit_count() * (
                p.denominator-p.numerator)**(9-flips.bit_count())
        limit = G(3, take.bit_count(), 3, p)
        for a in {v for v, z in hist}:
            x, y = hist[a, 0], hist[a, 1]
            assert F(abs(x-y), x+y) <= limit
            counts += 1
    assert counts == 3**6
    return counts


def balance(p):
    # Test all query allocations with lengths from 1 to n.
    tests = 0
    for n in (3, 5, 7):
        opt = [F(1)]
        for m in range(1, n+1):
            new = [F(0)]*(m*(n-1)+1)
            for q, score in enumerate(opt):
                for s in range(1, n+1):
                    new[q+s-1] = max(new[q+s-1], score*g(s, p))
            assert all(val == G(m, q, n, p) for q, val in enumerate(new))
            tests += len(new)
            opt = new
    return tests


def affine_cells():
    # Enumerate row spaces and right hand sides on the four differences, p=1/3.

    p = F(1, 3)
    r = p/2
    w = (p-r)/(1-2*r)
    q0 = w/(1-p)
    assert p == w+(1-2*w)*r and (1-q0)/q0 == F(5, 3)
    def span(M):
        return tuple(sorted(reduce(xor, a, 0) for a in product(*[(0, j) for j in M])))
    spaces = {span([]): []}
    for rank in range(4):
        for M in list(spaces.values()):
            if len(M) == rank:
                for j in range(1, 16):
                    if len(basis(M+[j])) == rank+1:
                        spaces.setdefault(span(M+[j]), M+[j])
    assert len(spaces) == 67
    cases = 0
    for M in spaces.values():
        hist = Counter()
        for f in range(64):
            u = 0
            for j in range(2):
                row = (f >> (3*j)) & 7
                u |= ((row >> 1) ^ ((row & 1)*3)) << (2*j)
            hist[dot(M, u), bit(f & 9)] += 2**(6-f.bit_count())
        for z in range(1 << len(M)):
            a, b = hist[z, 0], hist[z, 1]

            assert (F(min(a, b), a+b)/p)**6 * 5**(5*len(M)) >= 1
            cases += 1
    return cases


if __name__ == "__main__":
    p = F(1, 1000)
    print(json.dumps(dict(stim=stim.__version__,
        circuit=[physical(n, t) for n, t in [(3,1), (3,4), (5,2), (7,3), (9,4)]],
        rectangle_inequalities=rectangles(), mixed_translations=sum(row_orbits(n, p) for n in (3,5)),
        affine_leaves=affine_cells(), detector_leaves=all_leaves(p), balanced_products=balance(p),
        status="passed"), indent=2))

