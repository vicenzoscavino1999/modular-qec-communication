"""One-sided strip at the communication width. Run python -B check_strips.py.
The default recomputes the path tables. --quick checks all local circuit
templates and the implications of the displayed coefficient bounds only.
The script writes no files and uses no experimental samples.
"""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction as Q
import hashlib
import itertools
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
if not __debug__:
    raise RuntimeError("Run with assertions enabled")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bell_endpoints"))
import check_ends as e
assert hashlib.sha256(Path(e.__file__).read_bytes()).hexdigest() == (
    "3996e4400e348300c16a8d5127af858a6440c4f0c6bca6d2f4b61f1bdb20d5e9")
c = e.c
GAMMA = Q(61, 53)
V = Q(21, 10)
TARGET = Q(1, 100)


def free_columns(strip):
    """Check the actual retained fault id even when a free edge is parallel
    to an exit through the other free boundary of the same half."""
    used = set()
    for side, match in strip.local.items():
        real = set(match.vertices)
        first = {}
        for i, edge in enumerate(match.edges):
            internal = real.intersection(edge)
            if len(internal) == 1:
                first.setdefault(next(iter(internal)), i)
        virtual = match.decoder.boundary
        seen = set()
        for a, b, data in match.decoder.edges():
            if a not in virtual and b not in virtual:
                continue
            u = match.vertices[b if a in virtual else a]
            assert u not in seen and data["fault_ids"] == {first[u]}
            used.add(match.edges[first[u]])
            seen.add(u)
        assert seen == set(first)
        if side:
            for u, i in first.items():
                w = next(iter(set(match.edges[i]) - {u}))
                if w[1] == strip.k and 0 < w[0] < strip.L:
                    if side == 1:
                        assert (w[0], w[2]) == (u[0], u[2])
                    elif u[2] == strip.times - 1:
                        assert (w[0], w[2]) == (u[0], u[2] - 1)
                    else:
                        assert (w[0], w[2]) == (u[0] - 1, u[2])
    return used


def templates():
    # Keep the three edges distinct all the way up to the final sum.
    peaks = defaultdict(lambda: [0, 0])
    total = cuts = 0
    for n, T in itertools.product(range(3, 18, 2), range(1, 6)):
        m = c.Memory(n, T)
        resp = m.responses(m.rec_masks)
        weights = defaultdict(Counter)
        links = defaultdict(set)
        for j, (op, r) in enumerate(zip(m.ops, resp)):
            counts = Counter(c.effect(r, tag) for tag in c.paulis(op))
            unit, rem = divmod(15, sum(counts.values()))
            assert rem == 0
            for word, mult in counts.items():
                if word:
                    weights[word][op.noise == "link"] += mult * unit
                    if op.noise == "link":
                        links[word].add(j)
        edges = {c.endpoints(m, w): w for w in weights}
        assert len(edges) == len(weights)
        c.check_crossing_geometry(m, edges, weights)
        by_start = defaultdict(list)
        for (u, v), w in edges.items():
            if 0 < u[0] < v[0] < n:
                assert v[0] == u[0] + 1
                by_start[u].append((v, w))
        for L in range(2, n):
            strip = c.Strip(m, edges, L)
            used = free_columns(strip)
            cuts += 1
            k = n // 2
            assert len(strip.ports) == (L - 1) * (T + 1)
            for side in (-1, 1):
                assert len(strip.local[side].vertices) == k * (L - 1) * (T + 1)
            for y, t in itertools.product(range(n), range(T + 1)):
                u = (L - 1, y, t)
                out = by_start[u]
                shifts = {(v[1]-y, v[2]-t) for v, w in out}
                assert (0, 0) in shifts and shifts <= {(0, 0), (0, 1), (-1, 0)}
                assert len(shifts) == len(out)
                assert all((u, v) in strip.edges for v, _ in out)
                assert sum((u, v) in used for v, _ in out) <= 1
                if y == k:
                    assert all((u, v) not in used for v, _ in out if v[1] != k)
                bulk = sum(weights[w][False] for _, w in out)
                bell = sum(weights[w][True] for _, w in out)
                sites = set().union(*(links[w] for _, w in out))
                assert bulk <= (76 if y == k else 61)
                assert bell <= (8 if y == k else 0) and len(sites) <= int(y == k)
                slot = peaks[y == k, "first" if t == 0 else "final" if t == T else "middle"]
                slot[0] = max(slot[0], bulk)
                slot[1] = max(slot[1], bell)
                total += 1
    assert (cuts, total) == (320, 16160)
    assert [peaks[False, t] for t in ("first", "middle", "final")] == [[61,0],[50,0],[19,0]]
    assert [peaks[True, t] for t in ("first", "middle", "final")] == [[76,8],[65,8],[19,0]]
    assert Q(76, 68) <= GAMMA and 1 <= GAMMA
    print("40 circuits,", cuts, "cuts,", total, "outgoing groups. Bulk and Bell units:")
    for key in sorted(peaks):
        print("seam" if key[0] else "half", key[1], peaks[key])


# Upper roundings of the port coefficients in millionths.
CAPS = {L: Q(a, 10**6) for L, a in zip(range(29, 50, 2),
        [81545, 83694, 85665, 87493, 89358, 90975, 92420, 93820, 95176, 96490, 97813], strict=True)}

S = Q(61, 50)
BIG = Q(31, 25)


def time_check(L):
    # The classes min(6,T-t), min(2,t) stabilize at T=8.
    cells = {(6, 0), (6, 1)} | {(i, 2) for i in range(7)}
    for T in (8, 9, L, 31, 65, 127, 257, 501, 1099):
        assert {(min(6, T-t), min(2, t)) for t in range(T+1)} == cells
    # For unit jumps the dummy upper limit L in e.finite is inactive.
    # Each tested displacement is a run (radius 8) plus at most one unit step.
    assert L >= 9


def full_counts():
    blocks, ends, short, mid = e.b.build()
    terms = {j: {side: c.labelled_blocks(j, side) for side in (-1, 1)} for j in range(1, 6)}
    terms[6] = ends
    return blocks, terms, short, mid


def verify_paths(data):
    # Reuse the upstream tables, with exact checks of the infinite series.
    e.uniform(*data)
    for L, cap in CAPS.items():
        # The routine returns a rational total with the no-port term included.
        # Remove it exactly, then charge the actual n and T separately below.
        total = e.finite(*data, L, S, v=V, R=8, H=6, mem=2, mod=12)
        assert isinstance(total, Q)
        a = (total / (L+1) - 86 * L * (S*V)**(-L)) * S**L
        assert 0 < a <= cap, (L, e.show(a), cap)
    print("All finite port coefficients and the uniform tail passed.", flush=True)


def risk(n, T, L):
    assert n % 2 and 8 <= T and L < n and L % 2
    if L in CAPS:
        a, s = CAPS[L], S
    else:
        assert L >= 77
        a, s = Q(101), BIG
    return (T+1) * (GAMMA * a * s**(-L) + 86 * n * (s*V)**(-L))


def resources(n, T, L):
    contacts = (L-1) * (T+1)
    return contacts+1, ((n+1)//2) * contacts


def rule(n):
    """A sufficient width independent of the duration for 8 <= T <= n."""
    assert n % 2 and n >= 31
    if n < 1099:
        return next(L for L in CAPS if L < n and risk(n, n, L) < TARGET)
    L, base = 77, Q(1100)
    while n+1 > base:
        base *= BIG**2
        L += 2
    return L


def implications():
    for L in CAPS:
        time_check(L)
    # All n>=1099: write L=77+2j. For n+1 <= 1100*BIG^(2j) the first
    # term is bounded by its j=0 cap and the second contracts.
    assert BIG * V > BIG**2
    ceiling = 1100 * GAMMA * 101 * BIG**(-77) + 86 * 1100**2 * (BIG*V)**(-77)
    assert ceiling < TARGET
    print("Uniform tail upper bound", e.show(ceiling))
    # For j>=1, n-1 > 1100*BIG^(2j-2)-2 >= (76+2j)*125/11 by induction.
    assert 1098*11 >= 78*125 and 1100*(BIG**2-1)*11 > 2*125
    fractions = {31:Q(14,15), 65:Q(1,2), 127:Q(2,7), 257:Q(5,32), 501:Q(11,125)}
    selected = defaultdict(list)
    for n in range(31,1099,2):
        L = rule(n)
        assert L < n and risk(n, n, L) < TARGET
        assert all(L-1 <= f*(n-1) for start, f in fractions.items() if n >= start)
        selected[L].append(n)
    assert set(selected) == set(CAPS)
    print("Width, first and last odd n, worst upper bound for T=n")
    for L, group in selected.items():
        assert group == list(range(group[0],group[-1]+1,2))
        print(L, group[0], group[-1], e.show(risk(group[-1],group[-1],L)))
    print("n=T  L   bits(full/strip)  reads per module(full/strip)   R upper   last T<1%")
    for n, L in [(31,29), (65,33), (127,37), (257,41), (501,45)]:
        assert rule(n) == L
        r = risk(n,n,L)
        end = math.ceil(TARGET * (n+1) / r) - 2
        assert risk(n,end,L) < TARGET <= risk(n,end+1,L)
        bits, reads = resources(n,n,L)
        total, inputs = resources(n,n,n)
        assert total == n*n and Q(bits-1,total-1) == Q(reads,inputs) == Q(L-1,n-1)
        print(n,L,total,bits,inputs,reads,e.show(r),end,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="omit path enumeration")
    quick = parser.parse_args().quick
    templates()
    implications()
    if quick:
        print("PASS quick. Assumes the printed path coefficients.")
        return
    print("Rebuilding the physical path tables from scratch.", flush=True)
    verify_paths(full_counts())
    print("PASS full. The strip rule covers all odd n>=31, 8<=T<=n.")


if __name__ == "__main__":
    main()
