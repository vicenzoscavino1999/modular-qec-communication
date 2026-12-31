"""Exact witnesses for the selective exponent and the parallel-band readout."""
from fractions import Fraction as Q
from itertools import accumulate
from math import factorial
from operator import xor


def exp_bounds(x, degree=40):
    """Taylor partial sum and geometric bound on the positive remainder."""
    assert 0 < x < degree + 2
    lower = sum(x**k / factorial(k) for k in range(degree + 1))
    first = x**(degree + 1) / factorial(degree + 1)
    return lower, lower + first / (1 - x / (degree + 2))


def exponent_witness():
    p, a, h = Q(1, 1000), Q(12), Q(26, 3)
    v = Q(869, 1000)
    a2 = (1 - p) / (p * a)
    z = (1 - p) / a + p * a
    assert z == (1 - p) / a2 + p * a2 == Q(381, 4000)
    assert z < Q(1, 3) and 1 - (2 + h + 1 / h) * z + 3*z*z > 0
    assert h**v.denominator > a**v.numerator
    assert h**v.denominator * a2**v.numerator > 404**v.denominator
    assert exp_bounds(Q(6))[1] < 404
    # H2(11/100) < 1/2 and ln(999) < 6.91.
    assert 100**100 < 2**50 * 11**11 * 89**89
    assert exp_bounds(Q(691, 100))[0] > 999
    cap = Q(78, 100) * Q(691, 100)
    assert (1 - 2*p)*cap < Q(538, 100) and cap < Q(539, 100)
    print("Rational certificate: E_joint > 6, E_forward < 5.38, E_interactive < 5.39")


def patch(n):
    # Each rough terminal has its own vertex. Edge list stores coordinates (x,y).
    horiz = [((x, y), (x + 1, y)) for y in range(n) for x in range(n)]
    vert = [((x, y), (x, y + 1)) for y in range(n-1) for x in range(1, n)]
    edges = horiz + vert
    checks = {(x, y): 0 for y in range(n) for x in range(1, n)}
    graph = {}
    for i, (u, v) in enumerate(edges):
        bit = 1 << i
        for s, t in [(u, v), (v, u)]:
            graph.setdefault(s, []).append((t, bit))
            if s in checks:
                checks[s] |= bit
    return edges, checks, graph


def paths_across(n, graph):
    def visit(vertex, seen, word):
        for neighbour, bit in graph[vertex]:
            if neighbour in seen or neighbour[0] == 0:
                continue
            if neighbour[0] == n:
                yield word | bit
            else:
                yield from visit(neighbour, seen | {neighbour}, word | bit)
    return [word for y in range(n) for word in visit((0, y), {(0, y)}, 0)]


def finite_joint():
    n = 3
    edges, checks, graph = patch(n)
    paths = paths_across(n, graph)
    left = sum(1 << (y*n) for y in range(n))
    decisions = {}
    records = []
    for fault in range(1 << len(edges)):
        syndrome = tuple((m & fault).bit_count() % 2 for m in checks.values())
        label = (left & fault).bit_count() % 2
        margin = min(path.bit_count()-2*(path & fault).bit_count() for path in paths)
        if 1000*margin >= 869*n:
            assert decisions.setdefault(syndrome, label) == label
        records.append((fault, syndrome, label, margin))
    accept = errors = 0
    for fault, syndrome, label, margin in records:
        if syndrome not in decisions:
            assert 1000*margin < 869*n
            continue
        mass = 999**(len(edges)-fault.bit_count())
        accept += mass
        if decisions[syndrome] != label:
            assert 1000*margin <= -869*n
            errors += mass
    assert 0 < errors < accept < 1000**len(edges)
    print(f"n=3: {len(records)} chains, {len(paths)} paths, {len(decisions)} accepted syndromes")
    print("Exact coverage:", Q(accept, 1000**len(edges)), "selective risk:", Q(errors, accept))


def verify_bands(n, k):
    edges, checks, _ = patch(n)
    # Row numbering here is zero-based.
    seams = [y for j in range(k) for y in (4*j+1, 4*j+3)]
    inside = {4*j+2 for j in range(k)}
    left = sum(1 << (n*y) for y in range(n))
    unknown = sum(((1 << n)-1) << (n*y) for y in seams)
    dim = len(edges) + len(seams)*(n-1)
    assert n >= 4*k+1 and len(seams) == 2*k
    for i in range(-1, dim):
        state = 0 if i == -1 else 1 << i
        faults, masks = state % (1 << len(edges)), state >> len(edges)
        outside = faults & ~unknown

        def synd(f):
            return {v:(m & f).bit_count() % 2 for v, m in checks.items()}

        observed, offsets = synd(faults), synd(outside)
        packet = [bit for (_, y), bit in observed.items() if y in inside]
        rebuilt = {c:b for c,b in observed.items() if c[1] not in inside and c[1] not in seams}
        rebuilt.update(zip([c for c in observed if c[1] in inside],packet))
        label = (left & outside).bit_count() % 2
        for j, y in enumerate(seams):
            c = [(x, y) for x in range(1, n)]
            a = [(masks >> (j*(n-1)+i)) & 1 for i in range(n-1)]
            b = [bit ^ observed[coord] for bit,coord in zip(a,c)]
            packet.extend(a)
            rebuilt.update({coord:aa ^ bb for coord,aa,bb in zip(c,a,b)})
            u = list(accumulate(a, xor))
            v = list(accumulate([bb ^ offsets[coord] for coord,bb in zip(c,b)], xor))
            z = (faults >> (n*y)) & 1
            label ^= z
            tail = [(faults >> (n*y+x)) & 1 for x in range(1,n)]
            assert v == [aa ^ z ^ noise for aa,noise in zip(u,tail)]
            assert a == [prev ^ now for prev,now in zip([0]+u,u)]
            assert b == [prev ^ now ^ offsets[coord] for prev,now,coord in zip([0]+v,v,c)]
        for c in checks:
            if c[1] not in seams:
                assert observed[c] == offsets[c]
        assert rebuilt == observed and label == (faults & left).bit_count() % 2
        assert len(packet) == 3*k*(n-1)
    print(f"n={n}, k={k}: affine maps verified on zero and {dim} binary basis inputs; {3*k*(n-1)} bits")


if __name__ == "__main__":
    exponent_witness()
    finite_joint()
    for n, k in [(5,1), (9,2), (13,3)]:
        verify_bands(n,k)

