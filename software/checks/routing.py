"""Tie resolution, reverse routing, line votes and gate budgets."""
from functools import lru_cache
from itertools import combinations, permutations, product


def determinant_check():
    # F_2[x]. Posición del bit = exponente. Determinante por Leibniz en K4.
    edges = list(combinations(range(4), 2))
    pm = ((0, 5), (1, 4), (2, 3))
    der = [tuple(edges.index(tuple(sorted((i, j)))) for i, j in enumerate(p))
           for p in permutations(range(4)) if all(i != j for i, j in enumerate(p))]
    assert len(der) == 9
    isolated = ambiguous = cancelled = 0
    for cost in product(range(1, 5), repeat=6):
        totals = [cost[a]+cost[b] for a,b in pm]
        poly = 0
        for p in der:
            poly ^= 1 << sum(cost[a] for a in p)
        assert poly == (1 << (2*totals[0])) ^ (1 << (2*totals[1])) ^ (1 << (2*totals[2]))
        unique = totals.count(min(totals)) == 1
        if not unique:
            ambiguous += 1
            if not (poly >> (2*min(totals))) & 1:
                cancelled += 1
            continue
        isolated += 1
        low = (poly & -poly).bit_length()-1
        assert low == 2*min(totals)
        result = []
        for t, (a,b) in enumerate(edges):
            # El menor sobre los otros dos vértices tiene un solo monomio.
            rest = edges.index(tuple(i for i in range(4) if i not in (a,b)))
            if 2*cost[t]+2*cost[rest] == low:
                result.append(t)
        assert tuple(result) == pm[totals.index(min(totals))]
    assert (isolated, ambiguous, cancelled) == (3108, 988, 852)
    print('K4. Unique, tie, cancelled minimum', isolated, ambiguous, cancelled)


def routing():
    # Red pequeña de prueba. Los empates se mueven deliberadamente.
    # Dos selectores por intercambio usan copias de los mismos dos datos.
    n = 8
    good = wrong_dir = 0
    for mask in range(1 << n):
        req = [(mask >> i) & 1 for i in range(n)]
        order = list(range(n))
        log = []
        for j in range(n):
            for a in range(j % 2, n-1, 2):
                b = a+1
                flip = req[order[a]] <= req[order[b]]
                log.append((a, b, flip))
                if flip:
                    order[a], order[b] = order[b], order[a]
        assert [req[i] for i in order] == sorted(req, reverse=True)
        for z in range(1 << n):
            y = [(z >> i) & 1 for i in range(n)]
            adj = y.copy()
            for a,b,flip in reversed(log):
                # El selector de a envía su adjunto por un puerto.
                # El de b lo hace por el otro. Se suman en los puntos de copia.
                u,v = adj[a], adj[b]
                adj[a] = (u & (not flip)) ^ (v & flip)
                adj[b] = (u & flip) ^ (v & (not flip))
            assert [adj[j] for j in order] == y
            if [y[j] for j in order] != adj:
                wrong_dir += 1
            good += 1
    assert good == 65536 and wrong_dir == 56160
    print('Exact returns and failures from repeating forward routing', good, wrong_dir)


def intervals():
    pairs = [(a,b) for b in range(1, 6) for a in range(b)]
    @lru_cache(None)
    def best(s):
        if s == 0:
            return 0
        i = s.bit_length()-1
        left = s ^ (1 << i)
        a,b = pairs[i]
        disjoint = sum((1 << j) for j in range(i)
                       if pairs[j][1] < a and left & (1 << j))
        return max(best(left), b-a+best(disjoint))
    tight = 0
    for mask in range(1 << len(pairs)):
        cover = 0
        for j,(a,b) in enumerate(pairs):
            if mask & (1 << j):
                cover |= (1 << b)-(1 << a)
        assert cover.bit_count() <= 2*best(mask)
        tight += int(bool(mask) and cover.bit_count() == 2*best(mask))
    assert tight == 31
    print('Families and nonempty equalities in the double bound', 1 << len(pairs), tight)


def line():
    # Sitios 1..w, aristas 0..w. Los votos se anclan a izquierda.
    R = 3
    w = 64*R+1
    votes = tuple(range(R, w, R))
    def estimate(s, j, local):
        lo = max(1, j-R+1-8*R) if local else 1
        hi = min(w, j+8*R) if local else w
        x = [0]
        for i in range(lo, hi+1):
            x.append(x[-1] ^ ((s >> (i-1)) & 1))
        flipped = int(2*sum(x) > len(x))  # empate a favor de la salida izq. cero
        return x[j-lo+1] ^ flipped
    histories = [0,(1<<w)-1, sum(1<<j for j in range(0,w,2)),
                 sum(1<<j for j in range(1,w,3))]
    comparisons = peak = 0
    for s in histories:
        original = {j:estimate(s,j,True) for j in votes}
        for p in range(1, w+1):
            a = s ^ (1 << (p-1))
            dif = [j for j in votes if estimate(a,j,True) != original[j]]
            assert all(abs(p-j) <= 9*R for j in dif)
            peak = max(peak,len(dif))
            comparisons += len(votes)
    # Controles negativos. El prefijo original no cambia con un contacto.
    forced = sum(estimate(1,j,True) ^ 1 for j in votes)
    far = sum(estimate(1 << (w//2-1), j, False) for j in votes)
    assert (comparisons, peak, forced, far) == (49408, 13, 64, 31)
    print('Line. Comparisons, local maximum, wrong prefix and global minimum',
          comparisons, peak, forced, far)


def sizes():
    count = 0
    for a0 in (6, 17, 100):
        b = a0+8
        for t in (4096, 8192, 16384):
            for n in ((1 << t)-1, (1 << t)+1):
                r = (n-1).bit_length()
                h = r*r
                m = ((n+r-1)//r)**2
                s = (n*n+r**(2*b)-1)//r**(2*b)
                l = s//576
                assert l>n and s<m and m.bit_length()<=h<=m
                assert m*h<=4*n*n and m*r<=4*n*n
                assert s*r**a0*r**6 < n*n and n*r**(a0-1)*r**6 < n*n
                # e M/(l R^k) <= 13824 R^-4
                assert 3*m*r**4 <= 13824*l*r**(2*b+2)
                assert n**8 <= 1 << (8*r)
                count += 1
    print('Rounding and budgets', count)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O.')
    determinant_check()
    routing()
    intervals()
    line()
    sizes()
