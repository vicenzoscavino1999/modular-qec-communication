"""Local and global minima, witnesses and overlapping vote intervals."""
from collections import Counter, deque
from functools import lru_cache
from itertools import combinations
from math import prod


def bits(s):
    while s:
        e = s & -s
        yield e
        s ^= e


def grid(w, h):
    """Aristas con identidad global. Cada hoja libre tiene un extremo distinto."""
    edges = {}
    def v(x, y):
        return 1 << (w*y+x)
    def add(i, j=0):
        if j == 0:
            j = 1 << (w*h+len(edges))
        edges[1 << len(edges)] = i | j
    for y in range(h):
        add(v(0, y))
        for x in range(w-1):
            add(v(x, y), v(x+1, y))
        add(v(w-1, y))
    for x in range(w):
        add(v(x, 0))
        for y in range(h-1):
            add(v(x, y), v(x, y+1))
    return edges


def check_grid(w, h):
    edges = grid(w, h)
    allsites = (1 << (w*h))-1
    total = (1 << len(edges))-1
    stats = Counter()

    @lru_cache(None)
    def verts(chain):
        out = 0
        for e in bits(chain):
            out |= edges[e]
        return out

    @lru_cache(None)
    def components(chain, sites):
        """Solo se conecta por sitios reales, nunca por el sumidero del mínimo."""
        cc = []
        while chain:
            k = chain & -chain
            chain ^= k
            changed = k
            while changed:
                touch = verts(changed) & sites
                changed = sum(e for e in bits(chain) if edges[e] & touch)
                chain ^= changed
                k |= changed
            cc.append(k)
        return tuple(cc)

    def optima(sites, mask):
        """Enumera sin optimizador todas las cadenas por código Gray."""
        active = list(bits(mask))
        sy = word = 0
        groups = {}
        for z in range(1 << len(active)):
            if z:
                e = active[(z & -z).bit_length()-1]
                sy ^= edges[e] & sites
                word ^= e
            f = groups.get(sy)
            if not f or word.bit_count() < f[0].bit_count():
                groups[sy] = [word]
            elif word.bit_count() == f[0].bit_count():
                f.append(word)
        return groups

    def check_prices(sites, mask, fam):
        """Otra ruta. Programa dinámico de coste mínimo con un descuento unitario."""
        for e in bits(mask):
            value = {0: 0}
            for f in bits(mask):
                t = sites & edges[f]
                c = 2-int(e == f)
                prev = value.copy()
                for s, a in prev.items():
                    value[s ^ t] = min(value.get(s ^ t, 10**6), a+c)
            for sy, opts in fam.items():
                delta = 2*opts[0].bit_count()-value[sy]
                assert delta == int(any(z & e for z in opts))
                stats['descuentos'] += 1

    def choose(sites, sy, opts):
        allow = 0
        for z in opts:
            allow |= z
        # Una regla deliberadamente distinta del orden global de las aristas.
        # La elección de una pieza depende solo de ella y de su demanda.
        sizes, out = [], 0
        for k in components(allow, sites):
            sk = sy & verts(k)
            restrictions = sorted({u & k for u in opts})
            assert len({z.bit_count() for z in restrictions}) == 1
            sizes.append(len(restrictions))
            out |= restrictions[(17*k+7*sk+3) % len(restrictions)]
        assert prod(sizes) == len(opts) and out in opts
        stats['productos'] += 1
        return allow, out

    def witness(physical, sites, mask, opts_g, opts_w, seed, exits):
        """Cadena de piezas de longitud mínima, desde una arista hasta el corte."""
        pieces = set()
        for observed, active, family in ((physical, allsites, opts_g),
                                         (physical & mask, sites, opts_w)):
            for c in family:
                for p in components(observed | c, active):
                    assert 2*(p & physical).bit_count() >= p.bit_count()
                    pieces.add(p)
        # El grafo de intersección se calcula tras restituir los extremos.
        start = sorted(p for p in pieces if p & seed)
        todo, parent = deque(start), dict.fromkeys(start)
        while todo:
            p = todo.popleft()
            if p & exits:
                break
            for q in sorted(pieces):
                if q not in parent and verts(p) & verts(q):
                    parent[q] = p
                    todo.append(q)
        else:
            raise AssertionError('El desacuerdo no llega al borde artificial')
        used, whole = [], 0
        while p is not None:
            assert all(not (verts(p) & verts(other)) for other in used[:-1])
            used.append(p)
            whole |= p
            p = parent[p]
        assert len(components(whole, allsites)) == 1
        assert whole & seed and whole & exits
        faults = (physical & whole).bit_count()
        clean_occ = sum((f & ~physical).bit_count() for f in used)
        fault_occ = sum((f & physical).bit_count() for f in used)
        assert whole.bit_count()-faults <= clean_occ <= fault_occ <= 2*faults
        assert 3*faults >= whole.bit_count()
        if 3*faults == whole.bit_count():
            stats['un_tercio'] += 1
        stats['testigos'] += 1
        stats['max_piezas'] = max(stats['max_piezas'], len(used))
        if len(used) > 1:
            stats['varias_piezas'] += 1

    whole_families = optima(allsites, total)
    check_prices(allsites, total, whole_families)
    ref = {s: choose(allsites, s, f) for s, f in whole_families.items()}
    for x, u in combinations(range(w+1), 2):
        for y, v in combinations(range(h+1), 2):
            win = sum(1 << (w*r+c) for r in range(y, v) for c in range(x, u))
            if win == allsites:
                continue
            stats['ventanas'] += 1
            mask = sum(e for e in edges if edges[e] & win)
            cuts = sum(e for e in bits(mask) if edges[e] & (allsites ^ win))
            part = optima(win, mask)
            check_prices(win, mask, part)
            loc = {s: choose(win, s, f) for s, f in part.items()}
            for s, gf in whole_families.items():
                t = s & win
                wf = part[t]
                ag, cg = ref[s]
                aw, cw = loc[t]
                stats['comparaciones'] += 1
                bad = ((cg & mask) ^ cw)
                # Control negativo. Romper empates en direcciones opuestas.
                naive = (min(gf) & mask) ^ max(wf)
                for k in components((ag & mask) | aw, win):
                    if not k & cuts:
                        assert (ag & k) == (aw & k)
                        assert {c & k for c in gf} == {c & k for c in wf}
                        assert not bad & k
                        stats['interiores'] += 1
                        if naive & k:
                            stats['incoherencias_ingenuas'] += 1
                    elif bad & k:
                        stats['abiertas'] += 1
                        for edge in bits(k & bad & ~cuts):
                            # Una cadena física mínima y su modificación por una
                            # cadena horizontal de frontera nula para la misma demanda.
                            row = (1 << (w+1))-1
                            for physical in (min(gf), min(gf) ^ row):
                                witness(physical, win, mask, gf, wf, edge, k & cuts)
    assert stats['incoherencias_ingenuas'] and stats['varias_piezas']
    assert stats['comparaciones'] == stats['ventanas'] * (1 << (w*h))
    print(f'Face {w} x {h} with {len(edges)} edges', dict(stats))
    components.cache_clear()
    verts.cache_clear()
    return stats


def check_projection():
    """Recubrimiento irredundante y extracción por paridad, con extremos cerrados."""
    # [x,y] ocupa todos los puntos de la malla de paso 1/2, incluidos los extremos.
    # Los puntos medios de segmentos unitarios dan la longitud continua exacta.
    def encode(x, y):
        return x, y, ((1 << (2*(y-x)+1))-1) << (2*x)

    def insert(family, interval):
        # Por orden de inicio creciente, solo hay que vigilar los últimos miembros.
        x, y, _ = interval
        if family and family[-1][1] >= y:
            return family
        while len(family) >= 2 and x <= family[-2][1]:
            family = family[:-1]  # el último queda cubierto por sus dos vecinos
        return family + (interval,)

    def verify(family, union, midpoints):
        classes = [0, 0]
        for j, (_, _, mask) in enumerate(family):
            assert not (classes[j % 2] & mask)  # se excluyen incluso extremos comunes
            classes[j % 2] |= mask
        assert classes[0] | classes[1] == union
        length = (union & midpoints).bit_count()
        best = max((c & midpoints).bit_count() for c in classes)
        assert 2*best >= length
        return length, best

    # El intervalo central, más largo, toca los otros dos y por sí solo pierde
    # más de la mitad. La extracción alternada conserva ambos extremos.
    example = (encode(0,4), encode(3,8), encode(7,11))
    length, best = verify(example, (1 << 23)-1, sum(1 << (2*i+1) for i in range(11)))
    assert (length, best) == (11, 8) and 2*(8-3) < length

    intervals = [encode(x, y) for x in range(6) for y in range(5, x-1, -1)]
    midpoints = sum(1 << (2*i+1) for i in range(5))
    total = tight = 0

    def walk(i, union, family):
        nonlocal total, tight
        if i == len(intervals):
            length, best = verify(family, union, midpoints)
            total += 1
            tight += int(length > 0 and 2*best == length)
            return
        walk(i+1, union, family)
        current = intervals[i]
        walk(i+1, union | current[2], insert(family, current))

    walk(0, 0, ())
    assert total == 1 << 21 and tight == 7008
    print('Interval families', total, 'positive-length equalities', tight)


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Run without -O.')
    t = check_grid(4, 2) + check_grid(3, 3)
    assert t['ventanas'] == 64 and t['comparaciones'] == 25344
    assert t['descuentos'] == 23966 and t['interiores'] == 2647
    assert t['incoherencias_ingenuas'] == 285 and t['testigos'] == 28592
    assert t['varias_piezas'] == 3811 and t['un_tercio'] == 742
    check_projection()
    print('PASS finite window checks')
