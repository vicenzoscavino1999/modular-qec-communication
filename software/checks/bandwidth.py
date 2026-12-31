"""Decision time, communication and the transfer of a local calculation."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations, product
from math import factorial, prod


def par(x, y):
    return (x & y).bit_count() & 1


def malla():
    # Verticales primero. Horizontales ordenadas por columna, no por fila.
    def v(x, y):
        return 1 << (2*(x-1)+y) if x in (1, 2) else 0

    def f(x, y):
        return 1 << (4+3*x+y)

    caras = [f(x, y) ^ f(x, y+1) ^ v(x, y) ^ v(x+1, y)
             for y in range(2) for x in range(3)]
    filas = [sum(f(x, y) for x in range(3)) for y in range(3)]
    izq = sum(f(0, y) for y in range(3))
    alto = filas[1] | filas[2] | v(1, 1) | v(2, 1)
    bajo = filas[0] | v(1, 0) | v(2, 0)
    checks = [f(x-1, y) | f(x, y) | (v(x, y-1) if y else 0)
              | (v(x, y) if y < 2 else 0) for y in range(3) for x in range(1, 3)]
    base = caras + [filas[1]]
    ideal = [0]
    for c in base:
        ideal += [w ^ c for w in ideal]
    assert len(set(ideal)) == 128 and alto ^ bajo == 8191
    assert all(par(w, c) == 0 for w in ideal for c in checks)
    assert all((w ^ r) in set(ideal) for r in filas for w in ideal)
    # Verificar las dos fibras locales y la máscara de prefijos.
    datos = set()
    for e in range(8):
        err = sum(f(x, 1) for x in range(3) if e >> x & 1)
        segun_uv = defaultdict(set)
        for w in ideal:
            obs = w ^ err
            def pref(word):
                a, b = [par(word, c) for c in checks[2:4]]
                return a | ((a ^ b) << 1)
            u, b = pref(obs & alto), pref(obs & bajo)
            assert u ^ b == ((3 if e & 1 else 0) ^ (e >> 1))
            assert par(obs, izq) ^ par(w, izq) == e & 1
            segun_uv[u, b].add((obs & alto, obs & bajo))
            datos.add((e, w))
        assert len(segun_uv) == 4
        for pares in segun_uv.values():
            X, Y = (set(z) for z in zip(*pares))
            assert len(X) == 16 and len(Y) == 2 and pares == set(product(X, Y))
    print("Central row at n=3, histories", len(datos), "and 16 x 2 Cartesian fibres.")
    lecturas = set(1 << i for i in range(13))
    lecturas.update(checks)
    lecturas.update(c & lado for c in checks[2:4] for lado in (alto, bajo))
    return base, filas, izq, sorted(lecturas)


def invertir(espectro):
    paso = 1
    while paso < len(espectro):
        for i in range(0, len(espectro), 2*paso):
            for j in range(i, i+paso):
                a, b = espectro[j], espectro[j+paso]
                espectro[j], espectro[j+paso] = a+b, a-b
        paso *= 2


def conos():
    # Coeficientes de Walsh de las observaciones y el marco con p=1/1000.
    base, filas, izq, entradas = malla()
    def coef(x):
        return 998**x.bit_count() * 1000**(13-x.bit_count())
    tabla = [(0, 0) if any(par(mask, z) for z in base)
             else (coef(mask), coef(mask ^ izq)) for mask in range(8192)]
    soportes = fibras = igualdades = 0
    for k in range(5):
        for sondeos in combinations(entradas, k):
            observaciones = [0]
            utilizados = 0
            for e in sondeos:
                utilizados |= e
                observaciones += [s ^ e for s in observaciones]
            p0 = [tabla[t][0] for t in observaciones]
            p1 = [tabla[t][1] for t in observaciones]
            invertir(p0)
            invertir(p1)
            assert sum(p0) == 2**k * 1000**13
            s = [(r & (utilizados | izq)).bit_count() for r in filas]
            assert sum(s) <= 3 + 2*k
            num = prod(999**i-1 for i in s)
            den = prod(999**i+1 for i in s)
            soportes += 1
            for z, sesgo in zip(p0, p1):
                assert 0 <= abs(sesgo)*den <= z*num
                if z:
                    fibras += 1
                    igualdades += abs(sesgo)*den == z*num
                    assert z+abs(sesgo) <= (z-abs(sesgo))*999**min(s)
    assert (soportes, fibras, igualdades) == (7547, 106939, 939)
    print("Walsh inputs, supports, positive-mass fibres and equalities",
          len(entradas), soportes, fibras, igualdades)


def rectangulos():
    # Con d=3, dos bits de prefijos por parte. Recorremos todos los rectángulos.
    total = 0
    for D in (4, 1000):  # p=1/D
        K = max(2, (D+1)//2)
        h = 2*K
        P = [[[ (D-1)**(2-(u ^ v ^ (3*z)).bit_count()) for v in range(4)]
              for u in range(4)] for z in range(2)]
        for I, J in product(range(16), repeat=2):
            a = [sum(t[u][v] for u, v in product(range(4),repeat=2)
                     if I>>u & 1 and J>>v & 1) for t in P]
            for z in range(2):
                assert a[z] * (16**K) >= (4*D**2) * (I.bit_count()*J.bit_count())**K
                assert a[1-z]*(4*D**2)**(h-1) >= a[z]**h
                total += 1
    assert total == 1024
    print("Directed rectangles at two rates", total)


def interaccion():
    # Los puntos (acierto, fallo) se miden sobre denominador 4*D**3.
    # Poda únicamente si otro punto domina a la vez en los dos objetivos.
    D = 4
    def poda(S):
        record = 10**10
        keep = []
        for c, e in sorted(set(S), key=lambda t: (-t[0], t[1])):
            if e < record:
                keep.append((c, e))
                record = e
        return tuple(keep)

    def unir(P, Q):
        return poda((c+d, e+f) for c, e in P for d, f in Q)

    @lru_cache(None)
    def arbol(X, Y, b):
        S = ((0, 0),)
        for v in Y:
            a = [sum((D-1)**(3-z-(u ^ v ^ (z*3)).bit_count()) for u in X)
                 for z in range(2)]
            S = unir(S, [(0, 0), tuple(a), tuple(reversed(a))])
        if b:
            for lado in (0, 1):
                Z = (X, Y)[lado]
                for k in range(len(Z)-1):
                    for grupo in combinations(Z[1:], k):
                        izq = (Z[0],) + grupo
                        der = tuple(u for u in Z if u not in izq)
                        def hijo(T):
                            return arbol(T, Y, b-1) if not lado else arbol(X, T, b-1)
                        S = poda(S + unir(hijo(izq), hijo(der)))
        return S
    todo = tuple(range(4))
    n = 0
    for b in range(5):
        S = arbol(todo, todo, b)
        for g, e in S:
            assert e*(D-1)*(4*D**3 * 2**b)**3 >= g**4
            n += 1
    assert arbol.cache_info().currsize == 705 and n == 71
    print("Binary trees for 0 to 4 bits, subproblems and extreme points",
          arbol.cache_info().currsize, n)


def bases(n, rmax=None):
    # Una base reducida por cada subespacio, con pivotes de menor a mayor índice.
    for r in range(n+1 if rmax is None else rmax+1):
        for P in combinations(range(n), r):
            libres = [(i, j) for i, p in enumerate(P) for j in range(p+1, n) if j not in P]
            for bits in range(1 << len(libres)):
                v = [1 << p for p in P]
                for e, (i, j) in enumerate(libres):
                    if bits >> e & 1:
                        v[i] |= 1 << j
                yield v


def marcar():
    # Ensayo algebraico por núcleo. Se comprueba cada subconjunto marcado
    # para todas las matrices reducidas de 4 y 6 columnas.
    casos = cambios = promedios = 0
    for k in (4, 6):
        todo = (1 << k)-1
        grupos = [((1 << (k//2))-1) << (i*(k//2)) for i in (0,1)]
        for F in bases(k):
            E = [x for x in range(1 << k) if all(not par(x,v) for v in F)]
            assert len(E) == 2**(k-len(F))
            cuenta = []
            for M in range(1 << k):
                P = {x & (todo ^ M) for x in E}
                J = sum(1 << i for i in range(k) if not (M >> i & 1) and (1 << i) not in P)
                esenciales = M
                for dep in E:
                    if dep & M == dep:
                        esenciales &= ~dep
                assert esenciales.bit_count() <= len(F)
                cuenta.append(J.bit_count())
                for grupo in grupos:
                    # Cambio admisible en U. Los N sin marca que varían
                    # son exactamente las columnas de J en el grupo.
                    assert (grupo & ~(M | J)) in P
                    cambios += 1
                casos += 1
            if k == 4:
                # p=1/3. P(marca|N=0)=3/8, P(marca|N=1)=6/8.
                for N in range(1 << k):
                    pesos = [prod((3 if ((N >> i) & 1) == 0 else 6) if M>>i&1
                                  else (5 if N>>i&1 == 0 else 2) for i in range(k))
                             for M in range(1 << k)]
                    assert sum(pesos) == 8**k
                    assert 3*sum(x*w for x,w in zip(cuenta,pesos)) <= 5*len(F)*8**k
                    promedios += 1
    assert (casos, cambios, promedios) == (181872, 363744, 1072)
    print("Marks, matrix-mask pairs, flips and conditional means",
          casos, cambios, promedios)


def fibras_afines():
    # Modelo de dos pivotes independientes a p=1/3. Para 8 columnas se
    # incluyen sólo rangos hasta 2. Las matrices no dependen de las marcas.
    matrices = celdas = 0
    for k in (4, 6, 8):
        l = k//2
        dist = [[0,0] for _ in range(1 << k)]
        for H in range(4):
            flip = ((H & 1) + (H >> 1 << l)) * ((1 << l)-1)
            for N in range(1 << k):
                dist[N ^ flip][H.bit_count() & 1] += 2**(k+2-H.bit_count()-N.bit_count())
        assert sum(a+b for a,b in dist) == 3**(k+2)
        for F in bases(k, 2 if k == 8 else None):
            s = [[0, 0] for _ in range(1 << len(F))]
            for u, (a,b) in enumerate(dist):
                y = 0
                for v in F:
                    y = (y << 1) | par(u,v)
                s[y][0] += a
                s[y][1] += b
            # gamma=ln 2, L=ln 5, (1-q)/q=5/3, m=2. Potencia 6.
            for a,b in s:
                assert min(a,b) > 0 and max(a,b)**6 <= (2*min(a,b))**6*5**(5*len(F))
                celdas += 1
            matrices += 1
    assert (matrices, celdas) == (13943, 70385)
    print("Affine fibres, matrices and integer comparisons", matrices, celdas)


def traslado():
    # Tres puertas de dos entradas en A con un estado previo de tres bits.
    # Cada puerta recorre las 16 tablas. Se incluyen salidas directas
    # desde el estado y desde los datos. Comparamos los paquetes completos.
    def puerta(f, u, v):
        return (f >> (2*u+v)) & 1

    @lru_cache(None)
    def enlace(carga, W):
        salida = [None]*len(carga)
        t = 0
        for inicio in range(0, len(carga), W):
            t += 1
            for i in range(inicio, min(inicio+W, len(carga))):
                salida[i] = carga[i]
        assert t == (len(carga)+W-1)//W
        return tuple(salida)

    casos = 0
    for f, g, h in product(range(16), repeat=3):
        for a, b, c in product(range(2),repeat=3):
            estado = (a, b, c)
            for x, y, z in product(range(2),repeat=3):
                p = puerta(f, a, x)
                r = puerta(g, y, b)
                ult = puerta(h, p, r)
                original = (ult, p, z, c)
                for W in (1,2,3,4,5):
                    directo = enlace(original,W)
                    A, B, C = enlace(estado,W)
                    X, Y, Z = enlace((x,y,z),W)
                    P = (f >> (A*2+X)) & 1
                    R = (g >> (Y*2+B)) & 1
                    alterno = ((h >> (P*2+R)) & 1, P, Z, C)
                    assert directo == alterno
                    casos += 1
    assert casos == 1310720
    print("Relocation, table triples and cases", 16**3, casos)
    # Si el cableado dependiera gratis de una permutación privada,
    # las entradas de peso uno en cada mitad identificarían todos sus enlaces.
    for r in (3, 4, 5):
        vistas = {tuple(int(s[i] == j) for i, j in product(range(r), repeat=2))
                  for s in permutations(range(r))}
        assert len(vistas) == factorial(r)
    r = 64
    minimo = (factorial(r)-1).bit_length()
    puertos = 2*(2*r-1)+1
    assert minimo > puertos
    print("Negative control at r=64, bits needed and port bound", minimo, puertos)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O.")
    conos()
    rectangulos()
    interaccion()
    marcar()
    fibras_afines()
    traslado()
    print("PASS bandwidth checks")
