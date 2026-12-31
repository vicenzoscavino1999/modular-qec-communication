"""Independent bounds for random Toeplitz projections of 155 to 192 rows."""
import sys
import os
from pathlib import Path
from fractions import Fraction as Q
from math import isqrt, comb
from collections import Counter
from itertools import accumulate, product
import json

if not __debug__:
    raise RuntimeError("No usar -O.")
sys.dont_write_bytecode = True
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[var] = "1"
C = Path(__file__).resolve().parent
A = C/'independent'
L = 64
S = 10**36
UNIT = 10**12
# b, t y techo geométrico + compresión en la nota por verificar.
ROWS = [(155,151,9951927773), (179,179,5996799259), (192,195,5858889684)]


def read_weights():
    sys.path[:0] = [str(C),str(A)]
    import projection_bounds, path_counts, label_masses
    pairs = list(projection_bounds.labels())
    scores = {(i,j): q for i,j,q in pairs}
    _,_,small,medium = path_counts.tables()
    ends = [[Q(x) for x in row] for row in label_masses.witness()["extremos"]]
    assert scores == label_masses.generate_labels(label_masses.jumps(small,medium), ends)
    assert len(scores) == len(pairs) == 70679 and len(set(scores.values())) == 620
    for i in range(448):
        assert (i,-1) in scores and (i,-2) in scores
    ceilings = json.loads((C/"result.json").read_bytes())["upper"]
    assert ceilings == dict(central=4391567570, long_returns=1446891786,
        rough_to_rough=18411, rough_to_omitted=21, left_to_right_omitted=1,
        compression=222577080)
    a = Q(sum(v for k,v in ceilings.items() if k != "compression"),UNIT)
    assert a == Q(5838477789,UNIT)
    def digits(q):
        # Extraer los seis dígitos binarios tras la coma por cuadrados sucesivos.
        assert 0 < q < Q(1,2)
        x = 1/q-1
        n = 0
        while x >= 2:
            x /= 2
            n += 1
        for _ in range(6):
            x *= x
            n *= 2
            if x >= 2:
                n += 1
                x /= 2
        assert 1 <= x < 2 and n > 0
        return n
    groups = [(q,digits(q)+1,h) for q,h in sorted(Counter(scores.values()).items())]
    return a,groups


def rank_table(groups,top):
    # Evaluación de cada factor en una base mayor que cualquier coeficiente
    # que se conserva. No hay acarreo. Un desplazamiento por etiqueta.
    items = sum(h for _,_,h in groups)
    bound = sum(comb(items,i) for i in range(min(items,top//min(w-1 for _,w,_ in groups))+1))
    size = (bound.bit_length()+7)//8
    bits = 8*size
    assert 1<<bits > bound
    word = 1
    for _,w,h in groups:
        a = w-1
        if a > top:
            continue
        shift = bits*a
        low = (1<<(bits*(top+1-a)))-1
        for _ in range(h):
            word += (word & low) << shift
    raw = word.to_bytes(size*(top+1),"little")
    res = list(accumulate(int.from_bytes(raw[i:i+size],"little") for i in range(0,len(raw),size)))
    assert res[0]==1 and res[-1] <= bound
    return res


def stop_loss(groups,top):
    # h(d) = E[(sum w B - d)+] en unidades enteras, con un minorante a escala S.
    # Para d<=0 vale h(0)-d. Todos los éxitos binomiales que cruzan d se
    # integran exactamente con su probabilidad y primer momento antes de redondear.
    h = [0]*(top+1)
    err = 0
    limit = sum(w*mult for _,w,mult in groups)
    for p,w,mult in groups:
        n,f = p.numerator,p.denominator
        den = f**mult
        tail = den
        moment = mult*n*(den//f)
        v = [0]*(top+1)
        reach = min(mult,top//w)
        for i in range(reach+1):
            pr = comb(mult,i)*n**i*(f-n)**(mult-i)
            r = pr*S//den
            cost = i*w
            for d in range(cost,top+1):
                v[d] += r*h[d-cost]
            tail -= pr
            moment -= i*pr
            excess = moment-(i+1)*tail
            assert tail >= 0 and excess >= 0
            if tail:
                mass = tail*S//den
                surplus = w*S*(excess*S//den)
                for d in range(cost,min(cost+w,top+1)):
                    v[d] += mass*(h[0]+(cost+w-d)*S)+surplus
        # A lo sumo reach+1 label_masses explícitas, dos sumas de cola y un redondeo.
        # Las probabilidades antes de redondear suman uno, luego el error
        # heredado no se amplifica.
        err += (reach+3)*limit+1
        h = [x//S for x in v]
    assert all(0 <= b-a <= S+2*err for b,a in zip(h,h[1:]))
    def interval(d):
        return Q(h[d],S*L), Q(h[d]+err,S*L)
    return interval


def scaled_bounds(lo,hi,k):
    assert Q(k-1,UNIT) < lo <= hi <= Q(k,UNIT)
    assert (hi-lo) < Q(1,10**19)


def envelope(rank,loss,a):
    for b,t,expected in ROWS:
        worst = Q(0)
        at = -1
        tested = 0
        for j,n in enumerate(rank):
            x = Q(j,L)
            y = Q(1,2**20)+Q(1,4096)*max(0,x-t+26)+Q(5,49)*max(0,x-t+10)
            if y >= 1:
                break
            ratio = Q(4*n,3*2**b)/y
            tested += 1
            if ratio > worst:
                worst,at = ratio,j
        assert tested==j and y>=1 and worst<1
        v = loss(L*(t-26))
        z = loss(L*(t-10))
        lo,hi = [a+Q(1,2**20)+r/4096+5*s/49 for r,s in zip(v,z)]
        scaled_bounds(lo,hi,expected)
        print("PASS b =",b,"máximo cociente <=", Q(-(-worst*10**6//1),10**6),
              "en j =",at,"primera saturación en j =",j,"techo por 10^12 =",expected,
              "margen hasta 1% por 10^12 =",UNIT//100-expected)


def control_166(rank,groups,a):
    # r = 32^(1/2048), once raíces cuadradas enteras sucesivas.
    r = 32*S
    for _ in range(11):
        r = isqrt(r*S)
    assert r**2048 <= 32*S**2048 < (r+1)**2048
    bot,top = [S],[S]
    for _ in range(163*L):
        bot.append(bot[-1]*r//S)
        top.append(top[-1]*(r+1)//S+1)
    assert all(z*xx <= S<<165 for z,xx in zip(rank,reversed(top)))
    lo = hi = S
    for p,w,h in groups:
        x = S + (bot[w]-S)*p.numerator//p.denominator
        y = S + (top[w]-S)*p.numerator//p.denominator + 1
        lo = (lo*x**h)//S**h
        hi = (hi*y**h)//S**h+1
    scaled_bounds(a+Q(lo,top[-1]),a+Q(hi,bot[-1]),9917413095)
    # La cuenta de reference_bound usa dos bases diferentes para numerador y
    # denominador. Comprobar también esa envolvente, más conservadora.
    rl,rh,unit = 1001693686,1001693687,10**9
    assert rl*S < r*unit <= (r+1)*unit < rh*S
    lo = hi = S
    hi_power = S
    denom = S
    for j in range(163*L+1):
        assert rank[163*L-j]*hi_power <= S<<165
        if j < 163*L:
            denom = (denom*rl)//unit
            hi_power = (hi_power*rh)//unit+1
    for p,w,h in groups:
        x = p.numerator*(rh**w-unit**w)*S//(p.denominator*unit**w) + S
        lo = lo*x**h//S**h
        hi = hi*(x+1)**h//S**h+1
    # Para la cota inferior del cociente, el divisor se redondea hacia arriba.
    upper_den = (S*rl**(163*L))//unit**(163*L)+1
    scaled_bounds(a+Q(lo,upper_den),a+Q(hi,denom),9917455724)
    print("PASS 166 bits por 10^12, con raíz precisa 9917413095, con base original 9917455724")



def finite_checks():
    # Control exacto del cálculo de excesos con frecuencias conocidas.
    toy = [(Q(1,5),6,3),(Q(2,9),4,6),(Q(1,17),9,4)]
    table = stop_loss(toy,26)
    ranks = rank_table(toy,26)
    outcomes = []
    for occ in product(*(range(h+1) for p,w,h in toy)):
        ways = mass = 1
        cost = 0
        for k,(p,w,h) in zip(occ,toy):
            cost += k*w
            ways *= comb(h,k)
            mass *= p**k*(1-p)**(h-k)
        outcomes.append((cost,cost-sum(occ),ways,mass*ways))
    for j in range(27):
        value = sum(max(0,v-j)*p for v,_,_,p in outcomes)/L
        assert table(j)[0] <= value <= table(j)[1]
        assert ranks[j] == sum(n for _,v,n,_ in outcomes if v<=j)

    # Cuatro ubicaciones ternarias. Cada marca especifica un result 1 o 2.
    # Algunas son incompatibles y otras comparten soporte. Enumerar conjuntos
    # factibles directamente, sin usar la inducción del lema.
    witnesses = (((1,0,0,0),(0,1,0,0)), ((1,0,0,0),),
                 ((2,0,0,0),(0,0,1,1)), ((0,2,0,0),(1,0,0,2)),
                 ((0,0,2,0),), ((0,0,0,2),))
    probs = [sum(Q(1,8**sum(x!=0 for x in h)) for h in e) for e in witnesses]
    weights = (2,5,7,4,1,3)
    packs = []
    for choice in product(*(((0,0,0,0),)+e for e in witnesses)):
        if any(sum(v!=0 for v in col)>1 for col in zip(*choice)):
            continue
        required = tuple(map(sum,zip(*choice)))
        active = sum(1<<i for i,h in enumerate(choice) if any(h))
        packs.append((active,required))
    # Leyes físicas y auxiliares de los subconjuntos de las seis etiquetas.
    atoms = []
    for o in product(range(3),repeat=4):
        feasible = {z for z,h in packs if all(x==0 or x==y for x,y in zip(h,o))}
        atoms.append((feasible,Q(6**o.count(0),8**4)))
    def weight(z):
        return sum(v for i,v in enumerate(weights) if (z>>i)&1)
    model = []
    for z in range(64):
        p = Q(1)
        for i,q in enumerate(probs):
            p *= q if z&(1<<i) else 1-q
        model.append(p)
    assert sum(model) == sum(p for _,p in atoms) == 1
    for A in range(64):
        real = Counter()
        ind = Counter()
        for feasible,p in atoms:
            real[max(weight(A&z) for z in feasible)] += p
        for z,p in enumerate(model):
            ind[weight(A&z)] += p
        gap = 0
        # Integral de las colas desde arriba. Todos los quiebres son enteros.
        for t in range(sum(weights),0,-1):
            gap += sum(p for x,p in ind.items() if x>=t)-sum(p for x,p in real.items() if x>=t)
            assert gap >= 0
    # Sin disyunción, copiar la misma marca en dos etiquetas viola la comparación.
    assert Q(1,8) > Q(1,8)**2

    # Cuatro bits de semilla, cinco de entrada, tres de salida. Dos etiquetas
    # distintas tienen la misma columna. Cobrar todos los empates perjudiciales.
    columns = (1,1,2,4,8,16)
    incidence = []
    for z in range(64):
        s = 0
        for i,col in enumerate(columns):
            if z&(1<<i):
                s ^= col
        incidence.append(s)
    def image(s,r):
        return (s&7) ^ (((r>>1)&7) if s&8 else 0) ^ ((r&7) if s&16 else 0)
    for s in range(1,32):
        assert sum(image(s,r)==0 for r in range(16)) == (0 if s<8 else 2)
    # La selección es anterior a la semilla. Probar la peor subfamilia de
    # cada tamaño equivale a ordenar las 16 label_masses de error por matriz.
    costs = [Q(0)]*16
    competitors = Counter()
    ties = 0
    for feasible,p in atoms:
        z = max(feasible,key=lambda z:(weight(z),z))
        s = incidence[z]
        alt = [j for j in range(64) if model[j]>=model[z] and incidence[j]!=s]
        ties += sum(model[j]==model[z] for j in alt)
        competitors[len(alt)] += p
        for r in range(16):
            if any(image(s^incidence[j],r)==0 for j in alt):
                costs[r] += p
    assert ties>0 and max(costs)>min(costs)
    for k,worst in enumerate(accumulate(sorted(costs,reverse=True)),start=1):
        assert worst <= sum(p*min(k,2*j) for j,p in competitors.items())
    print("PASS controls exactos, 81 bloques físicos, 64 subconjuntos de etiquetas y 16 matrices")


def fractions_and_shapes():
    from projection_rule import mix
    # Comprobar también m=179 y las dos dimensiones extremas.
    for m in (1,155,159,160,165,179,192,447):
        k = 448-m
        for j in range(m):
            assert mix(1<<j,0,m,k)==1<<j
        for j in range(k):
            for bit in range(447):
                row = bit-k+1+j
                assert mix(1<<(m+j),1<<bit,m,k) == (1<<row if 0<=row<m else 0)
    # Truncar la matriz antigua perdería la coordenada de índice 155.
    assert (mix(1<<155,1<<292,192,256) & ((1<<155)-1)) == 0
    assert mix(1<<155,1<<292,155,293) == 1
    for m,n,d in [(155,1,4),(159,61,64),(160,125,128),
                  (179,2**26-3,2**26),(192,2**39-3,2**39)]:
        bad = Q(3,4*2**(m-155))
        assert 1-bad == Q(n,d)
        assert (bad*2**447).denominator==1
    assert Q(3,2**39) < Q(1,2**37)
    assert Q(3,4*2**(192-179)) == Q(3,2**15) < Q(1,10000)
    print("PASS proyecciones, fracciones estrictas y condición de 37 coordenadas")

def run():
    a,groups = read_weights()
    print("PASS pesos del receptor y catálogo físico, 70.679 etiquetas",flush=True)
    finite_checks()
    fractions_and_shapes()
    ranks = rank_table(groups,195*L)
    print("PASS recuento por desplazamientos",len(ranks),"entradas",flush=True)
    loss = stop_loss(groups,185*L)
    print("PASS esperanza de excesos, incluidos los saltos de la cola",flush=True)
    envelope(ranks,loss,a)
    control_166(ranks,groups,a)
    print("PASS exact projection bounds.")


if __name__ == "__main__":
    run()
