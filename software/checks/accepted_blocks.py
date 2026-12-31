"""Exact bounds on ranks, accepted blocks and the cost on both sides."""
from collections import defaultdict
from fractions import Fraction as F
from math import comb, prod
from itertools import combinations, product

def par(x):
    return x.bit_count() & 1

def span(columns):
    s = {0}
    for v in columns:
        s |= {x ^ v for x in s}
    return s


def erasures():
    # Enumerar cada espacio fila F en F_2^4 una sola vez. Dos grupos de dos columnas.
    spaces={}
    for k in range(5):
        for rows in combinations(range(1,16),k):
            code=frozenset(span(rows))
            if len(code)==1<<k:
                spaces.setdefault(code,rows)
    assert len(spaces)==67
    fibers=marks=0
    for den in [5,2998]:   # p=1/den, r=1/(2*den). Todas las cuentas son enteras.
        # condicionalmente a H, las marcas son ocultas; condicionalmente a N se sesgan.
        q=F(den,2*(den-1)**2)
        for rows in spaces.values():
            rank=len(rows)
            cols=[sum(((e>>i)&1)<<j for j,e in enumerate(rows)) for i in range(4)]
            by_n=[[0]*5 for _ in range(16)]
            for marked in range(16):
                subgroup=span(c for i,c in enumerate(cols) if marked>>i&1)
                live=sum(1<<i for i,c in enumerate(cols) if c not in subgroup)
                d=live.bit_count()
                assert live&marked==0
                # P(marca|N=0)=q, P(marca|N=1)=den/(2(den-1)).
                units=(2*(den-1)**2,2*(den-1))
                for n in range(16):
                    by_n[n][d]+=prod(den if marked>>i&1 else units[(n>>i)&1]-den for i in range(4))
                # Verificación por suma sobre todos los ruidos de cada fibra.
                mass=defaultdict(lambda:[0]*4)
                for h,n in product(range(4),range(16)):
                    u=n ^ (3*(h&1)) ^ (12*(h>>1))
                    prob=(den-1)**(2-h.bit_count()) * (2*den-1)**(4-(n|marked).bit_count())
                    z=tuple(par(e&u) for e in rows)
                    mass[z,u&live][h]+=prob
                for (_,obs),counts in mass.items():
                    fibers+=1
                    for h,value in enumerate(counts):
                        want=(den-1)**(2-h.bit_count())
                        for j in range(2):
                            group=(live>>(2*j))&3
                            ones=(((obs>>(2*j)) ^ (3*((h>>j)&1))) & group).bit_count()
                            want*=(2*den-1)**(group.bit_count()-ones)
                        # Cada columna marcada es justa. Las anuladas sin marca se suman.
                        vanished=4-d-marked.bit_count()
                        want*= (2*den)**vanished * (1<<marked.bit_count())//len(subgroup)
                        assert value==want
            for n,weights in enumerate(by_n):
                assert sum(weights)==prod(units[n>>i&1] for i in range(4))
                for D in range(5):
                    tail=sum(comb(rank+D,j)*q**j*(1-q)**(rank+D-j) for j in range(rank))
                    assert F(sum(weights[D+1:]),sum(weights))<=tail
                    marks+=1
                # Fórmula alternativa de momentos con s=1+q/2.
                s=1+q/2
                assert sum(w*s**i for i,w in enumerate(weights)) <= sum(weights)*(q/(1-(1-q)*s))**rank
    print("Rank checks on 67 spaces at two rates,", fibers, "nonempty fibres and",marks,"tail bounds.")


def selected():
    # Dos lados con una fila y tres columnas U por lado. El primer bit decide
    # si se pide otra coordenada al mismo lado o al contrario.
    total=0
    events=0
    for den in [5,1000,2998]:
        p=F(1,den)
        q=p/(2*(1-p)**2)
        weak=p/(2-p)
        def cost_floor(t):
            floors=[]
            for D in range(4):
                tau=sum(comb(t+D,j)*q**j*(1-q)**(t+D-j) for j in range(t))
                # m=1, minoría >= p exp(-LD). Este piso es incluso
                # más fuerte que el piso exponencial tras Jensen.
                floors.append((1-tau)*p*weak**D)
            return max(floors)
        H={i:cost_floor(i) for i in range(4)}
        distribution=defaultdict(lambda:[0,0])
        for mask in range(1<<8):
            A=mask&15
            B=mask>>4
            u=(A>>1)^(7*(A&1))
            v=(B>>1)^(7*(B&1))
            distribution[u,v][(A^B)&1]+=(den-1)**(8-mask.bit_count())
        assert sum(map(sum,distribution.values()))==den**8
        for start,aa,bb in product(range(2),range(1,8),range(1,8)):
            leaves=defaultdict(lambda:[0,0])
            for (u,v),mass in distribution.items():
                x,y=(u,v) if start==0 else (v,u)
                first=par(aa&x)
                second=par(bb&(y if first else x))
                third=par((aa^bb)&x) if second else -1
                kx,ky=1+int(not first)+int(second),first
                ka,kb=(kx,ky) if start==0 else (ky,kx)
                w=leaves[first,second,third,ka,kb]
                for j in range(2):
                    w[j]+=mass[j]
            totals=[sum(t) for t in leaves.values()]
            assert sum(totals)==den**8
            for key,ab in leaves.items():
                assert min(ab)>=max(H[x] for x in key[-2:])*sum(ab)
            for accept in range(1,1<<len(totals)):
                retained=[pair for j,pair in enumerate(leaves.items()) if accept>>j&1]
                wrong=sum(min(pair[1]) for pair in retained)
                for ta,tb in product(range(3),repeat=2):
                    # La prioridad de A hace disjuntos los dos grupos baratos.
                    bins=[0,0]
                    for (_,_,_,a,b),ab in retained:
                        if a<=ta:
                            bins[0]+=sum(ab)
                        elif b<=tb:
                            bins[1]+=sum(ab)
                    assert H[ta]*bins[0]+H[tb]*bins[1] <= wrong
                    events+=bool(sum(bins))
                    total+=1
    print("Selection and work on both sides,",total,"exact comparisons,",events,"with positive mass below the cost bound.")

if __name__=='__main__':
    if not __debug__: raise SystemExit("Run without -O.")
    erasures()
    selected()
