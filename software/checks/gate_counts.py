"""Gate elimination and accepted leaves of interactive protocols."""
from itertools import product
from functools import lru_cache
from math import comb, prod
from fractions import Fraction as F

def lik(den):
    counts=[[0,0] for _ in range(4)]
    for h,x,y in product((0,1),repeat=3):
        counts[(h^x)+2*(h^y)][h]+=(den-1)**(3-h-x-y)
    assert sum(map(sum,counts))==den**3
    return counts

@lru_cache(None)
def weights(den,m):
    row=lik(den)
    def parity(j):
        q=[row[j>>(2*i)&3] for i in range(m)]
        z=prod(a+b for a,b in q)
        s=prod(a-b for a,b in q)
        assert (z-s)%2==0
        return (z+s)//2,(z-s)//2
    return [parity(j) for j in range(4**m)]

@lru_cache(None)
def floor_risk(den,m,k):
    # Para algún grupo d_j <= floor(D/m). El riesgo del XOR es al menos
    # el de ese grupo. La cota racional evita redondear logaritmos.
    p=F(1,den); q=p/(2*(1-p)**2)
    best=F(0)
    for D in range(2*m+1):
        kept=sum(comb(k+D,j)*q**j*(1-q)**(k+D-j) for j in range(k,k+D+1))
        if D==2*m:kept=1
        best=max(best,kept*p*(p/(2-p))**(D//m))
    return best

@lru_cache(None)
def affine(mask):
    # Cerrar por suma la traslación al origen. No se construye F.
    pts=[x for x in range(mask.bit_length()) if mask>>x&1]
    z={p^pts[0] for p in pts}
    return all(x^y in z for x in z for y in z)

@lru_cache(None)
def verify_slice(mask,m):
    assert affine(mask)
    rank=2*m-(mask.bit_count().bit_length()-1)
    for den in ((2998,4) if m==2 else (1000,5)):
        arr=weights(den,m)
        val=[sum(row[k] for x,row in enumerate(arr) if mask>>x&1) for k in (0,1)]
        assert F(min(val),sum(val))>=floor_risk(den,m,rank)
    return rank

def protocol(cfg,X,Y,L,M):
    # X,Y llevan dos filas iniciales de 2 bits por lado. Al final se
    # ve una fila nueva enmascarada por una combinación de las primeras.
    u,v,w,z=cfg
    def bit(A,i):return (A>>(i%4))&1
    first=[[],[],[],[]]
    def gate(side,late,x,y):
        first[side].append(x)
        if late:first[side+2].append(x)
        return x*y
    a=bit(X,u)^gate(0,0,bit(X,u+1),bit(X,u+2)) if v else bit(X,u)
    b=bit(Y,w)^gate(1,0,bit(Y,1+w),bit(Y,3+w)) if a else -1
    early=(a,b)
    A=L^(X&3)^(X>>2)
    B=M^(Y&3)^(Y>>2)
    c=gate(0,1,bit(A,0),bit(A,1))^bit(X,w) if b!=1 else bit(A,z)
    d=gate(1,1,bit(B,0),bit(B,1))^bit(Y,u) if c else -1
    e=bit(A,1)^bit(X,1) if d==1 else -1
    answer=bit(B,z)^c^(d==1)^(e==1)^(b==1)
    accept=(a+c+(d==0)+bit(B,1-z))!=2
    transcript=early+(c,d,e,int(accept),answer)
    bits=(2+(e>=0),(b>=0)+(d>=0),1+(e>=0),int(d>=0))
    # La decisión y la aceptación se conceden como hasta dos ecuaciones.
    budget=tuple(len(g)+b+2 for g,b in zip(first,bits))
    return transcript,tuple(map(tuple,first)),budget

def test():
    # Los dos primeros componentes representan las ejecuciones completas.
    inputs=list(product(range(16),range(16),range(4),range(4)))
    rates=((2998,1000),(4,5))
    data=[]
    for den,fin in rates:
        arr=[]
        for x in inputs:
            wr=[weights(den if i<2 else fin,2 if i<2 else 1)[a] for i,a in enumerate(x)]
            mass=prod(a+b for a,b in wr)
            diff=prod(a-b for a,b in wr)
            arr.append((mass,(mass-diff)//2))
        assert sum(a for a,b in arr)==den**12*fin**6
        data.append(arr)
    calls=cells=raw_bad=accepted=refined=0
    c_types=set()
    for cfg in product(range(4),range(2),range(4),range(2)):
        groups={}; plain={}; totals={}
        for idx,x in enumerate(inputs):
            tr,trace,cost=protocol(cfg,*x)
            calls+=1
            val=totals.setdefault(tr,[cost,0,0,0,0])
            assert val[0]==cost
            if not tr[-2]:continue
            c_types.add(cost)
            for i,z in enumerate(x):
                key=(i,x[:i]+x[i+1:],tr)
                plain[key]=plain.get(key,0)|(1<<z)
                key2=(i,key[1],tr,trace[i],cost[i])
                groups[key2]=groups.get(key2,0)|(1<<z)
            for j,arr in enumerate(data):
                t,o=arr[idx]
                val[1+2*j]+=t;val[2+2*j]+=o
        raw_bad+=sum(not affine(mask) for mask in plain.values())
        for (i,_,tr,trace,limit),mask in groups.items():
            rk=verify_slice(mask,2 if i<2 else 1)
            assert rk<=limit
            refined+=1
        cells+=len(totals)
        for tr,val in totals.items():
            if not tr[-2]:continue
            accepted+=1
            # Para cualquier elección de la primera condición barata resulta
            # suficiente comprobar el máximo sobre las cuatro en esta hoja.
            for j,(den,fin) in enumerate(rates):
                mass,ones=val[1+2*j:3+2*j]
                bound=max(floor_risk(den if i<2 else fin,2 if i<2 else 1,k)
                          for i,k in enumerate(val[0]))
                assert min(ones,mass-ones)>=bound*mass
    print("Inputs for 64 protocols",calls,"leaves",cells,"accepted",accepted)
    print("Refined accepted fibres",refined,"non-affine unrefined fibres",raw_bad,
          "cost profiles",len(c_types))
    assert (calls,cells,accepted,refined,raw_bad,len(c_types))==(262144,2664,1524,481008,66688,16)
    # En el ejemplo n=31, T=1, eta=1/2 se acota ln(1500)<8 y ell>7.
    for den in [2998,1000]:
        p=F(1,den);q=p/(2*(1-p)**2)
        assert F(1,2)*q*15*8/((1-q)*7)<1

if __name__=='__main__':
    if not __debug__:raise SystemExit("Run without -O")
    test()
