"""Walsh exacto de las mitades, certificacion del converse y protocolo explicito."""

from fractions import Fraction as F

from itertools import combinations

from math import isqrt

from functools import lru_cache

UNIT=1<<72

def walsh(values):
    step=1
    while step<len(values):
        for start in range(0,len(values),2*step):
            for i in range(start,start+step):
                a,b=values[i],values[i+step]
                values[i],values[i+step]=a+b,a-b
        step*=2
    return values

@lru_cache(maxsize=None)
def half(n,h,p):
    checks=h*(n-1)
    rows=[0]*checks
    col=[0]*n
    e=0
    for y in range(h):
        for j in range(n):
            col[j] |= 1<<e
            for x in (j-1,j):
                if 0<=x<n-1:
                    rows[y*(n-1)+x] |= 1<<e
            e+=1
        for x in range(n-1):
            rows[y*(n-1)+x] |= 1<<e
            if y+1<h:
                rows[(y+1)*(n-1)+x] |= 1<<e
            e+=1
    def spans(vec):
        z=[0]
        for b in vec:
            z += [x^b for x in z]
        return z
    ht=spans(rows)
    jt=spans(col)
    s=1-2*p
    den=len(ht)*s.denominator**e
    weight=[s.numerator**v*s.denominator**(e-v) for v in range(e+1)]
    def moments(mask):
        return walsh([weight[(z^jt[mask]).bit_count()] for z in ht])
    zero=moments(0)
    assert min(zero)>0 and sum(zero)==den
    singles=[moments(1<<j) for j in range(n)]
    guess=[sum((v[i]<0)<<j for j,v in enumerate(singles)) for i in range(len(ht))]
    chart={}
    energy=[]
    residual=[]
    for mask in range(1<<n):
        v=zero if mask==0 else singles[mask.bit_length()-1] if mask.bit_count()==1 else moments(mask)
        if n<=5:
            chart[mask]=v
        acc=0
        for a,z in zip(v,zero):
            numer=UNIT*a*a
            acc += (numer+den*z-1)//(den*z)
        energy.append(F(min(acc,UNIT),UNIT))
        residual.append(sum((-a if (mask & g).bit_count()%2 else a) for a,g in zip(v,guess)))
    checks_pf=0
    if n<=5:
        for mask,v in chart.items():
            if mask.bit_count()%2!=1:
                continue
            ordered=[j for j in range(n) if mask&(1<<j)]
            for i,basis in enumerate(zero):
                rhs=sum((1 if t%2==0 else -1)*singles[j][i]*chart[mask^(1<<j)][i]
                        for t,j in enumerate(ordered))
                assert v[i]*basis==rhs
                checks_pf+=1
        for i in range(len(zero)):
            odd=[v[i] if mask.bit_count()%2 else 0 for mask,v in chart.items()]
            norm=sum(map(abs,walsh(odd)))
            assert norm <= (1<<n)*sum(abs(q[i]) for q in singles)
    return energy,residual,den,checks_pf

def selective(cells,alpha):
    target=alpha*sum(sum(v) for v in cells.values())
    left=target
    err=F(0)
    for good,bad in sorted(cells.values(),key=lambda x:F(min(x),sum(x))):
        q=F(min(good,bad),good+bad)
        take=min(left,good+bad)
        err+=take*q
        left-=take
        if not left:
            break
    assert left==0
    return err/target

def subset_risk(weights,n,k,alpha):
    best=None
    for coords in combinations(range(n),k):
        mask=sum(1<<j for j in coords)
        cells={}
        for z,w in enumerate(weights):
            count=(mask & z).bit_count()
            gap=abs(k-2*count)
            row=cells.setdefault(gap,[0,0])
            if 2*count==k:
                row[0]+=w
                row[1]+=w
            else:
                row[2*count>k]+=2*w
        r=selective(cells,alpha)
        if best is None or r<best[0]:
            best=r,coords
    return best

def ceil_sqrt_frac(q,unit=10**12):
    n=q.numerator*unit**2
    a=isqrt(n//q.denominator)
    return F(a+int(a*a*q.denominator<n),unit)

def experiment(n,p,alpha):
    ea,ra,da,pa=half(n,n//2,p)
    eb,rb,db,pb=half(n,n-1-n//2,p)
    s=1-2*p
    odd=sorted((ea[j]*eb[j]*s**(2*j.bit_count()) for j in range(1<<n) if j.bit_count()%2),
               reverse=True)
    rfour=[ra[j]*rb[j]*s.numerator**j.bit_count()*s.denominator**(n-j.bit_count())
           for j in range(1<<n)]
    weights=walsh(rfour)
    assert min(weights)>=0 and sum(weights)==(1<<n)*da*db*s.denominator**n
    rows=[]
    for k in sorted({n//3,n}):
        bound=sum(odd[:1<<k],F(0))
        lo=max(F(0),(1-ceil_sqrt_frac(bound)/alpha)/2)
        hi,idx=subset_risk(weights,n,k,alpha)
        assert lo<=hi
        rows.append(dict(bits=k,cota_inferior=str(lo),protocolo=str(hi),columnas=idx,
                         suma_cuadrada_superior=str(bound),inferior_decimal=float(lo),
                         protocolo_decimal=float(hi)))
    one=max(s*F(ra[1<<j],da)*F(rb[1<<j],db) for j in range(n))
    return dict(n=n,p=str(p),alpha=str(alpha),identidades_pf=pa+pb,
                contraste_voto_un_bit=str(one),tasas=rows)
