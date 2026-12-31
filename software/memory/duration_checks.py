"""Independent checks for Supplementary Note 6. Run Python 3.12 with -B and no -O."""
from fractions import Fraction as F
from itertools import product
from math import comb
from collections import defaultdict
from check_all_T import c

def independent_minimum(match):
    # Min-plus recurrence over ALL edge subsets, including parallel free edges.
    # Count every tied minimum, then compare actually chosen representatives.
    pos={v:i for i,v in enumerate(match.vertices)}
    columns=[sum(1<<pos[v] for v in e if v in pos) for e in match.edges]
    best={0:(0,1)}
    for col in columns:
        after=best.copy()
        for syn,(wt,ties) in best.items():
            h=syn^col
            w,t=after.get(h,(10**6,0))
            if wt+1<=w:
                after[h]=(wt+1,ties+(t if w==wt+1 else 0))
        best=after
    assert len(best)==1<<len(pos)
    for syn,(wt,ties) in best.items():
        odd={v for v,i in pos.items() if syn>>i&1}
        chosen=match.solve(odd)
        assert len(chosen)==wt and c.boundary(chosen)&pos.keys()==odd
        for e in chosen:
            j=match.edges.index(e)
            assert columns.index(columns[j])==j
    return len(best),sum(ties>1 for wt,ties in best.values())

def tie_test():
    total=tie=0
    for n,T in [(3,1),(3,2),(3,4),(5,1)]:
        m=c.Memory(n,T)
        _,edges,_,_=c.inspect(m)
        full=c.Strip(m,edges,n)
        for match in [full.local[1],full.local[-1]]+[c.Strip(m,edges,L).local[0] for L in range(2,n+1)]:
            count,tied=independent_minimum(match)
            total+=count
            tie+=tied
    print('minimum cardinality by independent dynamic programming:',total,'syndromes,',tie,'with ties')

def rounding_test():
    # Explicit finite iid auxiliary inputs for A, as used in the augmented XOR reduction.
    for p,n in product([F(1,2998),F(1,5),F(2,5)],[3,5,7,9]):
        pairs=[]
        for j in range(n):
            a=p**j*(1-p)**(n-j)
            b=p**(n-j)*(1-p)**j
            pairs.append((comb(n-1,j)*(a+b),b/(a+b)))
        cuts=sorted({F(0),F(1)}|{t for _,t in pairs})
        for mass,theta in pairs:
            assert sum(b-a for a,b in zip(cuts,cuts[1:]) if b<=theta)==theta
        assert sum(a for a,t in pairs)==1
        e=sum(a*min(t,1-t) for a,t in pairs)
        assert e==sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(n//2+1,n+1))
        assert sum(2*a*t*(1-t) for a,t in pairs)<=2*e
        # A selector using all three rows. Its accepted advantage is bounded
        # by the unconditional joint envelope, even if it observes all pairs.
        adv=F(0);keep=F(0);envelope=F(0)
        for (a,s),(b,t),(c_,u) in product(pairs,repeat=3):
            bias=(1-2*s)*(1-2*t)*(1-2*u)
            mass=a*b*c_
            envelope+=mass*abs(bias)
            if s+t+u<1:
                adv+=mass*bias
                keep+=mass
        assert 0<keep<1 and abs(adv)<=envelope==(1-2*e)**3
    print('augmented inputs and three-copy joint bounds: 12 rational instances')

def alternative_bound():
    # Discard ALL horizontal v-tilts on paths that miss every retained port.
    # sum_{x>=L} g^(L-x) = 1001 and n*g^(L-n) <= L+1000 by Bernoulli.
    H=F(21130130008,10**9)
    mixed=F(10518196148968684,10**9)
    # (L-1) mixed + 2H(L+2001) <= L*(mixed+2H*(1+2001/2)), L>=2.
    cap=mixed+2*H*(1+F(2001,2))
    assert cap < 11_000_000
    print('independent bound without the horizontal tilt, rounded up:',-(-cap.numerator//cap.denominator))

if __name__=='__main__':
    tie_test()
    rounding_test()
    alternative_bound()
