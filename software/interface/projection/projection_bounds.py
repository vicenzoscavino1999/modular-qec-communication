"""Fixed ceiling for a 193-bit frame decision. Rational risk bounds, no samples."""
from projection_data import D,Q,exits,blocks,ends,b,c,RB,tabs,json
from central import bound
from functools import lru_cache
if not __debug__:raise RuntimeError("Run without -O")
N=T=31; A=8; B=23; L=B-A
assert N-B==A and L==15
PORTS=[(x,t) for x in range(A+1,B) for t in range(T+1)]
INDEX={v:i for i,v in enumerate(PORTS)}
SCALE=10**22

def jc(t):
    return tabs[min(6,T-t),min(t,2)]

def labels():
    # An internal label has two active endpoints. A terminal has only one.
    half=exits()
    for i,(x,t) in enumerate(PORTS):
        tab=jc(t)
        for (u,v),p in tab.items():
            if (u,v)<=(0,0):continue
            j=INDEX.get((x+u,t+v))
            if j is not None and p:
                assert i<j
                yield i,j,p
        for side in (0,1):
            p=half[side][N-x if side else x]
            p+=sum(w for (u,v),w in tab.items() if (x+u>=B if side else x+u<=A))
            yield i,-1-side,p

def ceilroot(a,k):
    assert a>0
    u=1<<((a.bit_length()+k-1)//k)
    while True:
        smaller=((k-1)*u+a//u**(k-1))//k
        if smaller>=u:break
        u=smaller
    out=u+int(u**k<a)
    assert (out-1)**k<a<=out**k
    return out

@lru_cache(None)
def power(q):
    # S times q^(4/5), rounded up with an exact integer comparison.
    assert 0<q<1
    a=q.numerator**4*SCALE**5
    d=q.denominator**4
    u=ceilroot((a+d-1)//d,5)
    assert (u-1)**5*d<a<=u**5*d
    return u

def compress(nb=192):
    # Raise the collision bound to the fourth power and round upward.
    prod=SCALE
    n=0
    for _,_,q in labels():
        assert 0<q<Q(1,2)
        u=power(q)+power(1-q)
        prod=(prod*u+SCALE-1)//SCALE
        n+=1
    assert n==70679 and len(PORTS)==448
    top,bot=prod**5, (1<<nb)*SCALE**5
    k=ceilroot((top*10**48+bot-1)//bot,4)
    assert k**4*bot>=top*10**48
    val=Q(k,10**12)
    assert val<Q(23,100000)
    return val,n

def bypass():
    # All possible crossings with no active port. Length >=18 returns paid separately.
    h=Q(61,50)*Q(21,10)
    noport=2*c.end_series(blocks,RB,h,Q(17),Q(1))
    assert noport<=86
    base=(T+1)*N*86/h**N
    a,b=exits()
    rough=(T+1)*(sum(a[B:])+sum(b[N-A:]))
    jump=sum(p for x in range(1,A+1) for t in range(T+1)
             for (u,v),p in jc(t).items() if x+u>=B)
    assert base+rough+jump<Q(1,10**6)
    return base,rough,jump

def long():
    # With both tilts 1 the six direction terms are identical.
    mass6,contraction=b.tilt_tail(blocks,ends,Q(1),Q(1))
    assert contraction<Q(202,1000)
    p=mass6/6
    assert p<Q(301436,10**11)
    # Any discarded non-loop excursion has two real port endpoints.
    return Q((N-1)*(T+1),2)*p

def run():
    a,rows,margin=bound()
    conservative,rows2,slack=bound(relaxed=True)
    assert rows==81648 and rows2==43344 and conservative>=a
    z=long()
    h,k=compress()
    base,edge,skip=bypass()
    caps=dict(central=a,long_returns=z,rough_to_rough=base,rough_to_omitted=edge,
              left_to_right_omitted=skip,compression=h)
    total=sum(caps.values(),Q())
    assert total<Q(6062,10**6)
    # Two independent relaxations; the second charges all 960 orientations once.
    assert total-a+conservative<Q(91,10000) and total+z<Q(76,10000)
    def ceil12(x):return c.ceil_int(x*10**12)
    out=dict(n=N,T=T,active_stars=[A+1,B-1],syndrome_bits=len(PORTS),frame_bits=1,
             compressed_bits=192,wire_bits=193,labels=k,rows=int(rows),slack=int(margin),
             units='10^-12 in probability, rounded upwards',upper={t:ceil12(x) for t,x in caps.items()},
             total_upper=ceil12(total),loose_geometry_upper=ceil12(total-a+conservative),
             relaxed_rows=int(rows2),relaxed_slack=int(slack),full_orientation_upper=ceil12(total+z))
    print(json.dumps(out,indent=2),flush=True)
    return out
if __name__=='__main__':run()
