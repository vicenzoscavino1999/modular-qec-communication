"""Integer transfer on 2**L boundary states; dyadic Pfaffians for the Bell message."""

import hashlib

from fractions import Fraction as F

from functools import lru_cache

from itertools import combinations

import numpy as np

from src.core.planar_2d import rng,reference_modules
from src.stage1_exact_theory.frontera import bits_precision

def transfer(width,rows,p):
    # rows is the sequence of the strictly upper syndrome words.
    # The state is left contact in bit zero plus the outgoing vertical word.
    size=1<<width
    a,b=p.numerator,p.denominator-p.numerator
    mass=[1]+[0]*(size-1)
    stub_weights=[a**(t>>1).bit_count()*b**(width-1-(t>>1).bit_count()) for t in range(size)]
    for syndrome in rows:
        for j in range(width):
            move=int(j==0)
            if j>0: move^=1<<j
            if j+1<width: move^=1<<(j+1)
            mass=[b*v+a*mass[t^move] for t,v in enumerate(mass)]
        shift=int(syndrome)<<1
        mass=[weight*mass[t^shift] for t,weight in enumerate(stub_weights)]
    total_parity=sum(int(s).bit_count() for s in rows)%2
    return {t|(((total_parity^t.bit_count())&1)<<width):m for t,m in enumerate(mass)}

def precision(width,p,delta):
    return bits_precision(width + 1, (1 - p) / p, delta)

def encode(table,width,s,mask=0):
    pivot=min(table,key=lambda k:(-table[k],k))
    denominator=table[pivot]
    pairs=tuple((table[pivot^(1<<i)^(1<<j)]<<s)//denominator
                for i,j in combinations(range(width+1),2))
    return pivot,((pivot% (1<<width))^(mask<<1),pairs)

def reconstruct(width,coeff):
    pairs=dict(zip(combinations(range(width+1),2),coeff,strict=True))
    @lru_cache(None)
    def pf(z):
        if not z:return 1
        first=z&-z
        i=first.bit_length()-1
        rest=z^first
        v=rest
        sign=1
        total=0
        while v:
            bit=v&-v
            total+=sign*pairs[i,bit.bit_length()-1]*pf(rest^bit)
            sign=-sign
            v^=bit
        return total
    return pf

def validate_reference():
    mod,digest=reference_modules(17,['frontera','plaqueta','verificar'])
    ref=mod['frontera']; check=mod['verificar']
    cases=ratios=0
    for width,height in [(2,3),(3,3),(3,5),(4,4),(5,3)]:
        k=width+1
        for p in [F(3,100),F(1,20)]:
            cols=[]
            for is_a,left,right,vs in check.edges(width,height):
                if not is_a:continue
                col=int(left)|(int(right)<<width)
                for y,x in vs:
                    col^=1<<(1+x if y==height//2 else k+y*(width-1)+x)
                cols.append(col)
            tables=check.split(check.law(cols,p),k)
            s=precision(width,p,F(1,8))
            required = 8 * k**2 * ((1 - p) / p)**(2 * width - 1)
            assert 2**(s - 1) < required <= 2**s
            for word,expected in tables.items():
                rows=[word>>(t*(width-1))&((1<<(width-1))-1) for t in range(height//2)]
                table=transfer(width,rows,p)
                assert table==expected
                mask=word% (1<<(width-1))
                _,packet=encode(table,width,s,mask)
                assert packet==ref.sender(expected,mask,width,s)
                chart=ref.receiver_chart(packet,width,s)
                pf=reconstruct(width,packet[1])
                for t,w in enumerate(chart):
                    z=ref.even_contact(t,k)
                    assert F(pf(z),1<<(s*(z.bit_count()//2)))==w
                    ratios+=1
                cases+=1
    return dict(archive_sha256=digest,exact_tables_and_packets=cases,exact_ratios=ratios)

def panel(samples=200):
    result=[]
    for code in (300,500):
        p=F(code,10000)
        for width in (3,4,5,6):
            s=precision(width,p,F(1,8))
            for height in (6,10,16,24,32,40):
                random=rng(4,code,width,height)
                h=height//2
                hor=random.random((samples,h,width))<float(p)
                vert=random.random((samples,h,width-1))<float(p)
                syn=hor[:,:,:-1]^hor[:,:,1:]^vert
                syn[:,1:]^=vert[:,:-1]
                words=syn.astype(np.int64) @ (1<<np.arange(width-1))
                worst=F(0)
                unique,freq=np.unique(words,axis=0,return_counts=True)
                for rows in unique:
                    table=transfer(width,rows,p)
                    pivot,(_,coeff)=encode(table,width,s)
                    pf=reconstruct(width,coeff)
                    base=table[pivot]
                    for contact,mass in table.items():
                        z=contact^pivot
                        denom=mass<<(s*(z.bit_count()//2))
                        discrepancy=abs(pf(z)*base-denom)
                        if discrepancy*worst.denominator>worst.numerator*denom:
                            worst=F(discrepancy,denom)
                assert worst<F(1,8) and sum(freq)==samples
                result.append(dict(p=float(p),L=width,height=height,samples=samples,
                    unique_syndromes=len(unique),states=1<<width,ratios=samples*(1<<width),
                    seed=[31919001,4,code,width,height],precision=s,
                    bits=width+(width+1)*width//2*(s+1),delta=0.125,
                    max_relative_error=float(worst),exact_max=str(worst),
                    syndrome_sha256=hashlib.sha256(words.astype('<i8').tobytes()).hexdigest()))
    return result
