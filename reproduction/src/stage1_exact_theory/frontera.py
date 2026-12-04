"""Paquete de A y regla de B para el parche Bell. Solo biblioteca estandar."""

from fractions import Fraction

from functools import lru_cache

from itertools import combinations

def bits_precision(k, odds, delta):
    # 2^-s <= delta / (k^2 Q^(2L-1)), for L=k-1.
    odds = Fraction(odds)
    q = max(odds, 1 / odds)
    bound = Fraction(k*k) * q**(2*k-3) / delta
    s = max(0, bound.numerator.bit_length() - bound.denominator.bit_length())
    if (1 << s)*bound.denominator < bound.numerator:
        s += 1
    return s

def even_contact(left_and_seam, k):
    return left_and_seam | ((left_and_seam.bit_count() % 2) << (k-1))

def pf_chart(k, pairs):
    @lru_cache(maxsize=None)
    def pf(mask):
        if not mask:
            return Fraction(1)
        first = mask & -mask
        i = first.bit_length()-1
        rest = mask ^ first
        remaining = rest
        sign = 1
        total = Fraction(0)
        while remaining:
            edge = remaining & -remaining
            j = edge.bit_length()-1
            total += sign * pairs[i,j] * pf(rest ^ edge)
            remaining ^= edge
            sign = -sign
        return total
    return pf

def sender(table, a, width, precision):
    # table maps absolute contact words to likelihoods for A's interior syndrome.
    k = width + 1
    pivot = min(table, key=lambda x: (-table[x],x))
    denom = table[pivot]
    scale = 1 << precision
    packet = tuple((scale*table[pivot^(1<<i)^(1<<j)])//denom
                   for i,j in combinations(range(k),2))
    header = (pivot & ((1 << width)-1)) ^ (a<<1)
    return header, packet

def receiver_chart(packet, width, precision):
    _, values = packet
    pairs = {ij: Fraction(v,1 << precision) for ij,v in
             zip(combinations(range(width+1),2), values, strict=True)}
    pf = pf_chart(width+1, pairs)
    return [pf(even_contact(w,width+1)) for w in range(1 << width)]
