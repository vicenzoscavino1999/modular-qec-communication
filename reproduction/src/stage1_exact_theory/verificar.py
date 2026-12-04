"""Independent integer syndrome law for checking boundary transfers."""
from collections import defaultdict

def edges(width, height):
    # Check bits follow row-major order, logical bit is low bit of full code.
    mid = height//2
    for y in range(height):
        for j in range(width):
            vertices = [(y,x) for x in (j-1,j) if 0 <= x < width-1]
            yield y < mid, j==0, j==width-1, vertices
        if y+1 < height:
            for x in range(width-1):
                yield y < mid, False, False, [(y,x),(y+1,x)]

def law(columns, p):
    # Integer convolution of independent physical edge bits.
    a, b = p.numerator, p.denominator-p.numerator
    mass = {0: 1}
    for v in columns:
        nxt = defaultdict(int)
        for state, weight in mass.items():
            nxt[state] += b*weight
            nxt[state^v] += a*weight
        mass = nxt
    return mass

def split(law_, width):
    out = defaultdict(dict)
    for key, val in law_.items():
        out[key>>width][key% (1<<width)] = val
    return out
