from fractions import Fraction as F
from src.stage1_exact_theory.espectro import walsh
from src.common import load
def test_walsh_involution():
    weights=[2,3,5,7,11,13,17,19]
    assert list(walsh(walsh(weights.copy())))==[len(weights)*x for x in weights]
def test_strict_separation():
    test=load("finite_theory")["16"]["finito"]
    assert F(test["riesgo_protocolo_dos_bits"])<F(1,8)<F(test["riesgo_optimo_un_bit"])

def test_pfaffian_precision_across_half():
    from itertools import product
    from src.stage2_planar_erasures.pfaffian_altura import encode, precision, reconstruct, transfer

    width = 3
    delta = F(1, 4)
    for p, expected_bits in [(F(1, 100), 40), (F(1, 2), 6), (F(99, 100), 40)]:
        s = precision(width, p, delta)
        assert s == expected_bits
        for height in (1, 2):
            for syndrome in product(range(4), repeat=height):
                table = transfer(width, syndrome, p)
                pivot, (_, coefficients) = encode(table, width, s)
                pfaffian = reconstruct(width, coefficients)
                for word, mass in table.items():
                    mask = word ^ pivot
                    ratio = F(mass, table[pivot])
                    approximation = F(pfaffian(mask), 1 << (s * (mask.bit_count() // 2)))
                    assert abs(approximation - ratio) <= delta * ratio
