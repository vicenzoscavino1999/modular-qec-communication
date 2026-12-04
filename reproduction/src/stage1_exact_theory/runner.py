from fractions import Fraction as F
import json
from src.common import load
from . import minimal, frontera_finita as bell, caras, espectro
from .strips import disjoint_strip_test

def run():
    from src.stage2_planar_erasures.pfaffian_altura import validate_reference
    from src.stage4_circuit_2p1d.puente_2p1d_exacto import verify
    gold=load("finite_theory")
    assert json.loads(json.dumps(minimal.run()))==gold["13"]
    from . import plaqueta
    assert json.loads(json.dumps(plaqueta.verify()))==gold["17"]["plaqueta"]
    cert=gold["16"]["finito"]
    mass,scale=bell.table()
    one,lo,hi=bell.dual_one(mass,scale,F(9,10),F(658157,1528730))
    ids=[((x&5).bit_count()%2)+2*((x&10).bit_count()%2) for x in range(16)]
    two=bell.selective(bell.merged(mass,ids),scale,F(9,10))
    assert (str(one),str(two))==(cert["riesgo_optimo_un_bit"],cert["riesgo_protocolo_dos_bits"])
    assert cert["emisores_un_bit"]==32768
    strips=disjoint_strip_test()
    assert (strips["decoded_cases"],strips["bell_masks"],strips["external_flip_comparisons"])==(1604,256,1248)
    margin,block=caras.certificate(2,2,F(1449,10000),F(49999,100000))
    assert block==gold["18"]["ruido_alto"]
    ref=gold["18"]["espectro"][0]
    assert json.loads(json.dumps(espectro.experiment(ref["n"],F(ref["p"]),F(ref["alpha"]))))==ref
    assert validate_reference()["exact_ratios"]>0
    assert F(verify()["r0"])==F(1,2**72)
    return "1,296 vertices; 32,768 Bell encoders; 1,604 strip cases / 256 masks / 1,248 exterior changes; 2041/4800; 12,012 exteriors; Pfaffian/Walsh; r0=2^-72"
