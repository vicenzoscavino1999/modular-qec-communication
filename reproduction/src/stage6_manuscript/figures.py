"""Rebuild one of the six vector plots in a fresh plotting process.

Plot indices 1 through 6 correspond to printed figures 3, 5, 6, 8, 9 and 10.
Printed figures 1, 2, 4 and 7 are TikZ schematics compiled from main.tex.
"""
import sys
from src.common import load
def run(index):
    if index==1:
        from src.stage2_planar_erasures.analisis_g3_19a import figure
        d=load("planar_2d");figure(d["points"],d["pfaffian"]["panel"],d["crossings"])
    elif index==2:
        from src.stage2_planar_erasures.analisis_g3_19b import figure
        d=load("erasures_3L2");figure({(r["n"],r["t_code"]):r for r in d["points"]})
    elif index==3:
        from src.stage3_comb_exact.figura_g3_19c import plot
        d=load("comb_exact_dp")
        integers=lambda obj:{int(k):v for k,v in obj.items()}
        for group in d["homogeneous"].values():
            group["rows"]=integers(group["rows"]);group["bounds"]=integers(group["bounds"])
            for row in group["rows"].values():
                for key in ("budgets","normalized_grid"):row[key]=integers(row[key])
        for key,rows in d["heterogeneous"].items():d["heterogeneous"][key]=integers(rows)
        plot(d)
    elif index==4:
        from src.stage4_circuit_2p1d.analisis_g3_19d import figure
        figure(load("circuit_2p1d")["points"])
    elif index==5:
        from src.stage5_hardware.g3_20a_willow import figure
        figure(load("hardware_willow"))
    elif index==6:
        from src.stage5_hardware.informe_g3_20b import figure
        figure(load("hardware_kunlun_ibm"), load("hardware_willow"))
    else:raise ValueError(index)
if __name__=="__main__":run(int(sys.argv[1]))
