# Communication and local access limits in modular surface codes

Vicenzo Scavino Alfaro · Code and derived data · v1.2.0

## Start here

The steps below regenerate the ten numerical figures and check the calculations against the supplied data. After installation they run offline, without TeX or access to quantum hardware.

1. Extract the full package to a writable folder. Open a terminal in the folder containing `analysis/`, `hardware/` and `reproduction/`. Run all commands on this page from that folder.
2. Use **CPython 3.12.10** in a virtual environment. If you need one, run `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `. .venv/bin/activate` on Linux.
3. Extract the [supplementary software](analysis/Supplementary_Software_1.zip) and install the dependencies. Leave the ZIP in `analysis/` because the plotting script reads it directly.

```sh
python -m zipfile -e analysis/Supplementary_Software_1.zip software
python -m pip install -r reproduction/requirements.txt -r software/requirements.txt
```

4. Generate the plots and run the quick checks.

```sh
python -B analysis/generar_figuras_np.py --output figures
python -B software/verify.py
```

Look for **ten PDFs** in `figures/` and **PASS QUICK** on the last line. Keep Python assertions enabled. To locate the local-access comparison, open `figures/extended_certified_circuit.pdf`.

## Match figures to data

The table uses the article and supplement numbering. The remaining figures are schematics drawn in TeX.

| Figure | PDF in `figures/` | Inputs |
| --- | --- | --- |
| 2 | `extended_certified_circuit.pdf` | [Circuit results](circuit/results_certified_point.json), `software/memory/` and `software/long_duration/` |
| 3 | `fig5_hardware.pdf` | [Willow, Kunlun and IBM](reproduction/data), [alternative messages](hardware/results_soft_boundary.json) and [paired loss contrasts](analysis/quera_loss_contrasts.json) |
| Extended Data 1 | `fig3_comb_exact_dp.pdf` | [Forward](reproduction/data/comb_exact_dp.json.gz) and [reverse](feedback/results_comb_reverse_w200.json) communication |
| Extended Data 3 | `fig2_erasures_3L2_scale.pdf` | [Flagged erasures](reproduction/data/erasures_3L2.json.gz) |
| Extended Data 4 | `fig4_2p1d_stim_modular.pdf` | [Rotated memory](reproduction/data/circuit_2p1d.json.gz) |
| Extended Data 5 | `extended_soft_loss.pdf` | [Boundary messages](hardware/results_soft_boundary.json) and [neutral-atom losses](hardware/results_bluvstein.json) |
| Extended Data 6 | `fig5a_willow_virtual_bipartition.pdf` | [Willow](reproduction/data/hardware_willow.json.gz) |
| Extended Data 7 | `fig5b_kunlun_ibm_virtual_bipartition.pdf` | [Kunlun and IBM](reproduction/data/hardware_kunlun_ibm.json.gz) |
| Supplementary 1 | `supp_duration.pdf` | `software/memory/` and `software/long_duration/` |
| Supplementary 3 | `fig1_area_law_2d_scale.pdf` | [Planar codes](reproduction/data/planar_2d.json.gz) |

## Choose a deeper check

- **Proofs and duration experiments.** Open `software/README.txt` after step 3. It maps the programs to the supplement and separates the 500,000-block intermediate run from the 400,000-block replay at 96 and 128 rounds.
- **Planar bounds and feedback.** The [planar scripts](planar) check Bell rows, alternating ownership and the critical rate. See [interactive protocols](feedback/verify_interactive.py) for the feedback checks.
- **Baseline experiments.** The [baseline guide](reproduction/README.md) covers the original planar, erasure, comb, circuit and hardware studies. Its figure numbers refer to the [earlier manuscript](reproduction/manuscript/main.pdf).
- **Circuit and comb simulations.** Run `python -B circuit/sim_certified_point.py` or `python -B feedback/comb_reverse_w200.py` in a separate copy. These scripts replace the corresponding output files. Timings depend on the computer.

## Optional replay from experimental records

The device comparisons split existing records in software. To repeat the Willow and Harvard/QuEra analyses from raw data, use a separate working copy with the setup above. The two `sources.py` commands download the required records. The last two commands recompute the paired comparisons and the distance-five loss control.

```sh
python -m pip install ldpc==2.4.1
python -B hardware/sources.py willow
python -B hardware/sources.py bluvstein
python -B hardware/verify_hw_v11.py
python -B software/compare_quera_flags.py hardware
```

For Fig. 3b, `software/README.txt` explains how to match the signs of the two loss contrasts. The [baseline guide](reproduction/README.md) gives the separate Kunlun and IBM instructions.

## Citation and reuse

Cite [v1.2.0 on Zenodo](https://doi.org/10.5281/zenodo.25304459) using [CITATION.cff](CITATION.cff). The [v1.1.0 archive](https://doi.org/10.5281/zenodo.24852187) accompanies the [earlier preprint](https://arxiv.org/abs/2612.08578v1).

[MIT covers the original software](LICENSE). The original figures and derived data are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party records retain their original licences. The neutral-atom predictions and statistics derive from the CC BY 4.0 measurements of Dolev Bluvstein, Alexandra A. Geim and colleagues, partitioned and decoded here.

Original data are available from [Harvard/QuEra](https://doi.org/10.5281/zenodo.15685795), [Google Quantum AI](https://zenodo.org/records/13273331), [Ke Wang and colleagues](https://github.com/ZhideLu/Exp_BivariateBicycleCode/tree/09cc674091116ee898f8c8bbb2c9c57817e36f1c) and [Samuel Stein](https://zenodo.org/records/20768087).
