# Local processing separates communication from data access in modular surface codes

Vicenzo Scavino Alfaro · Code and derived data · v1.3.1

## Start here

The same software reproduces the 13 data graphics in the article and the revised preprint. After installation the checks run offline without TeX or quantum hardware.

1. Extract the full package to a writable folder and open a terminal beside `analysis/`, `hardware/` and `reproduction/`. Run all commands below from that folder.
2. Use **CPython 3.12.10** in a virtual environment. If needed, run `python -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `. .venv/bin/activate` on Linux.
3. Extract the [supplementary software](analysis/Supplementary_Software_1.zip) and install its dependencies.

```sh
python -m zipfile -e analysis/Supplementary_Software_1.zip software
python -m pip install -r reproduction/requirements.txt -r software/requirements.txt
```

4. Generate the figures and check the calculations, including the duration trends on Willow.

```sh
python -B software/make_figures.py --output figures
python -B software/verify.py
python -B software/willow_trends.py
```

The first command writes 13 PDFs to `figures/`. The second ends with **PASS QUICK**. The third checks the 78 series and six fitted slopes in `willow_series.csv` and `willow_trends.csv`. Keep Python assertions enabled.

## Match figures to data

Find a plot by its number in the article or in version 3 of [arXiv:2612.08578](https://arxiv.org/abs/2612.08578). The PDF filenames are the same in both versions. The other panels are diagrams drawn in TeX. Supplementary Notes 1–8 correspond to Appendices A–H of the preprint.

| Article | arXiv v3 | PDF in `figures/` | Inputs in this package |
| --- | --- | --- | --- |
| 1c | 1c | `constant_message.pdf` | `software/memory/`, three rounds and nine bits |
| 2 | 6 | `extended_certified_circuit.pdf` | [Circuit results](circuit/results_certified_point.json), `software/memory/`, `software/long_duration/` and `software/readout/forward_results.json` |
| 3 | 9 | `timing_windows.pdf` | `software/willow_series.csv` and `software/readout/` |
| Extended Data 1 | 5 | `fig3_comb_exact_dp.pdf` | [Forward](reproduction/data/comb_exact_dp.json.gz) and [reverse](feedback/results_comb_reverse_w200.json) communication |
| Extended Data 3 | 4 | `fig2_erasures_3L2_scale.pdf` | [Flagged erasures](reproduction/data/erasures_3L2.json.gz) |
| Extended Data 4 | 7 | `fig4_2p1d_stim_modular.pdf` | [Rotated memory](reproduction/data/circuit_2p1d.json.gz) |
| Extended Data 5 | 8 | `fig5_hardware.pdf` | [Boundary messages](hardware/results_soft_boundary.json), [loss contrasts](analysis/quera_loss_contrasts.json) and `software/matched/` |
| Extended Data 6 | 18 | `fig5a_willow_virtual_bipartition.pdf` | [Willow](reproduction/data/hardware_willow.json.gz) |
| Extended Data 7 | 19 | `fig5b_kunlun_ibm_virtual_bipartition.pdf` | [Kunlun and IBM](reproduction/data/hardware_kunlun_ibm.json.gz) |
| Supplementary 1 | 15 | `supp_duration.pdf` | `software/memory/` and `software/long_duration/` |
| Supplementary 3 | 3 | `fig1_area_law_2d_scale.pdf` | [Planar codes](reproduction/data/planar_2d.json.gz) |
| Supplementary 4 | 17 | `extended_soft_loss.pdf` | [Boundary messages](hardware/results_soft_boundary.json) and [neutral-atom losses](hardware/results_bluvstein.json) |
| Supplementary 5 | 16 | `supp_readout.pdf` | `software/readout/`, paired decisions and CPU times |

## Choose a deeper check

- **Raw measurements and readout.** Run `python -B software/verify.py --extensions` to isolate the comparisons in Sections 6.15 and 6.16 (Appendices F 15 and F 16 in the preprint) and the equal-bit controls. The two-stage bound and the finite-window tests use different protocols.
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

For Extended Data Fig. 5b, `software/README.txt` explains how to match the signs of the two loss contrasts. The [baseline guide](reproduction/README.md) gives the separate Kunlun and IBM instructions.

## Citation and reuse

Cite [software v1.3.1 on Zenodo](https://doi.org/10.5281/zenodo.25474172) using [CITATION.cff](CITATION.cff). Version 1.3.1 updates the figure guide and citation metadata. The computations and data are unchanged from [v1.3.0](https://doi.org/10.5281/zenodo.25464516). For earlier versions, [software v1.2.0](https://doi.org/10.5281/zenodo.25304459) accompanies [preprint v2](https://arxiv.org/abs/2612.08578v2) and [software v1.1.0](https://doi.org/10.5281/zenodo.24852187) accompanies [preprint v1](https://arxiv.org/abs/2612.08578v1).

[MIT covers the original software](LICENSE). The original figures and derived data are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Third-party records retain their original licences. The neutral-atom predictions and statistics derive from the CC BY 4.0 measurements of Dolev Bluvstein, Alexandra A. Geim and colleagues, partitioned and decoded here.

Original data are available from [Harvard/QuEra](https://doi.org/10.5281/zenodo.15685795), [Google Quantum AI](https://zenodo.org/records/13273331), [Ke Wang and colleagues](https://github.com/ZhideLu/Exp_BivariateBicycleCode/tree/09cc674091116ee898f8c8bbb2c9c57817e36f1c) and [Samuel Stein](https://zenodo.org/records/20768087).
